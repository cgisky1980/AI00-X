/**
 * Workbench session binding (host side).
 *
 * Implements 《工作台插件规范》§6.2 precondition ①②:
 * - The host owns the `projectId → sessions` mapping (plugins never store
 *   session ids). 一个工程可以有多条对话，`activeSessionId` 记录当前活跃项。
 *   Persisted in localStorage, validated against `dshSession.list()` on use
 *   (stale entries are dropped).
 * - 目录约定：每类工作台有一个**固定总工作目录**（承载工作台自己的
 *   `AGENTS.md`），每个项目是其中的一个子目录，也就是会话的工作目录。
 *   建会话前宿主写入项目级 `AGENTS.local.md`（内联工作台约定），dsh
 *   workbench preset 只从工程子目录发现指令（不向上递归）。
 */

import { invoke } from '@tauri-apps/api/core';
import { dshEngine, dshSession } from '@/infrastructure/api/service-api/DshAPI';
import { configManager } from '@/infrastructure/config/services/ConfigManager';
import {
  publishWindowMessage,
  queueWindowIntent,
} from '@/infrastructure/windows/windowBus';
import { useTodoStore } from '@/tools/todo/store/todoStore';
import type { WorkbenchEntry } from './workbenchRegistry';

const STORAGE_KEY = 'ai00-x.workbench-sessions.v1';

/**
 * 跨窗口打开「外部会话」的总线消息类型（策看板 → 工作台 AI 区）。
 *
 * 只带会话引用与展示标题：会话本体、cwd 与历史一律留在 dsh 引擎侧，
 * 宿主不复制、不迁移（P1 边界：只迁入口）。
 */
export const WORKBENCH_OPEN_SESSION = 'workbench:open-session';

/**
 * 跨窗口「定位到某张任务卡」的总线消息类型（overlay 通知 → 工作台任务场景）。
 *
 * 和 open-session 一样走「先落 pending 再广播」：工作台窗口可能没开，
 * 刚拉起的窗口订阅建立前的广播会丢，启动时从 pending 里取回来。
 */
export const WORKBENCH_FOCUS_TASK = 'workbench:focus-task';

export interface WorkbenchFocusTaskIntent {
  taskId: string;
}

/**
 * 工作台内置场景 id：`@settings` = 系统设置页。
 *
 * 与 `@tasks` / `@projects` 同属内置场景（不进插件 registry，不走卸载判定）。
 * 设置从独立窗口合并进来后，这个 id 是外部入口（灵动岛 / 托盘）唯一需要知道的
 * 目标——调用方只管发意图，不关心工作台内部怎么渲染。
 */
export const WORKBENCH_SETTINGS_SCENE_ID = '@settings';

/**
 * 跨窗口「打开工作台的某个内置场景」的意图（当前只有设置页用它）。
 *
 * 走 queueWindowIntent + 广播双时序：工作台窗口可能没开，冷启动订阅建立前
 * 的广播会丢，启动时从 pending 取回。TTL 与 open-session/focus-task 同档。
 */
export const WORKBENCH_OPEN_SCENE = 'workbench:open-scene';

export interface WorkbenchOpenSceneIntent {
  sceneId: string;
  /** 设置场景的目标 tab（如 `models`）；其它场景忽略。 */
  tab?: string;
}

/**
 * 同窗口导航事件：`BroadcastChannel` 会丢弃本窗口自己发出的消息（回声抑制），
 * 工作台内部的调用（如模型选择器的「管理自定义 API」）只走总线会看起来「没反应」。
 */
const WORKBENCH_SCENE_LOCAL_EVENT = 'ai00-x:workbench-open-scene';

/** 打开工作台并切到指定内置场景（开窗与发意图由调用方分别做）。 */
export function requestWorkbenchScene(sceneId: string, tab?: string): void {
  const payload: WorkbenchOpenSceneIntent = { sceneId, ...(tab ? { tab } : {}) };
  queueWindowIntent<WorkbenchOpenSceneIntent>(WORKBENCH_OPEN_SCENE, payload, 120_000);
  publishWindowMessage<WorkbenchOpenSceneIntent>(WORKBENCH_OPEN_SCENE, payload);
  try {
    window.dispatchEvent(
      new CustomEvent<WorkbenchOpenSceneIntent>(WORKBENCH_SCENE_LOCAL_EVENT, { detail: payload }),
    );
  } catch {
    // 非浏览器环境（构建期/测试）忽略：总线与 pending 仍然生效
  }
}

/** 订阅同窗口的「打开内置场景」请求，返回退订函数。 */
export function subscribeWorkbenchSceneRequest(
  listener: (intent: WorkbenchOpenSceneIntent) => void,
): () => void {
  const handler = (event: Event): void => {
    const detail = (event as CustomEvent<WorkbenchOpenSceneIntent>).detail;
    if (detail) listener(detail);
  };
  window.addEventListener(WORKBENCH_SCENE_LOCAL_EVENT, handler);
  return () => window.removeEventListener(WORKBENCH_SCENE_LOCAL_EVENT, handler);
}

/** 通知里的「去批准 / 去验收」：开窗（或聚焦）+ 定位到该任务。 */
export function requestWorkbenchTaskFocus(taskId: string): void {
  const payload: WorkbenchFocusTaskIntent = { taskId };
  // 冷启动（先建窗再加载页面）可能远超默认 10s：与 open-session 用同一档 TTL。
  queueWindowIntent<WorkbenchFocusTaskIntent>(WORKBENCH_FOCUS_TASK, payload, 120_000);
  publishWindowMessage<WorkbenchFocusTaskIntent>(WORKBENCH_FOCUS_TASK, payload);
}

export interface WorkbenchOpenSessionIntent {
  sessionId: string;
  /** 会话工作目录（只读展示；缺失时宿主用 session/list 反查，仍不建会话）。 */
  cwd?: string;
  /** 展示用标题（如任务名）。 */
  title?: string;
}

/**
 * 应用侧主模型引用 → dsh 引擎可用的模型引用。
 *
 * 引擎（ai-bridge）只认 `ai00-x` provider 下的模型 id；网关会把
 * `ai00s:<子模型>` 交给 client_factory 解析，本地则走 `rwkv-local`。
 * 其他应用模型（自定义 API 等）在引擎侧没有凭据，回落到 AI00-API 主模型槽。
 */
function toEngineModelRef(primary: string | null | undefined): string {
  const ref = (primary ?? '').trim();
  if (!ref || ref === 'auto') return 'ai00-api';
  if (ref.startsWith('ai00s:')) return ref;
  if (ref === 'local' || ref === 'rwkv-local' || ref.startsWith('gguf-local:') || ref.startsWith('local-model:')) return ref;
  return 'ai00-api';
}

/**
 * 复用会话的旧入口模型迁移：`ai00-salvo` → 当前应用主模型。
 * 失败不影响使用（网关仍接受旧 id）。
 */
async function migrateLegacyModel(sessionId: string): Promise<void> {
  try {
    const models = await dshSession.models(sessionId);
    if (models.current?.model !== 'ai00-salvo') return;
    const defaults = await configManager.getConfig<{ primary?: string }>('ai.default_models');
    await dshSession.selectModel(sessionId, 'ai00-x', toEngineModelRef(defaults?.primary));
  } catch {
    // 迁移失败不阻断绑定
  }
}

export interface BoundSession {
  sessionId: string;
  cwd: string;
  /** 建会话时的规约模式；老绑定没有该字段时按 delivery 处理。 */
  mode?: 'delivery' | 'creative';
  /** 宿主侧建会话时刻（毫秒）：列表排序与空标题兜底。 */
  createdAt?: number;
}

/** 一个工程下的全部对话（每条 = 一个 dsh 会话）与当前活跃项。 */
export interface ProjectSessionBinding {
  activeSessionId: string;
  sessions: BoundSession[];
}

/** 旧版单会话绑定：读取时自动迁移成 `ProjectSessionBinding`。 */
type StoredProjectBinding = ProjectSessionBinding | BoundSession;
type BindingTable = Record<string, Record<string, StoredProjectBinding>>;

function isRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value) && typeof value === 'object';
}

function normalizeSession(value: unknown): BoundSession | null {
  if (!isRecord(value)) return null;
  const sessionId = typeof value.sessionId === 'string' ? value.sessionId : '';
  const cwd = typeof value.cwd === 'string' ? value.cwd : '';
  if (!sessionId || !cwd) return null;
  const mode =
    value.mode === 'creative' || value.mode === 'delivery' ? value.mode : undefined;
  const createdAt = typeof value.createdAt === 'number' ? value.createdAt : undefined;
  return {
    sessionId,
    cwd,
    ...(mode ? { mode } : {}),
    ...(createdAt !== undefined ? { createdAt } : {}),
  };
}

function normalizeProjectBinding(value: unknown): ProjectSessionBinding | null {
  if (!isRecord(value)) return null;
  if (Array.isArray(value.sessions) && typeof value.activeSessionId === 'string') {
    const sessions = value.sessions
      .map(normalizeSession)
      .filter((item): item is BoundSession => Boolean(item));
    if (sessions.length === 0) return null;
    const activeSessionId = sessions.some((item) => item.sessionId === value.activeSessionId)
      ? value.activeSessionId
      : sessions[sessions.length - 1].sessionId;
    return { activeSessionId, sessions };
  }
  const legacy = normalizeSession(value);
  return legacy ? { activeSessionId: legacy.sessionId, sessions: [legacy] } : null;
}

function readTable(): BindingTable {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed = JSON.parse(raw) as unknown;
    return isRecord(parsed) ? (parsed as BindingTable) : {};
  } catch {
    return {};
  }
}

function writeTable(table: BindingTable): void {
  try {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(table));
  } catch {
    // 写盘失败不影响本次会话（运行态调用方仍持有 sessionId）
  }
}

/** 读取一个工程下的全部会话（自动兼容旧版单会话绑定）。 */
export function getProjectSessions(
  workbenchId: string,
  projectId: string,
): ProjectSessionBinding | null {
  return normalizeProjectBinding(readTable()[workbenchId]?.[projectId]);
}

function writeProjectBinding(
  workbenchId: string,
  projectId: string,
  binding: ProjectSessionBinding,
): void {
  const table = readTable();
  table[workbenchId] = { ...table[workbenchId], [projectId]: binding };
  writeTable(table);
}

/** 追加一条会话并设为活跃（同一 sessionId 去重）。 */
function noteBoundSession(
  workbenchId: string,
  projectId: string,
  binding: BoundSession,
): void {
  const current = getProjectSessions(workbenchId, projectId);
  const sessions = [
    ...(current?.sessions ?? []).filter((item) => item.sessionId !== binding.sessionId),
    binding,
  ];
  writeProjectBinding(workbenchId, projectId, {
    activeSessionId: binding.sessionId,
    sessions,
  });
}

/** 把已有会话设为当前活跃；会话不在绑定表里时返回 false。 */
export function setActiveBoundSession(
  workbenchId: string,
  projectId: string,
  sessionId: string,
): boolean {
  const binding = getProjectSessions(workbenchId, projectId);
  if (!binding || !binding.sessions.some((item) => item.sessionId === sessionId)) return false;
  if (binding.activeSessionId !== sessionId) {
    writeProjectBinding(workbenchId, projectId, { ...binding, activeSessionId: sessionId });
  }
  return true;
}

/** Drop a binding (stale session or explicit reset). */
export function forgetBoundSession(workbenchId: string, projectId: string): void {
  const table = readTable();
  if (!table[workbenchId]?.[projectId]) return;
  delete table[workbenchId][projectId];
  writeTable(table);
}

export interface EnsuredWorkbenchSession {
  sessionId: string;
  cwd: string;
  /** True when a new dsh session was created (false = reused binding). */
  created: boolean;
}

/**
 * 新建一个 workbench preset 的 dsh 会话（cwd 已由 `workbench_prepare_project` 准备好）。
 *
 * 默认模型跟随应用侧主模型（AI00-API 具体子模型 / 本地 RWKV），而不是把会话钉在
 * 网关入口上——引擎默认（deepseek-official）未配 key 时每回合 MISSING_CREDENTIAL。
 * 任务场景（内置「任务」）与会话绑定共用这一个创建口，避免两处各写一份。
 */
export async function createWorkbenchPresetSession(
  cwd: string,
  agentPreset = 'workbench',
  modelOverride?: string,
  recoverCreate?: (error: unknown) => Promise<{ sessionId: string }>,
): Promise<string> {
  const startedAt = performance.now();
  // workbench preset：指令根发现止于工程自身（AGENTS.local.md 作 rootMarker），
  // 不向上递归收集宿主仓库的 AGENTS.md
  const creating = dshSession.create({ cwd, agentPreset });
  const { sessionId } = await (recoverCreate ? creating.catch(recoverCreate) : creating);
  const createMs = Math.round(performance.now() - startedAt);
  if (modelOverride && modelOverride !== 'primary') {
    try {
      const selectStarted = performance.now();
      await dshSession.selectModel(sessionId, 'ai00-x', modelOverride);
      console.info(`[workbenchSession] preset=${agentPreset} create=${createMs}ms select=${Math.round(performance.now() - selectStarted)}ms`);
      return sessionId;
    } catch {
      // 选中的模型不在引擎目录（如旧别名 fast/ai00-salvo）：回落到应用主模型，不留无模型会话。
    }
  }
  try {
    const defaults = await configManager.getConfig<{ primary?: string }>('ai.default_models');
    const selectStarted = performance.now();
    await dshSession.selectModel(sessionId, 'ai00-x', toEngineModelRef(defaults?.primary));
    console.info(`[workbenchSession] preset=${agentPreset} create=${createMs}ms select=${Math.round(performance.now() - selectStarted)}ms (default)`);
  } catch {
    // 配置或模型目录暂不可用时保持引擎默认，用户可在输入区自己选
  }
  return sessionId;
}

/** 宿主侧准备工程目录与 agent 文件（幂等）；taskId 非空时把任务卡写进 loop 规约。 */
function makeProjectPreparer(
  entry: WorkbenchEntry,
  projectId: string,
  projectTitle: string | undefined,
  externalRoot: string | null,
): (taskId: string | null) => Promise<string> {
  return async (taskId) => {
    const ctx = await invoke<{ workbenchRoot: string; projectRoot: string }>(
      'workbench_prepare_project',
      {
        workbenchId: entry.id,
        dataDirName: entry.dataDir,
        workbenchTitle: entry.title,
        agentInstructions: entry.agentInstructions ?? null,
        projectId,
        projectTitle: projectTitle ?? null,
        taskId,
        executionMode: entry.executionMode ?? null,
        projectRoot: externalRoot,
      },
    );
    return ctx.projectRoot;
  };
}

/**
 * 在已准备好的工程目录里新建一条会话并登记为当前活跃对话。
 *
 * 内部工程 = 工作台新任务：先补登任务卡（origin='workbench'），把 taskId 写进
 * AGENTS.local.md 的 loop 规约，再建会话并回填 agentSessionId。外部工程（策移交
 * 或导入目录）不走任务卡，工作台约定内联进首条简报。
 */
async function createSessionForProject(
  entry: WorkbenchEntry,
  projectId: string,
  projectTitle: string | undefined,
  externalRoot: string | null,
  prepare: (taskId: string | null) => Promise<string>,
  root: string,
): Promise<EnsuredWorkbenchSession> {
  const mode = entry.executionMode ?? 'delivery';
  let taskId = '';
  if (!externalRoot) {
    // ⚠️ 必须先 load：todoStore.save() 是「整份内存数据落盘」，没读过盘就建卡会
    // 把文件里的旧任务全部覆盖掉（工作台窗口不一定会先访问任务场景）。
    if (!useTodoStore.getState().loaded) await useTodoStore.getState().load();
    const task = useTodoStore.getState().createWorkbenchTask({
      title: projectTitle?.trim() || entry.title,
      workbenchId: entry.id,
    });
    taskId = task.id;
    await prepare(task.id);
  }

  const sessionId = await createWorkbenchPresetSession(root);
  noteBoundSession(entry.id, projectId, {
    sessionId,
    cwd: root,
    mode,
    createdAt: Date.now(),
  });
  if (taskId) useTodoStore.getState().updateTask(taskId, { agentSessionId: sessionId });

  // 首条任务简报：把任务卡交到 agent 手里；用户还没提需求时只要求它待命，
  // 不许自行开工（避免空需求就改文件）。外部工程目录不写 `AGENTS.local.md`，
  // 因此把工作台约定内联进首条简报（一次性注入，后续靠会话历史延续）。
  // 创作工作台不走计划卡、也不消费 taskId，简报只会在聊天里留下内部噪声，直接跳过。
  const skipBrief = entry.executionMode === 'creative' && !externalRoot;
  const brief = externalRoot
    ? [
        `本会话已被 Ai00-X 工作台「${entry.title}」绑定到用户已有工程：${projectTitle ?? projectId}（${root}）。`,
        '这是用户已有目录：只在工程根内读写，不要创建、覆盖或整理无关文件。',
        entry.agentInstructions?.trim()
          ? `工作台约定：\n${entry.agentInstructions.trim()}`
          : '',
        '用户还没有提出具体需求时，只回复一句「已就绪，请描述要做什么」，不要创建或修改任何文件。',
      ]
        .filter(Boolean)
        .join('\n\n')
    : [
        `本会话已被 Ai00-X 工作台「${entry.title}」登记为任务卡 ${taskId}（工程：${projectTitle ?? projectId}）。`,
        entry.executionMode === 'creative'
          ? 'Creative contract: see ./AGENTS.local.md (story artifacts are the plan; no plan card / approval gate).'
          : 'Loop contract: see ./AGENTS.local.md (delivery workflow, approval gate, evidence gate).',
        '用户还没有提出具体需求时，只回复一句「已就绪，请描述要做什么」，不要创建或修改任何文件。',
      ].join('\n\n');
  if (!skipBrief) {
    await dshSession.prompt(sessionId, brief).catch(() => undefined);
  }

  return { sessionId, cwd: root, created: true };
}

/**
 * Ensure a live dsh session is bound to (workbench, project):
 * prepare workbench root + project subdir + agent files → reuse or create the
 * session with `cwd = project root`.
 */
async function doEnsureWorkbenchSession(
  entry: WorkbenchEntry,
  projectId: string,
  projectTitle?: string,
  externalProjectRoot?: string,
): Promise<EnsuredWorkbenchSession> {
  // 引擎必须先就绪（session/create 依赖 sidecar 在线）
  await dshEngine.ensureReady();

  /** 外部工程目录：跳过宿主目录生成与 AGENTS.local.md 写入（不污染用户已有工程）。 */
  const externalRoot = externalProjectRoot?.trim() || null;

  // 宿主侧准备目录与 agent 文件：工作台总目录 / 工作台 AGENTS.md /
  // 项目子目录 / 项目 AGENTS.local.md（全部幂等）。
  // 此时还不知道要复用还是新建会话，不传 taskId（新建分支会再写一次）。
  const prepare = makeProjectPreparer(entry, projectId, projectTitle, externalRoot);
  const root = await prepare(null);

  const mode = entry.executionMode ?? 'delivery';
  const binding = getProjectSessions(entry.id, projectId);
  if (binding) {
    try {
      const { items } = await dshSession.list();
      const alive = new Set(items.map((s) => s.sessionId));
      // 外部目录不写 AGENTS.local.md，模式只影响首条简报，无需因模式变化重建会话。
      const usable = binding.sessions.filter(
        (s) =>
          alive.has(s.sessionId) &&
          s.cwd === root &&
          (externalRoot !== null || (s.mode ?? 'delivery') === mode),
      );
      if (usable.length > 0) {
        const preferred =
          usable.find((s) => s.sessionId === binding.activeSessionId) ??
          usable[usable.length - 1];
        // 顺手清掉失效会话（引擎里已删除 / cwd 或模式不再匹配），列表不误导人。
        if (
          usable.length !== binding.sessions.length ||
          preferred.sessionId !== binding.activeSessionId
        ) {
          writeProjectBinding(entry.id, projectId, {
            activeSessionId: preferred.sessionId,
            sessions: usable,
          });
        }
        await migrateLegacyModel(preferred.sessionId);
        return { sessionId: preferred.sessionId, cwd: preferred.cwd, created: false };
      }
    } catch {
      // 引擎暂不可达 → 按失效处理，重建会话
    }
    forgetBoundSession(entry.id, projectId);
  }

  return createSessionForProject(
    entry,
    projectId,
    projectTitle,
    externalRoot,
    prepare,
    root,
  );
}

/** 同一 (workbench, project) 的并发 ensure 共享一个 promise（快速连点/重复上报时防重复建会话）。 */
const inflight = new Map<string, Promise<EnsuredWorkbenchSession>>();

/**
 * Ensure a live dsh session is bound to (workbench, project)。同键并发去重；
 * 不同工程的绑定互不阻塞（调用方自行处理「最后一次选择生效」的时序）。
 */
export async function ensureWorkbenchSession(
  entry: WorkbenchEntry,
  projectId: string,
  projectTitle?: string,
  externalProjectRoot?: string,
): Promise<EnsuredWorkbenchSession> {
  const key = `${entry.id}/${projectId}`;
  const existing = inflight.get(key);
  if (existing) return existing;
  const promise = doEnsureWorkbenchSession(
    entry,
    projectId,
    projectTitle,
    externalProjectRoot,
  ).finally(() => {
    inflight.delete(key);
  });
  inflight.set(key, promise);
  return promise;
}

/**
 * 同一工程下新开一条对话（不替换已有会话，历史保留在绑定表里可切换）。
 *
 * 与 `ensureWorkbenchSession` 共用准备与创建链路；并发连点共享同一个 promise，
 * 落定后再次调用才会真的再建一条。
 */
export async function createWorkbenchConversation(
  entry: WorkbenchEntry,
  projectId: string,
  projectTitle?: string,
  externalProjectRoot?: string,
): Promise<EnsuredWorkbenchSession> {
  const key = `new:${entry.id}/${projectId}`;
  const existing = inflight.get(key);
  if (existing) return existing;
  const promise = (async () => {
    // 引擎必须先就绪（session/create 依赖 sidecar 在线）
    await dshEngine.ensureReady();
    const externalRoot = externalProjectRoot?.trim() || null;
    const prepare = makeProjectPreparer(entry, projectId, projectTitle, externalRoot);
    const root = await prepare(null);
    return createSessionForProject(
      entry,
      projectId,
      projectTitle,
      externalRoot,
      prepare,
      root,
    );
  })().finally(() => {
    inflight.delete(key);
  });
  inflight.set(key, promise);
  return promise;
}
