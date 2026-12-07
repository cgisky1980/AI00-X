/**
 * @ai00-x/dsh-browser — Ai00-X 受控浏览器工具插件
 *
 * 把宿主（Ai00-X 桌面客户端）里的**直接 CDP 浏览器驱动**注册成 dsh 工具：
 *   http://127.0.0.1:2100/ai00-internal/browser/*
 *
 * 工具定义单一真源是同目录的 `tools.json`（P3.2）：注册时按它生成 schema，
 * 并在**派发前**做参数校验——缺字段、类型错、枚举越界、`@ref` 形状不对都在
 * 工具边界直接抛错，不进浏览器、不启停页面。
 *
 * 每个工具的结果都以统一信封（P1.2）作为第一个文本块返回：
 *   { success, summary, duration_ms, data, artifacts, error }
 * 宿主侧据此判定成功/失败与生成进度摘要，不再猜文本前缀。
 *
 * 会话隔离：每个 agent 会话一个页面，宿主按 sessionId 复用；页面导航后旧 ref
 * 失效，必须重新 browser_snapshot。
 */

import { readFile } from "node:fs/promises";

const name = "ai00-x-browser";
const inject = ["tools"];

/** 插件标识（npm 包名；宿主内部 API 按此头做 per-plugin scope 授权）。 */
const PLUGIN_ID = "@ai00-x/dsh-browser";

/** 默认宿主地址（Ai00-X 桌面客户端内嵌 Salvo，仅本机监听）。 */
const DEFAULT_BASE_URL = "http://127.0.0.1:2100";
/** 内部 token 环境变量名（与客户端 AI00_S_INTERNAL_TOKEN 约定一致）。 */
const TOKEN_ENV = "AI00_S_INTERNAL_TOKEN";

/** 文本块快捷构造。 */
const text = (s) => [{ type: "text", text: String(s) }];

function makeClient(baseURL, token) {
  async function call(path, body, signal) {
    const response = await fetch(`${baseURL}/ai00-internal${path}`, {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-ai00-internal-token": token,
        "x-ai00-plugin-id": PLUGIN_ID,
      },
      body: JSON.stringify(body ?? {}),
      signal,
    });
    const raw = await response.text().catch(() => "");
    let value;
    try {
      value = JSON.parse(raw);
    } catch {
      value = { raw };
    }
    if (!response.ok) {
      const message = value?.error?.message ?? `HTTP ${response.status}: ${raw.slice(0, 300)}`;
      throw new Error(`Ai00-X host API error: ${message}`);
    }
    return value;
  }
  return { post: (path, body, signal) => call(path, body, signal) };
}

/** 会话 id：优先取执行上下文里的 agent id（每个会话一个受控页面）。 */
function sessionOf(args, exec) {
  return (
    String(args?.sessionId ?? "").trim() ||
    String(exec?.agent?.id ?? exec?.agent?.sessionId ?? "").trim()
  );
}

function requireSession(args, exec) {
  const session = sessionOf(args, exec);
  if (!session) throw new Error("cannot resolve session id");
  return session;
}

// ---------------------------------------------------------------------------
// 参数校验（P3.2：工具边界即拒，不进浏览器）
// ---------------------------------------------------------------------------

function typeOf(value) {
  if (Array.isArray(value)) return "array";
  if (value === null) return "null";
  return typeof value;
}

/**
 * 按 tools.json 的 JSON Schema 子集校验参数。
 * 支持：type / required / enum / minLength / pattern / additionalProperties:false。
 * 违规抛 Error，消息点名具体字段。
 */
export function validateArgs(toolName, schema, args) {
  const value = args ?? {};
  if (typeOf(value) !== "object") {
    throw new Error(`${toolName}: arguments must be an object`);
  }
  const properties = schema?.properties ?? {};
  for (const key of schema?.required ?? []) {
    if (value[key] === undefined || value[key] === null || value[key] === "") {
      throw new Error(`${toolName}: missing required field "${key}"`);
    }
  }
  if (schema?.additionalProperties === false) {
    for (const key of Object.keys(value)) {
      if (!(key in properties)) {
        throw new Error(`${toolName}: unknown field "${key}"`);
      }
    }
  }
  for (const [key, spec] of Object.entries(properties)) {
    const item = value[key];
    if (item === undefined || item === null) continue;
    const expected = spec?.type;
    if (expected && typeOf(item) !== expected) {
      throw new Error(`${toolName}: field "${key}" must be ${expected}, got ${typeOf(item)}`);
    }
    if (Array.isArray(spec?.enum) && !spec.enum.includes(item)) {
      throw new Error(`${toolName}: field "${key}" must be one of ${spec.enum.join(" | ")}`);
    }
    if (typeof item === "string") {
      if (typeof spec?.minLength === "number" && item.trim().length < spec.minLength) {
        throw new Error(`${toolName}: field "${key}" must not be empty`);
      }
      if (spec?.pattern && !new RegExp(spec.pattern).test(item)) {
        throw new Error(`${toolName}: field "${key}" does not match ${spec.pattern}`);
      }
    }
  }
  return value;
}

// ---------------------------------------------------------------------------
// 统一信封（P1.2）
// ---------------------------------------------------------------------------

function envelope(value, summary, artifacts, data) {
  return {
    success: true,
    summary,
    duration_ms: typeof value?.durationMs === "number" ? value.durationMs : undefined,
    data: data ?? value,
    ...(artifacts?.length ? { artifacts } : {}),
  };
}

function failureEnvelope(tool, error) {
  return {
    success: false,
    summary: `${tool} 失败`,
    error: { message: String(error?.message ?? error) },
  };
}

/** 把信封 + 一行人话一起渲染成工具结果文本块。 */
function renderEnvelope(env, human) {
  return [{ type: "text", text: JSON.stringify(env) }, ...text(human)];
}

function fillSummary(template, args, value) {
  return template
    .replace("{url}", String(value?.url ?? args?.url ?? ""))
    .replace("{target}", String(args?.target ?? ""))
    .replace("{count}", String(Array.isArray(value?.elements) ? value.elements.length : 0));
}

// ---------------------------------------------------------------------------
// 工具派发表：工具名 → 宿主端点 + 参数映射 + 人话回执
// ---------------------------------------------------------------------------

const DISPATCH = {
  browser_navigate: {
    path: "/browser/navigate",
    body: (args, session) => ({
      sessionId: session,
      url: String(args.url),
      ...(args.wait_until ? { waitUntil: String(args.wait_until) } : {}),
    }),
    human: (args, value) => `opened ${value?.url ?? args.url}`,
    data: (value) => ({ url: value?.url, title: value?.title }),
  },
  browser_snapshot: {
    path: "/browser/snapshot",
    body: (args, session) => ({
      sessionId: session,
      ...(args.scope ? { scope: String(args.scope) } : {}),
      ...(typeof args.since_revision === "number" ? { sinceRevision: args.since_revision } : {}),
    }),
    // 紧凑回执：一行一个元素，模型不必解析整份 JSON；正文截断到 2000 字。
    human: (_args, value) => {
      if (value?.unchanged) return `${value?.url ?? ""} unchanged (revision ${value?.revision})`;
      const lines = (value?.elements ?? [])
        .map((el) => {
          const kind = [el.tag, el.type ? `[${el.type}]` : "", el.role ? ` role=${el.role}` : ""].join("");
          const label = el.text ? ` "${el.text}"` : "";
          return `${el.ref} ${kind}${el.disabled ? " (disabled)" : ""}${label}`;
        })
        .join("\n");
      const text = String(value?.text ?? "").slice(0, 2000);
      return [
        `${value?.url ?? ""} · ${(value?.elements ?? []).length} elements${
          value?.truncated ? " (truncated)" : ""
        } · revision ${value?.revision}`,
        lines,
        text ? `---\n${text}` : "",
      ]
        .filter(Boolean)
        .join("\n");
    },
    data: (value) => ({
      url: value?.url,
      title: value?.title,
      revision: value?.revision,
      unchanged: value?.unchanged === true,
      truncated: value?.truncated === true,
      elementCount: Array.isArray(value?.elements) ? value.elements.length : 0,
    }),
  },
  browser_click: {
    path: "/browser/click",
    body: (args, session) => ({ sessionId: session, target: String(args.target) }),
    human: (args) => `clicked ${args.target}`,
    data: (value) => ({ target: value?.target, text: value?.text }),
  },
  browser_fill: {
    path: "/browser/fill",
    body: (args, session) => ({
      sessionId: session,
      target: String(args.target),
      text: String(args.text ?? ""),
      ...(args.field_type ? { fieldType: String(args.field_type) } : {}),
    }),
    human: (args) => `filled ${args.target}`,
    data: (value) => ({ target: value?.target }),
  },
  browser_screenshot: {
    path: "/browser/screenshot",
    body: (args, session) => ({
      sessionId: session,
      fullPage: args.full_page === true,
      annotate: args.annotate === true,
    }),
    human: (_args, value) => `screenshot saved to ${value?.path}`,
    artifacts: (value) => (value?.path ? [String(value.path)] : []),
    data: (value) => ({ path: value?.path, annotated: value?.annotated === true }),
  },
  browser_eval: {
    path: "/browser/eval",
    body: (args, session) => ({
      sessionId: session,
      expression: String(args.expression),
    }),
    human: (_args, value) => `eval -> ${String(value?.value ?? "").slice(0, 2000)}`,
    data: (value) => ({ value: value?.value }),
  },
  browser_close: {
    path: "/browser/close",
    body: (_args, session) => ({ sessionId: session }),
    human: () => "browser page closed",
    data: (value) => ({ ok: value?.ok === true }),
  },
};

function defineTools(ctx, api, definitions) {
  for (const definition of definitions) {
    const dispatch = DISPATCH[definition.name];
    if (!dispatch) {
      ctx.logger.warn(`${name}: no dispatch for tool ${definition.name}, skipped`);
      continue;
    }
    ctx.tools.register({
      name: definition.name,
      description: definition.description,
      parameters: definition.parameters,
      output: {
        schema: definition.output,
        render: (_args, value) => {
          const env = value?.success === false ? value : value?.__envelope ?? value;
          return renderEnvelope(env, dispatch.human(_args, value?.data ?? value));
        },
      },
      isConcurrencySafe: () => definition.concurrencySafe === true,
      async execute(args, exec) {
        // 1) 工具边界校验：不合规直接抛错，浏览器页面都不会碰。
        const validated = validateArgs(definition.name, definition.parameters, args);
        const session = requireSession(validated, exec);
        // 2) 派发到宿主；宿主失败返回失败信封（模型看得到原因，宿主侧也能判失败）。
        try {
          const value = await api.post(
            dispatch.path,
            dispatch.body(validated, session),
            exec.signal
          );
          const summary = fillSummary(definition.summary ?? definition.name, validated, value);
          return {
            ...value,
            __envelope: envelope(
              value,
              summary,
              dispatch.artifacts?.(value),
              dispatch.data?.(value)
            ),
          };
        } catch (error) {
          return failureEnvelope(definition.name, error);
        }
      },
    });
  }
}

async function loadDefinitions() {
  const url = new URL("../tools.json", import.meta.url);
  const raw = await readFile(url, "utf8");
  const parsed = JSON.parse(raw);
  return Array.isArray(parsed?.tools) ? parsed.tools : [];
}

/** 本插件注册的全部工具名（restrict 模式与宿主对齐时用）。 */
const TOOL_NAMES = Object.keys(DISPATCH);

async function apply(ctx, config) {
  if (config?.mode === "restrict") {
    const filter = {};
    if (Array.isArray(config.allow) && config.allow.length > 0) filter.allow = config.allow;
    if (Array.isArray(config.deny) && config.deny.length > 0) filter.deny = config.deny;
    if (Object.keys(filter).length === 0) {
      ctx.logger.warn(`${name}: restrict mode without allow/deny, nothing to do`);
      return;
    }
    try {
      ctx.tools.restrict(filter);
    } catch (error) {
      const own = (filter.deny ?? []).filter((tool) => TOOL_NAMES.includes(tool));
      if (filter.allow === undefined && own.length > 0) {
        try {
          ctx.tools.restrict({ deny: own });
          ctx.logger.warn(`${name}: restrict narrowed to own tools (${error?.message ?? error})`);
          return;
        } catch (retryError) {
          ctx.logger.warn(`${name}: restrict failed (${retryError?.message ?? retryError})`);
          return;
        }
      }
      ctx.logger.warn(`${name}: restrict failed (${error?.message ?? error})`);
    }
    return;
  }

  const baseURL = config?.baseURL ?? DEFAULT_BASE_URL;
  const token = process.env[TOKEN_ENV] ?? "";
  if (!token) {
    ctx.logger.warn(
      `${name}: ${TOKEN_ENV} not set; host API auth will fail unless the host uses its default token`
    );
  }
  const definitions = await loadDefinitions();
  const api = makeClient(baseURL, token);
  defineTools(ctx, api, definitions);
  ctx.logger.info(
    `${name}: registered ${definitions.length} controlled browser tools -> ${baseURL}`
  );
}

export { name, inject, apply };
