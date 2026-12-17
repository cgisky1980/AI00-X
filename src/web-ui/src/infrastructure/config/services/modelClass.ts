/**
 * modelClass — AI 模型三概念分类（Local / Ai00-API / 自定义远程 API）。
 *
 * - local: 本地推理模型（RWKV 本地 + llama.cpp GGUF 本地）
 * - ai00-api: 官方收费 API 服务（ai00s fake 入口，子模型列表由远程服务器下发）
 * - custom: 用户自填的远程 API 配置
 *
 * 数据层（ai.models）不变，仅 UI 层按此分类呈现。
 */
import type { AIModelConfig } from '../types';
import { invoke } from '@tauri-apps/api/core';
import { configManager } from './ConfigManager';

export type ModelClass = 'local' | 'ai00-api' | 'custom';

/** 本地模型：RWKV 本地推理 + llama.cpp GGUF 本地模型 */
export const isLocalModelConfig = (m: AIModelConfig): boolean => {
  const provider = (m.provider || '').trim().toLowerCase();
  const id = (m.id || '').trim().toLowerCase();
  return provider === 'rwkv' || id === 'rwkv-local' || id.startsWith('gguf-local:');
};

/** Ai00-API 入口条目（服务器子模型的统一 fake 载体） */
export const isAi00ApiEntry = (m: AIModelConfig): boolean =>
  (m.provider || '').trim().toLowerCase() === 'ai00s';

export const classifyModel = (m: AIModelConfig): ModelClass =>
  isAi00ApiEntry(m) ? 'ai00-api' : isLocalModelConfig(m) ? 'local' : 'custom';

/** 从 GGUF 本地模型的 model_name（gguf 文件绝对路径）提取干净显示名（文件 stem） */
export const getGgufModelDisplayName = (modelName: string): string => {
  const fileName = modelName.split(/[\\/]/).pop() || modelName;
  return fileName.replace(/\.gguf$/i, '');
};

/** 是否为本地模型引用（逻辑 `local`，或物理 RWKV / llama.cpp GGUF / curated 本地包）。 */
export const isLocalModelRef = (ref: string | null | undefined): ref is string => {
  const value = (ref ?? '').trim();
  return value === 'local'
    || value === 'rwkv-local'
    || value.startsWith('gguf-local:')
    || value.startsWith('local-model:');
};

/**
 * 当前用户选择的本地对话模型物理引用（灵动岛等固定本地入口使用）。
 *
 * 优先级：
 * 1. `ai.local_model`（唯一本地后端选择，物理引用）；
 * 2. primary 若仍是物理本地引用 → 沿用；
 * 3. 默认用已就绪的 GGUF 本地模型（Spark-X2.6）；
 * 4. 都没有 → 回落到 RWKV，保持旧机器可用。
 */
export const resolveLocalChatRef = async (): Promise<string> => {
  try {
    const selected = await configManager.getConfig<string>('ai.local_model');
    const selectedRef = (selected ?? '').trim();
    if (isLocalModelRef(selectedRef) && selectedRef !== 'local') return selectedRef;
  } catch {
    // 配置尚未就绪：继续走默认本地模型
  }
  try {
    const defaults = await configManager.getConfig<{ primary?: string }>('ai.default_models');
    const ref = (defaults?.primary ?? '').trim();
    if (isLocalModelRef(ref) && ref !== 'local') return ref;
  } catch {
    // 配置尚未就绪：继续走默认本地模型
  }
  try {
    const catalog = await invoke<Array<{ key: string; downloaded: boolean; resolved_path?: string | null }>>(
      'gguf_builtin_catalog',
    );
    const ready = catalog.find(entry => entry.downloaded && entry.resolved_path);
    if (ready) return `local-model:${ready.key}`;
  } catch {
    // 非 Tauri 环境或目录不可用：仍优先 Spark 虚拟引用，Rust 侧缺失时回退 RWKV
  }
  return 'local-model:spark-x2.6-4b-q8';
};
