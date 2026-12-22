/**
 * modelClass — AI 模型三概念分类（Local / Ai00-API / 自定义远程 API）。
 *
 * - local: 本地推理模型（自研 `ai00-engine` 承载的 GGUF）
 * - ai00-api: 官方收费 API 服务（ai00s fake 入口，子模型列表由远程服务器下发）
 * - custom: 用户自填的远程 API 配置
 *
 * 数据层（ai.models）不变，仅 UI 层按此分类呈现。
 */
import type { AIModelConfig } from '../types';
import { invoke } from '@tauri-apps/api/core';
import { configManager } from './ConfigManager';

export type ModelClass = 'local' | 'ai00-api' | 'custom';

/** 本地模型：自研引擎 GGUF（含旧 rwkv-local 条目兼容） */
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
 * 3. 默认用已就绪的自研引擎 GGUF；
 * 4. 都没有 → 空串（调用方回落到远端）。
 */
export const resolveLocalChatRef = async (): Promise<string> => {
  const legacyAlias = (ref: string) => ref === 'rwkv-local' || ref.startsWith('rwkv-local:');
  try {
    const selected = await configManager.getConfig<string>('ai.local_model');
    const selectedRef = (selected ?? '').trim();
    if (isLocalModelRef(selectedRef) && selectedRef !== 'local' && !legacyAlias(selectedRef)) return selectedRef;
  } catch {
    // 配置尚未就绪：继续走默认本地模型
  }
  try {
    const defaults = await configManager.getConfig<{ primary?: string }>('ai.default_models');
    const ref = (defaults?.primary ?? '').trim();
    if (isLocalModelRef(ref) && ref !== 'local' && !legacyAlias(ref)) return ref;
  } catch {
    // 配置尚未就绪：继续走默认本地模型
  }
  try {
    const catalog = await invoke<Array<{ key: string; downloaded: boolean; resolved_path?: string | null }>>(
      'gguf_builtin_catalog',
    );
    const ready = catalog.find(entry => entry.downloaded && entry.resolved_path);
    if (ready?.resolved_path) return `gguf-local:${ready.resolved_path}`;
  } catch {
    // 非 Tauri 环境或目录不可用
  }
  return '';
};
