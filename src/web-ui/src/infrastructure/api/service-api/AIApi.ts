 

import { api } from './ApiClient';
import { createTauriCommandError } from '../errors/TauriCommandError';
import type { SendMessageRequest } from './tauri-commands';
import type { ConnectionTestMessageCode } from '@/shared/utils/aiConnectionTestMessages';
import { isTauri } from '@tauri-apps/api/core';
import { listen } from '@tauri-apps/api/event';
import { getStoredReasoningEffort } from '@/infrastructure/config/services/reasoningPreferences';

export interface CreateAISessionRequest {
  session_id?: string;
  agent_type: string;
  model_name: string;
  description?: string;
}

export interface CreateAISessionResponse {
  session_id: string;
}

export interface ConnectionTestResult {
  success: boolean;
  response_time_ms: number;
  model_response?: string;
  message_code?: ConnectionTestMessageCode;
  error_details?: string;
}

export interface AiToolDefinition {
  name: string;
  description: string;
  /** JSON Schema 参数定义（与 OpenAI function calling 一致）。 */
  parameters: Record<string, unknown>;
}

export interface AiToolCall {
  id: string;
  name: string;
  arguments: Record<string, unknown>;
}

export interface AiCompleteOnceRequest {
  userPrompt: string;
  systemPrompt?: string;
  history?: { role: 'user' | 'assistant'; content: string }[];
  /** Supports "fast"/"primary" aliases; "fast" falls back to primary */
  modelId?: string;
  /** Whole-call timeout in seconds (Rust-side enforced) */
  timeoutSecs?: number;
  /**
   * 本地 RWKV 分模式初始 state（zero/chat/dispatch/delegate/clarify）。
   * 远端模型会被忽略；非法值明确报错。见 参考/灵动岛助手-RWKV分模式state-tuning 计划。
   */
  stateMode?: string;
  /** 工具声明：给了就允许模型直接产出 toolCalls（原生 function calling）。 */
  tools?: AiToolDefinition[];
  /**
   * 采样参数（可选）：只对 OpenAI 兼容本地模型（Spark 等 GGUF）生效。
   * 工具选择轮建议低温（0.2），成文轮可稍高（0.6）。
   */
  temperature?: number;
  topP?: number;
  topK?: number;
  /**
   * 生成长度上限（只对 OpenAI 兼容本地模型生效）。
   * 结构化小输出（分类/关键词/决策）必须给上限：实测 4B 无上限时会写到 2600+ tokens。
   */
  maxTokens?: number;
  /**
   * 思考强度档位（off/low/medium/high/max）。未传时自动取模型选择器详情里
   * 保存的本地偏好（按子模型 id）；远端模型生效，服务端按模型能力归一化。
   */
  reasoningEffort?: string;
}

/// 请求未显式指定思考档位时，按模型 id 取模型选择器保存的本地偏好。
function withStoredReasoningEffort(request: AiCompleteOnceRequest): AiCompleteOnceRequest {
  if (request.reasoningEffort) return request;
  const rawId = (request.modelId ?? '').trim();
  if (!rawId || rawId === 'fast' || rawId === 'primary') return request;
  if (
    rawId === 'local' ||
    rawId.startsWith('rwkv-local') ||
    rawId.startsWith('gguf-local:') ||
    rawId.startsWith('local-model:')
  ) {
    return request;
  }
  const subId = rawId.startsWith('ai00s:') ? rawId.slice('ai00s:'.length) : rawId;
  const effort = getStoredReasoningEffort(subId) ?? getStoredReasoningEffort(rawId);
  return effort ? { ...request, reasoningEffort: effort } : request;
}

export interface AiCompleteOnceResponse {
  text: string;
  /** 实际解析到的模型标识（诊断用；旧后端可能缺省）。 */
  model?: string;
  /** 实际生效的 state_mode（远端/未传为空）。 */
  stateMode?: string;
  /** 实际装载的 state 文件指纹（零态/未装载为空）。 */
  stateSha256?: string;
  /** 模型原生工具调用（文本协议回退由调用方处理）。 */
  toolCalls?: AiToolCall[];
}

export interface AiCompleteOnceStreamRequest extends AiCompleteOnceRequest {
  /** 生成上限 token 数（默认 512，与本地聊天一致）。 */
  maxTokens?: number;
  /** 停止串；缺省用本地聊天默认集合。 */
  stop?: string[];
}

export interface AiCompleteOnceStream {
  /** 按到达顺序排好的 token 流；没人消费时先排队。 */
  tokens: AsyncIterable<string>;
  /** 生成结束后的完整文本（被取消时是已生成的部分）。 */
  text: Promise<AiCompleteOnceResponse>;
}

/** 本地 RWKV 聊天默认停止串，与 `ai_complete_once` 的本地路径同源。 */
const RWKV_CHAT_STOP = [
  '\n\nUser:', '\n\nSystem:', '\n\nInstruction:', '\n\nInput:',
  '\n\n', '\nUser:', '</tool_call>'
];

/**
 * 复刻本地 RWKV 客户端的 ChatML 渲染（`messages_to_prompt_ex`）：
 * 分模式 state 请求固定 `System/User/Assistant` 块，生成点 `Assistant: `。
 */
function rwkvChatPrompt(request: AiCompleteOnceRequest) {
  // 与 Rust `sanitize_rwkv_content` 同口径：CRLF 归一、连续空行折叠、去掉尾部换行。
  const block = (value: string) => value.replace(/\r\n?/g, '\n').replace(/\n{2,}/g, '\n').replace(/\n+$/, '');
  const parts: string[] = [];
  const system = request.systemPrompt?.trim();
  if (system) parts.push(`System: ${block(system)}`);
  for (const message of request.history ?? []) {
    parts.push(`${message.role === 'user' ? 'User' : 'Assistant'}: ${block(message.content)}`);
  }
  parts.push(`User: ${block(request.userPrompt.trim())}`);
  return `${parts.join('\n\n')}\n\nAssistant: `;
}

/** 把事件回调式的 token 转成可 `for await` 的流，等待播报侧按顺序消费。 */
function tokenQueue() {
  const pending: string[] = [];
  let wake: (() => void) | undefined;
  let closed = false;
  function notify() { const resume = wake; wake = undefined; resume?.(); }
  return {
    push(token: string) { pending.push(token); notify(); },
    close() { closed = true; notify(); },
    [Symbol.asyncIterator](): AsyncIterator<string> {
      return {
        async next() {
          for (;;) {
            if (pending.length) return { value: pending.shift()!, done: false };
            if (closed) return { value: undefined, done: true };
            await new Promise<void>(resolve => { wake = resolve; });
          }
        },
      };
    },
  } satisfies AsyncIterable<string> & { push(token: string): void; close(): void };
}

export interface RemoteModelInfo {
  id: string;
  display_name?: string;
}

export class AIApi {
   
  async listModels(): Promise<any[]> {
    try {
      return await api.invoke('list_ai_models', { 
        request: {} 
      });
    } catch (error) {
      throw createTauriCommandError('list_ai_models', error);
    }
  }

   
  async getModelInfo(modelId: string): Promise<any> {
    try {
      return await api.invoke('get_model_info', { 
        request: { modelId } 
      });
    } catch (error) {
      throw createTauriCommandError('get_model_info', error, { modelId });
    }
  }

   
  async testConnection(config: any): Promise<ConnectionTestResult> {
    try {
      return await api.invoke('test_ai_connection', { 
        request: config 
      });
    } catch (error) {
      throw createTauriCommandError('test_ai_connection', error, { config });
    }
  }

   
  async testConfigConnection(config: any): Promise<ConnectionTestResult> {
    try {
      return await api.invoke('test_ai_config_connection', { 
        request: { config } 
      });
    } catch (error) {
      throw createTauriCommandError('test_ai_config_connection', error, { config });
    }
  }

   
  async sendMessage(request: SendMessageRequest): Promise<any> {
    try {
      return await api.invoke('send_ai_message', { 
        request 
      });
    } catch (error) {
      throw createTauriCommandError('send_ai_message', error, request);
    }
  }

   
  async initializeAI(config: any): Promise<void> {
    try {
      await api.invoke('initialize_ai', { 
        request: { config } 
      });
    } catch (error) {
      throw createTauriCommandError('initialize_ai', error, { config });
    }
  }

   
  async testAIConfigConnection(config: any): Promise<ConnectionTestResult> {
    try {
      return await api.invoke('test_ai_config_connection', { 
        request: { config } 
      });
    } catch (error) {
      throw createTauriCommandError('test_ai_config_connection', error, { config });
    }
  }

  async listModelsByConfig(config: any): Promise<RemoteModelInfo[]> {
    try {
      return await api.invoke<RemoteModelInfo[]>('list_ai_models_by_config', {
        request: { config }
      });
    } catch (error) {
      throw createTauriCommandError('list_ai_models_by_config', error, { config });
    }
  }

   
  async createAISession(config: CreateAISessionRequest): Promise<CreateAISessionResponse> {
    try {
      return await api.invoke('create_ai_session', { 
        request: config 
      });
    } catch (error) {
      throw createTauriCommandError('create_ai_session', error, { config });
    }
  }

   
  async invokeAICommand<T = any>(command: string, config: any, additionalArgs?: Record<string, any>): Promise<T> {
    try {
      const args = {
        config,
        ...additionalArgs
      };
      return await api.invoke(command, args);
    } catch (error) {
      throw createTauriCommandError(command, error, { config, additionalArgs });
    }
  }

  async fixMermaidCode(request: { sourceCode: string; errorMessage: string }): Promise<string> {
    try {
      return await api.invoke('fix_mermaid_code', {
        request
      });
    } catch (error) {
      throw createTauriCommandError('fix_mermaid_code', error, request);
    }
  }

  /**
   * One-shot completion that returns text directly (no session, no event
   * stream). Works from any window — unlike editor_ai events it needs no
   * event-capability grants. Use for lightweight inline AI features.
   */
  async completeOnce(request: AiCompleteOnceRequest): Promise<AiCompleteOnceResponse> {
    try {
      const payload = withStoredReasoningEffort(request);
      return await api.invoke<AiCompleteOnceResponse>('ai_complete_once', {
        request: payload
      });
    } catch (error) {
      throw createTauriCommandError('ai_complete_once', error, request);
    }
  }

  /**
   * 本地 RWKV 流式补全：边推理边发 `rwkv://token`，返回 token 流和完整文本。
   *
   * 只有本地 RWKV 支持；调用方仍可用 `text` 拿最终结果（与 completeOnce 同形）。
   * 先注册监听再发命令，避免丢掉开头几个 token。
   */
  async completeOnceStream(request: AiCompleteOnceStreamRequest): Promise<AiCompleteOnceStream> {
    if (!isTauri()) throw new Error('流式生成仅在桌面端可用');
    // 上一轮没结束的推理先停掉，它的残余 token 不能灌进本轮字幕。
    await api.invoke('rwkv_chat_stream_cancel').catch(() => {});
    const tokens = tokenQueue();
    const unlisten = await listen<string>('rwkv://token', event => {
      if (typeof event.payload === 'string' && event.payload) tokens.push(event.payload);
    });
    const text = (async () => {
      try {
        const value = await api.invoke<string>('rwkv_chat_stream', {
          prompt: rwkvChatPrompt(request),
          maxTokens: request.maxTokens ?? 512,
          stop: request.stop ?? RWKV_CHAT_STOP,
          // 分模式 chat 的采样由 Rust 侧 chat_sampling 覆盖，这里只保证参数齐全。
          temperature: 0.3,
          topP: 0.6,
          topK: 50,
          presencePenalty: 0,
          frequencyPenalty: 0.5,
          penaltyDecay: 0.99654026,
          sessionId: null,
          modelText: null,
          stateMode: request.stateMode ?? 'chat',
        });
        return {
          text: value.trim(),
          model: 'rwkv-local',
          stateMode: request.stateMode ?? 'chat',
        } satisfies AiCompleteOnceResponse;
      } catch (error) {
        throw createTauriCommandError('rwkv_chat_stream', error, { stateMode: request.stateMode });
      } finally {
        tokens.close();
        unlisten();
      }
    })();
    return { tokens, text };
  }
}


export const aiApi = new AIApi();
