/**
 * 模型思考强度（reasoning_effort）本地偏好。
 *
 * 服务端模型目录下发 `reasoning: { efforts, default }`，用户在模型选择器详情里
 * 选定的档位按子模型 id 存 localStorage；请求侧（DSH 会话档位 / ai_complete_once）
 * 优先使用会话或存储的偏好，未设置时由服务端应用模型默认档位。
 */

const STORAGE_KEY = 'ai00x.reasoningEffort.v1';

/** 档位显示名（与模型选择器详情卡一致）。 */
export const REASONING_EFFORT_LABELS: Record<string, string> = {
  off: '关闭',
  minimal: '极低',
  low: '轻',
  medium: '中',
  high: '高',
  max: '极高',
};

/** 档位 id → 显示名（未知 id 原样返回）。 */
export function reasoningEffortLabel(id?: string | null): string {
  if (!id) return '';
  return REASONING_EFFORT_LABELS[id] ?? id;
}

function readEffortMap(): Record<string, string> {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (!raw) return {};
    const parsed: unknown = JSON.parse(raw);
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
    return parsed as Record<string, string>;
  } catch {
    return {};
  }
}

/** 读取某个子模型（服务端模型 id）保存的思考档位。 */
export function getStoredReasoningEffort(modelId: string): string | undefined {
  const value = readEffortMap()[modelId];
  return typeof value === 'string' && value ? value : undefined;
}

/** 保存思考档位偏好并广播变更事件。 */
export function setStoredReasoningEffort(modelId: string, effort: string): void {
  try {
    const map = readEffortMap();
    if (map[modelId] === effort) return;
    map[modelId] = effort;
    localStorage.setItem(STORAGE_KEY, JSON.stringify(map));
    window.dispatchEvent(
      new CustomEvent('ai00x:reasoning-effort-changed', { detail: { modelId, effort } })
    );
  } catch {
    // localStorage 不可用时仅本次状态生效（详情卡仍会即时高亮）
  }
}
