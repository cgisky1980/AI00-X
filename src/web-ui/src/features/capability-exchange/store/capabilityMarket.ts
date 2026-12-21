/**
 * N1 模拟市场 UI 状态辅助（所有金额、费率、通过门槛、状态迁移以服务端为准）。
 */

import type { MarketOrder } from '../types'

export function marketKey(prefix: string): string {
  return `${prefix}:${Date.now()}:${Math.random().toString(36).slice(2, 8)}`
}

function fnv1a(text: string): string {
  let hash = 2166136261
  for (let i = 0; i < text.length; i += 1) {
    hash ^= text.charCodeAt(i)
    hash = Math.imul(hash, 16777619)
  }
  return (hash >>> 0).toString(16).padStart(8, '0')
}

/** 生成本地模拟验收/争议证据摘要（仅标识本地演练输入，不含现场数据）。 */
export function simEvidenceDigest(seed: string): string {
  return `ev-${fnv1a(seed)}`
}

export function isOrderTerminal(order: Pick<MarketOrder, 'status'>): boolean {
  return order.status === 'settled' || order.status === 'released'
}
