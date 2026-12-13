import type { AIMemory } from './aiMemoryApi'

export function eligibleMemory(m: AIMemory, now = Date.now()) {
  const confidence = m.confidence ?? 1
  return m.enabled && (m.scope ?? 'user') === 'user' && m.kind !== 'belief'
    && confidence > 0 && confidence <= 1
    && (m.valid_from == null || Date.parse(m.valid_from) <= now)
    && (m.valid_until == null || Date.parse(m.valid_until) > now)
}
