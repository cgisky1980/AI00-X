import { useEffect, useState } from 'react'

/**
 * 灵动岛开关（localStorage 键 ai00-x:island-enabled，默认开启）。
 *
 * 关闭后岛不渲染，DSH 提问提醒回到左下角通知；同窗与跨窗都要即时同步。
 */
const KEY = 'ai00-x:island-enabled'
const EVENT = 'ai00-x:island-enabled-changed'

export function getIslandEnabled(): boolean {
  return localStorage.getItem(KEY) !== 'false'
}

export function setIslandEnabled(enabled: boolean): void {
  localStorage.setItem(KEY, enabled ? 'true' : 'false')
  window.dispatchEvent(new Event(EVENT))
}

export function useIslandEnabled(): boolean {
  const [enabled, setEnabled] = useState(getIslandEnabled)
  useEffect(() => {
    const sync = () => setEnabled(getIslandEnabled())
    window.addEventListener('storage', sync)
    window.addEventListener(EVENT, sync)
    return () => {
      window.removeEventListener('storage', sync)
      window.removeEventListener(EVENT, sync)
    }
  }, [])
  return enabled
}
