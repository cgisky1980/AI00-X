/**
 * 浏览器当前页共享上下文（跨窗口，同源 localStorage）。
 *
 * 浏览器窗口的 URL 轮询在地址变化时写入；灵动岛路由与 chat 上下文按需读取。
 * 只存 URL（标题需要页面内脚本回传，当前未接），并用 TTL 防止陈旧页面误导路由。
 */
export interface BrowserPage {
  url: string
  updatedAt: number
}

const KEY = 'ai00-x:browser-current-page'
const TTL_MS = 30 * 60_000

export function readBrowserPage(now = Date.now()): BrowserPage | undefined {
  try {
    const value = JSON.parse(localStorage.getItem(KEY) || 'null') as Partial<BrowserPage> | null
    if (!value || typeof value.url !== 'string' || !/^https?:\/\//i.test(value.url)) return
    if (!Number.isFinite(value.updatedAt) || now - (value.updatedAt as number) > TTL_MS) return
    return { url: value.url, updatedAt: value.updatedAt as number }
  } catch {
    return undefined
  }
}

export function writeBrowserPage(url: string) {
  if (!/^https?:\/\//i.test(url)) return
  try {
    localStorage.setItem(KEY, JSON.stringify({ url, updatedAt: Date.now() }))
  } catch {
    // 存储失败不影响浏览。
  }
}
