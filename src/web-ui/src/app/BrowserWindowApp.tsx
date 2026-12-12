import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { Globe, X } from 'lucide-react'
import BrowserPanel from './scenes/browser/BrowserPanel'
import { WindowTitleBar } from '@/infrastructure/windows/WindowTitleBar'
import { subscribeWindowMessage, takePendingWindowGroup } from '@/infrastructure/windows/windowBus'

interface Page { id: string; url: string }
export default function BrowserWindowApp() {
  const [pages, setPages] = useState<Page[]>([])
  const [active, select] = useState('')
  const [menu, setMenu] = useState<HTMLDivElement | null>(null)
  const [clearance, setClearance] = useState(0)
  const content = useRef<HTMLElement>(null)
  useLayoutEffect(() => {
    if (!menu) { setClearance(0); return }
    // The page is a native child WebView above all DOM layers. Reserve the menu's
    // footprint so the existing viewport observer moves and resizes that child.
    const measure = () => {
      if (content.current) setClearance(Math.max(0, Math.ceil(menu.getBoundingClientRect().bottom - content.current.getBoundingClientRect().top)))
    }
    const observer = new ResizeObserver(measure)
    observer.observe(menu)
    const frame = requestAnimationFrame(measure)
    window.addEventListener('resize', measure)
    return () => { cancelAnimationFrame(frame); observer.disconnect(); window.removeEventListener('resize', measure) }
  }, [menu])
  useEffect(() => {
    const receive = () => {
      const added = takePendingWindowGroup<Page>('browser:open').filter(page =>
        /^[a-f0-9-]{36}$/.test(page.id) && /^https?:\/\//i.test(page.url))
      if (!added.length) return
      setPages(previous => [...previous, ...added.filter(page => !previous.some(old => old.id === page.id))])
      select(added[added.length - 1].id)
    }
    const off = subscribeWindowMessage(message => { if (message.type === 'browser:open') receive() })
    // WebView2 can miss a cross-window broadcast while its window is backgrounded.
    const checkPending = window.setInterval(receive, 500)
    receive()
    return () => { off(); window.clearInterval(checkPending) }
  }, [])
  // target="_blank" / window.open 由 Rust 侧 NewWindowRequested 接管后发到这里，
  // 浏览器窗口负责开新标签页。
  useEffect(() => {
    let unlisten: (() => void) | undefined
    void import('@tauri-apps/api/event')
      .then(({ listen }) => listen<{ url?: string }>('browser:popup', ({ payload }) => {
        const url = payload?.url
        if (!url || !/^https?:\/\//i.test(url)) return
        const id = crypto.randomUUID()
        setPages(previous => [...previous, { id, url }])
        select(id)
      }))
      .then(stop => { unlisten = stop })
      .catch(() => {})
    return () => unlisten?.()
  }, [])
  const tabs = pages.length > 0 && <nav className="browser-window__tabs" aria-label="网页标签">{pages.map((page, index) => {
      const host = new URL(page.url).hostname.replace(/^www\./, '')
      return <div key={page.id} className="browser-window__tab" data-active={active === page.id}>
        <button type="button" className="browser-window__select" title={page.url} aria-pressed={active === page.id}
          onClick={() => select(page.id)}><Globe aria-hidden="true" /><span>{host}</span></button>
        {pages.length > 1 && <button type="button" className="browser-window__close" aria-label={'关闭 ' + host}
          onClick={() => {
            if (active === page.id) select((pages[index + 1] ?? pages[index - 1]).id)
            setPages(current => current.filter(item => item.id !== page.id))
          }}><X aria-hidden="true" /></button>}
      </div>
    })}</nav>
  return <WindowTitleBar title="浏览器" leading={tabs} skinMenuRef={setMenu}>
    <main className="browser-window" ref={content} style={{ boxSizing: 'border-box', paddingTop: clearance }}>
    <section hidden={!!active}>
      <BrowserPanel isActive={!active} />
    </section>
    {pages.map(page => <section hidden={page.id !== active} key={page.id}>
      <BrowserPanel isActive={page.id === active} initialUrl={page.url} taskId={page.id} />
    </section>)}
    </main>
  </WindowTitleBar>
}
