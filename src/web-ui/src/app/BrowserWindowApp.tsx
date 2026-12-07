import { useEffect, useState } from 'react'
import { Globe, X } from 'lucide-react'
import BrowserPanel from './scenes/browser/BrowserPanel'
import { WindowTitleBar } from '@/infrastructure/windows/WindowTitleBar'
import { subscribeWindowMessage, takePendingWindowGroup } from '@/infrastructure/windows/windowBus'

interface Page { id: string; url: string }
export default function BrowserWindowApp() {
  const [pages, setPages] = useState<Page[]>([])
  const [active, select] = useState('')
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
  return <WindowTitleBar title="浏览器" leading={tabs}>
    <main className="browser-window">
    {pages.map(page => <section hidden={page.id !== active} key={page.id}>
      <BrowserPanel isActive={page.id === active} initialUrl={page.url} taskId={page.id} />
    </section>)}
    </main>
  </WindowTitleBar>
}
