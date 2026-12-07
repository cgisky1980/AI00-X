import { useEffect, useState } from 'react'
import BrowserPanel from './scenes/browser/BrowserPanel'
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
  return <main className="browser-window">
    {pages.length > 1 && <nav>{pages.map(page => <button key={page.id} aria-pressed={active === page.id}
      onClick={() => select(page.id)}>{new URL(page.url).hostname}</button>)}</nav>}
    {pages.map(page => <section hidden={page.id !== active} key={page.id}>
      <BrowserPanel isActive={page.id === active} initialUrl={page.url} taskId={page.id} />
    </section>)}
  </main>
}
