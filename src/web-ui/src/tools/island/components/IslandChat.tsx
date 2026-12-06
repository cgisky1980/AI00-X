import { useEffect, useRef, useState } from 'react'
import { ArrowUp, Mic } from 'lucide-react'
import { aiApi } from '@/infrastructure/api/service-api/AIApi'
import { ModelSelector } from '@/shared/components/ModelSelector'
import { active, assistants, attention, labels, question, submit, transition } from '../store/concierge'
import { advanceDesk, updateTicket, useConcierge } from '../store/conciergeStore'
import { followWorkbench, openReview } from '../store/conciergeWorkbench'
import { useIslandVoice } from '../hooks/useIslandVoice'

export function IslandChat({ visible, target, select }: {
  visible: boolean; target?: string; select: (id?: string) => void
}) {
  const { desk, update } = useConcierge()
  const ticket = desk.tickets.find(t => t.id === target)
  const [draft, setDraft] = useState('')
  const [model, setModel] = useState(() => localStorage.getItem('ai00-x:island-model') || 'primary')
  const [error, setError] = useState('')
  const [opening, setOpening] = useState(false)
  const input = useRef<HTMLInputElement>(null)
  const log = useRef<HTMLDivElement>(null)
  const waiting = desk.tickets.filter(attention)
  async function send(text: string, source: '文字' | '语音', dest = target) {
    const next = submit(useConcierge.getState().desk, text, source, dest)
    update(() => next)
    if (!next.offline) setDraft('')
    else setDraft(text)
    const response = next.messages.at(-1)
    if (!response?.needsAnswer) return response?.text ?? ''
    let answer: string
    try {
      const history = next.messages.slice(-20, -1).filter(m => !m.needsAnswer)
      answer = (await aiApi.completeOnce({ modelId: model, userPrompt: history.map(m => m.role + '：' + m.text).join('\n') })).text
    } catch { answer = '模型回答失败，可以切换模型后重试。' }
    update(d => ({ ...d, messages: d.messages.map(m => m.id === response.id ? { ...m, text: answer, needsAnswer: false } : m) }))
    return answer
  }
  const voice = useIslandVoice(visible, text => send(text, '语音'))
  useEffect(() => {
    const timer = window.setInterval(advanceDesk, 500)
    const unsub = followWorkbench()
    return () => { window.clearInterval(timer); unsub() }
  }, [])
  useEffect(() => { if (visible) input.current?.focus() }, [visible, target])
  useEffect(() => { if (log.current) log.current.scrollTop = log.current.scrollHeight }, [desk.messages.length, visible])
  if (!visible) return null
  return <section className="island-chat" aria-label="总管家">
    <div className="island-chat__meta"><small>本地任务演示</small>
      <button onClick={() => update(d => ({ ...d, offline: !d.offline }))}>{desk.offline ? '恢复模拟连接' : '模拟断线'}</button></div>
    {desk.offline && <p role="status">连接已断开，显示上次进展。</p>}
    {waiting.length > 0 && voice.mode === 'idle' && <button className="island-chat__notice" onClick={() => select(waiting[0].id)}>
      需要你 · {waiting[0].phase === 'question' ? question(waiting[0]) : waiting[0].title + ' · ' + labels[waiting[0].phase]}
    </button>}
    <div className="island-chat__scroll">
      {desk.tickets.map(t => <button className="island-chat__ticket" key={t.id} aria-pressed={target === t.id} onClick={() => select(t.id)}>
        <strong>{t.title}</strong><small>{t.owner} · {labels[t.phase]}</small></button>)}
      {ticket && <article className="island-chat__detail">
        <strong>{ticket.title}</strong><small>{new Date(ticket.updated).toLocaleTimeString()} · {labels[ticket.phase]}</small>
        {ticket.notes.map((note, i) => <p key={i}>{note}</p>)}
        {ticket.nextOwner && <p>等待{ticket.nextOwner}接单</p>}
        {ticket.result && <details><summary>预览交付物</summary><p>{ticket.result}</p></details>}
        {active(ticket) && !['stopping','changing','review'].includes(ticket.phase) && <>
          <label>负责人 <select value={ticket.owner} disabled={desk.offline} onChange={e => send('改派给' + e.target.value, '文字')}>
            {assistants.map(a => <option key={a}>{a}</option>)}</select></label>
          <button disabled={desk.offline} onClick={() => send('停止这项委托', '文字')}>停止委托</button>
        </>}
        {ticket.phase === 'working' && <button onClick={() => updateTicket(ticket.id, t => transition(t, 'failed'))}>模拟投递失败</button>}
        {ticket.phase === 'failed' && <button disabled={desk.offline} onClick={() => updateTicket(ticket.id, t => transition(t, 'queued'))}>重新投递</button>}
        {(ticket.phase === 'review' || ticket.workbenchId) && <button disabled={opening} onClick={async () => {
          setOpening(true); setError('')
          try { await openReview(ticket) } catch (e) { setError(String(e)) } finally { setOpening(false) }
        }}>{opening ? '正在打开…' : '在工作台查看结果'}</button>}
      </article>}
      <div ref={log} role="log">{desk.messages.slice(-30).map(m => <p key={m.id}><small>{m.role} · {m.source}</small>{m.text}</p>)}</div>
    </div>
    {desk.pending && <div>请选择委托：{desk.tickets.filter(active).map(t => <button key={t.id} onClick={() => {
      if (desk.pending) send(desk.pending.text, desk.pending.source, t.id)
      select(t.id)
    }}>{t.title}</button>)}</div>}
    {ticket && <button className="island-chat__target" onClick={() => select(undefined)}>补充给：{ticket.title} ×</button>}
    {ticket?.phase === 'question' && <strong>{question(ticket)}</strong>}
    {(error || voice.error) && <small role="alert">{error || voice.error}</small>}
    {voice.mode !== 'idle' && <div role="status">{voice.mode === 'speaking' ? '正在播报' : voice.caption || '正在收音…'}
      <button onClick={voice.cancel}>{voice.mode === 'speaking' ? '停止播报' : '取消本句'}</button></div>}
    <button className="island-chat__talk" type="button" aria-pressed={voice.mode === 'listening'}
      onContextMenu={e => e.preventDefault()}
      onPointerDown={e => { if (e.isPrimary && e.button === 0) { e.currentTarget.setPointerCapture(e.pointerId); void voice.listen() } }}
      onPointerUp={e => { if (e.isPrimary) voice.release() }} onPointerCancel={voice.cancel}
      onBlur={() => { if (voice.mode === 'listening') voice.cancel() }}>
      <Mic aria-hidden="true"/>{voice.mode === 'listening' ? '松开发送' : '按住说话'}
    </button>
    <div className="island-chat__meta">
      <ModelSelector currentMode="agent-composer" controlledValue={model === 'primary' ? null : model}
        displayLabel={model === 'primary' ? '默认对话模型' : model} showEffortBadge={false}
        onControlledSelect={ref => { setModel(ref); localStorage.setItem('ai00-x:island-model', ref) }} />
      {model !== 'primary' && <button type="button" onClick={() => {
        localStorage.removeItem('ai00-x:island-model')
        setModel('primary')
      }}>恢复默认模型</button>}
    </div>
    <form onSubmit={e => { e.preventDefault(); if (draft.trim()) send(draft, '文字') }}>
      <input ref={input} aria-label="给总管家的消息" placeholder={ticket ? '补充这项委托…' : '有什么事交给我？'} value={draft} onChange={e => setDraft(e.target.value)} />
      <button disabled={!draft.trim()} aria-label="发送"><ArrowUp/></button>
    </form>
  </section>
}
