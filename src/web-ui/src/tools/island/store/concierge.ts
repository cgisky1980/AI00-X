// Local, deterministic transport for the island prototype. Only acknowledged assignments may advance.
export const assistants = ['执行助手', '资料助手', '写作助手'] as const
export type Assistant = typeof assistants[number]
export type Phase = 'queued' | 'working' | 'question' | 'review' | 'done' | 'stopping' | 'stopped' | 'failed' | 'changing'
export const labels: Record<Phase, string> = {
  queued: '等待接单', working: '执行中', question: '需要你回答', review: '等待验收', done: '已验收',
  stopping: '停止中', stopped: '已停止', failed: '投递失败', changing: '改派中',
}
export interface Ticket {
  id: string; title: string; owner: Assistant; nextOwner?: Assistant; assignment: string
  phase: Phase; updated: number; due: number; notes: string[]; answered: boolean
  result?: string; workbenchId?: string
}
interface Message { id: string; text: string; role: '你' | '总管家'; target?: string; source: '文字' | '语音'; needsAnswer?: boolean }
export interface Desk { tickets: Ticket[]; messages: Message[]; pending?: { text: string; source: Message['source'] }; offline: boolean }
export const emptyDesk = (): Desk => ({ tickets: [], messages: [], offline: false })
const id = () => crypto.randomUUID()
export const active = (t: Ticket) => t.phase !== 'stopped' && t.phase !== 'done'
export const attention = (t: Ticket) => ['question', 'review', 'failed'].includes(t.phase)
export const question = (t: Ticket) => /调研|调查/.test(t.title) ? '调研范围包含付费产品吗？' : '这项委托还有哪些范围要求？'
export function transition(t: Ticket, phase: Phase, now = Date.now()): Ticket {
  const delay = phase === 'working' ? 9000 : ['queued', 'changing', 'stopping'].includes(phase) ? 1200 : 0
  return { ...t, phase, updated: now, due: delay ? now + delay : 0 }
}
export function acknowledge(t: Ticket, assignment: string, due: number, now: number): Ticket {
  if (assignment !== t.assignment || !due || due !== t.due || now < due) return t
  if (t.phase === 'stopping') return transition(t, 'stopped', now)
  if (t.phase === 'queued' || t.phase === 'changing') return transition({ ...t, owner: t.nextOwner ?? t.owner, nextOwner: undefined }, 'working', now)
  if (t.phase !== 'working') return t
  if (/调研|调查/.test(t.title) && !t.answered) return transition(t, 'question', now)
  const result = /提纲/.test(t.title)
    ? '演示提纲\n1. 口述两项委托，查看分工。\n2. 插话调整调研范围，演示并行执行。\n3. 打开计划卡，验收交付物。'
    : '演示交付摘要：' + t.title + '\n范围：' + (t.notes.join('；') || '按原委托') + '\n请核对范围与预期交付。'
  return transition({ ...t, result }, 'review', now)
}
export function changeOwner(t: Ticket, owner: Assistant) {
  return transition({ ...t, assignment: id(), nextOwner: owner }, 'changing')
}
function newTicket(title: string): Ticket {
  return transition({ id: id(), title, owner: /提纲|写作/.test(title) ? '写作助手' : '执行助手',
    assignment: id(), phase: 'queued', updated: 0, due: 0, notes: [], answered: false }, 'queued')
}
export function submit(desk: Desk, input: string, source: Message['source'], target?: string, request = id()): Desk {
  const text = input.trim()
  if (!text || desk.messages.some(m => m.id === request)) return desk
  const live = desk.tickets.filter(active)
  const message: Message = { id: request, text, target, source, role: '你' }
  const reply = (answer: string, tickets = desk.tickets, pending?: Desk['pending']): Desk => ({
    ...desk, tickets, pending, messages: [...desk.messages, message, { id: id(), role: '总管家', text: answer, target: message.target, source }],
  })
  if (desk.offline) return reply('模拟连接已断开。恢复后可重新发送这条消息。')
  const named = live.filter(t => text.includes(t.title) || ['调研', '提纲'].some(k => text.split(/[，,]/)[0].includes(k) && t.title.includes(k)))
  const selected = target ? desk.tickets.find(t => t.id === target) : named.length === 1 ? named[0] : undefined
  if (/还剩|进度|谁在|在忙|哪些委托|怎么样了/.test(text)) {
    const owner = assistants.find(a => text.includes(a))
    const tickets = selected ? [selected] : live.filter(t => !owner || t.owner === owner)
    return reply(tickets.map(t => t.title + ' · ' + t.owner + ' · ' + labels[t.phase]).join('\n') || '目前没有进行中的委托。')
  }
  const steer = !!target || /^(只|改|补充|停|取消)|交给|改派/.test(text)
  if (steer) {
    const t = selected ?? (!target && live.length === 1 ? live[0] : undefined)
    if (!t) return live.length ? reply('这句话要交给哪项委托？', desk.tickets, { text, source }) : reply('目前没有可修改的委托。')
    if (!active(t)) return reply('这项委托已结束。')
    if (t.phase === 'stopping') return reply('正在等待停止回执。')
    message.target = t.id
    const owner = assistants.find(a => text.includes(a))
    let next: Ticket
    if (/停一下|停止|取消委托/.test(text)) next = transition({ ...t, assignment: id() }, 'stopping')
    else if (owner && /交给|改派/.test(text)) next = changeOwner(t, owner)
    else next = transition({ ...t, notes: [...t.notes, text], answered: t.answered || t.phase === 'question' }, t.phase === 'changing' ? 'changing' : 'queued')
    return reply('「' + t.title + '」' + (next.phase === 'queued' ? '已收到补充，等待执行方接单。' : labels[next.phase] + '。'), desk.tickets.map(old => old.id === t.id ? next : old))
  }
  if (!/调研|整理|写|准备|调查|做|生成|比较|制作|安排|帮我|提醒|分析|创建/.test(text)) {
    if (/^(你好|您好)[！!。]?$/.test(text)) return reply('我在。有什么事想交给我？')
    const answer = reply('正在回答…')
    answer.messages[answer.messages.length - 1].needsAnswer = true
    return answer
  }
  const created = text.split(/[，,；;。]\s*(?:再|另外|同时|并且)|[；;]/).map(s => s.trim()).filter(Boolean).map(newTicket)
  return reply('收到，已排队：' + created.map(t => t.title).join('；'), [...created, ...desk.tickets])
}
