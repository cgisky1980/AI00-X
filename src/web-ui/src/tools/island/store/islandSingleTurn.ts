/** The local RWKV chat state sees one user turn, including on a follow-up. */
export function renderChatUser(context: string, utterance: string): string {
  const escape = (text: string) => text.replace(/\r\n?/g, '\n').replace(/\n+/g, '\n').replace(/\n+$/, '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/^(System|User|Assistant):/gm, '$1：')
  const body = escape(context)
  return `<context>\n${body ? body + '\n' : ''}</context>\n${escape(utterance)}`
}
import rules from './chatStateRules.json'

export function renderChatSystem(name: string, address: string, tone: string, detail: string, custom = '') {
  return [`你是${rules.identity}，名字是「${name}」，称呼用户为「${address}」。`,
    `语气：${tone}；回答详略：${detail}。`, custom.trim(), rules.rules].filter(Boolean).join('\n')
}
