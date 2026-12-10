/** The local RWKV chat state sees one user turn, including on a follow-up. */
export function renderChatUser(context: string, utterance: string): string {
  const escape = (text: string) => text.replace(/\r\n?/g, '\n').replace(/\n+/g, '\n').replace(/\n+$/, '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/^(System|User|Assistant):/gm, '$1：')
  const body = escape(context)
  return `<context>\n${body ? body + '\n' : ''}</context>\n${escape(utterance)}`
}
