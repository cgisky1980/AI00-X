/** The local RWKV chat state sees one user turn, including on a follow-up. */
export function renderChatUser(context: string, utterance: string): string {
  const escape = (text: string) => text.replace(/\r\n?/g, '\n').replace(/\n+/g, '\n').replace(/\n+$/, '')
    .replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;')
    .replace(/^(System|User|Assistant):/gm, '$1：')
  const body = escape(context)
  return `<context>\n${body ? body + '\n' : ''}</context>\n${escape(utterance)}`
}
import rules from './chatStateRules.json'

export function readChatSearch(text: string) {
  const start = text.indexOf('<tool_call>')
  if (start < 0) {
    if (/(?:^|[。！？\s])\[(?:tool_call|tool_result|web_search|searching)(?:[:_\s\]]|$)|<\/?tool_result\b/i.test(text))
      throw new Error('Unexpected chat tool markup')
    return undefined
  }
  const match = /^<tool_call>([\s\S]+?)<\/tool_call>\s*$/.exec(text.slice(start))
  if (!match) throw new Error('Incomplete chat search call')
  const call = JSON.parse(match[1])
  const query = call?.arguments?.query
  if (call?.name !== 'web_search' || typeof query !== 'string' || !query.trim()
      || Object.keys(call).length !== 2 || Object.keys(call.arguments).length !== 1)
    throw new Error('Invalid chat search call')
  return { acknowledgement: text.slice(0, start).trim(), query: query.trim() }
}

export function renderChatSystem(name: string, address: string, tone: string, detail: string, custom = '', template = rules.defaultTemplate) {
  const fields: Record<string, string> = { identity: rules.identity, name, address, tone: tone === '默认' ? '简洁' : tone, detail }
  const fill = (line: string) => line.replace(/\{(\w+)\}/g, (_, key: string) => fields[key])
  return [fill(rules.identityLine), fill(rules.styleLine), custom, template, rules.rules].map(line => line.trim()).filter(Boolean).join('\n')
}
