/** Run the actual island send() handler, with in-memory fixtures at the IO boundaries.
 * No access to the user's stores, web, desktop commands or evaluation answer keys.
 */
import { createRequire } from 'node:module'
import { execFileSync } from 'node:child_process'
import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { createHash, randomUUID } from 'node:crypto'
import assert from 'node:assert/strict'

const ui = createRequire(resolve('src/web-ui/package.json'))
const ts = ui('typescript')
const React = ui('react')
const { renderToStaticMarkup } = ui('react-dom/server')
const root = 'src/web-ui/src/tools/island/'
const files = new Set(['concierge', 'islandDispatch', 'islandDispatchRules', 'islandEmotion',
  'islandSingleTurn', 'islandStateExperiment', 'islandGestures', 'islandAskMatcher', 'islandPersona',
  'islandContext', 'islandTopicContext', 'islandMemory', 'memoryPolicy', 'IslandChat', 'chatStateRules.json'])
const noop = () => {}
const empty = () => []
const memory = new Map()
Object.defineProperty(globalThis, 'localStorage', { value: {
  getItem: k => memory.get(k) ?? null, setItem: (k, v) => memory.set(k, v), removeItem: k => memory.delete(k),
}, configurable: true })
Object.defineProperty(navigator, 'locks', { value: { request: (_, fn) => fn() }, configurable: true })
globalThis.fetch = async () => { throw Error('network access forbidden during joint replay') }
// Keep the clock slot identical across state arms and repetitions. Only the
// client modules see the fixture date. Elapsed time uses performance.now().
export const fixtureTime = '2026-12-14T12:00:00+08:00'
class FixtureDate extends Date {
  constructor(...args) { super(...(args.length ? args : [fixtureTime])) }
  static now() { return Date.parse(fixtureTime) }
}

export const sha = data => createHash('sha256').update(data).digest('hex')
const normalize = text => text.replace(/\r\n?/g, '\n').replace(/\n+/g, '\n').replace(/\n$/, '')
// Same formatting as src/crates/ai-adapters/src/providers/rwkv/request.rs.
export function chatPrompt(req) {
  assert.equal(req.stateMode, 'chat')
  assert.equal(req.modelId, 'rwkv-local')
  assert.deepEqual(req.history, [])
  return 'System: ' + normalize(req.systemPrompt.trim()) + '\n\nUser: ' + normalize(req.userPrompt) + '\n\nAssistant: '
}

function source(path, old, hashes) {
  const commit = old ? 'a09d3298' : process.env.JOINT_UI_REVISION
  if (commit && !old) assert.match(commit, /^[0-9a-f]{40}$/)
  const data = commit ? execFileSync('git', ['show', commit + ':' + path]) : readFileSync(path)
  hashes[path] = sha(data)
  return data.toString('utf8')
}

function store(get) {
  return Object.assign((selector = s => s) => selector(get()), { getState: get })
}

export function loadHost(old, infer) {
  const sources = {}
  const code = path => source(path, old, sources)
  const messages = JSON.parse(code('src/web-ui/src/locales/zh-CN/vrm.json'))
  const cache = new Map()
  let turn
  const record = e => turn.events.push(e)
  const capture = api => { turn.api = api }
  const useConcierge = store(() => turn.concierge)
  const useIslandTopicStore = store(() => turn.topics)
  const useTodoStore = store(() => turn.todo)
  const t = (key, args = {}) => {
    const text = key.split('.').reduce((o, k) => o?.[k], messages)
    assert.equal(typeof text, 'string', 'unknown translation ' + key)
    return text.replace(/\{\{(\w+)\}\}/g, (_, k) => String(args[k]))
  }
  async function request(payload) {
    try {
      return await infer(payload)
    } catch (error) {
      turn.errors.push(String(error))
      throw error
    }
  }
  async function invoke(name, { request: req }) {
    assert.equal(name, 'jev_classify_island')
    assert.deepEqual(JSON.parse(req.payload), { text: turn.text })
    const response = await request({ op: 'classify', text: turn.text, locale: req.locale ?? null })
    assert.ok(response.guess)
    turn.guesses.push(response.guess)
    return response.guess
  }
  async function completeOnce(req) {
    const prompt = chatPrompt(req)
    const result = await request({ op: 'chat', prompt, seed: turn.seed })
    turn.outputs.push({ ...result, prompt_sha256: sha(prompt) })
    return { model: req.modelId, stateMode: result.state_mode, stateSha256: result.sha, text: result.text }
  }
  async function searchWeb(query) {
    const result = turn.context.mock_result
    const response = result ? { status: result.status, results: [{
      title: '检索记录', url: 'https://source.example.org/', snippet: result.body,
    }] } : { status: 'failed', results: [] }
    record({ action: 'search', query, response: structuredClone(response) })
    return response
  }
  const stubs = {
    react: React, 'react/jsx-runtime': ui('react/jsx-runtime'),
    '@tauri-apps/api/core': { invoke, isTauri: () => true },
    '@/infrastructure/i18n': { useI18n: () => ({ t, currentLanguage: 'zh-CN' }) },
    '@/infrastructure/api/aiMemoryApi': { getAllMemories: async () => [], embedMemoryQuery: async () => [] },
    '@/agent/orchestrator/delegation': { selectRelevantMemories: empty },
    '@/infrastructure/api/service-api/AIApi': { aiApi: { completeOnce } },
    '@/infrastructure/api/service-api/DshAPI': {
      dshSession: { prompt: async (id, text) => record({ action: 'followup', target: id, text }) },
    },
    islandMaterials: { useIslandMaterials: store(() => ({ entries: {} })) },
    conciergeStore: { useConcierge }, islandTopicStore: { useIslandTopicStore }, todoStore: { useTodoStore },
    islandContextLog: { recordContextBuild: noop, clearContextLog: noop },
    islandDiagnostics: { recordIslandIntent: event => turn.diagnostics.push(event) },
    islandImages: { imageCommand: noop }, browserContext: { readBrowserPage: noop },
    conciergeWorkbench: { createIslandTask: async item => {
      record({ action: 'delegate', text: item.request, phase: item.phase, workbench: item.workbenchId })
      return 'proposed-' + turn.events.length
    } },
    desktop: { routeIslandInput: async () => ({ kind: 'none' }) },
    embeddedBrowser: { runEmbeddedBrowser: (_, url) => {
      record({ action: 'navigate', url })
      // Stop at the browser accepting the command. No navigation or unrelated async result.
      return new Promise(noop)
    } },
    useIslandVoice: { useIslandVoice: () => ({ mode: 'idle', speak: noop, stopSpeaking: noop }) },
    islandAskStore: { useIslandAskStore: store(() => ({})), askKeyOf: (...v) => v.join('/') },
    IslandQuestion: { getIslandAskQueue: empty },
  }
  const unused = new Set(['lucide-react', 'IslandSidecar', '@tauri-apps/api/window', 'react-dom',
    '@/component-library', '@ai00-x/design-system/react', 'overlay', 'islandAskApi', 'islandCua',
    '@ai00-x/shared', '@/infrastructure/plugins/workbenchRegistry'])
  function load(name) {
    const key = name.startsWith('.') ? name.split('/').at(-1) : name
    if (Object.hasOwn(stubs, key)) return stubs[key]
    if (unused.has(key)) return {}
    if (!files.has(key)) throw Error('unexpected dependency: ' + name)
    if (cache.has(key)) return cache.get(key)
    if (key === 'chatStateRules.json') {
      const rules = JSON.parse(code(root + 'store/' + key))
      cache.set(key, rules)
      return rules
    }
    const relative = key === 'IslandChat' ? 'components/IslandChat.tsx' : 'store/' + key + '.ts'
    const path = key === 'memoryPolicy' ? 'src/web-ui/src/infrastructure/api/memoryPolicy.ts' : root + relative
    let input = code(path).replaceAll('import.meta.env.DEV', 'false')
    if (key === 'IslandChat') {
      const marker = 'if (!visible) return null'
      assert.equal(input.split(marker).length, 2)
      const entry = input.includes('const inputDestination =') ? 'send, pendingTool, inputDestination' : 'send, pendingTool'
      input = input.replace(marker, 'recordJointEntry({ ' + entry + ' }); ' + marker)
    }
    const { outputText } = ts.transpileModule(input, { fileName: relative, compilerOptions: {
      target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.CommonJS, jsx: ts.JsxEmit.ReactJSX, esModuleInterop: true,
    } })
    const module = { exports: {} }
    cache.set(key, module.exports)
    // Only transpile the allowlisted, versioned client modules above.
    new Function('require', 'exports', 'module', 'recordJointEntry', 'Date', outputText + '\n//# sourceURL=' + relative)(
      load, module.exports, module, capture, FixtureDate)
    if (key === 'islandDispatch') module.exports.searchWeb = searchWeb
    // A detached background summarizer writes to a persistent topic long after
    // send() returns. Fixtures have no persistent store or following turns.
    if (key === 'islandTopicContext') module.exports.rollTopicSummary = noop
    return module.exports
  }
  const { IslandChat } = load('IslandChat')
  async function send({ turns, locale, context }, seed, selected = undefined) {
    assert.equal(locale, 'zh')
    memory.clear()
    const topic = { id: 'topic', title: '测试对话', linkedTaskIds: [...(context.tasks ?? [])],
      linkedSessionIds: [], decisions: [],
      messages: turns.slice(0, -1).map(({ role, content }, i) =>
        ({ id: String(i), at: i, role, source: '文字', text: content, kind: 'chat' })) }
    const tasks = topic.linkedTaskIds.map(id => ({ id, title: '委托 ' + id, origin: 'workbench', agentSessionId: id }))
    const projects = (context.projects ?? []).map(p => ({ ...p, name: p.title }))
    const topics = { timeline: topic, ...(old ? { currentTopicId: topic.id, topics: [topic] } : {}),
      getTopic: id => id === undefined || id === topic.id ? topic : undefined,
      appendMessage(id, message) { assert.equal(id, topic.id); topic.messages.push(message) },
      linkTask(id, task) { assert.equal(id, topic.id); topic.linkedTaskIds.push(task) } }
    const concierge = { desk: { tickets: selected ? [selected] : [], messages: [] },
      update(fn) { this.desk = fn(this.desk) } }
    concierge.update = concierge.update.bind(concierge)
    const todo = { loaded: true, data: { projects, tasks },
      updateTask: (target, patch) => record({ action: 'followup', target, text: patch.notes }) }
    turn = { topics, concierge, todo, seed, context, text: turns.at(-1).content,
      events: [], diagnostics: [], guesses: [], outputs: [], errors: [] }
    renderToStaticMarkup(React.createElement(IslandChat, { visible: false, target: selected?.id, asks: [], openChat: noop, select: noop }))
    const { api, events, guesses, diagnostics, outputs, errors } = turn
    if (context.pending) api.pendingTool.current = { topicId: topic.id, kind: context.pending, base: context.previous }
    const start = performance.now()
    const response = await api.send(turn.text, '文字', api.inputDestination, undefined, randomUUID())
    const elapsed_ms = performance.now() - start
    assert.deepEqual(errors, [])
    assert.ok(!response.retry || outputs.length, 'host stopped before generation for ' + turn.text)
    const last = topic.messages.at(-1)
    const reply = last?.role === 'assistant' ? last.text : response.text ?? ''
    const pending = api.pendingTool.current?.kind
    const action = events[0]?.action ?? (outputs.length ? 'qa' : pending ? 'clarify'
      : context.pending && reply && reply === messages.islandTasks.requestCancelled ? 'cancel'
      : projects.some(p => reply.includes(p.name)) ? 'projects'
      : tasks.some(p => reply.includes(p.title)) ? 'tasks'
      : reply === messages.islandTasks.pick ? 'clarify' : 'unknown')
    return { action, reply, elapsed_ms, pending, events, guesses, diagnostics, outputs,
      forwards: guesses.length, calls: events.length, target: events[0]?.target,
      retry: !!response.retry, linked: topic.linkedTaskIds, tickets: concierge.desk.tickets.map(t => t.phase) }
  }
  return { sources, send }
}
