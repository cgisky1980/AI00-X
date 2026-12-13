/** Offline JEV gate comparison. Never runs browser, workbench or Tauri commands. */
import { readFileSync } from 'node:fs'
import { execFileSync } from 'node:child_process'
import { stripTypeScriptTypes } from 'node:module'

const dir = 'src/web-ui/src/tools/island/store/'
const historical = file => execFileSync('git', ['show', 'a09d3298:' + dir + file], {encoding: 'utf8'})
const baseline = process.argv[2] === 'baseline'
const load = baseline ? historical : file => readFileSync(dir + file, 'utf8')
const dispatch = load('islandDispatch.ts')
const slice = (start, end) => {
  const a = dispatch.indexOf(start)
  const b = dispatch.indexOf(end, a)
  if (a < 0 || b <= a) throw Error('dispatch source unavailable: ' + start)
  return dispatch.slice(a, b)
}
const source = load('islandDispatchRules.ts') + '\n' +
  (baseline ? slice('export function intentHint(', 'export interface EmotionGuess') : '') + '\n' +
  slice(baseline ? 'export function deterministicNavigation(' : 'export function navigationTarget(',
    'export async function decideIslandRequest')
const rules = await import('data:text/javascript;base64,' + Buffer.from(stripTypeScriptTypes(source)).toString('base64'))

function replay({id, turns, context, guess, locale, effective_locale}) {
  const text = turns.at(-1).content
  const hasMaterials = Boolean(context.materials)
  const linkedTaskIds = context.tasks ?? []
  const tasks = linkedTaskIds.map(id => ({id, title: ''}))
  const fast = baseline && rules.directSearchQuery(text, hasMaterials)
  const guard = baseline && !fast && rules.deterministicIntentGuard(text, hasMaterials)
  let hint, target, reason
  if (fast) hint = 'search'
  else if (baseline) {
    const tool = guard ? guard.label !== 'qa' : rules.intentNeedsTool(guess, 0.5)
    const cue = guess.head === 'route-v1' && guess.label === 'workbench' && rules.isFollowupCue(text)
    hint = !tool ? 'qa' : guard?.label ?? (cue ? 'followup' : rules.intentHint(guess, text))
    if (hint === 'followup') hint = 'clarify' // original host always asked to pick a task
    else if (hint === 'clarify' && !/打开|访问|浏览|进入|网址|链接|网站|查|搜|找/.test(text)) hint = 'qa'
  } else {
    const result = rules.resolveJevDecision({text, hasMaterials, tasks, linkedTaskIds, guess, legacyThreshold: 0.5,
      locale: effective_locale ?? locale, pending: context.pending})
    hint = result.hint
    reason = result.reason
    target = result.taskId
    // Offline ablation only. Do not relax missing-target, action or query checks.
    if (process.argv[3] === 'late' && hint === 'qa' && guess.label === 'chat' &&
        guess.legacy_probabilities?.followup >= 0.75 && tasks.length === 1 && tasks[0].id.trim()) {
      hint = 'followup'
      target = tasks[0].id
    }
    // Offline specialist can veto creation, never authorize a new task by itself.
    const task = guess.task
    if (task && (hint === 'delegate' || hint === 'followup') &&
        (task.label !== hint || (hint === 'followup' && task.confidence < 0.70))) {
      hint = 'clarify'
      target = undefined
    }
  }
  if (hint === 'navigate' && !(baseline ? rules.deterministicNavigation(text) : rules.navigationTarget(text))) hint = 'clarify'
  if (baseline && hint === 'qa' && rules.realtimeInfoQuery(text, hasMaterials)) hint = 'search'
  return {id, action: hint, target, reason, guard: guard?.rule, plannedForwards: fast ? 0 : 1}
}
const inputs = JSON.parse(readFileSync(0, 'utf8'))
process.stdout.write(JSON.stringify(inputs.map(replay)))
