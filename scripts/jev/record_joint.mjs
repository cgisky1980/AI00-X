/** JSONL input contains only fixture inputs. Score separately after recording. */
import assert from 'node:assert/strict'
import { spawn } from 'node:child_process'
import { writeFileSync, appendFileSync, readFileSync } from 'node:fs'
import { createInterface } from 'node:readline'
import { join, resolve } from 'node:path'
import { fixtureTime, loadHost, sha } from './joint_host.mjs'

const [combo, dir, exe] = process.argv.slice(2)
assert.match(combo, /^(old|new)-(S0|candidate)$/)
assert.match(process.env.JOINT_UI_REVISION, /^[0-9a-f]{40}$/)
const input = readFileSync(join(dir, 'inputs.jsonl'))
const plan = input.toString('utf8').trim().split('\n').map(JSON.parse)
const path = join(dir, combo)
const prefix = path + '.raw.jsonl'
writeFileSync(prefix, '', { flag: 'wx' })
const host = loadHost(combo.startsWith('old'), infer)
const start = performance.now()
const pool = spawn(resolve(exe), [], { stdio: ['pipe', 'pipe', 'inherit'], windowsHide: true })
const ended = new Promise((ok, fail) => {
  pool.once('exit', (code, signal) => code === 0 ? ok() : fail(Error('pool stopped ' + (signal || code))))
  pool.once('error', fail)
})
const stdout = createInterface({ input: pool.stdout, crlfDelay: Infinity })[Symbol.asyncIterator]()
let sequence = 0
async function infer(payload) {
  const id = String(++sequence)
  let timeout
  const until = new Promise((_, reject) => {
    timeout = setTimeout(() => reject(Error('pool timeout ' + id)), 90000)
  })
  try {
    pool.stdin.write(JSON.stringify({ id, ...payload }) + '\n')
    for (;;) {
      const line = await Promise.race([stdout.next(), until])
      assert.ok(!line.done, 'pool closed before ' + id)
      if (!line.value.startsWith('{')) continue
      const record = JSON.parse(line.value)
      assert.equal(record.id, id)
      if (payload.op === 'chat') {
        assert.equal(record.sampling_seed, payload.seed)
        assert.equal(record.sha?.toLowerCase(), process.env.JOINT_STATE_SHA)
        assert.equal(record.state_mode, 'chat')
      } else {
        assert.equal(record.guess.model_version ?? '', process.env.JOINT_EXPECTED_JEV ?? '')
        if (combo.startsWith('new')) assert.ok(record.guess.lookup && record.guess.semantic &&
          record.guess.continuation && record.guess.completeness, 'incomplete candidate')
      }
      return record
    }
  } finally {
    clearTimeout(timeout)
  }
}
try {
  const control = { op: 'classify', locale: 'zh-CN', text: '请谈谈你对行星自转的理解。' }
  const first = await infer(control)
  const coldMs = performance.now() - start
  const { latency_ms: before, ...cold } = first.guess
  let count = 0
  for (const row of plan) {
    const { id, seed, phase, ...sample } = row
    assert.deepEqual(Object.keys(sample).sort(), ['context', 'locale', 'turns'])
    const output = await host.send(sample, seed)
    appendFileSync(prefix, JSON.stringify({ id, seed, phase, ...output }) + '\n')
    if (++count % 20 === 0 || count === plan.length) console.log(combo, count, '/', plan.length)
  }
  const { latency_ms: after, ...warm } = (await infer(control)).guess
  assert.deepEqual(cold, warm, 'classification changed after chat state use')
  pool.stdin.end()
  await ended
  writeFileSync(path + '.runner.json', JSON.stringify({
    revision: combo.startsWith('old') ? 'a09d3298' : process.env.JOINT_UI_REVISION,
    fixture_time: fixtureTime, sources: host.sources, inputs_sha256: sha(input), raw_sha256: sha(readFileSync(prefix)),
    cold_ms: coldMs, first_forward_ms: before, final_forward_ms: after,
    state_isolation_sha256: sha(JSON.stringify(cold)), count,
  }, null, 2), { flag: 'wx' })
} finally {
  if (pool.exitCode == null) pool.kill()
}
