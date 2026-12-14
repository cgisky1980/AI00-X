/** Offline post-JEV dispatch fixtures. No host action is executed. */
import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { stripTypeScriptTypes } from 'node:module'
import { join } from 'node:path'

const store = new URL('../../src/web-ui/src/tools/island/store/', import.meta.url)
const read = file => readFileSync(new URL(file, store), 'utf8')
const dispatch = read('islandDispatch.ts')
function section(start, end) {
  const a = dispatch.indexOf(start)
  const b = dispatch.indexOf(end, a)
  assert(a >= 0 && b > a, start)
  return dispatch.slice(a, b)
}

// Follow replay_dispatch.mjs to reuse pure functions without loading Tauri.
const modes = read('islandStateExperiment.ts')
const source = [
  read('islandDispatchRules.ts'),
  section('const kinds =', 'type Kind ='),
  section('export interface Decision {', 'export function validateDecision('),
  section('export function navigationTarget(', 'export async function decideIslandRequest'),
  modes.slice(modes.indexOf('export function dispatchStateModeForHint')),
].join('\n')
const host = await import('data:text/javascript;base64,' + Buffer.from(stripTypeScriptTypes(source)).toString('base64'))
const hash = text => createHash('sha256').update(text).digest('hex')
const splits = {
  train: {
    cities: '武汉 南京 长沙 苏州 无锡 合肥 青岛 天津 宁波 杭州 成都 西安 重庆 济南 厦门 郑州 广州 北京 上海 深圳 石家庄 长春 哈尔滨 昆明',
    subjects: '图书馆 地铁 博物馆 体育馆 美术馆 科技馆 公园 机场 剧院 文化馆 展览馆 音乐厅',
    queries: [
      '查一下@今天的开放情况', '帮我搜搜@的最新公告', '网上查查@周末的安排',
      '@最近有什么变动，帮忙查一下', '我想知道@明天是否正常开放，帮我查查',
      '@这几天的预约政策有变化吗，查一下', '帮我核实@今天是否临时关闭',
      '@最新价格和优惠活动，网上搜搜', '查查@的交通管制或停运通知', '@下周有什么活动安排，联网看看',
      '@最近有没有调整营业时间，帮我查查', '搜搜@的实时情况',
    ],
    open: [
      '请打开@', '帮我访问@', '在浏览器里进入@', '打开这个链接：@',
      '用内置浏览器打开@', '帮我在浏览器里看看@', '跳转到 @ 这个地址', '打开 @ 首页', '浏览一下 @ 的内容',
    ],
    resume: [
      '把刚才的@再精简一点', '继续完善@，补上日期',
      '给之前的@补一份简短说明', '上次那份@改一下标题', '@接着写，补上联系人',
      '之前整理的@再加一列备注', '把@的结尾换成结论段',
    ],
    titles: '展览介绍 场馆说明 参观指南 活动预告 路线说明 交通提示 开放公告 预约须知 购票说明 服务清单 导览手册 讲座纪要',
  },
  dev: {
    cities: '温州 兰州 海口 贵阳 佛山 泉州 洛阳 株洲',
    subjects: '码头 渡口 客运站 火车站 高铁站 汽车站',
    queries: [
      '替我核实@今天的运行消息', '能查到@这周的通知吗',
      '@明早几点开始运营，帮我确认', '@有没有临时调整，网上查查',
    ],
    open: [
      '用浏览器载入@', '带我去这个网页@', '打开 @ 看看班次', '在浏览器里进入 @ 查询窗口',
    ],
    resume: [
      '上回那份@还得加个标题', '沿着前文改一下@的结尾',
      '上次的@再补一份时刻表', '@继续完善，加上联系电话',
    ],
    titles: '乘车手册 站点列表 换乘备忘 行程简报 发车提醒 值班安排',
  },
  eval: {
    cities: '南昌 珠海 福州 太原 大连',
    subjects: '植物园 动物园 海洋馆 湿地园 森林公园 花卉园',
    queries: [
      '搜一下有没有关于@近期闭园的消息', '@节假日怎么安排的，帮我联网确认',
      '@门票现在多少钱，网上查查', '@这周有没有夜间开放，帮我核实',
    ],
    open: [
      '麻烦把 @ 这个页面调出来', '我要浏览@', '打开 @ 的预约页面', '用浏览器访问 @ 看看公告',
    ],
    resume: [
      '那篇@的第一段换个说法', '之前写的@保留正文，去掉附录',
      '之前那份@补上开放时间', '@的结尾再简洁一些',
    ],
    titles: '游园攻略 观赏指引 园区概览 植物名录 亲子游记 赏花地图',
  },
}
const labels = ['qa','search','desktop','navigate','delegate','projects','tasks','followup','clarify','cancel']
function dimension(label, keys) {
  return { label, confidence: 1, probabilities: Object.fromEntries(keys.map(k => [k, Number(k === label)])) }
}
const seen = new Set()
const families = new Map()
const output = process.argv[2]
assert(output, 'Pass an output directory')
mkdirSync(output, { recursive: true })
const manifest = {}
for (const [split, data] of Object.entries(splits)) {
  const rows = []
  const audit = []
  function add(label, template, entity, expected, snapshot, history) {
    const text = template.replace('@', entity)
    assert(!seen.has(text), text)
    seen.add(text)
    assert.equal(families.get(template) ?? split, split)
    families.set(template, split)
    const result = host.resolveJevDecision({
      text, locale: 'zh-CN', hasMaterials: false, legacyThreshold: 0.5,
      tasks: snapshot.tasks, linkedTaskIds: snapshot.linkedTaskIds,
      guess: {
        feature_version: 'spec-base-seedq', semantic: dimension(label, labels),
        completeness: dimension('complete', ['complete', 'missing']),
        continuation: dimension(label === 'followup' ? 'followup' : 'new', ['new', 'followup']),
        lookup: dimension('search', ['local', 'search']),
      },
    })
    assert.equal(result.hint, label)
    assert.equal(host.dispatchStateModeForHint(result.hint), 'dispatch')
    assert(host.allowedKindsForState('dispatch').includes(expected.kind))
    if (label === 'followup') assert.equal(expected.taskId, result.taskId)
    if (label === 'search') assert.equal(expected.query, text.trim())
    if (label === 'navigate') assert.equal(host.navigationTarget(text), expected.url)
    const { systemPrompt, userPrompt } = host.buildIslandDecisionPrompt({
      text, hint: result.hint, materials: [], history, snapshot,
    })
    const gold = { kind: label, steps: [], ...expected }
    assert.deepEqual(host.validateDecisionAgainst(structuredClone(gold), text, snapshot), gold)
    const id = split + '-' + rows.length
    const prompt = 'System: ' + systemPrompt + '\n\nUser: ' + userPrompt + '\n\nAssistant: '
    const target = '```json\n' + JSON.stringify(gold) + '\n```'
    rows.push({ segments: [{ text: prompt, train: false }, { text: target, train: true }] })
    audit.push({ id, template, result, gold })
  }
  for (const city of data.cities.split(' ')) {
    for (const [i, subject] of data.subjects.split(' ').entries()) {
      const place = city + subject
      const title = city + data.titles.split(' ')[i]
      const key = hash(place).slice(0, 8)
      const taskId = 't-' + key
      const snapshot = {
        projects: [{ id: 'p-' + key, name: city + '资料' }],
        workbenches: [{ id: 'tasks', title: '通用任务' }],
        tasks: [{ id: taskId, title, projectId: 'p-' + key, workbenchId: 'tasks' },
          { id: 't-' + hash(title).slice(0, 8), title: title + '旧版' }],
      }
      if (i % 2) snapshot.tasks.reverse()
      for (const template of data.queries) {
        add('search', template, place, { kind: 'search', query: template.replace('@', place) }, snapshot)
      }
      for (const template of data.open) {
        const tld = ['example.org', 'example.com', 'example.net'][i % 3]
        const domain = 'site-' + key + '.' + tld
        const withPath = i % 2 === 0
        const link = withPath ? 'https://' + domain + ['/info', '/notice', '/guide'][i % 3] : domain
        add('navigate', template, link, { kind: 'navigate', url: new URL(withPath ? link : 'https://' + link).href }, snapshot)
      }
      for (const template of data.resume) {
        add('followup', template, title, { kind: 'followup', taskId },
          { ...snapshot, linkedTaskIds: [taskId] }, [['user', '帮我起草' + title], ['assistant', '初稿已列好。']])
      }
    }
  }
  // 训练集按 prompt 哈希确定性打乱，避免动作/模板成块导致 batch 内分布偏斜。
  if (split === 'train') rows.sort((a, b) => hash(a.segments[0].text).localeCompare(hash(b.segments[0].text)))
  const payload = rows.map(row => JSON.stringify(row) + '\n').join('')
  writeFileSync(join(output, split + '.jsonl'), payload)
  writeFileSync(join(output, split + '.audit.jsonl'), audit.map(row => JSON.stringify(row) + '\n').join(''))
  manifest[split] = { rows: rows.length, templates: new Set(audit.map(row => row.template)).size, sha256: hash(payload) }
}
writeFileSync(join(output, 'manifest.json'), JSON.stringify(manifest, null, 2))
console.log(manifest)
