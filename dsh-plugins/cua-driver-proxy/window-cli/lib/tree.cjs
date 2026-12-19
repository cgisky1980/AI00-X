'use strict'

/**
 * 解析 cua-driver `get_window_state` 返回的 markdown 元素树。
 *
 * 行格式（带编号的行可用 `<snapshot_id>:N` 作为 element_token）：
 *   `- [12] Button "发送" [actions=[invoke]]`
 *   `- Pane "会话列表" [actions=[scroll]]`
 *   `- [0] Document "文本编辑器" [value="正文" actions=[set_value,text]]`
 *
 * 节点字段除 index/role/name/actions/indent 外，还解析 value（控件当前值，如编辑器正文）、
 * id 与 selected，供生成脚本直接读取，不必再从 line 里手写正则。
 *
 * 注意：驱动的 markdown 缩进偶有跳级（例如时间分隔行的子节点比下一项更深），
 * 因此保留原始 indent 与扁平顺序，需要严格父子关系的场景（会话项、标题按钮）
 * 用 indent 范围切分，而不是完全依赖栈式父子关系。
 */
function parseTree(text) {
  const source = typeof text === 'string' ? text : ''
  const snapshotMatch = /\bsnapshot_id=([A-Za-z0-9_-]+)/.exec(source)
  const snapshotId = snapshotMatch ? snapshotMatch[1] : ''
  const partial = /PARTIAL TREE|\btruncated:\s*true/i.test(source)
  const all = []
  for (const rawLine of source.split(/\r?\n/)) {
    const match = /^(\s*)- (?:\[(\d+)\] )?(.*)$/.exec(rawLine)
    if (!match) continue
    const indent = match[1].length
    const index = match[2] != null ? Number(match[2]) : null
    const rest = match[3]
    const roleMatch = /^([A-Za-z][A-Za-z0-9_-]*)(?=\s|$)/.exec(rest)
    const role = roleMatch ? roleMatch[1] : ''
    const afterRole = roleMatch ? rest.slice(roleMatch[0].length) : rest
    let name = ''
    const nameMatch = /^\s+"((?:[^"\\]|\\.)*)"/.exec(afterRole)
    if (nameMatch) name = nameMatch[1].replace(/\\"/g, '"').replace(/\\\\/g, '\\')
    const actionsMatch = /actions=\[([^\]]*)\]/.exec(rest)
    const actions = actionsMatch
      ? actionsMatch[1].split(',').map(item => item.trim()).filter(Boolean)
      : []
    const valueMatch = /\bvalue="((?:[^"\\]|\\.)*)"/.exec(rest)
    const value = valueMatch ? valueMatch[1].replace(/\\"/g, '"').replace(/\\\\/g, '\\') : ''
    const idMatch = /\bid=([^\s\]]+)/.exec(rest)
    const id = idMatch ? idMatch[1] : ''
    const selectedMatch = /\bselected=(true|false)\b/.exec(rest)
    const selected = selectedMatch ? selectedMatch[1] === 'true' : null
    all.push({
      index,
      role,
      name,
      value,
      id,
      selected,
      actions,
      indent,
      line: rawLine,
      snapshotId,
    })
  }
  return { all, snapshotId, partial, source }
}

/** 节点是否有可用的 element_token。 */
function tokenOf(node, snapshotId) {
  if (!node || node.index == null || !snapshotId) return ''
  return `${snapshotId}:${node.index}`
}

/** 找到指定 role+name 的 Pane，并返回它在扁平节点列表里的范围（到第一个 indent <= pane.indent 为止）。 */
function findPaneRange(tree, paneName) {
  const start = tree.all.findIndex(node => node.role === 'Pane' && node.name === paneName)
  if (start < 0) return null
  const pane = tree.all[start]
  let end = tree.all.length
  for (let i = start + 1; i < tree.all.length; i++) {
    if (tree.all[i].indent <= pane.indent) {
      end = i
      break
    }
  }
  return { pane, start, end, nodes: tree.all.slice(start + 1, end) }
}

module.exports = { parseTree, tokenOf, findPaneRange }
