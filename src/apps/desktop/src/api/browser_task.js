(function operate(action) {
  const controls = 'a[href],button,input,textarea,select,[role="button"],[contenteditable="true"]'
  if (action.kind === 'observe') {
    const nodes = Array.from(document.querySelectorAll(controls)).filter(el =>
      el.getClientRects().length && !el.matches(':disabled,input[type=hidden]')).slice(0, 120)
    const revision = crypto.randomUUID ? crypto.randomUUID() : String(Math.random())
    window.__ai00TaskPage = { revision, nodes, url: location.href }
    return {
      url: location.href, title: document.title, ready: document.readyState, revision,
      text: document.body?.innerText?.slice(0, 5500) || '',
      controls: nodes.map((el, index) => ({
        index, tag: el.tagName, type: el.type,
        name: (el.getAttribute('aria-label') || el.labels?.[0]?.innerText || el.innerText || el.placeholder || el.name || '').slice(0, 160),
        checked: el.checked,
        invalid: el.validity && !el.validity.valid,
        options: el.options && Array.from(el.options, opt => opt.label).slice(0, 60),
      })),
    }
  }
  const state = window.__ai00TaskPage
  const el = state?.nodes[action.index]
  if (!el?.isConnected || state.url !== location.href || state.revision !== action.revision ||
      !el.getClientRects().length || el.matches(':disabled')) return { error: '页面已变化，请重新观察' }
  if (el.matches('input[type=password],input[type=file]')) return { error: '请在页面中手动完成此项' }
  el.focus()
  if (action.kind === 'click') el.click()
  else if (action.kind === 'fill') {
    if (el.readOnly || typeof action.value !== 'string') return { error: '此控件不可填写' }
    if (el instanceof HTMLSelectElement) {
      const opt = Array.from(el.options).find(item => item.label === action.value && !item.disabled)
      if (!opt) return { error: '找不到选项' }
      el.value = opt.value
    } else if (el.isContentEditable) el.textContent = action.value
    else {
      if (!el.matches('textarea,input:not([type]),input:is([type=text],[type=search],[type=email],[type=tel],[type=url],[type=number])')) return { error: '此控件不可填写' }
      const proto = el.tagName === 'TEXTAREA' ? HTMLTextAreaElement.prototype : HTMLInputElement.prototype
      Object.getOwnPropertyDescriptor(proto, 'value').set.call(el, action.value)
    }
    el.dispatchEvent(new Event('input', { bubbles: true }))
    el.dispatchEvent(new Event('change', { bubbles: true }))
  } else return { error: '未知操作' }
  return { applied: true }
})
