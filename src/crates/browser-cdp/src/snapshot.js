// 快照脚本：给可见的可交互元素打 data-ai00-ref="@eN"，并回传页面正文。
//
// 返回 { elements, truncated, text }：
// - elements：按文档顺序的可交互元素（ref / tag / type / role / text / href / disabled / selector）
// - selector：元素的稳定 CSS 路径——页面重渲染把 data-ai00-ref 抹掉时，宿主按它兜底定位
// - truncated：命中元素超过上限时为 true（模型应缩小 scope 再看）
// - text：body 可见文本（截断），供验收核对实际界面内容
function (scope) {
  const SELECTOR = [
    'a[href]',
    'button',
    'input',
    'select',
    'textarea',
    'summary',
    '[role=button]',
    '[role=link]',
    '[role=checkbox]',
    '[role=radio]',
    '[role=tab]',
    '[role=menuitem]',
    '[role=textbox]',
    '[role=combobox]',
    '[role=switch]',
    '[contenteditable=true]',
    '[onclick]',
    '[tabindex]',
  ].join(',');
  const MAX_ELEMENTS = 200;
  const MAX_TEXT = 4000;

  // 稳定 CSS 路径：优先 id，其次逐级 nth-of-type。
  function cssPath(el) {
    if (el.id) return '#' + CSS.escape(el.id);
    const parts = [];
    let node = el;
    while (node && node.nodeType === 1 && parts.length < 12) {
      const tag = node.tagName.toLowerCase();
      const parent = node.parentElement;
      if (!parent) {
        parts.unshift(tag);
        break;
      }
      const siblings = Array.from(parent.children).filter((child) => child.tagName === node.tagName);
      const index = siblings.indexOf(node) + 1;
      parts.unshift(siblings.length > 1 ? tag + ':nth-of-type(' + index + ')' : tag);
      node = parent;
    }
    return parts.join(' > ');
  }

  for (const stale of document.querySelectorAll('[data-ai00-ref]')) {
    stale.removeAttribute('data-ai00-ref');
  }

  let root = document;
  if (scope) {
    const scoped = document.querySelector(scope);
    if (!scoped) return { error: 'scope not found: ' + scope };
    root = scoped;
  }

  const nodes = root.querySelectorAll(SELECTOR);
  const elements = [];
  let index = 0;
  for (const el of nodes) {
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) continue;
    const style = window.getComputedStyle(el);
    if (style.visibility === 'hidden' || style.display === 'none') continue;
    index += 1;
    const ref = '@e' + index;
    el.setAttribute('data-ai00-ref', ref);
    const label = (
      el.getAttribute('aria-label') ||
      el.getAttribute('title') ||
      el.getAttribute('placeholder') ||
      el.innerText ||
      el.value ||
      ''
    )
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 120);
    elements.push({
      ref: ref,
      tag: el.tagName.toLowerCase(),
      type: el.getAttribute('type') || null,
      role: el.getAttribute('role') || null,
      text: label,
      href: el.getAttribute('href') || null,
      disabled: el.disabled === true || el.getAttribute('aria-disabled') === 'true',
      selector: cssPath(el),
    });
    if (elements.length >= MAX_ELEMENTS) break;
  }

  const body = document.body ? document.body.innerText || '' : '';
  return {
    elements: elements,
    truncated: nodes.length > elements.length,
    text: body.replace(/\n{3,}/g, '\n\n').slice(0, MAX_TEXT),
  };
}
