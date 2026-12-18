/**
 * Factory that generates the element-inspector script to be eval()'d inside a
 * Tauri native Webview.
 *
 * When injected, the script:
 *  1. Adds a semi-transparent blue highlight overlay over the hovered element.
 *  2. Shows a small tooltip with the element's tag/id/class info.
 *  3. On click, captures: tagName, CSS path, attributes, textContent, outerHTML.
 *  4. Emits a Tauri event `browser-inspector-element-selected-{label}` with the
 *     captured data so the host React component can receive it.
 *  5. Pressing Escape cancels inspection and emits
 *     `browser-inspector-cancelled-{label}`.
 *  6. Exposes `window.__ai00-x_inspector_cancel` so a second eval call can
 *     programmatically cancel an active session.
 */

const INSPECTOR_SCRIPT_BODY = /* js */ `
(function () {
  if (window['__ai00-x_inspector_active']) {
    window['__ai00-x_inspector_cancel'] && window['__ai00-x_inspector_cancel']();
    return;
  }
  window['__ai00-x_inspector_active'] = true;

  var LABEL = window['__ai00-x_inspector_label'] || '';
  var EVENT_SELECTED = 'browser-inspector-element-selected-' + LABEL;
  var EVENT_CANCELLED = 'browser-inspector-cancelled-' + LABEL;

  // ── overlay element ──────────────────────────────────────────────────────
  var overlay = document.createElement('div');
  overlay.style.cssText = [
    'position:fixed',
    'border:2px solid #3b82f6',
    'background:rgba(59,130,246,0.12)',
    'pointer-events:none',
    'z-index:2147483646',
    'box-sizing:border-box',
    'display:none',
    'border-radius:2px',
    'transition:top 0.05s,left 0.05s,width 0.05s,height 0.05s',
  ].join(';');

  // ── tooltip element ──────────────────────────────────────────────────────
  var tooltip = document.createElement('div');
  tooltip.style.cssText = [
    'position:fixed',
    'background:rgba(10,10,10,0.92)',
    'color:#e2e8f0',
    'padding:3px 8px',
    'border-radius:4px',
    'font-size:12px',
    'font-family:ui-monospace,SFMono-Regular,Menlo,monospace',
    'z-index:2147483647',
    'pointer-events:none',
    'display:none',
    'max-width:480px',
    'white-space:nowrap',
    'box-shadow:0 2px 8px rgba(0,0,0,0.5)',
    'line-height:1.6',
  ].join(';');

  document.documentElement.appendChild(overlay);
  document.documentElement.appendChild(tooltip);

  var hoveredEl = null;

  // ── helpers ───────────────────────────────────────────────────────────────
  function cssPath(el) {
    var parts = [];
    var cur = el;
    while (cur && cur.nodeType === 1 && cur !== document.documentElement) {
      var seg = cur.tagName.toLowerCase();
      if (cur.id) {
        try { seg += '#' + CSS.escape(cur.id); } catch (e) { seg += '#' + cur.id; }
        parts.unshift(seg);
        break;
      }
      if (cur.parentElement) {
        var siblings = Array.prototype.filter.call(
          cur.parentElement.children,
          function (s) { return s.tagName === cur.tagName; }
        );
        if (siblings.length > 1) {
          seg += ':nth-of-type(' + (siblings.indexOf(cur) + 1) + ')';
        }
      }
      var classes = Array.prototype.slice.call(cur.classList, 0, 3).join('.');
      if (classes) seg += '.' + classes;
      parts.unshift(seg);
      cur = cur.parentElement;
    }
    return parts.join(' > ') || 'html';
  }

  function getAttrs(el) {
    var attrs = {};
    for (var i = 0; i < el.attributes.length; i++) {
      attrs[el.attributes[i].name] = el.attributes[i].value;
    }
    return attrs;
  }

  function tooltipText(el) {
    var tag = el.tagName.toLowerCase();
    var id = el.id ? '#' + el.id : '';
    var cls = el.classList.length
      ? '.' + Array.prototype.slice.call(el.classList, 0, 3).join('.')
      : '';
    return tag + id + cls;
  }

  function updateOverlay(el) {
    if (!el) {
      overlay.style.display = 'none';
      tooltip.style.display = 'none';
      return;
    }
    var rect = el.getBoundingClientRect();
    overlay.style.display = 'block';
    overlay.style.top = rect.top + 'px';
    overlay.style.left = rect.left + 'px';
    overlay.style.width = rect.width + 'px';
    overlay.style.height = rect.height + 'px';

    tooltip.textContent = tooltipText(el);
    tooltip.style.display = 'block';
    var ty = rect.top - 26;
    if (ty < 4) ty = rect.bottom + 4;
    var tx = rect.left;
    if (tx + 200 > window.innerWidth) tx = window.innerWidth - 204;
    if (tx < 4) tx = 4;
    tooltip.style.top = ty + 'px';
    tooltip.style.left = tx + 'px';
  }

  function emitTauri(eventName, payload) {
    var internals = window.__TAURI_INTERNALS__;
    if (!internals) return;
    try {
      if (typeof internals.invoke === 'function') {
        internals.invoke('plugin:event|emit', { event: eventName, payload: payload }).catch(function () {});
      }
    } catch (e) {}
  }

  // ── cleanup ───────────────────────────────────────────────────────────────
  function cleanup() {
    document.removeEventListener('mouseover', onMouseOver, true);
    document.removeEventListener('click', onClick, true);
    document.removeEventListener('keydown', onKeyDown, true);
    try { overlay.parentNode && overlay.parentNode.removeChild(overlay); } catch (e) {}
    try { tooltip.parentNode && tooltip.parentNode.removeChild(tooltip); } catch (e) {}
    delete window['__ai00-x_inspector_active'];
    delete window['__ai00-x_inspector_cancel'];
    delete window['__ai00-x_inspector_label'];
  }

  // ── event handlers ────────────────────────────────────────────────────────
  function onMouseOver(e) {
    var el = e.target;
    if (el === overlay || el === tooltip) return;
    hoveredEl = el;
    updateOverlay(el);
  }

  function onClick(e) {
    if (!hoveredEl) return;
    e.preventDefault();
    e.stopPropagation();

    var data = {
      tagName: hoveredEl.tagName.toLowerCase(),
      path: cssPath(hoveredEl),
      attributes: getAttrs(hoveredEl),
      textContent: (hoveredEl.textContent || '').replace(/\\s+/g, ' ').trim().slice(0, 500),
      outerHTML: (hoveredEl.outerHTML || '').slice(0, 2000),
    };

    emitTauri(EVENT_SELECTED, data);

    overlay.style.borderColor = '#22c55e';
    overlay.style.background = 'rgba(34,197,94,0.18)';
    setTimeout(function () {
      overlay.style.borderColor = '#3b82f6';
      overlay.style.background = 'rgba(59,130,246,0.12)';
    }, 300);
  }

  function onKeyDown(e) {
    if (e.key === 'Escape') {
      emitTauri(EVENT_CANCELLED, null);
      cleanup();
    }
  }

  window['__ai00-x_inspector_cancel'] = function () {
    emitTauri(EVENT_CANCELLED, null);
    cleanup();
  };

  document.addEventListener('mouseover', onMouseOver, true);
  document.addEventListener('click', onClick, true);
  document.addEventListener('keydown', onKeyDown, true);
})();
`;

/**
 * Returns the JavaScript string to eval() inside the Tauri embedded webview.
 *
 * @param webviewLabel  The label of the webview whose events should be listened to.
 */
export function createInspectorScript(webviewLabel: string): string {
  // Inject the label as a global before the IIFE runs.
  return `window['__ai00-x_inspector_label'] = ${JSON.stringify(webviewLabel)};\n${INSPECTOR_SCRIPT_BODY}`;
}

/** Script to cancel an active inspector session without triggering a selection. */
export const CANCEL_INSPECTOR_SCRIPT =
  `if (window['__ai00-x_inspector_cancel']) { window['__ai00-x_inspector_cancel'](); }`;

/**
 * Script injected into every browser page to turn `target="_blank"` /
 * `window.open` into Ai00-X browser tabs.
 *
 * The embedded page already has a permitted `plugin:event|emit` channel, so we
 * emit `browser:popup` and let the browser shell append a tab. This avoids the
 * native opener path (and its ACL errors) entirely. Re-injected after every
 * page load since full navigations destroy JS state.
 */
export function blankTargetInterceptScript(taskView = false) {
  return `(function(){
  if(window['__ai00-x_blank_intercept']){return;}
  window['__ai00-x_blank_intercept']=true;
  var TASK_VIEW=${taskView ? 'true' : 'false'};
  function emit(url){
    if(!url||!/^https?:/i.test(url))return false;
    // 任务视图没有标签栏：点击 target=_blank / window.open 必须在当前任务页同页跳转，
    // 否则任务模型观察到的仍是旧页面，会不停点下一个卡片直到步数上限。
    if(TASK_VIEW){
      try{location.href=url;}catch(e){return false;}
      return true;
    }
    try{
      var internals=window.__TAURI_INTERNALS__;
      if(!internals||typeof internals.invoke!=='function')return false;
      internals.invoke('plugin:event|emit',{event:'browser:popup',payload:{url:url}}).catch(function(){});
      return true;
    }catch(e){return false;}
  }
  function blankHref(el){
    while(el&&el.tagName!=='A'){el=el.parentElement;}
    if(!el)return '';
    return (el.getAttribute('target')||'').toLowerCase()==='_blank'?el.href:'';
  }
  function onClick(e){
    var href=blankHref(e.target);
    if(!href)return;
    e.preventDefault();
    e.stopPropagation();
    if(!emit(href))location.href=href;
  }
  document.addEventListener('click',onClick,true);
  document.addEventListener('auxclick',function(e){
    if(e.button===1)onClick(e);
  },true);
  document.addEventListener('submit',function(e){
    var form=e.target;
    if(!form||(form.getAttribute('target')||'').toLowerCase()!=='_blank')return;
    if(emit(form.action))e.preventDefault();
  },true);
  var nativeOpen=window.open;
  window.open=function(url){
    var target='';
    try{target=url?new URL(url,location.href).href:'';}catch(e){}
    if(emit(target))return {closed:false,focus:function(){},blur:function(){},close:function(){this.closed=true;},postMessage:function(){},location:{href:target}};
    return nativeOpen.apply(window,arguments);
  };
})()`;
}

export const BLANK_TARGET_INTERCEPT_SCRIPT = blankTargetInterceptScript(false);
