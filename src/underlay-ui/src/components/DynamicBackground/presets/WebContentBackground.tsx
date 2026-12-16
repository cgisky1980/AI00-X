import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { DefaultBackground } from './DefaultBackground';

interface Props {
  config: Record<string, unknown>;
  style: React.CSSProperties;
}

/** Bridge script injected into wallpaper iframes */
const BRIDGE_SCRIPT = `
(function() {
  if (window.Ai00Wallpaper) return; // already injected

  var callbacks = { mouse: [], focus: [], property: [] };
  var state = {
    mouse: { x: 0, y: 0 },
    audio: { enabled: false },
    focused: true,
    properties: {}
  };

  window.addEventListener('message', function(e) {
    var d = e.data;
    if (!d) return;
    if (d.type === 'ai00-mouse') {
      state.mouse.x = d.x;
      state.mouse.y = d.y;
      callbacks.mouse.forEach(function(cb) { cb(d.x, d.y); });
    }
    if (d.type === 'ai00-focus') {
      state.focused = d.focused;
      callbacks.focus.forEach(function(cb) { cb(d.focused); });
    }
  });

  window.Ai00Wallpaper = {
    audio: {
      get enabled() { return state.audio.enabled; },
      requestPermission: function() {
        return new Promise(function(resolve) {
          state.audio.enabled = true;
          window.parent.postMessage({ type: 'ai00-request-audio' }, '*');
          resolve(true);
        });
      }
    },
    mouse: {
      get x() { return state.mouse.x; },
      get y() { return state.mouse.y; },
      onMove: function(cb) { callbacks.mouse.push(cb); }
    },
    system: {
      isDesktopFocused: function() { return state.focused; },
      onFocusChange: function(cb) { callbacks.focus.push(cb); }
    },
    properties: {
      get: function(key) { return state.properties[key]; },
      set: function(key, value) {
        state.properties[key] = value;
        callbacks.property.forEach(function(cb) { cb(key, value); });
      },
      onChange: function(cb) { callbacks.property.push(cb); }
    }
  };
})();
`;

/**
 * iframe embedded web content as background (no scroll, no interaction).
 *
 * 加载健壮性：底层始终铺内置默认背景并在 iframe 加载完成前隐藏 iframe，
 * 因此本地页面缺失/内嵌服务尚未就绪时显示的是默认背景而不是白屏。
 */
export function WebContentBackground({ config, style }: Props) {
  const ref = useRef<HTMLIFrameElement>(null);
  const injectedRef = useRef(false);
  const [readySrc, setReadySrc] = useState<string | null>(null);
  const [loaded, setLoaded] = useState(false);

  const src = useMemo(() => {
    const s = config.src;
    return typeof s === 'string' && s.trim().length > 0 ? s.trim() : undefined;
  }, [config.src]);

  // Validate local project URLs before mounting the iframe (missing project => keep default bg).
  useEffect(() => {
    let cancelled = false;
    setLoaded(false);
    setReadySrc(null);
    injectedRef.current = false;
    if (!src) return;

    try {
      const parsed = new URL(src, window.location.href);
      const isLocal = parsed.hostname === '127.0.0.1' || parsed.hostname === 'localhost';
      if (!isLocal) {
        setReadySrc(src);
        return;
      }
      fetch(src, { method: 'GET', cache: 'no-store' })
        .then((res) => {
          if (!cancelled && res.ok) setReadySrc(src);
        })
        .catch(() => {
          // keep default fallback visible
        });
    } catch {
      setReadySrc(src);
    }

    return () => {
      cancelled = true;
    };
  }, [src]);

  // Inject Ai00Wallpaper bridge on iframe load
  const handleLoad = useCallback(() => {
    setLoaded(true);
    const iframe = ref.current;
    if (!iframe || injectedRef.current) return;
    try {
      (iframe.contentWindow as any)?.eval?.(BRIDGE_SCRIPT);
      injectedRef.current = true;
    } catch {
      // Cross-origin iframes cannot be injected — that's OK
    }
  }, []);

  // Reload iframe when page becomes visible again (desktop switch)
  useEffect(() => {
    const el = ref.current;
    if (!el) return;

    const onVisible = () => {
      if (document.visibilityState !== 'visible') return;
      const iframe = ref.current;
      if (!iframe) return;
      // Briefly clear src and restore to force iframe reload
      const prev = iframe.src;
      if (!prev || prev === 'about:blank') return;
      iframe.src = 'about:blank';
      requestAnimationFrame(() => {
        iframe.src = prev;
      });
    };

    document.addEventListener('visibilitychange', onVisible);
    window.addEventListener('pageshow', onVisible);

    return () => {
      document.removeEventListener('visibilitychange', onVisible);
      window.removeEventListener('pageshow', onVisible);
    };
  }, []);

  return (
    <div style={{ ...style, backgroundColor: '#06080a' }}>
      <DefaultBackground
        style={{
          position: 'absolute',
          inset: 0,
          width: '100%',
          height: '100%',
          zIndex: 0,
        }}
      />
      {readySrc && (
        <iframe
          ref={ref}
          src={readySrc}
          onLoad={handleLoad}
          // pointerEvents:'none' 让鼠标事件穿透 iframe，到达下层的 PIXI canvas / document。
          // 壁纸交互通过 useRawMouseInjection 的 postMessage 转发，不依赖 iframe 自身接收事件。
          style={{
            position: 'absolute',
            inset: 0,
            width: '100%',
            height: '100%',
            border: 'none',
            overflow: 'hidden',
            pointerEvents: 'none',
            backgroundColor: 'transparent',
            opacity: loaded ? 1 : 0,
            transition: 'opacity 0.25s ease',
          }}
          scrolling="no"
          title="background"
        />
      )}
    </div>
  );
}
