import { useEffect, useRef, type ReactNode } from 'react'
import { createPortal } from 'react-dom'
import { refreshRegions } from '../../../infrastructure/overlay'

export function IslandSidecar({ anchor, children, leftOnly = false, label = '灵动岛附加内容' }: {
  anchor: HTMLElement; children: ReactNode; leftOnly?: boolean; label?: string
}) {
  const ref = useRef<HTMLElement>(null)
  useEffect(() => {
    const panel = ref.current
    const island = anchor.closest('.dynamic-island')
    if (!panel || !island) return
    function place() {
      if (!panel || !island) return
      const rect = island.getBoundingClientRect()
      const gap = 16
      const width = panel.offsetWidth
      const height = panel.offsetHeight
      const side = rect.left >= width + gap * 2 ? rect.left - width - gap
        : !leftOnly && rect.right + width + gap * 2 <= innerWidth ? rect.right + gap : undefined
      const x = side ?? Math.max(gap, Math.min(innerWidth - width - gap, rect.left))
      const y = side !== undefined ? rect.top + rect.height / 2 - height / 2
        : rect.bottom + height + gap <= innerHeight ? rect.bottom + gap : rect.top - height - gap
      const left = Math.round(x) + 'px'
      const top = Math.round(Math.max(gap, Math.min(innerHeight - height - gap, y))) + 'px'
      if (panel.style.left === left && panel.style.top === top) return
      panel.style.left = left
      panel.style.top = top
      refreshRegions()
    }
    place()
    const observer = new ResizeObserver(() => { place(); refreshRegions() })
    observer.observe(panel)
    const timer = window.setInterval(place, 80)
    return () => { observer.disconnect(); clearInterval(timer); requestAnimationFrame(refreshRegions) }
  }, [anchor, leftOnly])
  return createPortal(<aside ref={ref} className="island-sidecar no-penetrate" aria-label={label}>{children}</aside>, document.body)
}
export function IslandCaption({ text, className }: { text: string; className: string }) {
  const track = useRef<HTMLSpanElement>(null)
  const animation = useRef<Animation | undefined>(undefined)
  function stop() { animation.current?.cancel() }
  useEffect(() => stop, [text])
  function move() {
    stop()
    const line = track.current
    const distance = line ? line.scrollWidth - (line.parentElement?.clientWidth ?? 0) : 0
    const motion = document.documentElement.dataset.motion
    if (distance <= 0 || motion === 'reduced' || matchMedia('(prefers-reduced-motion: reduce)').matches) return
    animation.current = line?.animate(
      [{ transform: 'translateX(0)' }, { transform: `translateX(-${distance}px)` }],
      { duration: Math.max(1800, distance * 30), delay: 450, fill: 'forwards' },
    )
  }
  return <p className={className} title={text || undefined} tabIndex={text ? 0 : undefined}
    onMouseEnter={move} onMouseLeave={stop} onFocus={move} onBlur={stop}>
    <span ref={track}>{text}</span>
  </p>
}
