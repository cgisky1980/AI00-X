import React from 'react';
import { useBackground } from './BackgroundContext';
import type { BackgroundSlot } from './types';
import { TransparentBackground } from './presets/TransparentBackground';
import { VideoBackground } from './presets/VideoBackground';
import { ImageBackground } from './presets/ImageBackground';
import { WebContentBackground } from './presets/WebContentBackground';
import { DefaultBackground } from './presets/DefaultBackground';

function slotStyle(bounds?: { x: number; y: number; w: number; h: number }): React.CSSProperties {
  return bounds
    ? {
        position: 'fixed',
        top: bounds.y,
        left: bounds.x,
        width: bounds.w,
        height: bounds.h,
        overflow: 'hidden',
        zIndex: 0,
      }
    : {
        position: 'fixed',
        top: 0,
        left: 0,
        width: '100vw',
        height: '100vh',
        overflow: 'hidden',
        zIndex: 0,
      };
}

function renderSlot(slot: BackgroundSlot, key: string, cliff: boolean, bounds?: { x: number; y: number; w: number; h: number }) {
  const style = slotStyle(bounds);

  if (slot.type === 'web') {
    const src = slot.config?.src;
    // 空/非法 src 绝不渲染空白 iframe：回落到内置默认背景
    if (typeof src !== 'string' || !src.trim()) {
      return <DefaultBackground key={key} style={style} cliff={cliff} />;
    }
    return <WebContentBackground key={key} config={slot.config} style={style} />;
  }

  switch (slot.type) {
    case 'transparent':
      return <TransparentBackground key={key} style={style} />;
    case 'video':
      return <VideoBackground key={key} config={slot.config} style={style} />;
    case 'image':
      return <ImageBackground key={key} config={slot.config} style={style} />;
    case 'default':
    default:
      return <DefaultBackground key={key} style={style} cliff={cliff} />;
  }
}

export function DynamicBackground() {
  const { config, monitors, cliff } = useBackground();

  if (config.mode === 'per-monitor' && monitors.length > 0 && config.monitors) {
    const dpr = window.devicePixelRatio || 1;
    return (
      <>
        {monitors.map((m) => {
          const slot = config.monitors?.[m.id] ?? config.default;
          return renderSlot(slot, `bg-${m.id}`, cliff, {
            x: m.x / dpr,
            y: m.y / dpr,
            w: m.width / dpr,
            h: m.height / dpr,
          });
        })}
      </>
    );
  }

  // single mode: one background covering entire window
  return renderSlot(config.default, 'bg-single', cliff);
}
