/**
 * WinRust topbar skin sync.
 *
 * Copies the active Ai00-X skin colours into `%ProgramData%\WinRust\colors.txt`
 * through the desktop `winrust_apply_skin` command. WinRust re-reads the file
 * within a second, so the taskbar follows every skin switch.
 *
 * Silent no-op in a plain browser or when the WinRust topbar is not installed.
 */

import { invoke } from '@tauri-apps/api/core';
import { createLogger } from '@/shared/utils/logger';

const log = createLogger('WinrustSkinSync');

interface WinrustApplyResult {
  applied: boolean;
  reason: string | null;
}

let initialized = false;
let lastSignature: string | null = null;

function isTauriEnv(): boolean {
  return (
    typeof window !== 'undefined' &&
    ('__TAURI__' in window || '__TAURI_INTERNALS__' in window)
  );
}

/** Pushes the current skin colours to WinRust; safe to call repeatedly. */
export async function syncWinrustSkin(): Promise<void> {
  if (!isTauriEnv()) return;
  try {
    const { themeService } = await import('@/infrastructure/theme');
    const skin = themeService.getSkin();
    const signature = JSON.stringify([
      skin.id,
      skin.seeds.surface,
      skin.seeds.ink,
      skin.seeds.muted,
      skin.seeds.accent,
    ]);
    if (signature === lastSignature) return;
    const result = await invoke<WinrustApplyResult>('winrust_apply_skin', {
      request: {
        name: skin.name,
        seeds: {
          surface: skin.seeds.surface,
          ink: skin.seeds.ink,
          muted: skin.seeds.muted,
          accent: skin.seeds.accent,
        },
      },
    });
    if (result.applied) {
      lastSignature = signature;
      log.debug('WinRust topbar colours synced', { skin: skin.id });
    } else if (result.reason && result.reason !== 'not_installed' && result.reason !== 'unsupported') {
      log.debug('WinRust skin sync skipped', { reason: result.reason });
    }
  } catch (error) {
    log.debug('WinRust skin sync failed (ignored)', error);
  }
}

/** Subscribes to skin changes and pushes the current skin once. */
export function initWinrustSkinSync(): void {
  if (initialized) return;
  initialized = true;
  void (async () => {
    const { themeService } = await import('@/infrastructure/theme');
    themeService.on('skin:after-change', () => {
      void syncWinrustSkin();
    });
    themeService.on('skin:register', () => {
      void syncWinrustSkin();
    });
    await syncWinrustSkin();
  })().catch((error) => {
    log.debug('WinRust skin sync init failed', error);
  });
}
