import { builtinSkins, parseSkin, skinAttributes, skinCss } from '@ai00-x/design-system/skin';

export const WINDOW_SKIN_SNAPSHOT = 'ai00-x:window-skin';

export function primeWindowSkin(): void {
  const root = document.documentElement;
  const id = root.dataset.skin;
  let skin = builtinSkins.find(item => item.id === id);
  const custom = !skin;
  if (custom) {
    try {
      const cached = parseSkin(JSON.parse(localStorage.getItem(WINDOW_SKIN_SNAPSHOT) ?? 'null')).skin;
      if (cached && cached.id === id) skin = cached;
    } catch {
      // Use the HTML theme mirror when storage is unavailable.
    }
  }
  if (!skin) return;
  for (const [key, value] of Object.entries(skinAttributes(skin))) root.setAttribute(key, value);
  root.dataset.themeType = skin.mode;
  root.dataset.theme = 'ai00-x-' + skin.mode;
  if (custom) {
    const style = document.createElement('style');
    style.id = 'ai00-skin';
    style.textContent = skinCss(skin, `html[data-skin='${skin.id}']`);
    document.head.appendChild(style);
  }
}
