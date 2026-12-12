#!/usr/bin/env node
/**
 * 新增前端视觉模板脚手架（Template System v2.0）
 *
 * 用法：
 *   pnpm --filter @ai00-x/design-system run template:new <id> --mode <dark|light> [--name "显示名"]
 *
 * 自动完成：
 *   1) 生成 skins/<id>.ai00skin.json（format 3，含 seeds 与 surfaces 部件配置模板）
 *   2) 创建 assets/templates/<id>/ 目录（用于放置部件背景图/SVG/WebP）
 *   3) 追加 <id> 到 skins/order.json
 *   4) 提示后续运行 pnpm --filter @ai00-x/design-system build 校验对比度与资产
 */
import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const pkgRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const args = process.argv.slice(2);
const id = args[0];

if (!id || id.startsWith('-')) {
  console.error('用法: node scripts/new-template.mjs <id> --mode <dark|light> [--name "模板名"]');
  process.exit(1);
}
if (!/^[a-z0-9][a-z0-9-]{1,47}$/.test(id)) {
  console.error(`id "${id}" 不合法，只能包含 2-48 位小写字母、数字与连字符`);
  process.exit(1);
}

const getArg = (flag, fallback) => {
  const idx = args.indexOf(flag);
  return idx >= 0 && args[idx + 1] ? args[idx + 1] : fallback;
};

const mode = getArg('--mode', 'dark');
if (mode !== 'dark' && mode !== 'light') {
  console.error('--mode 必须是 dark 或 light');
  process.exit(1);
}

const name = getArg('--name', `${id} · ${mode === 'dark' ? '暗' : '亮'}`);
const skinPath = join(pkgRoot, 'skins', `${id}.ai00skin.json`);
if (existsSync(skinPath)) {
  console.error(`模板已存在: ${skinPath}`);
  process.exit(1);
}

const assetDir = join(pkgRoot, 'assets', 'templates', id);
mkdirSync(assetDir, { recursive: true });
writeFileSync(
  join(assetDir, 'README.md'),
  `# ${name} (${id}) 部件背景资产目录\n\n可将 welcome.webp / nav-pattern.svg / composer-bg.png 等图片放在此目录，并在 \`skins/${id}.ai00skin.json\` 的 \`surfaces\` 中引用相对路径 \`assets/templates/${id}/<文件名>\`。\n`,
  'utf8',
);

const defaultSeeds =
  mode === 'dark'
    ? {
        bg: '#101216',
        surface: '#191c22',
        ink: '#f2f4f8',
        muted: '#9096a3',
        accent: '#6ec1e4',
        accentInk: '#0b1014',
        mark: '#ff7a59',
        markInk: '#140b08',
      }
    : {
        bg: '#f7f5f0',
        surface: '#ece8df',
        ink: '#191815',
        muted: '#615d55',
        accent: '#235a72',
        accentInk: '#f7f5f0',
        mark: '#c84b31',
        markInk: '#f7f5f0',
      };

const template = {
  format: 3,
  id,
  name,
  author: 'Ai00-X',
  description: '自定义视觉模板（支持色板、字体形态与部件背景图片/材质）。',
  mode,
  seeds: defaultSeeds,
  type: {
    display: 'geist',
    text: 'geist',
    mono: 'geist-mono',
  },
  shape: {
    radius: 'soft',
    buttons: 'solid',
  },
  motion: 'full',
  surfaces: {
    welcome: {
      gradient:
        mode === 'dark'
          ? 'radial-gradient(80% 70% at 80% 20%, rgba(110, 193, 228, 0.14) 0%, transparent 65%)'
          : 'radial-gradient(80% 70% at 80% 20%, rgba(35, 90, 114, 0.10) 0%, transparent 65%)',
      opacity: 1,
    },
  },
};

writeFileSync(skinPath, `${JSON.stringify(template, null, 2)}\n`, 'utf8');

const orderPath = join(pkgRoot, 'skins', 'order.json');
const order = JSON.parse(readFileSync(orderPath, 'utf8'));
if (!order.includes(id)) {
  order.push(id);
  writeFileSync(orderPath, `${JSON.stringify(order)}\n`, 'utf8');
}

console.log(`✓ 已创建新模板: skins/${id}.ai00skin.json`);
console.log(`✓ 资产目录已就绪: assets/templates/${id}/`);
console.log(`下一步: 放入背景图片并编辑 surfaces 后，运行 pnpm --filter @ai00-x/design-system build`);
