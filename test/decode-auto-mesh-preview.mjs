// Temporary: decode canvas captures from MCP persisted output and compose a four-view sheet.
import { readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const OUT = 'c:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview/';
const captureFile = process.argv[2] ?? 'C:/Users/cgisk/.trae-cn/work/.trae/mcp-output/0c2faf8a-8c4f-4af0-93bd-b8a60a440e66.txt';
const names = { F: 'avatar-front-auto.png', B: 'avatar-back-auto.png', L: 'avatar-left-auto.png', R: 'avatar-right-auto.png' };
const text = await readFile(captureFile, 'utf8');
const map = ['F', 'B', 'L', 'R'];
const all = [...text.matchAll(/data:image\/png;base64,([A-Za-z0-9+/=]+)/g)].map((m) => m[1]);
if (all.length < 4) throw new Error(`Expected 4 PNG captures in ${captureFile}, got ${all.length}`);
for (let i = 0; i < 4; i++) {
  const direction = map[i];
  await writeFile(OUT + names[direction], Buffer.from(all[i], 'base64'));
  console.log(direction, Buffer.from(all[i], 'base64').length);
}
const order = [['F 前', names.F], ['B 后', names.B], ['L 左', names.L], ['R 右', names.R]];
const cell = 448;
const header = 48;
const cells = [];
const labels = [];
for (let i = 0; i < order.length; i++) {
  const [label, file] = order[i];
  const trimmed = await sharp(OUT + file).trim({ threshold: 8 }).png().toBuffer();
  const body = await sharp(trimmed)
    .resize(cell - 32, cell - 32, { fit: 'contain', background: { r: 245, g: 245, b: 245, alpha: 1 } })
    .png().toBuffer();
  const x = (i % 2) * cell;
  const y = Math.floor(i / 2) * (cell + header);
  cells.push({ input: body, left: x + 16, top: y + header + 8 });
  labels.push(`<text x="${x + 16}" y="${y + 30}" font-family="sans-serif" font-size="22" fill="#111">${label}</text>`);
}
const svg = Buffer.from(
  `<svg width="${cell * 2}" height="${(cell + header) * 2}" xmlns="http://www.w3.org/2000/svg">` +
  `<rect width="100%" height="100%" fill="#f5f5f5"/>${labels.join('')}</svg>`,
);
await sharp(svg).composite(cells).png().toFile(OUT + 'avatar-four-view-auto.png');
console.log('done');
