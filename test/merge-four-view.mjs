// Temporary: merge two MCP capture files and compose the four-view sheet.
import { readFileSync, writeFileSync } from 'node:fs';
import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const OUT = 'C:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview/';
const grab = (file) => [...readFileSync(file, 'utf8').matchAll(/data:image\/png;base64,([A-Za-z0-9+/=]+)/g)].map((m) => m[1]);
const first = grab('C:/Users/cgisk/.trae-cn/work/.trae/mcp-output/24c7b2bf-49ad-48e4-997a-e222dda39a9f.txt');
const second = grab('C:/Users/cgisk/.trae-cn/work/.trae/mcp-output/b5f1369b-c0e2-4288-b378-3fd45722490d.txt');
const files = {
  F: OUT + 'avatar-front-auto.png',
  B: OUT + 'avatar-back-auto.png',
  L: OUT + 'avatar-left-auto.png',
  R: OUT + 'avatar-right-auto.png',
};
writeFileSync(files.F, Buffer.from(second[1], 'base64'));
writeFileSync(files.B, Buffer.from(second[0], 'base64'));
writeFileSync(files.L, Buffer.from(first[0], 'base64'));
writeFileSync(files.R, Buffer.from(first[1], 'base64'));
const order = [['F 前', files.F], ['B 后', files.B], ['L 左', files.L], ['R 右', files.R]];
const cell = 448;
const header = 48;
const cells = [];
const labels = [];
for (let i = 0; i < order.length; i++) {
  const [label, file] = order[i];
  const trimmed = await sharp(file).trim({ threshold: 8 }).png().toBuffer();
  const body = await sharp(trimmed).resize(cell - 32, cell - 32, { fit: 'contain', background: { r: 245, g: 245, b: 245, alpha: 1 } }).png().toBuffer();
  const x = (i % 2) * cell;
  const y = Math.floor(i / 2) * (cell + header);
  cells.push({ input: body, left: x + 16, top: y + header + 8 });
  labels.push(`<text x="${x + 16}" y="${y + 30}" font-family="sans-serif" font-size="22" fill="#111">${label}</text>`);
}
const svg = Buffer.from(`<svg width="${cell * 2}" height="${(cell + header) * 2}" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#f5f5f5"/>${labels.join('')}</svg>`);
await sharp(svg).composite(cells).png().toFile(OUT + 'avatar-four-view-auto.png');
console.log('done');
