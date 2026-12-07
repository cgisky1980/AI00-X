import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const dir = 'c:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview/';
const files = [
  ['F 前', 'avatar-front.png'],
  ['B 后', 'avatar-back.png'],
  ['L 左', 'avatar-left.png'],
  ['R 右', 'avatar-right.png'],
];
const cell = 448;
const header = 48;
const cells = [];
const labels = [];
for (let i = 0; i < files.length; i++) {
  const [label, file] = files[i];
  const trimmed = await sharp(dir + file).trim({ threshold: 8 }).png().toBuffer();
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
await sharp(svg).composite(cells).png().toFile(dir + 'avatar-four-view-labeled.png');
console.log('done');
