// Temporary: compare seam-fix variants at normal contrast.
import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const DIR = 'C:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/';
const files = [
  ['orig', 'prompt-research/v10-dye-white-B.png'],
  ['b4', 'prompt-research/v10-dye-white-B-fixed-b4.png'],
  ['b8', 'prompt-research/v10-dye-white-B-fixed-b8.png'],
  ['b12', 'prompt-research/v10-dye-white-B-fixed-b12.png'],
  ['b28', 'prompt-research/v10-dye-white-B-fixed.png'],
];
const parts = [];
let y = 0;
const labels = [];
for (const [name, file] of files) {
  const crop = await sharp(DIR + file).extract({ left: 40, top: 480, width: 944, height: 170 }).toBuffer();
  labels.push(`<text x="8" y="${y + 16}" font-family="sans-serif" font-size="14" fill="#111">${name}</text>`);
  parts.push({ input: crop, left: 0, top: y + 20 });
  y += 190;
}
const svg = Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="984" height="${y}"><rect width="100%" height="100%" fill="#ffffff"/>${labels.join('')}</svg>`);
await sharp(svg).composite(parts).png().toFile(DIR + 'aa-preview/mesh/seam-compare.png');
console.log('ok', y);
