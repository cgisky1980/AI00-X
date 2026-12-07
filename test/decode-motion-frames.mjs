// Temporary: decode a multi-frame capture and compose a filmstrip for motion inspection.
import { readFile, writeFile } from 'node:fs/promises';
import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const OUT = 'c:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview/';
const file = process.argv[2];
const text = await readFile(file, 'utf8');
const all = [...text.matchAll(/data:image\/png;base64,([A-Za-z0-9+/=]+)/g)].map((m) => m[1]);
if (all.length < 2) throw new Error(`Expected frames, got ${all.length}`);
const frames = [];
for (let i = 0; i < all.length; i++) {
  const png = Buffer.from(all[i], 'base64');
  await writeFile(OUT + `motion-frame-${i + 1}.png`, png);
  const trimmed = await sharp(png).trim({ threshold: 8 }).png().toBuffer();
  frames.push(trimmed);
}
const names = frames.map((_, i) => `frame ${i + 1}`);
const metas = await Promise.all(frames.map((f) => sharp(f).metadata()));
const cell = 448;
const header = 40;
const width = cell * frames.length;
const height = cell + header;
const cells = frames.map((f, i) => ({
  input: f,
  left: i * cell + Math.round((cell - metas[i].width) / 4),
  top: header + Math.round((cell - metas[i].height) / 4),
}));
const svg = Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}"><rect width="100%" height="100%" fill="#f5f5f5"/>${names.map((n, i) => `<text x="${i * cell + 16}" y="26" font-family="sans-serif" font-size="18" fill="#111">${n}</text>`).join('')}</svg>`);
await sharp({ create: { width, height, channels: 4, background: { r: 245, g: 245, b: 245, alpha: 1 } } })
  .composite([{ input: svg, left: 0, top: 0 }, ...cells])
  .png().toFile(OUT + 'motion-filmstrip.png');
console.log('frames', frames.length, '-> motion-filmstrip.png');
