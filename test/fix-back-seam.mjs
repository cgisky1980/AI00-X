// Temporary: cancel the hard horizontal tone step at y=564 in the AI back hair art.
// The step is a rectangular lower patch edge. For each column we measure the mean tone
// above/below the seam and apply a smooth vertical ramp of the difference, so the tone
// is continuous while strands, outlines and texture detail keep their local contrast.
import { createRequire } from 'module';
import path from 'node:path';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const DIR = 'C:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/prompt-research';
const SRC = path.join(DIR, 'v10-dye-white-B.png');
const OUT = path.join(DIR, 'v10-dye-white-B-fixed.png');
const SEAM_Y = 564;
const HALF = 20;

const { data, info } = await sharp(SRC).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
const { width, height } = info;
const out = Buffer.from(data);
const y0 = SEAM_Y - HALF;
const y1 = SEAM_Y + HALF;
for (let x = 0; x < width; x++) {
  const sample = (from, to) => {
    let sum = 0;
    let count = 0;
    for (let y = from; y <= to; y++) {
      const i = (y * width + x) * 4;
      if (data[i + 3] < 250) continue;
      const tone = (data[i] + data[i + 1] + data[i + 2]) / 3;
      // Skip strands and the black outline; they keep their gradient.
      if (tone < 170 || tone > 245) continue;
      sum += tone;
      count++;
    }
    return count ? sum / count : null;
  };
  const above = sample(SEAM_Y - 26, SEAM_Y - 8);
  const below = sample(SEAM_Y + 8, SEAM_Y + 26);
  if (above === null || below === null) continue;
  const step = above - below;
  if (Math.abs(step) < 0.5) continue;
  for (let y = y0; y <= y1; y++) {
    const p = y * width + x;
    if (data[p * 4 + 3] < 250) continue;
    const t = (y - y0) / (y1 - y0);
    const s = t * t * (3 - 2 * t);
    const correction = step * (0.5 - s);
    for (let k = 0; k < 3; k++) out[p * 4 + k] = Math.max(0, Math.min(255, out[p * 4 + k] + correction));
  }
}
await sharp(out, { raw: { width, height, channels: 4 } }).png().toFile(OUT);

// Contrast-stretched verification crop.
const boost = Buffer.from(out);
for (let i = 0; i < boost.length; i += 4) {
  if (boost[i + 3] === 0) continue;
  for (const k of [0, 1, 2]) boost[i + k] = Math.max(0, Math.min(255, Math.round((boost[i + k] - 190) * 6 + 128)));
}
await sharp(boost, { raw: { width, height, channels: 4 } })
  .extract({ left: 40, top: SEAM_Y - 90, width: width - 80, height: 180 })
  .png().toFile(path.join(DIR, '../aa-preview/mesh/seam-fixed-boost.png'));
console.log('fixed', OUT);
