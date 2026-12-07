// Temporary: place raw AI hair (uniform scale) over the tinted head reference for F/B/L.
import { createRequire } from 'module';
import path from 'node:path';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const ROOT = 'C:/work/ai00-x-dev';
const AI = path.join(ROOT, '参考/调研素材/aa-avatar-AI发型-2026-11-30/prompt-research');
const OUT = path.join(ROOT, '参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview/mesh');
const GAIN = 4;

// Head bbox measured in the hair canvas (canvas pixels), from head-in-hair composites.
const VIEWS = {
  F: { file: 'v10-dye-white-F.png', headCenterX: 132, headTop: 16, headHeight: 201, canvasH: 206 },
  B: { file: 'v10-dye-white-B.png', headCenterX: 132, headTop: 4, headHeight: 202, canvasH: 214 },
  L: { file: 'v10-dye-white-L.png', headCenterX: 129, headTop: 11, headHeight: 196, canvasH: 216 },
};

async function bboxOf(file) {
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  let minX = info.width, minY = info.height, maxX = -1, maxY = -1;
  for (let y = 0; y < info.height; y++) {
    for (let x = 0; x < info.width; x++) {
      if (data[(y * info.width + x) * 4 + 3] > 8) {
        minX = Math.min(minX, x); minY = Math.min(minY, y);
        maxX = Math.max(maxX, x); maxY = Math.max(maxY, y);
      }
    }
  }
  return { left: minX, top: minY, width: maxX - minX + 1, height: maxY - minY + 1 };
}

for (const [direction, view] of Object.entries(VIEWS)) {
  const file = path.join(AI, view.file);
  const src = await bboxOf(file);
  const headRaw = await sharp(path.join(OUT, `head-in-hair-${direction}.png`)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  for (let i = 0; i < headRaw.data.length; i += 4) {
    if (headRaw.data[i + 3] > 8) {
      headRaw.data[i] = 255;
      headRaw.data[i + 1] = 190;
      headRaw.data[i + 2] = 175;
    }
  }
  const headRef = await sharp(headRaw.data, { raw: { width: headRaw.info.width, height: headRaw.info.height, channels: 4 } }).png().toBuffer();

  for (const [name, params] of Object.entries({
    // Fit by height to the hair canvas, center horizontally on the head.
    fitA: { height: view.canvasH - 4, top: 2 },
    // Slightly smaller, sitting a bit lower.
    fitB: { height: view.headHeight + 4, top: view.headTop - 12 },
  })) {
    const scale = params.height / src.height;
    const width = Math.round(src.width * scale);
    const height = Math.round(src.height * scale);
    const left = Math.round((view.headCenterX - width / 2) * GAIN);
    const top = Math.round(params.top * GAIN);
    const cropped = await sharp(file).ensureAlpha()
      .extract({ left: src.left, top: src.top, width: src.width, height: src.height })
      .resize(width * GAIN, height * GAIN, { fit: 'fill' }).png().toBuffer();
    await sharp({ create: { width: 264 * GAIN, height: view.canvasH * GAIN, channels: 4, background: { r: 255, g: 255, b: 255, alpha: 0 } } })
      .composite([{ input: headRef, left: 0, top: 0 }, { input: cropped, left, top }])
      .png().toFile(path.join(OUT, `fit-${direction}-${name}.png`));
    console.log(direction, name, { width, height, left, top });
  }
}
