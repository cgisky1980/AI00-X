// Temporary: align the raw AI hair/mask sheets to Short_Bob with a uniform (contain) scale,
// so the art keeps its own aspect ratio instead of being stretched to the reference bbox.
import { createRequire } from 'module';
import path from 'node:path';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const ROOT = 'C:/work/ai00-x-dev';
const SRC = path.join(ROOT, '参考/调研素材/aa-avatar-AI发型-2026-11-30/prompt-research');
const REF = 'C:/baidunetdiskdownload/XD10425/Little Sim World/paper-doll/assets/sprites/Hair';
const OUT = path.join(ROOT, '参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview');
const VIEWS = [
  ['F', 'v10-dye-white-F.png', 'v10-mask-F.png', 'Albedo_Hair_Short_Bob_F__20502.png'],
  ['B', 'v10-dye-white-B-fixed.png', 'v10-mask-B.png', 'Albedo_Hair_Short_Bob_B__21868.png'],
  ['L', 'v10-dye-white-L.png', 'v10-mask-L.png', 'Albedo_Hair_Short_Bob_L__21943.png'],
  ['R', 'v10-dye-white-R.png', 'v10-mask-R.png', 'Albedo_Hair_Short_Bob_R__8582.png'],
];

async function alphaBbox(file) {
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
  return { left: minX, top: minY, width: maxX - minX + 1, height: maxY - minY + 1, canvasWidth: info.width, canvasHeight: info.height };
}

async function align(srcFile, refFile, outBase) {
  const src = await alphaBbox(srcFile);
  const ref = await alphaBbox(refFile);
  const scale = Math.min(ref.width / src.width, ref.height / src.height);
  const width = Math.round(src.width * scale);
  const height = Math.round(src.height * scale);
  const left = Math.round(ref.left + ref.width / 2 - width / 2);
  const top = ref.top;
  const scaled = await sharp(srcFile).ensureAlpha()
    .extract({ left: src.left, top: src.top, width: src.width, height: src.height })
    .resize(width, height, { fit: 'fill' })
    .png().toBuffer();
  const canvas = await sharp({
    create: { width: ref.canvasWidth, height: ref.canvasHeight, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0 } },
  }).composite([{ input: scaled, left, top }]).png().toBuffer();
  await sharp(canvas).png().toFile(path.join(OUT, `${outBase}.png`));
  if (outBase.startsWith('hair-')) {
    await sharp(canvas).webp({ lossless: true }).toFile(path.join(OUT, `${outBase}.webp`));
  }
  return { src, ref, scale, width, height, left, top };
}

for (const [direction, hairFile, maskFile, refName] of VIEWS) {
  const refFile = path.join(REF, refName);
  const hair = await align(path.join(SRC, hairFile), refFile, `hair-${direction}-fit`);
  const mask = await align(path.join(SRC, maskFile), refFile, `mask-${direction}-fit`);
  console.log(direction, {
    src: hair.src, ref: hair.ref, scale: hair.scale.toFixed(4),
    placed: { width: hair.width, height: hair.height, left: hair.left, top: hair.top },
    maskPlaced: { width: mask.width, height: mask.height, left: mask.left, top: mask.top },
  });
}
