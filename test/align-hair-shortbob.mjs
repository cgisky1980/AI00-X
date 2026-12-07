import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');
const fs = require('fs');
const path = require('path');

const base = 'c:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/prompt-research/';
const sourceHair = 'C:/baidunetdiskdownload/XD10425/Little Sim World/paper-doll/assets/sprites/Hair';
const outDir = 'c:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview';
fs.mkdirSync(outDir, { recursive: true });

const views = [
  ['F', 'v10-dye-white-F.png', 'v10-mask-F.png', 'Albedo_Hair_Short_Bob_F__20502.png'],
  ['B', 'v10-dye-white-B.png', 'v10-mask-B.png', 'Albedo_Hair_Short_Bob_B__21868.png'],
  ['L', 'v10-dye-white-L.png', 'v10-mask-L.png', 'Albedo_Hair_Short_Bob_L__21943.png'],
  ['R', 'v10-dye-white-R.png', 'v10-mask-R.png', 'Albedo_Hair_Short_Bob_R__8582.png'],
];

async function alphaBbox(file) {
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  let minX = info.width, minY = info.height, maxX = -1, maxY = -1;
  for (let y = 0; y < info.height; y++) {
    for (let x = 0; x < info.width; x++) {
      const a = data[(y * info.width + x) * 4 + 3];
      if (a > 8) {
        if (x < minX) minX = x;
        if (y < minY) minY = y;
        if (x > maxX) maxX = x;
        if (y > maxY) maxY = y;
      }
    }
  }
  return {
    data, info,
    bbox: { left: minX, top: minY, width: maxX - minX + 1, height: maxY - minY + 1 },
  };
}

async function align(srcFile, sourceFile, outName) {
  const src = await alphaBbox(srcFile);
  const dst = await alphaBbox(sourceFile);
  const crop = await sharp(srcFile)
    .extract(src.bbox)
    .resize(dst.bbox.width, dst.bbox.height, { fit: 'fill' })
    .png().toBuffer();
  const canvas = await sharp({
    create: { width: dst.info.width, height: dst.info.height, channels: 4, background: { r: 0, g: 0, b: 0, alpha: 0 } },
  }).composite([{ input: crop, left: dst.bbox.left, top: dst.bbox.top }]).png().toBuffer();
  const outPng = path.join(outDir, `${outName}.png`);
  const outWebp = path.join(outDir, `${outName}.webp`);
  await sharp(canvas).png().toFile(outPng);
  await sharp(canvas).webp({ quality: 90 }).toFile(outWebp);
  return { outPng, outWebp, srcBbox: src.bbox, dstBbox: dst.bbox, size: { w: dst.info.width, h: dst.info.height } };
}

for (const [dir, hairFile, maskFile, sourceName] of views) {
  const sourceFile = path.join(sourceHair, sourceName);
  const hair = await align(base + hairFile, sourceFile, `hair-${dir}`);
  const mask = await align(base + maskFile, sourceFile, `mask-${dir}`);
  console.log(dir, {
    src: hair.srcBbox,
    dst: hair.dstBbox,
    canvas: hair.size,
    hair: hair.outPng,
    mask: mask.outPng,
  });
}
