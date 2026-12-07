import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');
const fs = require('fs');

const base = 'c:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview/';
const sourceDir = 'C:/baidunetdiskdownload/XD10425/Little Sim World/paper-doll/assets';
const sourceAlb = `${sourceDir}/sprites/Hair/Albedo_Hair_Short_Bob_L__21943.png`;
const sourceMask = `${sourceDir}/masks/Hair/Albedo_Hair_Short_Bob_L__21943.png`;

const ourAlb = base + 'hair-L.png';
const ourMask = base + 'mask-L.png';

async function raw(file) {
  const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  return { data, w: info.width, h: info.height };
}

const src = await raw(sourceAlb);
const srcMask = await raw(sourceMask);
const ours = await raw(ourAlb);
const ourMaskRaw = await raw(ourMask);
if (src.w !== ours.w || src.h !== ours.h) throw new Error('side size mismatch');
if (srcMask.w !== ours.w || srcMask.h !== ours.h) throw new Error('mask size mismatch');

const outAlb = Buffer.alloc(src.w * src.h * 4);
const outMask = Buffer.alloc(src.w * src.h * 4);

for (let i = 0; i < src.w * src.h; i++) {
  const sa = src.data[i * 4 + 3];
  if (sa === 0) continue;
  if (ours.data[i * 4 + 3] > 0) {
    outAlb[i * 4] = ours.data[i * 4];
    outAlb[i * 4 + 1] = ours.data[i * 4 + 1];
    outAlb[i * 4 + 2] = ours.data[i * 4 + 2];
  } else {
    outAlb[i * 4] = src.data[i * 4];
    outAlb[i * 4 + 1] = src.data[i * 4 + 1];
    outAlb[i * 4 + 2] = src.data[i * 4 + 2];
  }
  outAlb[i * 4 + 3] = 255;

  if (ourMaskRaw.data[i * 4 + 3] > 0) {
    outMask[i * 4] = ourMaskRaw.data[i * 4];
    outMask[i * 4 + 1] = ourMaskRaw.data[i * 4 + 1];
    outMask[i * 4 + 2] = ourMaskRaw.data[i * 4 + 2];
  } else if (srcMask.data[i * 4 + 3] > 0) {
    outMask[i * 4] = srcMask.data[i * 4];
    outMask[i * 4 + 1] = srcMask.data[i * 4 + 1];
    outMask[i * 4 + 2] = srcMask.data[i * 4 + 2];
  } else {
    outMask[i * 4] = 255;
    outMask[i * 4 + 1] = 0;
    outMask[i * 4 + 2] = 0;
  }
  outMask[i * 4 + 3] = 255;
}

const outPng = base + 'hair-L-template.png';
const outWebp = base + 'hair-L-template.webp';
const outMaskPng = base + 'mask-L-template.png';
await sharp(outAlb, { raw: { width: src.w, height: src.h, channels: 4 } }).png().toFile(outPng);
await sharp(outAlb, { raw: { width: src.w, height: src.h, channels: 4 } }).webp({ quality: 90 }).toFile(outWebp);
await sharp(outMask, { raw: { width: src.w, height: src.h, channels: 4 } }).png().toFile(outMaskPng);

const pub = 'c:/work/ai00-x-dev/client/tools/avatar-action-studio/public/hair-preview';
fs.copyFileSync(outPng, `${pub}/hair-L.png`);
fs.copyFileSync(outWebp, `${pub}/hair-L.webp`);
fs.copyFileSync(outMaskPng, `${pub}/mask-L.png`);
console.log({ outPng, outWebp, outMaskPng });
