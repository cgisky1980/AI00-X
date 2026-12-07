// Temporary: place the head Round1 texture into the hair canvas (world-space alignment) for fitting.
import { readFile } from 'node:fs/promises';
import { createRequire } from 'module';
import path from 'node:path';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const ROOT = 'C:/work/ai00-x-dev';
const CONTENT = path.join(ROOT, 'client/packages/aa-avatar-packs/content/aa-avatar');
const HAIR_META = path.join(CONTENT, 'metadata/3e1752c619886a0c846fac17cd754d2bd1d37a729942ac1f12f15ca196a84d9c.json');
const HEAD_DIR = path.join(CONTENT, 'packs/outfit/head-round1-acddcaf618e8');
const OUT = path.join(ROOT, '参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview/mesh');
const PPU = 512;
const GAIN = 4;

function fit(entry, mesh) {
  let ax = 0;
  let ay = 0;
  for (const v of mesh.verts) {
    ax += v[2] * entry.width - v[0] * PPU;
    ay += v[3] * entry.height + v[1] * PPU;
  }
  return { ax: ax / mesh.verts.length, ay: ay / mesh.verts.length };
}

const hairMeta = JSON.parse(await readFile(HAIR_META, 'utf8'));
const headMeta = JSON.parse(await readFile(path.join(HEAD_DIR, 'metadata.json'), 'utf8'));
const headManifest = JSON.parse(await readFile(path.join(HEAD_DIR, 'manifest.json'), 'utf8'));
const assetDigest = (assetId) => {
  const asset = headManifest.assets.find((a) => a.assetId === assetId);
  const variant = asset.variants.find((v) => v.mediaType === 'image/png') ?? asset.variants[0];
  return { digest: variant.digest.slice(7), ext: variant.mediaType === 'image/webp' ? 'webp' : 'png' };
};

for (const [direction, headView] of [['F', 'F'], ['B', 'B'], ['L', 'S']]) {
  const hairView = hairMeta.views[direction];
  const head = headMeta.views[headView];
  const hairMap = fit(hairView.entry, hairView.mesh);
  const headMap = fit(head.entry, head.mesh);
  const key = head.mesh.meshAssetId;
  const picked = assetDigest(key);
  const file = path.join(CONTENT, 'textures', `${picked.digest}.${picked.ext}`);
  const offX = Math.round((hairMap.ax - headMap.ax) * GAIN);
  const offY = Math.round((hairMap.ay - headMap.ay) * GAIN);
  const headBig = await sharp(file).ensureAlpha().resize(Math.round(head.entry.width * GAIN), Math.round(head.entry.height * GAIN), { kernel: 'nearest' }).png().toBuffer();
  await sharp({ create: { width: hairView.entry.width * GAIN, height: hairView.entry.height * GAIN, channels: 4, background: { r: 255, g: 255, b: 255, alpha: 0 } } })
    .composite([{ input: headBig, left: offX, top: offY }])
    .png().toFile(path.join(OUT, `head-in-hair-${direction}.png`));
  console.log(direction, 'head map', headMap, 'hair map', hairMap, 'offset', offX, offY, 'head size', head.entry.width, head.entry.height);
}
