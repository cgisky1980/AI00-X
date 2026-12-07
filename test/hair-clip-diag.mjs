// Temporary diagnostic: highlight raw AI alpha pixels that the Short_Bob authored mesh does not cover.
import { readFile, writeFile } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';

const ROOT = 'C:/work/ai00-x-dev';
const PREVIEW = path.join(ROOT, '参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview');
const META = path.join(ROOT, 'client/packages/aa-avatar-packs/content/aa-avatar/metadata/3e1752c619886a0c846fac17cd754d2bd1d37a729942ac1f12f15ca196a84d9c.json');
const IMAGES = { F: 'hair-F.png', B: 'hair-B.png', L: 'hair-L.png' };
const PPU = 512;

const meta = JSON.parse(await readFile(META, 'utf8'));
for (const [direction, file] of Object.entries(IMAGES)) {
  const view = meta.views[direction];
  const { width, height } = view.entry;
  const { data, info } = await sharp(path.join(PREVIEW, file)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  if (info.width !== width || info.height !== height) throw new Error(`${file} size mismatch`);
  let ax = 0;
  let ay = 0;
  for (const vert of view.mesh.verts) {
    ax += vert[2] * width - vert[0] * PPU;
    ay += vert[3] * height + vert[1] * PPU;
  }
  ax /= view.mesh.verts.length;
  ay /= view.mesh.verts.length;
  const points = [];
  for (const vert of view.mesh.verts) points.push(ax + vert[0] * PPU, ay - vert[1] * PPU);
  const covered = new Uint8Array(width * height);
  const tris = view.mesh.tris;
  for (let t = 0; t < tris.length; t += 3) {
    const axp = points[tris[t] * 2];
    const ayp = points[tris[t] * 2 + 1];
    const bxp = points[tris[t + 1] * 2];
    const byp = points[tris[t + 1] * 2 + 1];
    const cxp = points[tris[t + 2] * 2];
    const cyp = points[tris[t + 2] * 2 + 1];
    const minX = Math.max(0, Math.floor(Math.min(axp, bxp, cxp) - 0.5));
    const maxX = Math.min(width - 1, Math.ceil(Math.max(axp, bxp, cxp) + 0.5));
    const minY = Math.max(0, Math.floor(Math.min(ayp, byp, cyp) - 0.5));
    const maxY = Math.min(height - 1, Math.ceil(Math.max(ayp, byp, cyp) + 0.5));
    const den = (byp - cyp) * (axp - cxp) + (cxp - bxp) * (ayp - cyp);
    if (den === 0) continue;
    for (let y = minY; y <= maxY; y++) {
      for (let x = minX; x <= maxX; x++) {
        const px = x + 0.5;
        const py = y + 0.5;
        const w1 = ((byp - cyp) * (px - cxp) + (cxp - bxp) * (py - cyp)) / den;
        const w2 = ((cyp - ayp) * (px - cxp) + (axp - cxp) * (py - cyp)) / den;
        const w3 = 1 - w1 - w2;
        if (w1 >= -0.001 && w2 >= -0.001 && w3 >= -0.001) covered[y * width + x] = 1;
      }
    }
  }
  const out = Buffer.from(data);
  let missing = 0;
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = y * width + x;
      const alpha = data[i * 4 + 3];
      if (alpha >= 128 && !covered[i]) {
        missing++;
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
        out[i * 4] = 255;
        out[i * 4 + 1] = 0;
        out[i * 4 + 2] = 0;
        out[i * 4 + 3] = Math.max(alpha, 160);
      }
    }
  }
  const scale = 3;
  await sharp(out, { raw: { width, height, channels: 4 } })
    .resize(width * scale, height * scale, { kernel: 'nearest' })
    .png()
    .toFile(path.join(PREVIEW, 'mesh', `clip-${direction}.png`));
  console.log(`${direction}: missing ${missing}px, bbox ${minX},${minY} - ${maxX},${maxY}`);
}
