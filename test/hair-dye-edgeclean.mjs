import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const base = 'c:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/prompt-research/';
const views = ['F', 'B', 'L', 'R'];
const palettes = ['white', 'brown', 'orange'];

const min = (r, g, b) => Math.min(r, g, b);

function cleanAlpha(data, w, h, threshold) {
  const n = w * h;
  const reached = new Uint8Array(n);
  const stack = [];
  const push = (x, y) => {
    const i = y * w + x;
    if (reached[i]) return;
    const a = data[i * 4 + 3];
    if (a === 0 || min(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]) >= threshold) {
      reached[i] = 1;
      stack.push(i);
    }
  };
  for (let x = 0; x < w; x++) { push(x, 0); push(x, h - 1); }
  for (let y = 0; y < h; y++) { push(0, y); push(w - 1, y); }
  while (stack.length) {
    const i = stack.pop();
    const x = i % w;
    const y = (i / w) | 0;
    if (x > 0) push(x - 1, y);
    if (x + 1 < w) push(x + 1, y);
    if (y > 0) push(x, y - 1);
    if (y + 1 < h) push(x, y + 1);
  }
  for (let i = 0; i < n; i++) {
    if (reached[i]) {
      data[i * 4 + 3] = 0;
    }
  }
}

for (const palette of palettes) {
  const threshold = palette === 'white' ? 230 : 190;
  for (const view of views) {
    const file = base + `v10-dye-${palette}-${view}.png`;
    const { data, info } = await sharp(file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    cleanAlpha(data, info.width, info.height, threshold);
    await sharp(data, { raw: { width: info.width, height: info.height, channels: 4 } }).png().toFile(file);
    console.log(palette, view, 'cleaned');
  }
}

// Re-compose the contact sheet.
{
  const cell = 512, header = 64, labelW = 96;
  const rows = ['white', 'brown', 'orange'];
  const width = labelW + cell * 4, height = header + cell * 3;
  const cells = [];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 4; c++) {
      const buf = await sharp(base + `v10-dye-${rows[r]}-${views[c]}.png`)
        .resize(cell, cell, { fit: 'contain', background: { r: 255, g: 255, b: 255, alpha: 1 } })
        .png().toBuffer();
      cells.push({ input: buf, left: labelW + c * cell, top: header + r * cell });
    }
  }
  const top = views.map((n, i) => `<text x="${labelW + i * cell + 16}" y="40" font-family="sans-serif" font-size="24" fill="#111">${n}</text>`).join('');
  const left = rows.map((n, i) => `<text x="8" y="${header + i * cell + 32}" font-family="sans-serif" font-size="18" fill="#111">${n.toUpperCase()}</text>`).join('');
  const svg = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/>${top}${left}</svg>`);
  await sharp(svg).composite(cells).png().toFile(base + 'v10-dye-contact-sheet.png');
}

// Rebuild the B top-edge close-up.
await sharp(base + 'v10-dye-brown-B.png')
  .extract({ left: 160, top: 16, width: 704, height: 360 })
  .resize(1408, 720, { kernel: 'nearest' })
  .png().toFile(base + 'v10-edge-closeup.png');

console.log('done');
