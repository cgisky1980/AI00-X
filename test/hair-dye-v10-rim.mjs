import { createRequire } from 'module';
const require = createRequire('c:/work/ai00-x-dev/client/packages/aa-avatar-packs/package.json');
const sharp = require('sharp');

const base = 'c:/work/ai00-x-dev/参考/调研素材/aa-avatar-AI发型-2026-11-30/prompt-research/';
const views = [
  ['F', 'v16-front-outline-thick.png'],
  ['B', 'v29-back-colorcast-hl.png'],
  ['L', 'v28-left-colorcast-hl.png'],
  ['R', 'v28-right-colorcast-hl.png'],
];
const palettes = {
  white: { primary: [255, 255, 255], secondary: [225, 225, 235] },
  brown: { primary: [197, 139, 69], secondary: [90, 58, 42] },
  orange: { primary: [232, 152, 46], secondary: [138, 82, 48] },
};
const mixWhite = (c) => c.map((v) => Math.round(v + (255 - v) * 0.4));
const lum = (r, g, b) => 0.299 * r + 0.587 * g + 0.114 * b;
const min = (r, g, b) => Math.min(r, g, b);

function floodBackground(data, w, h, threshold) {
  const n = w * h;
  const bg = new Uint8Array(n);
  const stack = [];
  const push = (x, y) => {
    const i = y * w + x;
    if (bg[i]) return;
    if (min(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]) >= threshold) {
      bg[i] = 1;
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
  return bg;
}

function distanceToBlack(data, w, h) {
  const n = w * h;
  const dist = new Int32Array(n).fill(1e9);
  const queue = [];
  for (let i = 0; i < n; i++) {
    const l = lum(data[i * 4], data[i * 4 + 1], data[i * 4 + 2]);
    if (l < 80) { dist[i] = 0; queue.push(i); }
  }
  let head = 0;
  while (head < queue.length) {
    const i = queue[head++];
    const x = i % w;
    const y = (i / w) | 0;
    const d = dist[i] + 1;
    if (x > 0 && dist[i - 1] > d) { dist[i - 1] = d; queue.push(i - 1); }
    if (x + 1 < w && dist[i + 1] > d) { dist[i + 1] = d; queue.push(i + 1); }
    if (y > 0 && dist[i - w] > d) { dist[i - w] = d; queue.push(i - w); }
    if (y + 1 < h && dist[i + w] > d) { dist[i + w] = d; queue.push(i + w); }
  }
  return dist;
}

function distanceToBackground(bg, w, h) {
  const n = w * h;
  const dist = new Int32Array(n).fill(1e9);
  const queue = [];
  for (let i = 0; i < n; i++) if (bg[i]) { dist[i] = 0; queue.push(i); }
  let head = 0;
  while (head < queue.length) {
    const i = queue[head++];
    const x = i % w;
    const y = (i / w) | 0;
    const d = dist[i] + 1;
    if (x > 0 && dist[i - 1] > d) { dist[i - 1] = d; queue.push(i - 1); }
    if (x + 1 < w && dist[i + 1] > d) { dist[i + 1] = d; queue.push(i + 1); }
    if (y > 0 && dist[i - w] > d) { dist[i - w] = d; queue.push(i - w); }
    if (y + 1 < h && dist[i + w] > d) { dist[i + w] = d; queue.push(i + w); }
  }
  return dist;
}

function classify(l) {
  if (l < 80) return 'base';
  if (l < 175) return 'secondary';
  if (l < 220) return 'primary';
  return 'highlight';
}

async function processView(name, file) {
  const { data, info } = await sharp(base + file).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
  const w = info.width, h = info.height, n = w * h;
  const bg = floodBackground(data, w, h, 140);
  const distBg = distanceToBackground(bg, w, h);
  const distBlack = distanceToBlack(data, w, h);

  const mask = Buffer.alloc(n * 4);
  const classes = new Array(n);
  const albedo = new Uint8Array(n);
  const counts = { base: 0, secondary: 0, primary: 0, highlight: 0, transparent: 0 };

  for (let i = 0; i < n; i++) {
    let r = data[i * 4], g = data[i * 4 + 1], b = data[i * 4 + 2];
    if (bg[i]) {
      counts.transparent++;
      classes[i] = null;
      continue;
    }
    let l = lum(r, g, b);

    if (name === 'B' && l >= 80) {
      const x = i % w;
      const y = (i / w) | 0;
      if (y < h * 0.55 && distBg[i] <= 48) {
        const t = 1 - distBg[i] / 48;
        const boost = 34 * t;
        r = Math.min(255, r + boost * 1.05);
        g = Math.min(255, g + boost * 0.95);
        b = Math.min(255, b + boost * 0.9);
        l = lum(r, g, b);
      }
    }

    // Kill the light rim just inside the outer black outline, not around internal lines.
    if (l >= 80 && distBg[i] <= 32 && distBlack[i] <= 16 && l > 215) {
      const k = 190 / l;
      r = Math.round(r * k);
      g = Math.round(g * k);
      b = Math.round(b * k);
      l = lum(r, g, b);
    }

    const cls = classify(l);
    classes[i] = cls;
    albedo[i] = l;
    counts[cls]++;
    let mr = 255, mg = 255, mb = 255;
    if (cls === 'secondary') { mr = 0; mg = 255; mb = 0; }
    else if (cls === 'primary') { mr = 255; mg = 0; mb = 0; }
    else if (cls === 'highlight') { mr = 255; mg = 0; mb = 255; }
    mask[i * 4] = mr;
    mask[i * 4 + 1] = mg;
    mask[i * 4 + 2] = mb;
    mask[i * 4 + 3] = 255;
  }

  await sharp(mask, { raw: { width: w, height: h, channels: 4 } }).png().toFile(base + `v10-mask-${name}.png`);

  for (const [paletteName, palette] of Object.entries(palettes)) {
    const primary = palette.primary;
    const secondary = palette.secondary;
    const highlight = mixWhite(primary);
    const out = Buffer.alloc(n * 4);
    for (let i = 0; i < n; i++) {
      const cls = classes[i];
      if (!cls) continue;
      const l = albedo[i];
      let color;
      if (cls === 'secondary') color = secondary;
      else if (cls === 'primary') color = primary;
      else if (cls === 'highlight') color = highlight;
      else color = [255, 255, 255];
      out[i * 4] = Math.round(color[0] * l / 255);
      out[i * 4 + 1] = Math.round(color[1] * l / 255);
      out[i * 4 + 2] = Math.round(color[2] * l / 255);
      out[i * 4 + 3] = 255;
    }
    await sharp(out, { raw: { width: w, height: h, channels: 4 } }).png().toFile(base + `v10-dye-${paletteName}-${name}.png`);
  }

  console.log(name, counts);
}

for (const [name, file] of views) await processView(name, file);

// Contact sheet + mask sheet + close-up
{
  const cell = 512, header = 64, labelW = 96;
  const rows = ['white', 'brown', 'orange'];
  const width = labelW + cell * 4, height = header + cell * 3;
  const cells = [];
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 4; c++) {
      const buf = await sharp(base + `v10-dye-${rows[r]}-${views[c][0]}.png`)
        .resize(cell, cell, { fit: 'contain', background: { r: 255, g: 255, b: 255, alpha: 1 } })
        .png().toBuffer();
      cells.push({ input: buf, left: labelW + c * cell, top: header + r * cell });
    }
  }
  const top = views.map(([n], i) => `<text x="${labelW + i * cell + 16}" y="40" font-family="sans-serif" font-size="24" fill="#111">${n}</text>`).join('');
  const left = rows.map((n, i) => `<text x="8" y="${header + i * cell + 32}" font-family="sans-serif" font-size="18" fill="#111">${n.toUpperCase()}</text>`).join('');
  const svg = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#fff"/>${top}${left}</svg>`);
  await sharp(svg).composite(cells).png().toFile(base + 'v10-dye-contact-sheet.png');
}
{
  const cell = 512, header = 64, labelW = 64;
  const width = labelW + cell * 4, height = header + cell;
  const cells = [];
  for (let i = 0; i < 4; i++) {
    const buf = await sharp(base + `v10-mask-${views[i][0]}.png`)
      .resize(cell, cell, { fit: 'contain', background: { r: 128, g: 128, b: 128, alpha: 1 } })
      .png().toBuffer();
    cells.push({ input: buf, left: labelW + i * cell, top: header });
  }
  const labels = views.map(([n], i) => `<text x="${labelW + i * cell + 16}" y="40" font-family="sans-serif" font-size="24" fill="#111">${n}</text>`).join('');
  const svg = Buffer.from(`<svg width="${width}" height="${height}" xmlns="http://www.w3.org/2000/svg"><rect width="100%" height="100%" fill="#808080"/>${labels}</svg>`);
  await sharp(svg).composite(cells).png().toFile(base + 'v10-mask-sheet.png');
}
await sharp(base + 'v10-dye-brown-B.png')
  .extract({ left: 160, top: 16, width: 704, height: 360 })
  .resize(1408, 720, { kernel: 'nearest' })
  .png().toFile(base + 'v10-edge-closeup.png');

console.log('done');
