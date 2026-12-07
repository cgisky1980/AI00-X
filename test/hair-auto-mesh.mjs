// Temporary PoC: derive a hair mesh from the AI hair texture alpha via marching squares + earcut.
// Mapping constants (pixel -> rig-local units) are recovered from Short_Bob's authored mesh.
import { readFile, writeFile, mkdir } from 'node:fs/promises';
import path from 'node:path';
import sharp from 'sharp';
import earcut from '../node_modules/.pnpm/earcut@3.0.2/node_modules/earcut/src/earcut.js';

const ROOT = 'C:/work/ai00-x-dev';
const PREVIEW = path.join(ROOT, '参考/调研素材/aa-avatar-AI发型-2026-11-30/aa-preview');
const OUT = path.join(PREVIEW, 'mesh');
const SHORT_BOB_META = path.join(
  ROOT,
  'client/packages/aa-avatar-packs/content/aa-avatar/metadata/3e1752c619886a0c846fac17cd754d2bd1d37a729942ac1f12f15ca196a84d9c.json',
);
const IMAGES = { F: 'hair-F-fit.png', B: 'hair-B-fit.png', L: 'hair-L-fit.png' };
const THRESHOLD = 128;
const PPU = 512;
const RDP_EPSILON = 1.0;

function maskOf(data, width, height) {
  const mask = new Uint8Array(width * height);
  for (let i = 0; i < width * height; i++) mask[i] = data[i * 4 + 3] >= THRESHOLD ? 1 : 0;
  return mask;
}

function at(mask, width, height, x, y) {
  if (x < 0 || y < 0 || x >= width || y >= height) return 0;
  return mask[y * width + x];
}

// Marching squares over pixel-center samples; boundary vertices sit on half-pixel edges.
function traceContours(mask, width, height) {
  const segments = [];
  const point = (x2, y2) => `${x2},${y2}`; // x2/y2 are doubled pixel coords (integers)
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const tl = at(mask, width, height, x, y);
      const tr = at(mask, width, height, x + 1, y);
      const br = at(mask, width, height, x + 1, y + 1);
      const bl = at(mask, width, height, x, y + 1);
      if (tl === tr && tr === br && br === bl) continue;
      const top = point(2 * x + 1, 2 * y);
      const right = point(2 * x + 2, 2 * y + 1);
      const bottom = point(2 * x + 1, 2 * y + 2);
      const left = point(2 * x, 2 * y + 1);
      const edges = [];
      if (tl !== tr) edges.push(top);
      if (tr !== br) edges.push(right);
      if (br !== bl) edges.push(bottom);
      if (bl !== tl) edges.push(left);
      if (edges.length === 2) segments.push([edges[0], edges[1]]);
      else if (edges.length === 4) {
        // Saddle: pair top-left with bottom-right when TL is inside.
        if (tl) {
          segments.push([top, left], [right, bottom]);
        } else {
          segments.push([top, right], [bottom, left]);
        }
      }
    }
  }
  const adjacency = new Map();
  for (const [a, b] of segments) {
    if (!adjacency.has(a)) adjacency.set(a, []);
    if (!adjacency.has(b)) adjacency.set(b, []);
    adjacency.get(a).push(b);
    adjacency.get(b).push(a);
  }
  const used = new Set();
  const loops = [];
  const edgeKey = (a, b) => (a < b ? `${a}|${b}` : `${b}|${a}`);
  for (const [a, b] of segments) {
    if (used.has(edgeKey(a, b))) continue;
    const loop = [a];
    used.add(edgeKey(a, b));
    let current = b;
    while (current !== loop[0]) {
      loop.push(current);
      const next = (adjacency.get(current) ?? []).find((candidate) => !used.has(edgeKey(current, candidate)));
      if (!next) break;
      used.add(edgeKey(current, next));
      current = next;
    }
    if (loop.length >= 4 && current === loop[0]) loops.push(loop);
  }
  return loops.map((loop) => loop.map((key) => {
    const [x2, y2] = key.split(',').map(Number);
    return [x2 / 2, y2 / 2];
  }));
}

function signedArea(points) {
  let area = 0;
  for (let i = 0; i < points.length; i++) {
    const [x1, y1] = points[i];
    const [x2, y2] = points[(i + 1) % points.length];
    area += x1 * y2 - x2 * y1;
  }
  return area / 2;
}

function pointInPolygon([px, py], points) {
  let inside = false;
  for (let i = 0, j = points.length - 1; i < points.length; j = i++) {
    const [xi, yi] = points[i];
    const [xj, yj] = points[j];
    if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

function perpendicularDistance([px, py], [x1, y1], [x2, y2]) {
  const dx = x2 - x1;
  const dy = y2 - y1;
  if (dx === 0 && dy === 0) return Math.hypot(px - x1, py - y1);
  return Math.abs(dy * px - dx * py + x2 * y1 - y2 * x1) / Math.hypot(dx, dy);
}

function rdp(points, epsilon) {
  if (points.length < 3) return points;
  let maxDistance = 0;
  let index = 0;
  for (let i = 1; i < points.length - 1; i++) {
    const distance = perpendicularDistance(points[i], points[0], points[points.length - 1]);
    if (distance > maxDistance) {
      maxDistance = distance;
      index = i;
    }
  }
  if (maxDistance <= epsilon) return [points[0], points[points.length - 1]];
  const left = rdp(points.slice(0, index + 1), epsilon);
  const right = rdp(points.slice(index), epsilon);
  return [...left.slice(0, -1), ...right];
}

function simplifyLoop(loop, epsilon) {
  const open = [...loop, loop[0]];
  const simplified = rdp(open, epsilon);
  simplified.pop();
  return simplified;
}

function triangulateLoops(loops) {
  const entries = loops.map((points) => ({ points, area: signedArea(points), depth: 0 }));
  for (const entry of entries) {
    const sample = entry.points[Math.floor(entry.points.length / 3)];
    for (const other of entries) {
      if (other === entry) continue;
      if (pointInPolygon(sample, other.points)) entry.depth++;
    }
  }
  const groups = [];
  const outers = entries.filter((entry) => entry.depth % 2 === 0);
  for (const outer of outers) {
    const holes = entries.filter((entry) => entry.depth === outer.depth + 1
      && pointInPolygon(entry.points[0], outer.points));
    const flat = [];
    const holeIndices = [];
    for (const point of outer.points) flat.push(point[0], point[1]);
    for (const hole of holes) {
      holeIndices.push(flat.length / 2);
      for (const point of hole.points) flat.push(point[0], point[1]);
    }
    const triangles = earcut(flat, holeIndices, 2);
    if (triangles.length === 0) continue;
    groups.push({ points: flat, triangles });
  }
  return groups;
}

function rasterCoverage(groups, width, height, mask) {
  const covered = new Uint8Array(width * height);
  for (const { points, triangles } of groups) {
    for (let t = 0; t < triangles.length; t += 3) {
      const ax = points[triangles[t] * 2];
      const ay = points[triangles[t] * 2 + 1];
      const bx = points[triangles[t + 1] * 2];
      const by = points[triangles[t + 1] * 2 + 1];
      const cx = points[triangles[t + 2] * 2];
      const cy = points[triangles[t + 2] * 2 + 1];
      const minX = Math.max(0, Math.floor(Math.min(ax, bx, cx) - 0.5));
      const maxX = Math.min(width - 1, Math.ceil(Math.max(ax, bx, cx) + 0.5));
      const minY = Math.max(0, Math.floor(Math.min(ay, by, cy) - 0.5));
      const maxY = Math.min(height - 1, Math.ceil(Math.max(ay, by, cy) + 0.5));
      const denominator = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy);
      if (denominator === 0) continue;
      for (let y = minY; y <= maxY; y++) {
        for (let x = minX; x <= maxX; x++) {
          const px = x + 0.5;
          const py = y + 0.5;
          const w1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / denominator;
          const w2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / denominator;
          const w3 = 1 - w1 - w2;
          if (w1 >= -0.001 && w2 >= -0.001 && w3 >= -0.001) covered[y * width + x] = 1;
        }
      }
    }
  }
  let alphaCount = 0;
  let missing = 0;
  let extra = 0;
  for (let i = 0; i < width * height; i++) {
    if (mask[i]) alphaCount++;
    if (mask[i] && !covered[i]) missing++;
    if (!mask[i] && covered[i]) extra++;
  }
  return { alphaCount, missing, extra, missingRatio: missing / Math.max(alphaCount, 1), extraRatio: extra / Math.max(alphaCount, 1) };
}

function polygonsToSvg(groups, color, strokeOpacity, scale) {
  const lines = [];
  for (const { points, triangles } of groups) {
    for (let t = 0; t < triangles.length; t += 3) {
      for (let k = 0; k < 3; k++) {
        const i = triangles[t + k];
        const j = triangles[t + ((k + 1) % 3)];
        lines.push(`<line x1="${points[i * 2] * scale}" y1="${points[i * 2 + 1] * scale}" x2="${points[j * 2] * scale}" y2="${points[j * 2 + 1] * scale}" stroke="${color}" stroke-opacity="${strokeOpacity}" stroke-width="1"/>`);
      }
    }
  }
  return lines.join('');
}

function vertexRow(x, y, u, v, weights, bones) {
  return [x, y, u, v, ...weights, ...bones].map((value) => Math.round(value * 100000) / 100000);
}

// Copy the authored skinning behaviour: blend the 4 nearest Short_Bob vertices' bone
// weights (inverse distance) so the auto mesh deforms exactly like the reference hair.
function transferWeights(points, referenceVerts, referencePoints) {
  const result = [];
  for (let i = 0; i < points.length; i += 2) {
    const px = points[i];
    const py = points[i + 1];
    const nearest = [];
    for (let j = 0; j < referenceVerts.length; j++) {
      const dx = referencePoints[j * 2] - px;
      const dy = referencePoints[j * 2 + 1] - py;
      nearest.push({ d2: dx * dx + dy * dy, j });
    }
    nearest.sort((a, b) => a.d2 - b.d2);
    const boneScore = new Map();
    for (const { d2, j } of nearest.slice(0, 4)) {
      const influence = 1 / Math.max(d2, 1e-6);
      const vertex = referenceVerts[j];
      for (let slot = 0; slot < 4; slot++) {
        const weight = vertex[4 + slot];
        if (!weight) continue;
        const bone = Math.round(vertex[8 + slot]);
        boneScore.set(bone, (boneScore.get(bone) ?? 0) + weight * influence);
      }
    }
    const top = [...boneScore.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4);
    const total = top.reduce((sum, entry) => sum + entry[1], 0) || 1;
    const weights = [0, 0, 0, 0];
    const bones = [0, 0, 0, 0];
    top.forEach(([bone, score], index) => {
      weights[index] = score / total;
      bones[index] = bone;
    });
    result.push({ weights, bones });
  }
  return result;
}

async function main() {
  await mkdir(OUT, { recursive: true });
  const shortBob = JSON.parse(await readFile(SHORT_BOB_META, 'utf8'));
  const result = {};
  const report = [];
  for (const [direction, file] of Object.entries(IMAGES)) {
    const entry = shortBob.views[direction].entry;
    const { width, height } = entry;
    const { data, info } = await sharp(path.join(PREVIEW, file)).ensureAlpha().raw().toBuffer({ resolveWithObject: true });
    if (info.width !== width || info.height !== height) {
      throw new Error(`${file}: ${info.width}x${info.height} does not match Short_Bob ${width}x${height}`);
    }
    // Recover the authored pixel->rig mapping from Short_Bob's own UVs.
    let ax = 0;
    let ay = 0;
    for (const vert of shortBob.views[direction].mesh.verts) {
      ax += vert[2] * width - vert[0] * PPU;
      ay += vert[3] * height + vert[1] * PPU;
    }
    ax /= shortBob.views[direction].mesh.verts.length;
    ay /= shortBob.views[direction].mesh.verts.length;

    const mask = maskOf(data, width, height);
    const contours = traceContours(mask, width, height);
    const simplified = contours.map((loop) => simplifyLoop(loop, RDP_EPSILON)).filter((loop) => loop.length >= 3);
    const groups = triangulateLoops(simplified);
    const coverage = rasterCoverage(groups, width, height, mask);

    const verts = [];
    const tris = [];
    const referenceVerts = shortBob.views[direction].mesh.verts;
    const referencePoints = [];
    for (const vert of referenceVerts) referencePoints.push(ax + vert[0] * PPU, ay - vert[1] * PPU);
    for (const { points, triangles } of groups) {
      const base = verts.length;
      const skin = transferWeights(points, referenceVerts, referencePoints);
      let skinIndex = 0;
      for (let i = 0; i < points.length; i += 2) {
        const X = points[i];
        const Y = points[i + 1];
        const { weights, bones } = skin[skinIndex++];
        verts.push(vertexRow((X - ax) / PPU, (ay - Y) / PPU, X / width, Y / height, weights, bones));
      }
      for (const index of triangles) tris.push(index + base);
    }

    const scale = 3;
    const base = sharp(path.join(PREVIEW, file)).resize(width * scale, height * scale, { kernel: 'nearest' }).ensureAlpha();
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width * scale}" height="${height * scale}">
      ${polygonsToSvg(groups, '#16a34a', '0.9', scale)}
    </svg>`;
    const composed = await base.composite([{ input: Buffer.from(svg) }]).png().toBuffer();
    await writeFile(path.join(OUT, `mesh-${direction}.png`), composed);
    await writeFile(path.join(OUT, `mesh-${direction}.json`), JSON.stringify({
      direction, file, width, height, entry,
      mapping: { ppu: PPU, ax: Math.round(ax * 1000) / 1000, ay: Math.round(ay * 1000) / 1000 },
      loops: simplified.length, verts: verts.length, tris: tris.length / 3,
      coverage: {
        alphaPixels: coverage.alphaCount,
        missingRatio: Math.round(coverage.missingRatio * 10000) / 100,
        extraRatio: Math.round(coverage.extraRatio * 10000) / 100,
      },
      mesh: { verts, tris },
    }, null, 1));
    // Reference: how much of our alpha the Short_Bob authored mesh fails to cover.
    const sbMesh = shortBob.views[direction].mesh;
    const sbPoints = [];
    for (const vert of sbMesh.verts) sbPoints.push(ax + vert[0] * PPU, ay - vert[1] * PPU);
    const sbCoverage = rasterCoverage([{ points: sbPoints, triangles: sbMesh.tris }], width, height, mask);
    result[direction] = { verts: verts.length, tris: tris.length / 3, ...coverage, shortBobMissingRatio: sbCoverage.missingRatio };
    report.push(`${direction}: ${simplified.length} loops, ${verts.length} verts, ${tris.length / 3} tris, missing ${(coverage.missingRatio * 100).toFixed(2)}%, extra ${(coverage.extraRatio * 100).toFixed(2)}%, Short_Bob mesh clips ${(sbCoverage.missingRatio * 100).toFixed(2)}% of alpha (ax ${ax.toFixed(3)}, ay ${ay.toFixed(3)})`);
  }
  console.log(report.join('\n'));
  console.log(`output: ${OUT}`);
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
