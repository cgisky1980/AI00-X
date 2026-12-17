#!/usr/bin/env node
/**
 * pack-cua-driver.mjs
 *
 * 按 cua-driver.lock.json 的固定版本下载官方 cua-driver 发布包，校验 sha256，
 * 抽出桌面操作所需二进制与许可证，打成 dist/cua-driver.zip（解压到 <exe>/cua-driver/）。
 *
 * 设计约束：
 * - 版本来自锁文件（人工验证后才升级），不跟随上游最新版；
 * - 下载包必须先通过锁文件里的 sha256 校验，失败不落地；
 * - 产物目录结构：bin/cua-driver(.exe)、bin/cua-driver-uia(.exe)、bin/cua-cursor-theme(.exe)、
 *   LICENSE、THIRD_PARTY_NOTICES.md、VERSION。
 *
 * 用法：node scripts/pack-cua-driver.mjs [--out dist/cua-driver.zip]
 */
import { spawnSync } from 'child_process';
import { createHash } from 'crypto';
import { existsSync, mkdirSync, readFileSync, readdirSync, renameSync, rmSync, statSync, writeFileSync, copyFileSync, chmodSync } from 'fs';
import { dirname, join, relative, resolve, basename } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, '..');
const LOCK = JSON.parse(readFileSync(join(ROOT, 'cua-driver.lock.json'), 'utf8'));
const VERSION = String(LOCK.version);
const TAG = String(LOCK.tag);

function platformKey() {
  const os = process.platform === 'win32' ? 'windows' : process.platform;
  const arch = process.arch === 'x64' ? 'x86_64' : process.arch;
  return `${os}-${arch}`;
}

function sha256File(path) {
  const hash = createHash('sha256');
  hash.update(readFileSync(path));
  return hash.digest('hex');
}

function download(url, dest) {
  const r = spawnSync('curl', [
    '-L', '--fail', '--connect-timeout', '15', '--max-time', '240',
    '--retry', '2', '--retry-delay', '2', '-s', '-o', dest, url,
  ], { stdio: 'inherit' });
  return r.status === 0 && existsSync(dest) && statSync(dest).size > 1024;
}

function ensureArchive(entry) {
  const cacheDir = join(ROOT, 'target', 'cua-driver-cache', VERSION);
  mkdirSync(cacheDir, { recursive: true });
  const dest = join(cacheDir, entry.file);
  if (existsSync(dest) && sha256File(dest) === entry.sha256) {
    console.log(`[cua-driver] cache hit ${entry.file}`);
    return dest;
  }
  const base = `https://github.com/trycua/cua/releases/download/${TAG}`;
  const direct = `${base}/${entry.file}`;
  const urls = [
    direct,
    `https://gh-proxy.com/${direct}`,
    `https://ghproxy.net/${direct}`,
    `https://mirror.ghproxy.com/${direct}`,
  ];
  for (const url of urls) {
    const tmp = `${dest}.download`;
    if (existsSync(tmp)) rmSync(tmp, { force: true });
    console.log(`[cua-driver] downloading ${entry.file} from ${url.split('/')[2]}`);
    if (!download(url, tmp)) continue;
    const actual = sha256File(tmp);
    if (actual !== entry.sha256) {
      console.warn(`[cua-driver] sha256 mismatch from ${url}: ${actual}`);
      rmSync(tmp, { force: true });
      continue;
    }
    rmSync(dest, { force: true });
    renameSync(tmp, dest);
    if (existsSync(dest)) return dest;
  }
  throw new Error(`failed to download verified ${entry.file} (${VERSION})`);
}

function extractArchive(archive, destDir) {
  rmSync(destDir, { recursive: true, force: true });
  mkdirSync(destDir, { recursive: true });
  const args = archive.endsWith('.zip') ? ['-xf', archive, '-C', destDir] : ['-xzf', archive, '-C', destDir];
  const r = spawnSync('tar', args, { stdio: 'inherit' });
  if (r.status !== 0) throw new Error(`extract failed: ${archive}`);
}

function findFiles(dir, names, acc = []) {
  for (const name of readdirSync(dir)) {
    const p = join(dir, name);
    const st = statSync(p);
    if (st.isDirectory()) findFiles(p, names, acc);
    else if (names.includes(name)) acc.push(p);
  }
  return acc;
}

function main() {
  const args = process.argv.slice(2);
  const key = platformKey();
  let out = join(ROOT, 'dist', `cua-driver-${key}.zip`);
  for (let i = 0; i < args.length; i++) {
    if (args[i] === '--out' && args[i + 1]) out = resolve(args[i + 1]);
  }
  const entry = LOCK.archives[key];
  if (!entry) throw new Error(`cua-driver lock has no archive for ${key}`);
  const archive = ensureArchive(entry);
  const extractDir = join(ROOT, 'target', 'cua-driver-cache', VERSION, `extracted-${key}`);
  extractArchive(archive, extractDir);

  const suffix = process.platform === 'win32' ? '.exe' : '';
  const wanted = [`cua-driver${suffix}`, `cua-driver-uia${suffix}`, `cua-cursor-theme${suffix}`];
  const found = findFiles(extractDir, wanted);
  const driver = found.find(p => basename(p) === wanted[0]);
  if (!driver) throw new Error(`cua-driver binary not found in ${archive}`);
  const binDir = dirname(driver);
  const stage = join(ROOT, 'target', 'cua-driver-cache', VERSION, `stage-${key}`);
  rmSync(stage, { recursive: true, force: true });
  mkdirSync(join(stage, 'bin'), { recursive: true });
  for (const p of found) {
    if (dirname(p) !== binDir) continue;
    const dest = join(stage, 'bin', basename(p));
    copyFileSync(p, dest);
    if (process.platform !== 'win32') chmodSync(dest, 0o755);
  }
  for (const name of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) {
    const p = join(binDir, name);
    if (existsSync(p)) copyFileSync(p, join(stage, name));
    else {
      const up = join(dirname(binDir), name);
      if (existsSync(up)) copyFileSync(up, join(stage, name));
    }
  }
  writeFileSync(join(stage, 'VERSION'), `${VERSION}\n`);
  mkdirSync(dirname(out), { recursive: true });
  if (existsSync(out)) rmSync(out, { force: true });
  const r = spawnSync(process.execPath, [join(__dirname, 'zip-dir.mjs'), stage, out], { stdio: 'inherit' });
  if (r.status !== 0) throw new Error('zip-dir failed for cua-driver');
  console.log(`[cua-driver] packed ${VERSION} (${key}) -> ${relative(ROOT, out)} (${statSync(out).size} bytes)`);
}

try {
  main();
} catch (e) {
  console.error(`[cua-driver] ${e.message}`);
  process.exit(1);
}
