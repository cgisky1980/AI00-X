/**
 * 音色管理工具（独立 Web 页，开发用）。
 *
 *   node scripts/voice-manager/server.mjs
 *   → http://127.0.0.1:8791/
 *
 * 功能：
 * - 列出 preset_speakers 下 954 个音色（female/male/unknown）。
 * - 试听：直接播放 speakers_cloned 的原始参考音频（wav）。
 * - 悬停显示 description（MOSS 生成后写入 VoiceFile）。
 * - 删除：移动到 preset_speakers_backup/<时间戳>/<gender>/<id>.json（可恢复）。
 *
 * 只监听 127.0.0.1；无第三方依赖。
 */
import http from 'node:http';
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const CLIENT_DIR = path.resolve(__dirname, '..', '..');
const VOICES_DIR = path.join(CLIENT_DIR, '.ai00-x-dev', 'models', 'tts', 'preset_speakers');
const BACKUP_ROOT = path.join(CLIENT_DIR, '.ai00-x-dev', 'models', 'tts', 'preset_speakers_backup');
const FLAT_DIR = path.join(CLIENT_DIR, '.ai00-x-dev', 'models', 'tts', 'preset_speakers_flat');
const PREVIEW_DIR = path.join(CLIENT_DIR, '.ai00-x-dev', 'models', 'tts', 'voice_previews');
const INDEX_JSON = 'C:/work/ai00-tts/qwen3-tts-rust/speakers_cloned/index.json';
const SOURCE_ROOTS = [
  'C:/work/ai00-tts/qwen3-tts-rust/参考/800+克隆必备音色素材合集',
  'C:/work/rwkv-tts2/参考项目/800+克隆必备音色素材合集',
];
const QWEN_TTS_URL = process.env.QWEN_TTS_URL || 'http://127.0.0.1:3000';
const PREVIEW_TEXT = '你好，我是灵，很高兴见到你。今天想聊点什么？我可以陪你聊天，也可以帮你查资料、做点有趣的事。';
// 文案变化时自动换缓存文件，避免继续播放旧文案的缓存。
const PREVIEW_VERSION = crypto.createHash('sha1').update(PREVIEW_TEXT).digest('hex').slice(0, 8);
const PORT = 8791;

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.wav': 'audio/wav',
  '.svg': 'image/svg+xml',
};

let cache = { at: 0, voices: [] };

function loadSourceMap() {
  try {
    const index = JSON.parse(fs.readFileSync(INDEX_JSON, 'utf8'));
    return new Map((index.speakers ?? []).map((item) => [item.id, item.source]));
  } catch {
    return new Map();
  }
}

function resolveSource(id, sourceMap) {
  const rel = sourceMap.get(id);
  if (!rel) return null;
  for (const root of SOURCE_ROOTS) {
    const file = path.join(root, rel);
    if (fs.existsSync(file)) return file;
  }
  return null;
}

/** qwen3_tts_server 只支持扁平 speakers 目录：用硬链接建一份 flat 视图。 */
function rebuildFlatSpeakers() {
  fs.rmSync(FLAT_DIR, { recursive: true, force: true });
  fs.mkdirSync(FLAT_DIR, { recursive: true });
  let count = 0;
  for (const genderDir of fs.readdirSync(VOICES_DIR)) {
    const dir = path.join(VOICES_DIR, genderDir);
    if (!fs.statSync(dir).isDirectory()) continue;
    for (const file of fs.readdirSync(dir)) {
      if (!file.endsWith('.json')) continue;
      const link = path.join(FLAT_DIR, `${genderDir}__${file}`);
      try {
        fs.linkSync(path.join(dir, file), link);
      } catch {
        fs.copyFileSync(path.join(dir, file), link);
      }
      count++;
    }
  }
  return count;
}

async function ttsAvailable() {
  try {
    const response = await fetch(`${QWEN_TTS_URL}/health`, {
      signal: AbortSignal.timeout(1500),
    });
    return response.ok;
  } catch {
    return false;
  }
}

/** 用 qwen3_tts_server 按克隆音色合成试听 wav，并缓存。 */
async function synthesizePreview(id) {
  const flatId = id.replace('/', '__');
  const cacheFile = path.join(PREVIEW_DIR, `${flatId}-${PREVIEW_VERSION}.wav`);
  if (fs.existsSync(cacheFile)) return fs.readFileSync(cacheFile);
  const response = await fetch(`${QWEN_TTS_URL}/api/tts`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ text: PREVIEW_TEXT, speaker: flatId }),
  });
  if (!response.ok) throw new Error(`TTS HTTP ${response.status}`);
  const data = await response.json();
  if (!data.success || !data.audio_base64) {
    throw new Error(data.message || 'TTS failed');
  }
  const buffer = Buffer.from(data.audio_base64, 'base64');
  fs.mkdirSync(PREVIEW_DIR, { recursive: true });
  fs.writeFileSync(cacheFile, buffer);
  return buffer;
}

function listVoices(force = false) {
  if (!force && Date.now() - cache.at < 5000) return cache.voices;
  const sourceMap = loadSourceMap();
  const voices = [];
  for (const genderDir of fs.readdirSync(VOICES_DIR)) {
    const dir = path.join(VOICES_DIR, genderDir);
    if (!fs.statSync(dir).isDirectory()) continue;
    for (const file of fs.readdirSync(dir)) {
      if (!file.endsWith('.json')) continue;
      const id = `${genderDir}/${file.replace(/\.json$/, '')}`;
      try {
        const voice = JSON.parse(fs.readFileSync(path.join(dir, file), 'utf8'));
        const originId = voice.origin_id || id;
        voices.push({
          id,
          dir: genderDir,
          name: voice.name || id,
          gender: voice.gender || genderDir,
          age: voice.age || '',
          dialect: voice.dialect || '',
          isDialect: genderDir === 'dialect' || Boolean(voice.dialect),
          description: voice.description || '',
          source: resolveSource(originId, sourceMap),
          refText: voice.ref_text || '',
        });
      } catch (error) {
        console.warn('[voice-manager] skip invalid voice', id, error.message);
      }
    }
  }
  voices.sort((a, b) => a.id.localeCompare(b.id));
  cache = { at: Date.now(), voices };
  return voices;
}

function sendJson(res, code, data) {
  const body = JSON.stringify(data);
  res.writeHead(code, { 'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store' });
  res.end(body);
}

function serveFile(res, file, range) {
  const stat = fs.statSync(file);
  const type = MIME[path.extname(file).toLowerCase()] || 'application/octet-stream';
  if (!range) {
    res.writeHead(200, { 'Content-Type': type, 'Content-Length': stat.size });
    fs.createReadStream(file).pipe(res);
    return;
  }
  const match = /bytes=(\d*)-(\d*)/.exec(range);
  const start = match && match[1] ? Number(match[1]) : 0;
  const end = match && match[2] ? Number(match[2]) : stat.size - 1;
  if (Number.isNaN(start) || Number.isNaN(end) || start > end || start >= stat.size) {
    res.writeHead(416, { 'Content-Range': `bytes */${stat.size}` });
    res.end();
    return;
  }
  res.writeHead(206, {
    'Content-Type': type,
    'Content-Range': `bytes ${start}-${end}/${stat.size}`,
    'Accept-Ranges': 'bytes',
    'Content-Length': end - start + 1,
  });
  fs.createReadStream(file, { start, end }).pipe(res);
}

function readBody(req) {
  return new Promise((resolve, reject) => {
    const chunks = [];
    req.on('data', (chunk) => chunks.push(chunk));
    req.on('end', () => {
      try {
        resolve(chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {});
      } catch (error) {
        reject(error);
      }
    });
    req.on('error', reject);
  });
}

async function handle(req, res) {
  const url = new URL(req.url, `http://127.0.0.1:${PORT}`);

  if (url.pathname === '/api/voices') {
    const force = url.searchParams.get('refresh') === '1';
    const voices = listVoices(force).map(({ source, refText, ...rest }) => ({
      ...rest,
      hasAudio: Boolean(source),
      refText: refText.slice(0, 40),
    }));
    sendJson(res, 200, { total: voices.length, voices });
    return;
  }

  if (url.pathname === '/api/status') {
    sendJson(res, 200, { tts: await ttsAvailable(), qwen: QWEN_TTS_URL });
    return;
  }

  if (url.pathname === '/api/audio') {
    const id = url.searchParams.get('id') || '';
    const mode = url.searchParams.get('mode') || 'qwen';
    const voice = listVoices().find((item) => item.id === id);
    if (!voice) {
      sendJson(res, 404, { error: 'voice not found' });
      return;
    }
    if (mode === 'source') {
      if (!voice.source) {
        sendJson(res, 404, { error: 'source audio not found' });
        return;
      }
      serveFile(res, voice.source, req.headers.range);
      return;
    }
    try {
      const wav = await synthesizePreview(id);
      res.writeHead(200, { 'Content-Type': 'audio/wav', 'Content-Length': wav.length, 'Cache-Control': 'no-store' });
      res.end(wav);
    } catch (error) {
      sendJson(res, 503, {
        error: `Qwen TTS 不可用：${error.message}。请先启动 qwen3_tts_server（见 scripts/voice-manager/README）。`,
      });
    }
    return;
  }

  if (url.pathname === '/api/delete' && req.method === 'POST') {
    try {
      const { id } = await readBody(req);
      if (typeof id !== 'string' || !/^[a-z]+\/[0-9A-Za-z_-]+$/.test(id)) {
        sendJson(res, 400, { error: 'invalid id' });
        return;
      }
      const [gender, stem] = id.split('/');
      const source = path.join(VOICES_DIR, gender, `${stem}.json`);
      if (!fs.existsSync(source)) {
        sendJson(res, 404, { error: 'voice not found' });
        return;
      }
      const stamp = new Date().toISOString().replace(/[:.]/g, '-');
      const targetDir = path.join(BACKUP_ROOT, stamp, gender);
      fs.mkdirSync(targetDir, { recursive: true });
      const target = path.join(targetDir, `${stem}.json`);
      fs.renameSync(source, target);
      const flatJson = path.join(FLAT_DIR, `${gender}__${stem}.json`);
      if (fs.existsSync(flatJson)) fs.rmSync(flatJson);
      if (fs.existsSync(PREVIEW_DIR)) {
        for (const file of fs.readdirSync(PREVIEW_DIR)) {
          if (file.startsWith(`${gender}__${stem}`) && file.endsWith('.wav')) {
            fs.rmSync(path.join(PREVIEW_DIR, file));
          }
        }
      }
      cache.at = 0;
      sendJson(res, 200, { ok: true, movedTo: path.relative(CLIENT_DIR, target) });
      return;
    } catch (error) {
      sendJson(res, 500, { error: String(error) });
      return;
    }
  }

  const staticFiles = {
    '/': path.join(__dirname, 'index.html'),
    '/app.js': path.join(__dirname, 'app.js'),
    '/style.css': path.join(__dirname, 'style.css'),
  };
  const staticFile = staticFiles[url.pathname];
  if (staticFile && fs.existsSync(staticFile)) {
    serveFile(res, staticFile);
    return;
  }
  if (url.pathname.startsWith('/design/')) {
    const rel = url.pathname.replace('/design/', '');
    const file = path.join(CLIENT_DIR, 'packages', 'design-system', 'css', rel);
    if (fs.existsSync(file)) {
      serveFile(res, file);
      return;
    }
  }
  sendJson(res, 404, { error: 'not found' });
}

const flatCount = rebuildFlatSpeakers();

http
  .createServer((req, res) => {
    handle(req, res).catch((error) => sendJson(res, 500, { error: String(error) }));
  })
  .listen(PORT, '127.0.0.1', () => {
    const voices = listVoices(true);
    console.log(`Voice manager: http://127.0.0.1:${PORT}/  (${voices.length} voices, ${flatCount} flat links)`);
    ttsAvailable().then((ok) => {
      console.log(ok ? `Qwen TTS ready: ${QWEN_TTS_URL}` : `Qwen TTS offline: ${QWEN_TTS_URL} (sound will fail until it starts)`);
    });
  });
