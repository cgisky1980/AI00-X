const AGE_LABELS = {
  child: '儿童',
  youth: '青少年',
  mid: '中年',
  old: '老年',
};

const AGE_ORDER = ['child', 'youth', 'mid', 'old'];

const TIMBRE_WORDS = [
  '甜美', '明亮', '清脆', '柔和', '细腻', '低沉', '浑厚', '沙哑', '磁性',
  '温暖', '自然', '高音调', '鼻音', '清晰', '空灵', '醇厚', '清亮', '慵懒',
];
const EMOTION_WORDS = [
  '平静', '愉快', '热情', '兴奋', '温柔', '严肃', '庄重', '活泼', '悲伤',
  '愤怒', '冷静', '自信', '亲切', '好奇', '欢快', '真诚', '坚定', '戏谑',
];

const FAVORITES_KEY = 'ai00-voice-favorites';

function normalizeAge(age) {
  return age === 'teens' ? 'youth' : age;
}

function readFavorites() {
  try {
    const raw = localStorage.getItem(FAVORITES_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return new Set(Array.isArray(parsed) ? parsed.filter((item) => typeof item === 'string') : []);
  } catch {
    return new Set();
  }
}

const favorites = readFavorites();

const GENDER_LABELS = {
  female: '女声',
  male: '男声',
  unknown: '其他',
};

const state = {
  voices: [],
  gender: 'all',
  age: 'all',
  query: '',
  playingId: null,
  mode: 'qwen',
};

const els = {
  grid: document.getElementById('grid'),
  count: document.getElementById('count'),
  empty: document.getElementById('empty'),
  search: document.getElementById('search'),
  tabs: document.getElementById('tabs'),
  ages: document.getElementById('ages'),
  modes: document.getElementById('modes'),
  ttsStatus: document.getElementById('tts-status'),
  refresh: document.getElementById('refresh'),
  toast: document.getElementById('toast'),
  audio: document.getElementById('player'),
  favCount: document.getElementById('fav-count'),
  ageBars: document.getElementById('age-bars'),
  genderBars: document.getElementById('gender-bars'),
  wordBars: document.getElementById('word-bars'),
};

let objectUrl = null;
let playToken = 0;

function releaseUrl() {
  if (!objectUrl) return;
  URL.revokeObjectURL(objectUrl);
  objectUrl = null;
}

let toastTimer = 0;
function toast(message) {
  els.toast.textContent = message;
  els.toast.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => {
    els.toast.hidden = true;
  }, 2600);
}

function matches(voice) {
  if (state.gender === 'favorite') {
    if (!favorites.has(voice.id)) return false;
  } else if (state.gender === 'dialect') {
    if (!voice.isDialect) return false;
  } else {
    if (voice.isDialect) return false;
    if (state.gender !== 'all' && voice.gender !== state.gender) return false;
  }
  if (state.age !== 'all' && normalizeAge(voice.age) !== state.age) return false;
  const query = state.query.trim().toLowerCase();
  if (!query) return true;
  return (
    voice.name.toLowerCase().includes(query) ||
    voice.id.toLowerCase().includes(query) ||
    (voice.description || '').toLowerCase().includes(query) ||
    (voice.refText || '').toLowerCase().includes(query)
  );
}

function saveFavorites() {
  try {
    localStorage.setItem(FAVORITES_KEY, JSON.stringify([...favorites]));
  } catch {
    // localStorage 不可用时忽略。
  }
}

function updateFavCount() {
  if (els.favCount) els.favCount.textContent = String(favorites.size);
}

function toggleFavorite(id, button) {
  if (favorites.has(id)) favorites.delete(id);
  else favorites.add(id);
  saveFavorites();
  if (button) button.classList.toggle('voice__fav--active', favorites.has(id));
  updateFavCount();
  if (state.gender === 'favorite') render();
}

function setPlaying(id) {
  if (state.playingId === id) return;
  const previous = state.playingId;
  state.playingId = id;
  for (const card of els.grid.querySelectorAll('.voice')) {
    const cardId = card.dataset.id;
    if (cardId !== previous && cardId !== id) continue;
    card.classList.toggle('voice--playing', cardId === id);
    const button = card.querySelector('.btn--play');
    if (button) button.textContent = cardId === id ? '停止' : '试听';
  }
}

async function togglePlay(voice, button) {
  if (state.playingId === voice.id) {
    playToken += 1;
    els.audio.pause();
    els.audio.currentTime = 0;
    setPlaying(null);
    return;
  }
  const token = ++playToken;
  els.audio.pause();
  releaseUrl();
  button.disabled = true;
  const idleLabel = button.textContent;
  button.textContent = state.mode === 'qwen' ? '合成中…' : '加载中…';
  try {
    const response = await fetch(
      `/api/audio?id=${encodeURIComponent(voice.id)}&mode=${state.mode}`,
    );
    if (!response.ok) {
      const data = await response.json().catch(() => ({}));
      throw new Error(data.error || `HTTP ${response.status}`);
    }
    const blob = await response.blob();
    if (token !== playToken) return;
    releaseUrl();
    objectUrl = URL.createObjectURL(blob);
    els.audio.src = objectUrl;
    await els.audio.play();
    if (token === playToken) setPlaying(voice.id);
  } catch (error) {
    if (token === playToken) toast(`试听失败：${error.message}`);
  } finally {
    button.disabled = false;
    button.textContent = state.playingId === voice.id ? '停止' : idleLabel === '停止' ? '试听' : idleLabel;
  }
}

async function removeVoice(voice) {
  if (!window.confirm(`将「${voice.name}」移到备份文件夹？\n\n${voice.id}`)) return;
  try {
    const response = await fetch('/api/delete', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ id: voice.id }),
    });
    const data = await response.json();
    if (!response.ok) {
      toast(`移入备份失败：${data.error}`);
      return;
    }
    if (state.playingId === voice.id) {
      els.audio.pause();
      setPlaying(null);
    }
    state.voices = state.voices.filter((item) => item.id !== voice.id);
    render();
    toast(`已移到 ${data.movedTo}`);
  } catch (error) {
    toast(`移入备份失败：${error.message}`);
  }
}

function buildCard(voice) {
  const card = document.createElement('article');
  card.className = 'voice';
  card.dataset.id = voice.id;

  const top = document.createElement('div');
  top.className = 'voice__top';
  const title = document.createElement('div');
  const name = document.createElement('h2');
  name.className = 'voice__name';
  name.textContent = voice.name;
  const id = document.createElement('div');
  id.className = 'voice__id';
  id.textContent = voice.id;
  title.append(name, id);
  const fav = document.createElement('button');
  fav.type = 'button';
  fav.className = `voice__fav${favorites.has(voice.id) ? ' voice__fav--active' : ''}`;
  fav.textContent = '♥';
  fav.title = favorites.has(voice.id) ? '取消收藏' : '收藏';
  fav.setAttribute('aria-label', fav.title);
  fav.addEventListener('click', (event) => {
    event.stopPropagation();
    toggleFavorite(voice.id, fav);
    fav.title = favorites.has(voice.id) ? '取消收藏' : '收藏';
    fav.setAttribute('aria-label', fav.title);
  });
  top.append(title, fav);
  card.append(top);

  const badges = document.createElement('div');
  badges.className = 'voice__badges';
  const badgeTexts = [
    GENDER_LABELS[voice.gender] || voice.gender,
    AGE_LABELS[normalizeAge(voice.age)] || voice.age,
    voice.isDialect ? '方言' : '',
    voice.dialect || '',
  ].filter(Boolean);
  for (const text of badgeTexts) {
    const badge = document.createElement('span');
    badge.className = 'badge';
    badge.textContent = text;
    badges.append(badge);
  }
  if (!voice.hasAudio) {
    const badge = document.createElement('span');
    badge.className = 'badge';
    badge.textContent = '无源音频';
    badges.append(badge);
  }
  card.append(badges);

  const desc = document.createElement('p');
  desc.className = 'voice__desc';
  if (voice.description) {
    desc.textContent = voice.description;
  } else {
    desc.classList.add('voice__desc--empty');
    desc.textContent = '暂无描述';
  }
  card.append(desc);

  const tip = document.createElement('div');
  tip.className = 'voice__tip';
  const tipName = document.createElement('strong');
  tipName.textContent = voice.name;
  tip.append(tipName, document.createTextNode(voice.description || '暂无描述'));
  if (voice.refText) {
    const ref = document.createElement('div');
    ref.className = 'voice__ref';
    ref.textContent = `参考：${voice.refText}`;
    tip.append(ref);
  }
  card.append(tip);

  const actions = document.createElement('div');
  actions.className = 'voice__actions';
  const play = document.createElement('button');
  play.type = 'button';
  play.className = 'btn btn--play';
  play.textContent = state.playingId === voice.id ? '停止' : '试听';
  play.disabled = !voice.hasAudio;
  if (!voice.hasAudio) play.title = '没有找到原始参考音频';
  play.addEventListener('click', () => togglePlay(voice, play));
  const remove = document.createElement('button');
  remove.type = 'button';
  remove.className = 'btn btn--danger';
  remove.textContent = '移入备份';
  remove.addEventListener('click', () => removeVoice(voice));
  actions.append(play, remove);
  card.append(actions);

  if (state.playingId === voice.id) card.classList.add('voice--playing');
  return card;
}

function renderBars(container, rows) {
  if (!container) return;
  const max = Math.max(1, ...rows.map((row) => row.count));
  const fragment = document.createDocumentFragment();
  for (const row of rows) {
    const bar = document.createElement('div');
    bar.className = 'bar';
    const label = document.createElement('span');
    label.className = 'bar__label';
    label.textContent = row.label;
    const track = document.createElement('span');
    track.className = 'bar__track';
    const fill = document.createElement('span');
    fill.className = 'bar__fill';
    fill.style.width = `${Math.round((row.count / max) * 100)}%`;
    track.append(fill);
    const count = document.createElement('span');
    count.className = 'bar__count';
    count.textContent = String(row.count);
    bar.append(label, track, count);
    fragment.append(bar);
  }
  container.replaceChildren(fragment);
}

function renderStats(visible) {
  const ages = AGE_ORDER.map((age) => ({
    label: AGE_LABELS[age],
    count: visible.filter((voice) => normalizeAge(voice.age) === age).length,
  }));
  renderBars(els.ageBars, ages);

  const genders = [
    { label: '女声', count: visible.filter((voice) => !voice.isDialect && voice.gender === 'female').length },
    { label: '男声', count: visible.filter((voice) => !voice.isDialect && voice.gender === 'male').length },
    { label: '其他', count: visible.filter((voice) => !voice.isDialect && !['female', 'male'].includes(voice.gender)).length },
    { label: '方言', count: visible.filter((voice) => voice.isDialect).length },
  ];
  renderBars(els.genderBars, genders);

  const words = [...TIMBRE_WORDS, ...EMOTION_WORDS]
    .map((word) => ({
      label: word,
      count: visible.filter((voice) => (voice.description || '').includes(word)).length,
    }))
    .filter((row) => row.count > 0)
    .sort((a, b) => b.count - a.count)
    .slice(0, 10);
  renderBars(els.wordBars, words);
}

function render() {
  const visible = state.voices.filter(matches);
  const fragment = document.createDocumentFragment();
  for (const voice of visible) fragment.append(buildCard(voice));
  els.grid.replaceChildren(fragment);
  els.empty.hidden = visible.length > 0;
  els.count.textContent = `显示 ${visible.length} / ${state.voices.length}`;
  updateFavCount();
  renderStats(visible);
}

async function load() {
  els.count.textContent = '加载中…';
  try {
    const response = await fetch('/api/voices?refresh=1');
    const data = await response.json();
    state.voices = data.voices || [];
    render();
  } catch (error) {
    els.count.textContent = `加载失败：${error.message}`;
  }
}

let searchTimer = 0;
els.search.addEventListener('input', () => {
  state.query = els.search.value;
  clearTimeout(searchTimer);
  searchTimer = setTimeout(render, 120);
});

els.tabs.addEventListener('click', (event) => {
  const button = event.target.closest('.tab');
  if (!button) return;
  state.gender = button.dataset.gender;
  for (const tab of els.tabs.querySelectorAll('.tab')) {
    tab.classList.toggle('tab--active', tab === button);
  }
  render();
});

els.ages?.addEventListener('click', (event) => {
  const button = event.target.closest('.tab');
  if (!button) return;
  state.age = button.dataset.age;
  for (const tab of els.ages.querySelectorAll('.tab')) {
    tab.classList.toggle('tab--active', tab === button);
  }
  render();
});

els.modes.addEventListener('click', (event) => {  const button = event.target.closest('.tab');
  if (!button) return;
  state.mode = button.dataset.mode;
  for (const tab of els.modes.querySelectorAll('.tab')) {
    tab.classList.toggle('tab--active', tab === button);
  }
  playToken += 1;
  els.audio.pause();
  releaseUrl();
  setPlaying(null);
});

async function checkStatus() {
  try {
    const response = await fetch('/api/status');
    const data = await response.json();
    if (data.tts) return;
    els.ttsStatus.hidden = false;
    els.ttsStatus.textContent = `Qwen TTS 未启动（${data.qwen}）：先启动 qwen3_tts_server 才能试听合成音；也可切到「原声」。`;
  } catch {
    // 状态探测失败不阻塞页面。
  }
}

els.audio.addEventListener('ended', () => {
  setPlaying(null);
  releaseUrl();
});
els.audio.addEventListener('error', () => {
  setPlaying(null);
  releaseUrl();
  if (els.audio.src) toast('音频加载失败');
});

els.refresh.addEventListener('click', () => {
  load();
  checkStatus();
});

load();
checkStatus();
