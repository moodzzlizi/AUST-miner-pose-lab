'use strict';

/* Miner Pose Lab · small vanilla-JS frontend for the local FastAPI demo. */

const state = {
  mode: 'photo',
  file: null,
  result: null,
  jobId: null,
  objectUrl: null,
  token: 0,
  busy: false,
  abort: null,
  selectedPerson: 0,
  selectedWindowIndex: null,
  selectedTrack: null,
  currentFrame: 0,
  photoImage: null,
  video: null,
  videoCanvas: null,
  videoFps: 8,
  rafId: null,
  modelCard: null
};

const $ = (id) => document.getElementById(id);

const STATUS = {
  completed: {label: '分析完成', cls: 'ok'},
  partial: {label: '部分完成 · 有人无有效骨架', cls: 'warn'},
  no_person: {label: '未检测到人体', cls: 'muted'},
  insufficient_temporal: {label: '时序不足 · 未形成 T=8 同轨窗', cls: 'warn'}
};

const CLASS_CN = {
  walking: '行走', sitting: '坐姿', standing: '站立', operation: '操作',
  stoop: '俯身', lean_against: '倚靠', tumble: '摔倒', climb_over: '攀爬'
};

const KP_CN = {
  left_shoulder: '左肩', right_shoulder: '右肩', left_elbow: '左肘', right_elbow: '右肘',
  left_wrist: '左腕', right_wrist: '右腕', left_hip: '左髋', right_hip: '右髋',
  left_knee: '左膝', right_knee: '右膝', left_ankle: '左踝', right_ankle: '右踝',
  top_head: '头顶', neck: '颈部'
};

const TIMING_LABEL = {decode: '视频解码', detect: '人体检测', pose: 'RTMPose 姿态', track: '跨帧跟踪', classify: '行为分类'};
const RISK_LABEL = {low: '低（演示）', medium: '中（演示）', high: '高（演示）', critical: '极高（演示）'};
const TRACK_COLORS = ['#5fe2c1', '#86b7ff', '#ffcf7a', '#ff9e9e', '#b9a6ff', '#7fe1e7', '#ffc16b', '#a0d96b'];

const MODES = {
  photo: {
    kicker: 'PHOTO · SINGLE-FRAME', title: '上传一张井下照片',
    help: '人物检测 → RTMPose 14 点 → 56 维骨架特征 → 单帧行为分类。照片没有时间轴，不执行 STGCN。',
    chip: 'MLP M0 × 3', accept: 'image/*', hint: 'JPG / PNG / WEBP · 最大 100 MiB',
    drop: '拖入照片，或点击选择', busyTitle: '正在分析照片…',
    busyText: '人体检测 → RTMPose → 单帧 MLP，首次加载模型可能需要数秒。'
  },
  video: {
    kicker: 'VIDEO · TEMPORAL', title: '上传一段井下短视频',
    help: '逐帧人体检测 → RTMPose → 跨帧跟踪 → 同一轨迹的 T=8 连续窗口 → STGCN。少于 8 帧同轨窗时只显示骨架，不产生时序行为。',
    chip: 'STGCN B0 × 9', accept: 'video/*', hint: 'MP4 / MOV / AVI / WEBM · 最大 100 MiB',
    drop: '拖入视频，或点击选择', busyTitle: '正在分析视频…',
    busyText: '逐帧检测与姿态 → 跟踪 → T=8 窗口 → STGCN，24 帧样例通常几秒。'
  }
};

function esc(value) {
  return String(value == null ? '' : value).replace(/[&<>"']/g, (ch) => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[ch]));
}
function isNum(v) { return typeof v === 'number' && Number.isFinite(v); }
function pct(v, digits = 1) {
  if (v == null || !Number.isFinite(Number(v))) return '—';
  return (Number(v) * 100).toFixed(digits) + '%';
}
function fmtMs(v) {
  if (!isNum(Number(v))) return '—';
  const n = Number(v);
  if (n < 1) return n.toFixed(2) + ' ms';
  if (n < 100) return n.toFixed(1) + ' ms';
  return Math.round(n) + ' ms';
}
function fmtBytes(n) {
  if (!isNum(Number(n))) return '';
  if (n >= 1048576) return (n / 1048576).toFixed(1) + ' MiB';
  if (n >= 1024) return (n / 1024).toFixed(1) + ' KiB';
  return Math.round(n) + ' B';
}
function fmtTime(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  return Number.isNaN(d.getTime()) ? iso : d.toLocaleString('zh-CN', {hour12: false});
}
function trackColor(trackId) {
  const n = Math.max(1, Number(trackId) || 1);
  return TRACK_COLORS[(n - 1) % TRACK_COLORS.length];
}

/* ---------- health / model card -------------------------------------------------- */

async function refreshHealth() {
  const chip = $('healthChip');
  try {
    const r = await fetch('/api/v1/health', {cache: 'no-store'});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const h = await r.json();
    chip.classList.remove('chip-idle');
    if (h.model_loaded) {
      chip.classList.add('chip-ok');
      chip.textContent = '模型已加载 · ' + (h.device === 'cuda' ? 'CUDA' : 'CPU');
    } else {
      chip.classList.add('chip-ok');
      chip.textContent = '服务正常 · 模型待加载';
    }
  } catch (err) {
    chip.className = 'chip chip-idle';
    chip.textContent = '服务未连接';
  }
}

async function loadModelCard() {
  const host = $('modelSnapshot');
  try {
    const r = await fetch('/api/v1/model-card', {cache: 'no-store'});
    if (!r.ok) throw new Error('HTTP ' + r.status);
    state.modelCard = await r.json();
    host.innerHTML = modelCardHtml(state.modelCard);
  } catch (err) {
    host.innerHTML = '<div class="panel"><p class="empty-note">模型卡暂时无法读取。请确认本地服务正在运行。</p></div>';
  }
}

function metric(label, value, sub) {
  return '<div class="model-metric"><span>' + esc(label) + '</span><strong>' + esc(value) + '</strong>' + (sub ? '<small>' + esc(sub) + '</small>' : '') + '</div>';
}
function deltaLine(label, current, base, unit) {
  const d = (Number(current) - Number(base)) * (unit === '%' ? 100 : 1);
  const sign = d >= 0 ? '+' : '';
  const cls = d >= 0 ? 'delta-pos' : 'delta-neg';
  return '<span>' + esc(label) + '</span> <b class="' + cls + '">' + sign + d.toFixed(2) + (unit === '%' ? 'pp' : '') + '</b>';
}

function modelCardHtml(card) {
  const ph = card.photo;
  const vi = card.video;
  const phd = (ph.cv_3seed.pooled_macro_f1 - ph.baseline_3seed.pooled_macro_f1) * 100;
  const vid = (vi.cv_3seed.pooled_macro_f1 - vi.baseline_3seed.pooled_macro_f1) * 100;
  const via = (vi.cv_3seed.accuracy - vi.baseline_3seed.accuracy) * 100;
  const lim = (card.limitations || []).map((s) => '<li>' + esc(s) + '</li>').join('');
  return [
    '<div class="section-heading">',
    '  <div><p class="eyebrow">MODEL CARD · 先看边界，再看数字</p><h2>成绩与边界，放在同一屏。</h2>',
    '  <p>以下为课程研究阶段同源数据的分组交叉验证，不是新的独立测试，也不是当前集成部署的实测成绩。照片 MLP 与视频 STGCN 的评估单位不同，不能横向排名。</p></div>',
    '  <span class="source-chip">' + esc(card.updated || '') + '</span>',
    '</div>',
    '<div class="model-grid">',
    '  <article class="model-card model-photo">',
    '    <div class="model-card-head"><span class="model-badge">照片</span><h3>' + esc(ph.name) + '</h3></div>',
    '    <p class="model-arch">' + esc(ph.architecture) + '</p>',
    '    <div class="model-metrics">' + metric('Accuracy', pct(ph.cv_3seed.accuracy, 2), '3seed OOF') + metric('Macro-F1', pct(ph.cv_3seed.pooled_macro_f1, 2), 'pooled') + metric('Macro-F1', pct(ph.cv_3seed.mean_fold_macro_f1, 2), 'mean-fold') + '</div>',
    '    <p class="model-compare">相对同折基线：pooled Macro-F1 <b class="delta-pos">+' + phd.toFixed(2) + 'pp</b>；Accuracy −0.96pp（预注册门限内）。</p>',
    '    <p class="model-foot">输入 ' + esc(ph.input) + ' · 单模型 ' + Number(ph.params_per_model).toLocaleString() + ' 参数 · 集成 ' + ph.ensemble_members + ' 个三seed refit 权重</p>',
    '  </article>',
    '  <article class="model-card model-video">',
    '    <div class="model-card-head"><span class="model-badge">视频</span><h3>' + esc(vi.name) + '</h3></div>',
    '    <p class="model-arch">' + esc(vi.architecture) + '</p>',
    '    <div class="model-metrics">' + metric('Accuracy', pct(vi.cv_3seed.accuracy, 2), '3seed OOF') + metric('Macro-F1', pct(vi.cv_3seed.pooled_macro_f1, 2), 'pooled') + metric('Macro-F1', pct(vi.cv_3seed.mean_fold_macro_f1, 2), 'mean-fold') + '</div>',
    '    <p class="model-compare">相对同折基线：Accuracy <b class="delta-pos">+' + via.toFixed(2) + 'pp</b>，pooled Macro-F1 <b class="delta-pos">+' + vid.toFixed(2) + 'pp</b>。按用户优先级选用 D97；<b>未通过原预注册 G5 稀有类门槛</b>。</p>',
    '    <p class="model-foot">输入 ' + esc(vi.input) + ' · 单模型 ' + Number(vi.params_per_model).toLocaleString() + ' 参数 · ' + vi.ensemble_members + ' 个 fold/seed 成员，每个用自己 fold-train 标准化</p>',
    '  </article>',
    '</div>',
    '<div class="model-data-line"><span>数据：' + Number(card.data.images).toLocaleString() + ' 张图 · ' + Number(card.data.instances).toLocaleString() + ' 个实例 · ' + card.data.clips + ' 个 clip</span><span>STGCN：' + Number(card.data.stgcn_windows).toLocaleString() + ' 个 D97 窗 / ' + card.data.stgcn_clips + ' clip</span><span>类别：' + esc((card.data.classes || []).join(' / ')) + '</span></div>',
    '<details class="limitation-details"><summary>限制与不作声明</summary><ul>' + lim + '</ul></details>'
  ].join('');
}

/* ---------- state changes -------------------------------------------------------- */

function setError(message) {
  const box = $('errorBox');
  if (!message) { box.hidden = true; box.textContent = ''; return; }
  box.hidden = false; box.textContent = message;
}

function setBusy(on, mode) {
  state.busy = on;
  $('busyBox').hidden = !on;
  if (on) {
    const m = MODES[mode || state.mode];
    $('busyTitle').textContent = m.busyTitle;
    $('busyText').textContent = m.busyText;
  }
  $('analyzeBtn').disabled = on || !state.file;
  $('clearBtn').textContent = on ? '取消分析' : '重置';
}

function normalizeMode(result) {
  return result && result.mode === 'video' ? 'video' : 'photo';
}

function teardownResult() {
  if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = null; }
  if (state.video) { try { state.video.pause(); } catch (err) {} }
  if (state.objectUrl) { URL.revokeObjectURL(state.objectUrl); state.objectUrl = null; }
  state.result = null; state.jobId = null; state.photoImage = null;
  state.video = null; state.videoCanvas = null; state.rafId = null;
  state.selectedPerson = 0; state.selectedWindowIndex = null; state.selectedTrack = null;
  state.currentFrame = 0;
  const area = $('resultArea'); area.hidden = true; area.innerHTML = '';
}

function abortPending() {
  if (state.abort) { try { state.abort.abort(); } catch (err) {} state.abort = null; }
  state.busy = false;
  const box = $('busyBox'); if (box) box.hidden = true;
  const btn = $('clearBtn'); if (btn) btn.textContent = '重置';
}

function resetFileInput() {
  state.file = null;
  $('fileInput').value = '';
  $('dropZone').classList.remove('has-file');
  const chosen = $('fileChosen');
  if (chosen) { chosen.textContent = '尚未选择文件'; chosen.classList.remove('has-file-text'); }
  $('analyzeBtn').disabled = true;
}

function resetAll() {
  abortPending();
  state.token += 1;
  teardownResult();
  resetFileInput();
  setError('');
}

function setMode(mode) {
  if (mode !== 'photo' && mode !== 'video') return;
  if (state.mode === mode && !state.result) return;
  abortPending();
  state.token += 1;
  teardownResult();
  state.mode = mode;
  resetFileInput();
  setError('');
  const cfg = MODES[mode];
  $('modePhoto').classList.toggle('is-active', mode === 'photo');
  $('modeVideo').classList.toggle('is-active', mode === 'video');
  $('modePhoto').setAttribute('aria-selected', String(mode === 'photo'));
  $('modeVideo').setAttribute('aria-selected', String(mode === 'video'));
  $('uploadKicker').textContent = cfg.kicker;
  $('uploadTitle').textContent = cfg.title;
  $('uploadHelp').textContent = cfg.help;
  $('uploadModelChip').textContent = cfg.chip;
  $('uploadModelChip').className = 'model-chip' + (mode === 'video' ? ' model-chip-video' : '');
  $('dropTitle').textContent = cfg.drop;
  $('fileHint').textContent = cfg.hint;
  $('fileInput').accept = cfg.accept;
  $('fileInput').value = '';
}

function chooseFile(file) {
  if (!file) return;
  const ext = ((file.name.split('.').pop() || '') + '').toLowerCase();
  const allowed = state.mode === 'photo' ? ['jpg', 'jpeg', 'png', 'bmp', 'webp'] : ['mp4', 'avi', 'mov', 'mkv', 'webm'];
  if (allowed.indexOf(ext) < 0) {
    setError(state.mode === 'photo' ? '当前是照片入口，请选择 JPG / PNG / WEBP。若要分析视频，请先切到“视频”。' : '当前是视频入口，请选择 MP4 / MOV / AVI / WEBM。若要分析照片，请先切到“照片”。');
    state.file = null; $('analyzeBtn').disabled = true; return;
  }
  if (file.size > 100 * 1024 * 1024) {
    setError('文件超过 100 MiB 上限，请压缩或剪辑后再试。');
    state.file = null; $('analyzeBtn').disabled = true; return;
  }
  setError('');
  state.file = file;
  $('fileChosen').textContent = file.name + ' · ' + fmtBytes(file.size);
  $('fileChosen').classList.add('has-file-text');
  $('dropZone').classList.add('has-file');
  $('analyzeBtn').disabled = false;
}

/* ---------- request --------------------------------------------------------------- */

async function startAnalyze() {
  if (state.busy || !state.file) return;
  const mode = state.mode;
  const ac = new AbortController();
  state.abort = ac;
  const token = ++state.token;
  teardownResult();
  setError('');
  setBusy(true, mode);
  const fd = new FormData();
  fd.append('file', state.file, state.file.name);
  try {
    const endpoint = mode === 'photo' ? '/api/v1/analyze/image' : '/api/v1/analyze/video';
    const response = await fetch(endpoint, {method: 'POST', body: fd, signal: ac.signal});
    let payload = null;
    try { payload = await response.json(); } catch (err) { /* non-JSON error body */ }
    if (!response.ok) {
      const detail = payload && (payload.detail || payload.message) ? (payload.detail || payload.message) : ('HTTP ' + response.status);
      throw new Error(typeof detail === 'string' ? detail : JSON.stringify(detail));
    }
    if (token !== state.token) return;
    state.result = payload.result;
    state.jobId = payload.job_id;
    state.objectUrl = URL.createObjectURL(state.file);
    showResult(payload.result, token);
    refreshHealth();
  } catch (err) {
    if (err && err.name === 'AbortError') return;
    if (token !== state.token) return;
    setError('分析失败：' + (err && err.message ? err.message : String(err)));
    refreshHealth();
  } finally {
    if (state.abort === ac) state.abort = null;
    state.busy = false;
    if (token === state.token) setBusy(false, mode);
  }
}

/* ---------- summary rendering ---------------------------------------------------- */

function summaryMetric(label, value, unit, note) {
  return '<div class="summary-metric"><span class="summary-label">' + esc(label) + '</span><strong>' + esc(value) + (unit ? '<small>' + esc(unit) + '</small>' : '') + '</strong>' + (note ? '<span class="summary-note">' + esc(note) + '</span>' : '') + '</div>';
}

function highest(values) {
  const arr = values.filter((v) => isNum(v));
  return arr.length ? Math.max.apply(null, arr) : null;
}

function renderSummary(res) {
  const isPhoto = res.mode === 'photo';
  const si = STATUS[res.status] || {label: res.status || '未知状态', cls: 'muted'};
  const persons = isPhoto ? (res.photo && res.photo.persons ? res.photo.persons : []) : [];
  const wins = isPhoto ? [] : ((res.video && res.video.window_predictions) || []);
  const maxProb = isPhoto ? highest(persons.map((p) => p.behavior && p.behavior.probability)) : highest(wins.map((w) => w.probability));
  const maxRisk = isPhoto ? highest(persons.map((p) => p.risk && p.risk.score)) : highest(wins.map((w) => w.risk_score));
  const metrics = [];
  if (isPhoto) {
    metrics.push(summaryMetric('检出人员', persons.length ? String(persons.length) : '0', '人', '检测分数 ≥ 0.30'));
    metrics.push(summaryMetric('最高行为概率', maxProb == null ? '—' : pct(maxProb), '', '单帧 MLP · 未校准'));
    metrics.push(summaryMetric('最高提示危险分', maxRisk == null ? '—' : maxRisk.toFixed(1), '/100', '演示启发式'));
    metrics.push(summaryMetric('端到端耗时', fmtMs(res.timings_ms_total), '', '含检测 + 姿态 + 分类'));
  } else {
    const nFrames = res.video.frame_count;
    const tracks = res.video.tracks || [];
    metrics.push(summaryMetric('解码帧数', String(nFrames), '帧', res.input.fps ? res.input.fps.toFixed(1) + ' fps 容器时基' : '输入未报告 FPS'));
    metrics.push(summaryMetric('人体轨迹', String(tracks.length), '条', '经相邻帧匹配、歧义即断'));
    metrics.push(summaryMetric('时序窗口', String(wins.length), '个', 'T=8 · stride ' + res.video.window_stride));
    metrics.push(summaryMetric('最高行为概率', maxProb == null ? '—' : pct(maxProb), '', 'STGCN 集成 · 未校准'));
    metrics.push(summaryMetric('最高提示危险分', maxRisk == null ? '—' : maxRisk.toFixed(1), '/100', '演示启发式'));
    metrics.push(summaryMetric('端到端 FPS', isNum(res.performance.fps_end_to_end) ? Number(res.performance.fps_end_to_end).toFixed(2) : '—', '帧/秒', '含检测 + 姿态 + 跟踪 + 分类'));
  }
  const warnings = (res.warnings || []).length ? '<div class="alert alert-warn"><strong>提示（' + res.warnings.length + '）</strong><ul>' + res.warnings.map((w) => '<li>' + esc(w) + '</li>').join('') + '</ul></div>' : '';
  const type = isPhoto ? '单帧 MLP × 3' : 'STGCN × 9';
  const device = res.device_name ? ' · ' + esc(res.device_name) : '';
  return [
    '<section class="panel result-head">',
    '  <div class="result-head-top">',
    '    <div class="result-title-wrap">',
    '      <p class="eyebrow">RESULT · ' + (isPhoto ? 'PHOTO / MLP' : 'VIDEO / STGCN') + '</p>',
    '      <h2>' + esc(res.filename) + '</h2>',
    '      <p class="result-meta">任务 <code>' + esc(res.job_id || res.jobId || '—') + '</code> · ' + esc(fmtTime(res.created_at)) + ' · ' + esc(res.input.width) + '×' + esc(res.input.height) + device + '</p>',
    '    </div>',
    '    <div class="result-tags"><span class="status-pill status-' + esc(si.cls) + '">' + esc(si.label) + '</span><span class="model-chip">' + type + '</span></div>',
    '  </div>',
    '  <div class="summary-grid">' + metrics.join('') + '</div>',
    warnings,
    '  <p class="caveat">关键点置信度、行为 softmax 概率和提示危险分是三个不同的量。' + esc(res.risk_policy && res.risk_policy.confidence_note ? ' ' + res.risk_policy.confidence_note : '') + '</p>',
    '</section>'
  ].join('\n');
}

/* ---------- generic probability / risk blocks ----------------------------------- */

function probabilityRows(probabilities, classNames) {
  if (!Array.isArray(probabilities) || !probabilities.length) return '<p class="empty-note">没有概率向量。</p>';
  const max = Math.max.apply(null, probabilities.map(Number));
  const rows = probabilities.map((v, i) => ({v: Number(v), i: i})).sort((a, b) => b.v - a.v);
  return rows.map((row) => {
    const nm = CLASS_CN[classNames[row.i]] || classNames[row.i] || ('class ' + row.i);
    const width = Math.max(0, Math.min(100, row.v * 100)).toFixed(1);
    return '<div class="prob-row' + (row.v === max ? ' is-top' : '') + '"><div class="prob-label"><span>' + esc(nm) + '</span><b>' + pct(row.v) + '</b></div><div class="prob-track"><i style="width:' + width + '%"></i></div></div>';
  }).join('');
}

function riskBlock(risk, label) {
  if (!risk) return '<p class="empty-note">无有效骨架，未产生提示危险分。</p>';
  const lv = RISK_LABEL[risk.level] ? risk.level : 'low';
  const score = Number(risk.score);
  const width = Number.isFinite(score) ? Math.max(0, Math.min(100, score)).toFixed(1) : '0.0';
  const lvText = risk.level_cn || RISK_LABEL[lv] || lv;
  return '<div class="risk-card risk-' + lv + '">' +
    '<div class="risk-top"><span>' + esc(label || '提示危险分（演示）') + '</span><span class="risk-badge">' + esc(lvText) + '</span></div>' +
    '<div class="risk-value">' + (Number.isFinite(score) ? score.toFixed(1) : '—') + '<small>/100</small></div>' +
    '<div class="risk-track"><i style="width:' + width + '%"></i></div>' +
    '<p class="risk-caption">100 × Σ 行为概率 × 类别权重 · 演示启发式，不是伤害概率或安全裁定</p></div>';
}

function keypointGrid(person, res) {
  return person.keypoints.map((kp, i) => {
    const rawName = res.keypoint_names[i] || ('point ' + i);
    const name = KP_CN[rawName] || rawName;
    const valid = Boolean(kp[3]);
    if (!valid) return '<div class="kp-row is-invalid"><span class="kp-name">' + esc(name) + '</span><span class="kp-val">无效</span></div>';
    const c = Number.isFinite(Number(kp[2])) ? Math.max(0, Math.min(1, Number(kp[2]))) : 0;
    const cls = c >= 0.5 ? 'hi' : c >= 0.3 ? 'mid' : 'lo';
    return '<div class="kp-row kp-' + cls + '"><span class="kp-name">' + esc(name) + '</span><span class="kp-bar"><i style="width:' + (c * 100).toFixed(0) + '%"></i></span><span class="kp-val">' + Math.round(c * 100) + '%</span></div>';
  }).join('');
}

/* ---------- photo ----------------------------------------------------------------- */

function photoMarkup(res) {
  return [
    '<div class="result-grid">',
    '  <article class="panel viewer-panel">',
    '    <div class="viewer-head"><div><p class="eyebrow">POSE & BEHAVIOUR OVERLAY</p><h3>骨架与行为标注</h3></div><span class="viewer-hint">点击右侧人员卡片可切换</span></div>',
    '    <div class="viewer-stage photo-stage"><canvas id="photoCanvas" aria-label="照片上的检测框与关键点叠加"></canvas></div>',
    '    <p class="viewer-note">框：检测器预测的人体框。线：14 点骨架（仅 valid mask 点参与训练输入）。点色：<span class="legend-dot dot-hi"></span>≥ 0.5 <span class="legend-dot dot-mid"></span>≥ 0.3 <span class="legend-dot dot-lo"></span>&lt; 0.3；无效点不画。</p>',
    '  </article>',
    '  <aside class="panel detail-panel" id="detailPanel"></aside>',
    '</div>'
  ].join('\n');
}

function renderPhotoDetail(res) {
  const detail = $('detailPanel');
  if (!detail) return;
  const persons = (res.photo && res.photo.persons) || [];
  if (!persons.length) {
    detail.innerHTML = '<div class="detail-head"><div><p class="eyebrow">PERSON DETAIL</p><h3>未检出可显示的人员</h3></div></div><div class="empty-state"><strong>没有达到检测阈值的人体框</strong><p>可换一张更清晰的照片；也可以查看上方 warnings。此处不生成行为或危险分。</p></div>';
    return;
  }
  if (state.selectedPerson < 0 || state.selectedPerson >= persons.length) state.selectedPerson = 0;
  const p = persons[state.selectedPerson];
  const beh = p.behavior;
  const name = beh ? beh.name_cn : '未分类';
  const selector = persons.map((pp, i) => {
    const b = pp.behavior;
    return '<button type="button" class="person-option' + (i === state.selectedPerson ? ' is-active' : '') + '" data-photo-person="' + i + '" aria-pressed="' + (i === state.selectedPerson ? 'true' : 'false') + '">' +
      '<span class="person-index">P' + pp.person_id + '</span>' +
      '<span class="person-option-main"><b>' + esc(b ? b.name_cn : '未分类') + '</b><small>' + pct(pp.detection_score, 0) + ' 检测分</small></span>' +
      '<span class="person-option-pct">' + (b ? pct(b.probability, 0) : '—') + '</span></button>';
  }).join('');
  const q = p.keypoint_quality || {};
  const validMean = q.valid_mean_keypoint_confidence == null ? q.mean_keypoint_confidence : q.valid_mean_keypoint_confidence;
  const probSection = beh ? ('<div class="detail-block"><div class="label-row"><h3>行为概率</h3><span class="small">8 类 · 3seed softmax 平均</span></div>' + probabilityRows(beh.probabilities, res.class_names) + '</div>') : '<div class="empty-state"><strong>没有合法关键点，不输出行为与危险分。</strong><p>valid mask 为 0 的点不进入 MLP。</p></div>';
  detail.innerHTML = [
    '<div class="detail-head"><div><p class="eyebrow">PERSON DETAIL</p><h3>人员 #' + p.person_id + ' · ' + esc(name) + '</h3></div><span class="model-chip">MLP × 3</span></div>',
    '<div class="person-selector" aria-label="选择人员">' + selector + '</div>',
    probSection,
    riskBlock(p.risk, '提示危险分（演示）'),
    '<div class="detail-block"><div class="label-row"><h3>关键点质量</h3><span class="small">valid mask：有限值 ∧ 画面内 ∧ conf ∈ [0,1]</span></div>',
    '  <div class="quality-strip"><div><span>有效点</span><b>' + Number(q.valid_keypoints || 0) + '<small>/14</small></b></div><div><span>有效点均值</span><b>' + pct(validMean, 0) + '</b></div><div><span>检测分数</span><b>' + pct(p.detection_score, 0) + '</b></div></div>',
    '  <div class="kp-grid">' + keypointGrid(p, res) + '</div>',
    '</div>',
    '<p class="detail-foot">点置信度是 RTMPose 的模型分数，不是定位误差；未对关键点人工真值计算 PCK/OKS。无效点不进入四通道特征。</p>'
  ].join('\n');
}

function setupPhoto(res, token) {
  const img = new Image();
  img.onload = () => {
    if (token !== state.token) return;
    state.photoImage = img;
    const canvas = $('photoCanvas');
    if (!canvas) return;
    const targetW = Math.min(1280, img.naturalWidth || res.input.width || 1280);
    const targetH = Math.max(1, Math.round((img.naturalHeight || res.input.height || 720) * targetW / Math.max(1, img.naturalWidth || res.input.width || 1280)));
    canvas.width = targetW; canvas.height = targetH;
    drawPhoto();
  };
  img.onerror = () => { if (token === state.token) setError('浏览器无法读取这张图片的预览；结果 JSON 仍已保存。'); };
  img.src = state.objectUrl;
}

function drawPerson(ctx, person, res, scale, opts) {
  const cw = ctx.canvas.width;
  const bbox = person.bbox || [0, 0, 0, 0];
  const x1 = bbox[0] * scale, y1 = bbox[1] * scale, x2 = bbox[2] * scale, y2 = bbox[3] * scale;
  const color = opts.color;
  const selected = !!opts.selected;
  ctx.save();
  ctx.globalAlpha = selected ? 1 : 0.58;
  ctx.strokeStyle = color;
  ctx.lineWidth = Math.max(2, cw / 440) * (selected ? 1.35 : 1);
  ctx.strokeRect(x1, y1, Math.max(1, x2 - x1), Math.max(1, y2 - y1));
  const kps = person.keypoints || [];
  const edges = res.skeleton_edges || [];
  for (const edge of edges) {
    const a = edge[0], b = edge[1];
    if (!kps[a] || !kps[b] || !kps[a][3] || !kps[b][3]) continue;
    ctx.beginPath(); ctx.moveTo(kps[a][0] * scale, kps[a][1] * scale); ctx.lineTo(kps[b][0] * scale, kps[b][1] * scale); ctx.stroke();
  }
  const rad = Math.max(2.2, cw / 450);
  for (let i = 0; i < kps.length; i++) {
    const kp = kps[i];
    if (!kp[3]) continue;
    const conf = Number.isFinite(Number(kp[2])) ? Number(kp[2]) : 0;
    ctx.beginPath(); ctx.arc(kp[0] * scale, kp[1] * scale, rad, 0, Math.PI * 2);
    ctx.fillStyle = conf >= 0.5 ? '#f7fbff' : conf >= 0.3 ? '#ffd36d' : '#ff8b7b';
    ctx.fill();
  }
  ctx.restore();
  // label drawn at full opacity so it stays readable
  let label = '';
  const beh = person.behavior;
  if (res.mode === 'photo') {
    label = (beh ? beh.name_cn + ' ' + pct(beh.probability, 0) : '未分类') + ' · P' + (person.person_id == null ? '?' : person.person_id);
  } else {
    label = 'T' + person.track_id + ' ' + (beh ? beh.name_cn + ' ' + pct(beh.probability, 0) + ((beh.age_frames || 0) > 0 ? ' · 旧窗+' + beh.age_frames : '') : '待 T=8 窗口');
  }
  const font = Math.max(12, Math.round(cw / 68));
  ctx.save();
  ctx.font = '600 ' + font + 'px "Microsoft YaHei UI", "Microsoft YaHei", "Segoe UI", sans-serif';
  ctx.textBaseline = 'middle';
  const tw = ctx.measureText(label).width;
  const pad = Math.max(4, Math.round(font * 0.25));
  const lx = Math.max(0, Math.min(x1, cw - tw - pad * 2));
  const ly = Math.max(0, y1 - font * 1.55);
  ctx.fillStyle = 'rgba(3, 10, 18, 0.84)';
  ctx.fillRect(lx, ly, tw + pad * 2, font * 1.55);
  ctx.fillStyle = color;
  ctx.fillText(label, lx + pad, ly + font * 0.8);
  ctx.restore();
}

function drawPhoto() {
  const canvas = $('photoCanvas');
  const img = state.photoImage;
  const res = state.result;
  if (!canvas || !img || !res || res.mode !== 'photo') return;
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  const persons = (res.photo && res.photo.persons) || [];
  const scale = canvas.width / Math.max(1, Number(res.input.width) || img.naturalWidth || canvas.width);
  const order = persons.map((_, i) => i).filter((i) => i !== state.selectedPerson);
  if (persons[state.selectedPerson]) order.push(state.selectedPerson); // selected drawn last / on top
  for (const i of order) {
    const p = persons[i];
    drawPerson(ctx, p, res, scale, {color: i === state.selectedPerson ? '#5fe2c1' : '#9bb2c8', selected: i === state.selectedPerson});
  }
}

/* ---------- video ---------------------------------------------------------------- */

function videoMarkup(res) {
  const n = res.video.frame_count || 0;
  return [
    '<div class="result-grid">',
    '  <article class="panel viewer-panel">',
    '    <div class="viewer-head"><div><p class="eyebrow">TEMPORAL SKELETON OVERLAY</p><h3>逐帧骨架与窗口判定</h3></div><span class="viewer-hint">播放或拖动帧；点击右侧窗口跳到末帧</span></div>',
    '    <div class="viewer-stage video-stage"><div class="video-frame"><video id="videoPlayer" controls muted playsinline preload="metadata" aria-label="原始输入视频"></video><canvas id="videoCanvas" aria-label="视频帧上的检测框与关键点叠加"></canvas></div></div>',
    '    <div class="transport-row">',
    '      <button id="prevFrame" class="btn btn-icon" type="button" title="上一帧" aria-label="上一帧">◀</button>',
    '      <button id="togglePlay" class="btn" type="button">▶ 播放</button>',
    '      <button id="nextFrame" class="btn btn-icon" type="button" title="下一帧" aria-label="下一帧">▶</button>',
    '      <input id="frameRange" class="frame-range" type="range" min="0" max="' + Math.max(0, n - 1) + '" step="1" value="0" aria-label="选择视频帧">',
    '      <span id="frameLabel" class="frame-label">帧 0 / ' + Math.max(0, n - 1) + '</span>',
    '    </div>',
    '    <p class="viewer-note">点色：<span class="legend-dot dot-hi"></span>≥ 0.5 <span class="legend-dot dot-mid"></span>≥ 0.3 <span class="legend-dot dot-lo"></span>&lt; 0.3；无效点不画。行为标注来自最近一个与该轨迹同轨的 T=8 窗口；旧窗会标出 +N 帧。</p>',
    '  </article>',
    '  <aside class="panel detail-panel" id="detailPanel"></aside>',
    '</div>'
  ].join('\n');
}

function chooseInitialWindow(res) {
  const windows = (res.video && res.video.window_predictions) || [];
  if (!windows.length) return null;
  const counts = {};
  for (const w of windows) counts[w.track_id] = (counts[w.track_id] || 0) + 1;
  let bestTrack = null, bestCount = -1;
  for (const k of Object.keys(counts)) if (counts[k] > bestCount) { bestCount = counts[k]; bestTrack = Number(k); }
  const c = windows.map((w, i) => ({w: w, i: i})).filter((o) => o.w.track_id === bestTrack);
  c.sort((a, b) => (b.w.window_end_frame - a.w.window_end_frame) || (b.i - a.i));
  return c.length ? c[0].i : null;
}

function windowButtonHtml(w, i, active) {
  const lv = RISK_LABEL[w.risk_level] ? w.risk_level : 'low';
  return '<button type="button" class="window-item' + (active ? ' is-active' : '') + '" data-window-index="' + i + '" aria-pressed="' + (active ? 'true' : 'false') + '">' +
    '<span class="win-top"><b>' + esc(w.name_cn) + '</b><span class="win-pct">' + pct(w.probability, 0) + '</span></span>' +
    '<span class="win-meta">T' + w.track_id + ' · 帧 ' + w.window_start_frame + '–' + w.window_end_frame + '</span>' +
    '<span class="win-risk risk-text-' + lv + '">提示 ' + Number(w.risk_score).toFixed(1) + ' · ' + esc(RISK_LABEL[lv]) + '</span></button>';
}

function renderVideoDetail(res) {
  const detail = $('detailPanel');
  if (!detail) return;
  const wins = (res.video.window_predictions || []);
  const ordered = wins.map((w, i) => ({w: w, i: i}));
  ordered.sort((a, b) => (b.w.window_end_frame - a.w.window_end_frame) || (b.i - a.i));
  const list = ordered.length ? ordered.map((o) => windowButtonHtml(o.w, o.i, o.i === state.selectedWindowIndex)).join('') : '<p class="empty-note">还没有任何轨迹达到 T=8 连续窗口。请查看逐帧骨架；行为与危险分不生成。</p>';
  detail.innerHTML = [
    '<div class="detail-head"><div><p class="eyebrow">VIDEO DETAIL</p><h3>逐帧观察与窗口判定</h3></div><span class="model-chip">STGCN × 9</span></div>',
    '<div id="currentFrameBox"></div>',
    '<div id="selectedWindowBox"></div>',
    '<div class="window-block"><div class="label-row"><h3>全部时序窗口 <span class="count-pill">' + wins.length + '</span></h3><span class="small">点击跳到末帧</span></div><div class="window-list" id="windowList">' + list + '</div></div>'
  ].join('\n');
}

function frameBoxHtml(res, index) {
  const fr = res.video.frames[index] || {persons: []};
  const persons = fr.persons || [];
  const rows = persons.map((p) => {
    const beh = p.behavior;
    const text = beh ? ('<b>' + esc(beh.name_cn) + '</b> <span>' + pct(beh.probability, 0) + '</span>' + ((beh.age_frames || 0) > 0 ? ' <small>旧窗 +' + beh.age_frames + '</small>' : '')) : '<span class="muted">等待 T=8 连续帧…</span>';
    const mq = p.keypoint_quality && p.keypoint_quality.valid_mean_keypoint_confidence;
    return '<div class="frame-person"><span class="track-tag" style="border-color:' + trackColor(p.track_id) + '">T' + p.track_id + '</span><span class="fp-text">' + text + '</span><span class="fp-conf">点均值 ' + pct(mq, 0) + '</span></div>';
  }).join('');
  return '<div class="frame-box"><div class="frame-box-head"><span class="frame-pill">帧 ' + index + '</span><span class="small">' + persons.length + ' 人' + (fr.timestamp_s == null ? '' : ' · t=' + Number(fr.timestamp_s).toFixed(2) + 's') + '</span></div>' + (persons.length ? rows : '<p class="empty-note">当前帧未检测到人体。</p>') + '</div>';
}

function updateWindowDetail(res) {
  const box = $('selectedWindowBox');
  if (!box) return;
  const idx = state.selectedWindowIndex;
  if (idx == null || !res.video.window_predictions || !res.video.window_predictions[idx]) {
    box.innerHTML = '<div class="empty-note">从下方选择一个窗口，查看该 T=8 窗的 8 类概率与提示分。</div>';
    return;
  }
  const w = res.video.window_predictions[idx];
  const pseudoRisk = {score: w.risk_score, level: w.risk_level, level_cn: RISK_LABEL[w.risk_level] || w.risk_level};
  box.innerHTML = '<div class="window-detail"><div class="window-detail-head"><span class="eyebrow">SELECTED WINDOW</span><b>轨迹 ' + w.track_id + ' · 帧 ' + w.window_start_frame + ' → ' + w.window_end_frame + '</b></div>' +
    '<div class="detail-block"><div class="label-row"><h3>' + esc(w.name_cn) + ' · ' + pct(w.probability, 1) + '</h3><span class="small">STGCN 9 成员平均</span></div>' + probabilityRows(w.probabilities, res.class_names) + '</div>' +
    riskBlock(pseudoRisk, '窗口提示危险分（演示）') + '</div>';
}

function syncWindowButtons() {
  const nodes = document.querySelectorAll('#detailPanel [data-window-index]');
  nodes.forEach((b) => {
    const on = Number(b.dataset.windowIndex) === state.selectedWindowIndex;
    b.classList.toggle('is-active', on);
    b.setAttribute('aria-pressed', on ? 'true' : 'false');
  });
}

function selectWindow(index, seek) {
  const res = state.result;
  if (!res || res.mode !== 'video') return;
  const w = res.video.window_predictions[index];
  if (!w) return;
  state.selectedWindowIndex = index;
  state.selectedTrack = w.track_id;
  if (state.video && !state.video.paused) state.video.pause();
  updateWindowDetail(res);
  syncWindowButtons();
  setFrame(w.window_end_frame, seek !== false);
}

function setFrame(index, seek) {
  const res = state.result;
  if (!res || res.mode !== 'video') return;
  const n = Math.max(1, res.video.frame_count || res.video.frames.length || 1);
  index = Math.max(0, Math.min(n - 1, Math.round(Number(index) || 0)));
  state.currentFrame = index;
  const range = $('frameRange');
  if (range) { range.max = String(Math.max(0, n - 1)); range.value = String(index); }
  const label = $('frameLabel');
  if (label) label.textContent = '帧 ' + index + ' / ' + Math.max(0, n - 1);
  const box = $('currentFrameBox');
  if (box) box.innerHTML = frameBoxHtml(res, index);
  drawVideoFrame(index);
  if (seek) {
    const v = state.video;
    const fps = state.videoFps || 8;
    if (v && v.readyState >= 1) {
      const t = (index + 0.25) / fps;
      const maxT = v.duration && Number.isFinite(v.duration) ? Math.max(0, v.duration - 0.005) : t;
      v.currentTime = Math.min(Math.max(0, t), maxT);
    }
  }
}

function drawVideoFrame(index) {
  const canvas = $('videoCanvas');
  const res = state.result;
  if (!canvas || !res || res.mode !== 'video') return;
  const frames = res.video.frames || [];
  const fr = frames[index];
  const ctx = canvas.getContext('2d');
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (!fr) return;
  const scale = canvas.width / Math.max(1, Number(res.input.width) || canvas.width);
  const ps = fr.persons || [];
  const order = ps.map((_, i) => i).filter((i) => ps[i].track_id !== state.selectedTrack);
  const selectedIdx = ps.findIndex((p) => p.track_id === state.selectedTrack);
  if (selectedIdx >= 0) order.push(selectedIdx);
  for (const i of order) {
    const p = ps[i];
    const sel = p.track_id === state.selectedTrack;
    drawPerson(ctx, p, res, scale, {color: trackColor(p.track_id), selected: sel});
  }
}

function syncFromClock() {
  const v = state.video;
  if (!v) return;
  const fps = state.videoFps || 8;
  const n = Math.max(1, state.result.video.frame_count || state.result.video.frames.length || 1);
  const idx = Math.max(0, Math.min(n - 1, Math.floor(v.currentTime * fps + 0.0001)));
  if (idx !== state.currentFrame) setFrame(idx, false);
}

function rafLoop() {
  const v = state.video;
  if (!v) return;
  syncFromClock();
  if (!v.paused && !v.ended) state.rafId = requestAnimationFrame(rafLoop);
  else state.rafId = null;
}

function updatePlayButton() {
  const v = state.video, btn = $('togglePlay');
  if (v && btn) btn.textContent = v.paused ? '▶ 播放' : '❚❚ 暂停';
}

function setupVideo(res, token) {
  const v = $('videoPlayer');
  const canvas = $('videoCanvas');
  if (!v || !canvas) return;
  state.video = v;
  state.videoCanvas = canvas;
  const fps = Number(res.video.fps || res.input.fps || 8);
  state.videoFps = Number.isFinite(fps) && fps > 0 ? fps : 8;
  state.currentFrame = 0;

  renderVideoDetail(res);
  const initial = chooseInitialWindow(res);
  state.selectedWindowIndex = initial;
  state.selectedTrack = initial == null ? null : res.video.window_predictions[initial].track_id;
  if (initial != null) updateWindowDetail(res); else updateWindowDetail(res);
  const startFrame = initial == null ? 0 : res.video.window_predictions[initial].window_end_frame;
  canvas.width = Math.max(1, Number(res.input.width) || 1);
  canvas.height = Math.max(1, Number(res.input.height) || 1);

  v.addEventListener('loadedmetadata', () => {
    if (token !== state.token) return;
    if (v.videoWidth) canvas.width = v.videoWidth;
    if (v.videoHeight) canvas.height = v.videoHeight;
    setFrame(startFrame, true);
  });
  v.addEventListener('timeupdate', () => { if (token === state.token) syncFromClock(); });
  v.addEventListener('seeked', () => { if (token === state.token) syncFromClock(); });
  v.addEventListener('play', () => { updatePlayButton(); if (state.rafId) cancelAnimationFrame(state.rafId); state.rafId = requestAnimationFrame(rafLoop); });
  v.addEventListener('pause', () => { updatePlayButton(); if (state.rafId) { cancelAnimationFrame(state.rafId); state.rafId = null; } });
  v.addEventListener('ended', () => { updatePlayButton(); });
  v.addEventListener('error', () => { if (token === state.token) setError('浏览器无法解码这个视频。请试用 H.264 MP4，或查看后端是否返回了结果。'); });

  $('togglePlay').addEventListener('click', () => {
    if (v.paused) v.play().catch((err) => setError('无法播放：' + err.message));
    else v.pause();
  });
  $('prevFrame').addEventListener('click', () => { v.pause(); setFrame(state.currentFrame - 1, true); });
  $('nextFrame').addEventListener('click', () => { v.pause(); setFrame(state.currentFrame + 1, true); });
  $('frameRange').addEventListener('input', (ev) => { v.pause(); setFrame(Number(ev.target.value), true); });

  v.src = state.objectUrl;
  setFrame(startFrame, false);
  updatePlayButton();
  syncWindowButtons();
}

function onDetailClick(ev) {
  const pBtn = ev.target.closest ? ev.target.closest('[data-photo-person]') : null;
  if (pBtn && state.result && state.result.mode === 'photo') {
    state.selectedPerson = Number(pBtn.dataset.photoPerson);
    renderPhotoDetail(state.result);
    drawPhoto();
    return;
  }
  const wBtn = ev.target.closest ? ev.target.closest('[data-window-index]') : null;
  if (wBtn && state.result && state.result.mode === 'video') {
    selectWindow(Number(wBtn.dataset.windowIndex), true);
  }
}

/* ---------- technical panels and raw JSON ---------------------------------------- */

function renderTechnical(res) {
  const entries = Object.entries(res.timings_ms || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
  const total = Number(res.timings_ms_total) || 0;
  const timingRows = entries.length ? entries.map(([k, v]) => {
    const width = total > 0 ? Math.max(0.8, Math.min(100, Number(v) / total * 100)) : 0.8;
    return '<div class="timing-row"><span>' + esc(TIMING_LABEL[k] || k) + '</span><div class="timing-track"><i style="width:' + width.toFixed(1) + '%"></i></div><b>' + esc(fmtMs(v)) + '</b></div>';
  }).join('') : '<p class="empty-note">没有耗时数据。</p>';
  const perf = res.performance || {};
  const perfRows = [];
  perfRows.push(['端到端 wall', fmtMs(perf.wall_ms)]);
  if (perf.frames != null) perfRows.push(['解码帧数', String(perf.frames)]);
  if (perf.fps_end_to_end != null) perfRows.push(['端到端 FPS', Number(perf.fps_end_to_end).toFixed(2) + ' 帧/秒']);
  if (perf.mean_ms_per_frame != null) perfRows.push(['平均每帧', fmtMs(perf.mean_ms_per_frame)]);
  if (perf.gpu_peak_allocated_mib != null) perfRows.push(['GPU 峰值 allocated', Number(perf.gpu_peak_allocated_mib).toFixed(2) + ' MiB']);
  if (perf.gpu_peak_reserved_mib != null) perfRows.push(['GPU 峰值 reserved', Number(perf.gpu_peak_reserved_mib).toFixed(2) + ' MiB']);
  perfRows.push(['推理设备', res.device_name || res.device || '—']);
  const perfHtml = perfRows.map((r) => '<div class="perf-row"><span>' + esc(r[0]) + '</span><b>' + esc(r[1]) + '</b></div>').join('');
  const notes = (res.mode === 'video' ? (res.video && res.video.notes) || [] : (res.photo && res.photo.notes) || []);
  if (res.mode === 'video' && res.input && res.input.fps_note) notes.push(res.input.fps_note);
  const notesHtml = notes.map((s) => '<li>' + esc(s) + '</li>').join('');
  const memo = perf.memory_note ? '<p class="tech-note">' + esc(perf.memory_note) + '</p>' : '';
  return [
    '<div class="telemetry-grid">',
    '  <section class="panel tech-panel">',
    '    <div class="label-row"><div><p class="eyebrow">LATENCY</p><h3>耗时分解</h3></div><span class="tech-total">' + esc(fmtMs(res.timings_ms_total)) + '</span></div>',
    '    <div class="timing-list">' + timingRows + '</div>',
    '    <p class="tech-note">按本次请求实测，包含必要的 CUDA 同步；其他 GPU 负载下会变化。端到端 FPS 是解码帧数 ÷ 墙钟秒数，不等于模型吞吐。</p>',
    '  </section>',
    '  <section class="panel tech-panel">',
    '    <div class="label-row"><div><p class="eyebrow">RUNTIME</p><h3>运行信息</h3></div></div>',
    '    <div class="perf-list">' + perfHtml + '</div>',
    memo,
    notesHtml ? '<details class="notes-details"><summary>输入与时序说明</summary><ul class="notes-list">' + notesHtml + '</ul></details>' : '',
    '  </section>',
    '</div>'
  ].join('\n');
}

function rawMarkup() {
  return '<details class="panel raw-panel"><summary><span><strong>API 原始 JSON</strong> <small>miner-demo-1.0</small></span><span class="small">点击展开</span></summary><pre id="rawJson"></pre></details>';
}

/* ---------- result assembly ------------------------------------------------------- */

function showResult(res, token) {
  state.result = res;
  state.selectedPerson = 0;
  state.selectedWindowIndex = null;
  state.selectedTrack = null;
  state.currentFrame = 0;
  const isPhoto = res.mode === 'photo';
  const markup = renderSummary(res) + (isPhoto ? photoMarkup(res) : videoMarkup(res)) + renderTechnical(res) + rawMarkup();
  const area = $('resultArea');
  area.innerHTML = markup;
  const raw = $('rawJson'); if (raw) raw.textContent = JSON.stringify(res, null, 2);
  area.hidden = false;
  const detail = $('detailPanel'); if (detail) detail.addEventListener('click', onDetailClick);
  if (isPhoto) {
    renderPhotoDetail(res);
    setupPhoto(res, token);
  } else {
    setupVideo(res, token);
  }
  try { area.scrollIntoView({behavior: 'smooth', block: 'start'}); } catch (err) {}
}

/* ---------- wiring ---------------------------------------------------------------- */

function init() {
  document.querySelectorAll('.mode-tab').forEach((btn) => btn.addEventListener('click', () => setMode(btn.dataset.mode)));
  $('fileInput').addEventListener('change', (ev) => chooseFile(ev.target.files && ev.target.files[0]));
  $('analyzeBtn').addEventListener('click', startAnalyze);
  $('clearBtn').addEventListener('click', () => { if (state.busy) resetAll(); else { resetAll(); setMode(state.mode); } });
  const dz = $('dropZone');
  ['dragenter', 'dragover'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add('is-dragging'); }));
  ['dragleave', 'drop'].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove('is-dragging'); }));
  dz.addEventListener('drop', (e) => { chooseFile(e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]); });
  window.addEventListener('keydown', (e) => { if (e.key === 'Escape' && state.busy) resetAll(); });
  state.mode = null; // force initial setMode to apply accept attribute and labels
  setMode('photo');
  refreshHealth();
  loadModelCard();
}

if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
else init();
