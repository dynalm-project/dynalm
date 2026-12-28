// DynaLM Studio: chat with the model and watch the server, from the server itself.
// Data comes from this server only: GET /v1/status (polled) and
// POST /v1/chat/completions (streamed). Server text is always set as text, never as HTML.

const $ = (sel) => document.querySelector(sel);

// ---------------------------------------------------------------- icons
// The dynalm.in icon language: a 16-unit grid, 1.5 strokes, round caps and joins.
const ICONS = {
  home: '<path d="M2.5 7.2 8 2.5l5.5 4.7V13a.5.5 0 0 1-.5.5H10V9.5H6v4H3a.5.5 0 0 1-.5-.5z"/>',
  chat: '<path d="M3 3h10a.5.5 0 0 1 .5.5v7a.5.5 0 0 1-.5.5H7l-3 2.5V11H3a.5.5 0 0 1-.5-.5v-7A.5.5 0 0 1 3 3z"/><path d="M5.5 6h5M5.5 8.2h3"/>',
  pulse: '<path d="M1.5 8h3l1.5-4 3 8 1.5-4h4"/>',
  plug: '<path d="M6 1.8v3.2M10 1.8v3.2M4 5h8v2a4 4 0 0 1-8 0zM8 11v3.2"/>',
  settings: '<circle cx="8" cy="8" r="2"/><path d="M8 1.5v1.8M8 12.7v1.8M14.5 8h-1.8M3.3 8H1.5M12.6 3.4l-1.3 1.3M4.7 11.3l-1.3 1.3M12.6 12.6l-1.3-1.3M4.7 4.7 3.4 3.4"/>',
  chip: '<rect x="4" y="4" width="8" height="8" rx="1.2"/><path d="M6.5 1.5V4M9.5 1.5V4M6.5 12v2.5M9.5 12v2.5M1.5 6.5H4M1.5 9.5H4M12 6.5h2.5M12 9.5h2.5"/>',
  list: '<path d="M6 4h7.5M6 8h7.5M6 12h7.5M2.5 4h.01M2.5 8h.01M2.5 12h.01"/>',
  box: '<path d="M14 5 8 2 2 5l6 3 6-3zM2 5v6l6 3 6-3V5M8 8v6"/>',
  gauge: '<path d="M2.5 12a6 6 0 1 1 11 0"/><path d="M8 9l2.8-2.8"/>',
  file: '<path d="M9.5 1.5H4a.5.5 0 0 0-.5.5v12a.5.5 0 0 0 .5.5h8a.5.5 0 0 0 .5-.5V4.5z"/><path d="M9.5 1.5v3h3M5.5 8.5h5M5.5 11h3"/>',
  trash: '<path d="M2.5 4.5h11M6 4.5v-2h4v2M4 4.5l.7 9h6.6l.7-9"/>',
  arrow: '<path d="M3 8h9M8.5 4.5 12 8l-3.5 3.5"/>',
  copy: '<rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M10.5 3.5v-.5a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h.5"/>',
};
const svg = (name) => `<svg viewBox="0 0 16 16" aria-hidden="true" focusable="false">${ICONS[name] || ''}</svg>`;
const RAIL_ICON = { home: 'home', chat: 'chat', dashboard: 'pulse', models: 'box', benchmarks: 'gauge', api: 'plug' };
document.querySelectorAll('.rail-btn[data-view]').forEach((el) => { el.innerHTML = svg(RAIL_ICON[el.dataset.view]); });
$('#health').innerHTML = svg('chip');
$('#open-settings').innerHTML = svg('settings');
document.querySelectorAll('[data-icon]').forEach((el) => { el.innerHTML = svg(el.dataset.icon); });

// ---------------------------------------------------------------- small helpers
function el(tag, props = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'class') e.className = v;
    else if (k === 'text') e.textContent = v;
    else if (k.startsWith('on')) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v);
  }
  for (const c of children) if (c != null) e.append(c);
  return e;
}
const store = {
  get(k, d) { try { const v = localStorage.getItem(k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch { /* storage off: keep in memory only */ } },
};
const session = {
  get(k) { try { return sessionStorage.getItem(k) || ''; } catch { return ''; } },
  set(k, v) { try { sessionStorage.setItem(k, v); } catch { /* ignore */ } },
};
function fmtBytes(b) {
  if (!(b > 0)) return '0 B';
  const u = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.min(u.length - 1, Math.floor(Math.log(b) / Math.log(1024)));
  const v = b / 1024 ** i;
  return `${v >= 100 || i === 0 ? v.toFixed(0) : v.toFixed(1)} ${u[i]}`;
}
const fmtNum = (n) => (n == null ? '–' : Number(n).toLocaleString());
function fmtMs(ms) {
  if (!(ms > 0)) return '–';
  return ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${Math.round(ms)} ms`;
}
function fmtUptime(s) {
  if (s < 60) return `${s} s`;
  if (s < 3600) return `${Math.floor(s / 60)} min`;
  if (s < 86400) return `${Math.floor(s / 3600)} h ${Math.floor((s % 3600) / 60)} min`;
  return `${Math.floor(s / 86400)} d ${Math.floor((s % 86400) / 3600)} h`;
}
function toast(msg) {
  const t = $('#toast');
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 2600);
}
function authHeaders(extra = {}) {
  const key = session.get('dynalm.key');
  return key ? { ...extra, Authorization: `Bearer ${key}` } : extra;
}

// ---------------------------------------------------------------- routing
const TITLES = { home: 'Home', chat: 'Chat', dashboard: 'Dashboard', models: 'Models', benchmarks: 'Benchmarks', api: 'Connect an app' };
function route() {
  const view = (location.hash.slice(1) || 'home').split('/')[0];
  const name = TITLES[view] ? view : 'home';
  for (const v of Object.keys(TITLES)) $(`#view-${v}`).hidden = v !== name;
  document.querySelectorAll('.rail-btn[data-view]').forEach((b) => {
    b.classList.toggle('is-active', b.dataset.view === name);
    if (b.dataset.view === name) b.setAttribute('aria-current', 'page'); else b.removeAttribute('aria-current');
  });
  $('#title').textContent = TITLES[name];
  document.title = `${TITLES[name]} · DynaLM Studio`;
  if (name === 'chat') setTimeout(() => $('#prompt').focus(), 0);
  if (name === 'dashboard') renderDashboard();
  if (name === 'models') loadModels();
  if (name === 'benchmarks') renderBench();
}
addEventListener('hashchange', route);

// ---------------------------------------------------------------- status polling
const HISTORY = 120;
const state = { status: null, ok: false, tok: [], mem: [], rate: 0, last: null, authFailed: false };
let pollTimer = null;

async function poll() {
  try {
    const r = await fetch('/v1/status', { headers: authHeaders(), cache: 'no-store' });
    if (r.status === 401) {
      state.ok = false;
      if (!state.authFailed) { state.authFailed = true; toast('This server needs an API key: open Settings.'); }
      return updateHealth('API key needed');
    }
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    const s = await r.json();
    state.authFailed = false;
    state.status = s;
    state.ok = s.status === 'ok';
    const t = Date.now();
    // Tokens generated since the previous poll, per second (the engine's own figure needs a full busy second).
    if (state.last && t > state.last.t) state.rate = Math.max(0, (s.tokens.generated - state.last.n) / ((t - state.last.t) / 1000));
    state.last = { t, n: s.tokens.generated };
    state.tok.push([t, state.rate]);
    state.mem.push([t, s.memory.process_bytes / 1024 ** 3]);
    if (state.tok.length > HISTORY) state.tok.shift();
    if (state.mem.length > HISTORY) state.mem.shift();
    updateHealth(s.status === 'ok' ? 'Running' : 'Shutting down');
    renderHeader();
    renderHome();
    if (!$('#view-dashboard').hidden) renderDashboard();
    if (!$('#view-benchmarks').hidden && !bench.running) renderBench();
  } catch {
    state.ok = false;
    updateHealth('Not reachable');
  }
}
function startPolling() {
  clearInterval(pollTimer);
  poll();
  pollTimer = setInterval(poll, Number(store.get('dynalm.poll', 1000)));
}
function updateHealth(label) {
  const h = $('#health');
  h.classList.toggle('ok', state.ok);
  h.classList.toggle('bad', !state.ok);
  h.title = `Server: ${label}`;
  h.setAttribute('aria-label', `Server status: ${label}`);
}

function renderHeader() {
  const s = state.status;
  if (!s) return;
  $('#pill-model').textContent = `${s.model.id} · ${s.model.quantization}`;
  $('#pill-device').textContent = `${deviceShort(s.device.name)} · ${s.device.threads} threads`;
  $('#pill-device').title = s.device.name;
  $('#chip-model').textContent = s.model.id;
  $('#hero-version').textContent = `DynaLM ${s.version}`;
}

// "compiled/CPU/neon+qmm/..." -> "CPU": the device without its mode and kernel details.
function deviceShort(name) {
  const parts = name.split('/').filter((p) => p !== 'compiled');
  return parts[0] || name;
}

function renderHome() {
  const s = state.status;
  if (!s) return;
  const facts = [
    ['Model', `${s.model.name} (${s.model.quantization})`],
    ['Device', `${deviceShort(s.device.name)}, ${s.device.threads} threads`],
    ['Memory used', fmtBytes(s.memory.process_bytes)],
    ['Running for', fmtUptime(s.uptime_s)],
  ];
  $('#home-facts').replaceChildren(...facts.map(([k, v]) => el('div', { class: 'fact' }, el('span', { text: k }), el('b', { text: v, title: v }))));
}

// ---------------------------------------------------------------- dashboard
function tile(label, value, unit, sub) {
  return el('div', { class: 'tile' },
    el('div', { class: 'tile-label', text: label }),
    el('div', { class: 'tile-value' }, value, unit ? el('small', { text: unit }) : null),
    el('div', { class: 'tile-sub', text: sub || '' }));
}
function dl(rows) {
  return el('dl', { class: 'kv' }, ...rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', { text: v })]));
}
function meter(frac, label) {
  const bar = el('i');
  bar.style.width = `${Math.max(0, Math.min(1, frac)) * 100}%`;
  return el('div', { class: 'meter', role: 'meter', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round(frac * 100)), 'aria-label': label }, bar);
}

function renderDashboard() {
  const s = state.status;
  if (!s) return;
  const r = s.requests;
  const tok = state.rate;
  $('#tiles').replaceChildren(
    tile('Generation speed', tok > 0 ? tok.toFixed(1) : '0', 'tok/s', `${fmtNum(s.tokens.generated)} tokens generated so far`),
    tile('Requests now', String(r.active), `of ${r.max_active}`, `${r.running} running · ${r.waiting} waiting`),
    tile('First token', s.latency_ms.ttft.count ? fmtMs(s.latency_ms.ttft.mean) : '–', '', s.latency_ms.ttft.count ? `average of ${fmtNum(s.latency_ms.ttft.count)} request${s.latency_ms.ttft.count === 1 ? '' : 's'}` : 'no requests yet'),
    tile('Memory used', fmtBytes(s.memory.process_bytes), '', `peak ${fmtBytes(s.memory.process_peak_bytes)} · ${fmtBytes(s.memory.system_total_bytes)} RAM`),
  );

  lineChart($('#chart-tok'), state.tok, { unit: 'tok/s', digits: 1 });
  lineChart($('#chart-mem'), state.mem, { unit: 'GB', digits: 2 });

  const kv = s.kv_cache;
  const kvFrac = kv.total_blocks ? kv.used_blocks / kv.total_blocks : 0;
  $('#p-kv').replaceChildren(
    meter(kvFrac, 'KV cache in use'),
    dl([
      ['In use', `${Math.round(kvFrac * 100)}% (${fmtNum(kv.used_blocks)} of ${fmtNum(kv.total_blocks)} blocks)`],
      ['Holds up to', `${fmtNum(kv.capacity_tokens)} tokens`],
      ['Size', fmtBytes(kv.bytes)],
      ['Prompt reuse', `${Math.round((kv.prefix_hit_rate || 0) * 100)}%`],
    ]));
  $('#p-req').replaceChildren(dl([
    ['Total', fmtNum(r.total)],
    ['Failed', fmtNum(r.failed)],
    ['Cancelled', fmtNum(r.cancelled)],
    ['Refused (busy)', fmtNum(r.rejected)],
    ['Tokens generated', fmtNum(s.tokens.generated)],
    ['Prompt tokens', fmtNum(s.tokens.prompt)],
  ]));
  const L = s.latency_ms;
  // Averages are exact; p95 comes from histogram buckets (approximate), so it shows from 20 requests on.
  const p95 = (h) => (h.count >= 20 ? `about ${fmtMs(h.p95)}` : '–');
  $('#p-lat').replaceChildren(dl([
    ['First token, average', fmtMs(L.ttft.mean)],
    ['First token, slowest 5%', p95(L.ttft)],
    ['Per output token, average', fmtMs(L.per_token.mean)],
    ['Whole request, average', fmtMs(L.request.mean)],
    ['Whole request, slowest 5%', p95(L.request)],
  ]));

  const ex = s.experts;
  $('#panel-experts').hidden = !ex;
  if (ex) {
    const total = ex.hits + ex.misses;
    const hit = total ? ex.hits / total : 0;
    $('#p-exp').replaceChildren(
      meter(hit, 'Experts already in RAM'),
      dl([
        ['Already in RAM when needed', `${(hit * 100).toFixed(1)}%`],
        ['Expert cache', fmtBytes(ex.cache_bytes)],
        ['Read from disk', fmtBytes(ex.bytes_read)],
        ['Guessed ahead and used', ex.prefetched ? `${Math.round((ex.prefetch_used / ex.prefetched) * 100)}%` : '–'],
        ['Time spent waiting for disk', fmtMs(ex.wait_ms)],
      ]));
  }
  const m = s.model;
  $('#p-model').replaceChildren(dl([
    ['Model', m.name],
    ['Architecture', m.architecture],
    ['Quantization', m.quantization],
    ['Layers', fmtNum(m.layers)],
    ['Trained context', `${fmtNum(m.context_length)} tokens`],
    ['Weights', fmtBytes(m.weight_bytes)],
    ['Device', `${s.device.name}, ${s.device.threads} threads`],
    ['DynaLM', s.version],
    ['Running for', fmtUptime(s.uptime_s)],
  ]));
}

// One series per chart: the panel title names it, so there is no legend.
function lineChart(host, points, { unit, digits }) {
  const W = host.clientWidth || 600, H = host.clientHeight || 180;
  const pad = { l: 40, r: 10, t: 10, b: 22 };
  host.replaceChildren();
  if (points.length < 2) {
    host.append(el('div', { class: 'chart-empty', text: 'Collecting data…' }));
    return;
  }
  const t0 = points[0][0], t1 = points[points.length - 1][0];
  const maxV = Math.max(...points.map((p) => p[1]));
  const top = niceMax(maxV);
  const x = (t) => pad.l + ((t - t0) / Math.max(1, t1 - t0)) * (W - pad.l - pad.r);
  const y = (v) => pad.t + (1 - v / top) * (H - pad.t - pad.b);
  const axisDigits = top >= 30 ? 0 : top >= 3 ? 1 : 2;
  const ns = 'http://www.w3.org/2000/svg';
  const s = document.createElementNS(ns, 'svg');
  s.setAttribute('viewBox', `0 0 ${W} ${H}`);
  s.setAttribute('role', 'img');
  const last = points[points.length - 1][1];
  s.setAttribute('aria-label', `Now ${last.toFixed(digits)} ${unit}, highest ${maxV.toFixed(digits)} ${unit} in the last ${Math.round((t1 - t0) / 1000)} seconds`);
  const add = (tag, attrs, text) => {
    const n = document.createElementNS(ns, tag);
    for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
    if (text != null) n.textContent = text;
    s.append(n);
    return n;
  };
  for (let i = 0; i <= 3; i++) {
    const v = (top * i) / 3, yy = y(v);
    add('line', { class: 'grid-line', x1: pad.l, x2: W - pad.r, y1: yy, y2: yy });
    add('text', { class: 'axis-text', x: pad.l - 6, y: yy + 4, 'text-anchor': 'end' }, v.toFixed(axisDigits));
  }
  add('text', { class: 'axis-text', x: pad.l, y: H - 4 }, `${Math.round((t1 - t0) / 1000)} s ago`);
  add('text', { class: 'axis-text', x: W - pad.r, y: H - 4, 'text-anchor': 'end' }, 'now');
  const d = points.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`).join('');
  add('path', { class: 'area', d: `${d}L${x(t1).toFixed(1)},${y(0)}L${x(t0).toFixed(1)},${y(0)}Z` });
  add('path', { class: 'series', d });
  const cross = add('line', { class: 'cross', y1: pad.t, y2: H - pad.b, visibility: 'hidden' });
  const dot = add('circle', { class: 'dot', r: 4.5, visibility: 'hidden' });
  host.append(s);
  const tip = el('div', { class: 'chart-tip', hidden: '' });
  host.append(tip);
  // Crosshair: the nearest sample to the pointer.
  host.onpointermove = (ev) => {
    const rect = s.getBoundingClientRect();
    const px = ((ev.clientX - rect.left) / rect.width) * W;
    let best = 0;
    for (let i = 1; i < points.length; i++) if (Math.abs(x(points[i][0]) - px) < Math.abs(x(points[best][0]) - px)) best = i;
    const [t, v] = points[best];
    cross.setAttribute('x1', x(t)); cross.setAttribute('x2', x(t)); cross.setAttribute('visibility', 'visible');
    dot.setAttribute('cx', x(t)); dot.setAttribute('cy', y(v)); dot.setAttribute('visibility', 'visible');
    tip.hidden = false;
    tip.textContent = `${v.toFixed(digits)} ${unit} · ${Math.round((t1 - t) / 1000)} s ago`;
    tip.style.left = `${(x(t) / W) * 100}%`;
  };
  host.onpointerleave = () => { cross.setAttribute('visibility', 'hidden'); dot.setAttribute('visibility', 'hidden'); tip.hidden = true; };
}
function niceMax(v) {
  if (!(v > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(v));
  for (const m of [1, 1.5, 2, 3, 5, 7.5, 10]) if (v <= m * p) return m * p;
  return 10 * p;
}
addEventListener('resize', () => { if (!$('#view-dashboard').hidden) renderDashboard(); });

// ---------------------------------------------------------------- chat
const chat = {
  convs: store.get('dynalm.convs', []),
  current: null,
  abort: null,
};
const opts = store.get('dynalm.chatopts', { system: '', temperature: 0.7, top_p: 0.95, max_tokens: 1024 });

function saveConvs() { store.set('dynalm.convs', chat.convs.slice(0, 100)); }
function newConv() {
  const c = { id: `c${Date.now().toString(36)}`, title: 'New chat', messages: [] };
  chat.convs.unshift(c);
  chat.current = c;
  saveConvs();
  renderConvs();
  renderMessages();
}
function renderConvs() {
  const items = chat.convs.map((c) => {
    const del = el('button', { class: 'conv-del', type: 'button', 'aria-label': `Delete ${c.title}`, title: 'Delete' });
    del.innerHTML = svg('trash');
    del.addEventListener('click', (ev) => {
      ev.stopPropagation();
      chat.convs = chat.convs.filter((x) => x !== c);
      if (chat.current === c) chat.current = chat.convs[0] || null;
      saveConvs();
      renderConvs();
      renderMessages();
    });
    const li = el('li', { class: `conv${c === chat.current ? ' is-active' : ''}`, tabindex: '0', onclick: () => select(c),
      onkeydown: (ev) => { if (ev.key === 'Enter') select(c); } }, el('span', { class: 'conv-title', text: c.title }), del);
    return li;
  });
  $('#conv-list').replaceChildren(...items);
}
function select(c) {
  if (chat.abort) return toast('Wait for the answer to finish, or stop it.');
  chat.current = c;
  renderConvs();
  renderMessages();
}

// Text with ``` code fences, after the thinking of reasoning models: the server's
// reasoning_content, or a leading <think> block (chats saved before reasoning_content).
function renderBody(container, text, streaming, reasoning = '') {
  container.replaceChildren();
  let rest = text;
  let thought = null;
  if (reasoning) {
    thought = { text: reasoning, done: !streaming || text !== '' };
  } else {
    const think = rest.match(/^\s*<think>([\s\S]*?)(<\/think>|$)/);
    if (think) {
      thought = { text: think[1].trim(), done: think[2] === '</think>' };
      rest = rest.slice(think[0].length).replace(/^\s+/, '');
    }
  }
  if (thought) {
    const det = el('details', { class: 'msg-think' }, el('summary', { text: thought.done ? 'Thought process' : 'Thinking…' }), el('div', { text: thought.text }));
    if (!thought.done) det.open = true;
    container.append(det);
  }
  const body = el('div', { class: `msg-body${streaming ? ' cursor' : ''}` });
  const parts = rest.split('```');
  parts.forEach((p, i) => {
    if (i % 2 === 1) {
      const code = p.replace(/^[^\n]*\n/, '');
      body.append(el('pre', {}, el('code', { text: code })));
    } else if (p) {
      body.append(document.createTextNode(p));
    }
  });
  container.append(body);
}

function messageNode(m, streaming = false) {
  const who = m.role === 'user' ? 'You' : 'Model';
  const content = el('div');
  if (m.role === 'user') content.append(el('div', { class: 'msg-body', text: m.content }));
  else renderBody(content, m.content, streaming, m.reasoning);
  const node = el('li', { class: `msg msg-${m.role}` }, el('div', { class: 'msg-who', text: who }), content);
  if (m.error) node.append(el('div', { class: 'msg-stats msg-error', text: m.error }));
  else if (m.stats) node.append(el('div', { class: 'msg-stats', text: m.stats }));
  return node;
}
function renderMessages() {
  const msgs = chat.current ? chat.current.messages : [];
  $('#chat-empty').hidden = msgs.length > 0;
  $('#messages').replaceChildren(...msgs.map((m) => messageNode(m)));
  scrollChat();
}
function scrollChat() { const sc = $('#chat-scroll'); sc.scrollTop = sc.scrollHeight; }

async function send(text) {
  if (!chat.current) newConv();
  const conv = chat.current;
  conv.messages.push({ role: 'user', content: text });
  if (conv.title === 'New chat') conv.title = text.slice(0, 60);
  const answer = { role: 'assistant', content: '' };
  conv.messages.push(answer);
  saveConvs();
  renderConvs();
  renderMessages();
  const node = $('#messages').lastElementChild;
  const content = node.children[1];

  const history = conv.messages.slice(0, -1).filter((m) => !m.error).map(({ role, content }) => ({ role, content }));
  if (opts.system.trim()) history.unshift({ role: 'system', content: opts.system.trim() });
  const body = {
    model: state.status ? state.status.model.id : undefined,
    messages: history,
    stream: true,
    stream_options: { include_usage: true },
    temperature: Number(opts.temperature),
    top_p: Number(opts.top_p),
    max_tokens: Number(opts.max_tokens) || 1024,
  };

  setBusy(true);
  chat.abort = new AbortController();
  const t0 = performance.now();
  let tFirst = 0, usage = null, finish = '';
  try {
    const r = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: authHeaders({ 'Content-Type': 'application/json' }),
      body: JSON.stringify(body),
      signal: chat.abort.signal,
    });
    if (!r.ok) {
      let msg = `HTTP ${r.status}`;
      try { msg = (await r.json()).error.message || msg; } catch { /* not JSON */ }
      throw new Error(r.status === 401 ? 'This server needs an API key: open Settings.' : msg);
    }
    const reader = r.body.getReader();
    const dec = new TextDecoder();
    let buf = '';
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += dec.decode(value, { stream: true });
      let cut;
      while ((cut = buf.indexOf('\n\n')) >= 0) {
        const evt = buf.slice(0, cut);
        buf = buf.slice(cut + 2);
        for (const line of evt.split('\n')) {
          if (!line.startsWith('data:')) continue;
          const data = line.slice(5).trim();
          if (data === '[DONE]') continue;
          let j;
          try { j = JSON.parse(data); } catch { continue; }
          if (j.error) throw new Error(j.error.message || 'error');
          if (j.usage) usage = j.usage;
          const ch = j.choices && j.choices[0];
          if (ch) {
            const delta = ch.delta && ch.delta.content;
            const thinking = ch.delta && ch.delta.reasoning_content;
            if (delta || thinking) {
              if (!tFirst) tFirst = performance.now();
              if (thinking) answer.reasoning = (answer.reasoning || '') + thinking;
              if (delta) answer.content += delta;
              renderBody(content, answer.content, true, answer.reasoning);
              scrollChat();
            }
            if (ch.finish_reason) finish = ch.finish_reason;
          }
        }
      }
    }
    const t1 = performance.now();
    const n = usage ? usage.completion_tokens : 0;
    const genS = tFirst ? (t1 - tFirst) / 1000 : 0;
    const parts = [];
    if (n) parts.push(`${n} tokens`);
    if (n > 1 && genS > 0) parts.push(`${((n - 1) / genS).toFixed(1)} tok/s`);
    if (tFirst) parts.push(`first token ${fmtMs(tFirst - t0)}`);
    if (finish === 'length') parts.push('stopped at max tokens');
    answer.stats = parts.join(' · ');
  } catch (e) {
    if (e.name === 'AbortError') answer.stats = 'Stopped';
    else answer.error = e.message || 'Request failed';
  } finally {
    chat.abort = null;
    setBusy(false);
    saveConvs();
    const fresh = messageNode(answer);
    node.replaceWith(fresh);
    scrollChat();
    poll();
  }
}
function setBusy(busy) {
  const b = $('#send');
  b.textContent = busy ? 'Stop' : 'Send';
  b.classList.toggle('btn-primary', !busy);
  b.classList.toggle('btn-stop', busy);
  $('#composer-note').textContent = busy ? 'Generating on this computer…' : '';
}

$('#composer').addEventListener('submit', (ev) => {
  ev.preventDefault();
  if (chat.abort) { chat.abort.abort(); return; }
  const p = $('#prompt');
  const text = p.value.trim();
  if (!text) return;
  p.value = '';
  autosize();
  send(text);
});
$('#prompt').addEventListener('keydown', (ev) => {
  if (ev.key === 'Enter' && !ev.shiftKey && !ev.isComposing) { ev.preventDefault(); $('#composer').requestSubmit(); }
});
function autosize() { const p = $('#prompt'); p.style.height = 'auto'; p.style.height = `${Math.min(240, p.scrollHeight)}px`; }
$('#prompt').addEventListener('input', autosize);
$('#new-chat').addEventListener('click', () => { if (chat.abort) return toast('Wait for the answer to finish, or stop it.'); newConv(); $('#prompt').focus(); });

function bindOpts() {
  const sys = $('#opt-system'), temp = $('#opt-temp'), topp = $('#opt-topp'), max = $('#opt-max');
  sys.value = opts.system; temp.value = opts.temperature; topp.value = opts.top_p; max.value = opts.max_tokens;
  const show = () => {
    $('#opt-temp-v').textContent = Number(temp.value).toFixed(2);
    $('#opt-topp-v').textContent = Number(topp.value).toFixed(2);
    $('#chip-temp').textContent = `temperature ${Number(temp.value).toFixed(2)}`;
  };
  const save = () => {
    opts.system = sys.value; opts.temperature = Number(temp.value); opts.top_p = Number(topp.value);
    opts.max_tokens = Math.max(1, Math.min(32768, Number(max.value) || 1024));
    store.set('dynalm.chatopts', opts);
    show();
  };
  for (const e of [sys, temp, topp, max]) e.addEventListener('input', save);
  show();
}

// ---------------------------------------------------------------- models
async function loadModels() {
  let m;
  try {
    const r = await fetch('/v1/studio/models', { headers: authHeaders(), cache: 'no-store' });
    if (!r.ok) throw new Error(r.status === 401 ? 'This server needs an API key: open Settings.' : `HTTP ${r.status}`);
    m = await r.json();
  } catch (e) {
    $('#models-local').replaceChildren(el('tr', { class: 'empty-row' }, el('td', { text: e.message })));
    return;
  }
  const copyBtn = (cmd) => el('button', { class: 'copy-cmd', type: 'button', title: 'Copy', text: cmd,
    onclick: async () => { try { await navigator.clipboard.writeText(cmd); toast('Copied'); } catch { toast('Copy failed: select the text instead'); } } });
  const head = (...cols) => el('tr', {}, ...cols.map(([t, cls]) => el('th', { text: t, class: cls || '' })));

  const rows = m.local.map((f) => {
    const ref = f.name || f.file;
    return el('tr', {},
      el('td', {}, el('div', { class: 'strong', text: f.name || f.file }), f.name ? el('div', { class: 'muted small', text: f.file }) : null),
      el('td', { class: 'num', text: fmtBytes(f.size_bytes) }),
      el('td', {}, f.running ? el('span', { class: 'tag tag-run', text: 'Running' }) : copyBtn(`dynalm serve ${ref}`)));
  });
  $('#models-local').replaceChildren(head(['Model'], ['Size', 'num'], ['']),
    ...(rows.length ? rows : [el('tr', { class: 'empty-row' }, el('td', { colspan: '3', text: 'No models in the model store yet.' }))]));
  $('#models-note').textContent = rows.length ? 'Models in the model store (~/.dynalm/models, or DYNALM_MODELS_DIR) and ./models. To run another one, stop this server and start it with the command shown.' : '';

  $('#models-catalog').replaceChildren(head(['Name'], ['About'], ['Size', 'num'], ['']),
    ...m.catalog.map((c) => el('tr', {},
      el('td', {}, el('code', { text: c.name })),
      el('td', { text: c.note }),
      el('td', { class: 'num', text: fmtBytes(c.size_bytes) }),
      el('td', {}, c.downloaded ? el('span', { class: 'tag tag-have', text: 'Downloaded' }) : copyBtn(`dynalm pull ${c.name}`)))));
}

// ---------------------------------------------------------------- benchmarks
// A fixed workload, so runs compare: the same prompt, 128 output tokens (end of text ignored),
// greedy, 1 user and then 4 users at once. A short warm-up request is not counted.
const BENCH_PROMPT = 'The history of computing is a story of machines that became smaller, faster and more personal. ' +
  'Early computers filled rooms and needed teams to run them; later, minicomputers served departments, and personal ' +
  'computers brought computing to homes and schools. Phones then put a computer in every pocket. Today, language ' +
  'models can run on a laptop without a network connection. Write a detailed essay about what this change means for ' +
  'privacy, education and work, with examples from the past and ideas for the future.';
const BENCH_OUT = 128;
const bench = { runs: store.get('dynalm.bench', []), running: false, fresh: null };

async function benchRequest(maxTokens) {
  const t0 = performance.now();
  let tFirst = 0, usage = null;
  const r = await fetch('/v1/completions', {
    method: 'POST',
    headers: authHeaders({ 'Content-Type': 'application/json' }),
    body: JSON.stringify({ prompt: BENCH_PROMPT, max_tokens: maxTokens, temperature: 0, ignore_eos: true,
      stream: true, stream_options: { include_usage: true } }),
  });
  if (!r.ok) {
    let msg = `HTTP ${r.status}`;
    try { msg = (await r.json()).error.message || msg; } catch { /* not JSON */ }
    throw new Error(msg);
  }
  const reader = r.body.getReader();
  const dec = new TextDecoder();
  let buf = '';
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buf += dec.decode(value, { stream: true });
    let cut;
    while ((cut = buf.indexOf('\n\n')) >= 0) {
      const evt = buf.slice(0, cut);
      buf = buf.slice(cut + 2);
      for (const line of evt.split('\n')) {
        if (!line.startsWith('data:')) continue;
        const data = line.slice(5).trim();
        if (data === '[DONE]') continue;
        let j;
        try { j = JSON.parse(data); } catch { continue; }
        if (j.error) throw new Error(j.error.message || 'error');
        if (j.usage) usage = j.usage;
        if (!tFirst && j.choices && j.choices[0] && j.choices[0].text) tFirst = performance.now();
      }
    }
  }
  const t1 = performance.now();
  const n = usage ? usage.completion_tokens : 0;
  return { ttft: tFirst - t0, total: t1 - t0, tokens: n, prompt: usage ? usage.prompt_tokens : 0,
           speed: n > 1 && t1 > tFirst ? (n - 1) / ((t1 - tFirst) / 1000) : 0 };
}

async function benchRound(users) {
  const t0 = performance.now();
  const res = await Promise.all(Array.from({ length: users }, () => benchRequest(BENCH_OUT)));
  const wall = (performance.now() - t0) / 1000;
  const avg = (k) => res.reduce((a, r) => a + r[k], 0) / res.length;
  return { users, ttft: avg('ttft'), speed: avg('speed'), total: res.reduce((a, r) => a + r.tokens, 0) / wall,
           prompt: res[0].prompt, tokens: res[0].tokens };
}

async function runBench() {
  if (bench.running) return;
  const s = state.status;
  bench.running = true;
  $('#bench-start').disabled = true;
  const progress = $('#bench-progress');
  try {
    progress.textContent = 'Warming up…';
    await benchRequest(8);
    progress.textContent = '1 user…';
    const one = await benchRound(1);
    progress.textContent = '4 users at once…';
    const four = await benchRound(4);
    const run = {
      id: Date.now(), date: new Date().toISOString(),
      model: s ? s.model.id : '', quant: s ? s.model.quantization : '',
      device: s ? `${deviceShort(s.device.name)}, ${s.device.threads} threads` : '',
      version: s ? s.version : '', prompt: one.prompt, out: one.tokens, one, four,
    };
    bench.runs.unshift(run);
    bench.runs = bench.runs.slice(0, 50);
    bench.fresh = run.id;
    store.set('dynalm.bench', bench.runs);
    progress.textContent = 'Done';
    toast('Speed test done');
  } catch (e) {
    progress.textContent = '';
    toast(`Speed test failed: ${e.message}`);
  } finally {
    bench.running = false;
    $('#bench-start').disabled = false;
    renderBench();
  }
}

function renderBench() {
  const s = state.status;
  const busy = s && s.requests.active > 0 && !bench.running;
  const warn = $('#bench-warn');
  warn.hidden = !busy;
  warn.textContent = busy ? `${s.requests.active} other request(s) are running now: results will be slower than this server can do.` : '';
  const head = el('tr', {}, ...[['When'], ['Model'], ['First token', 'num'], ['1 user', 'num'], ['4 users, each', 'num'], ['4 users, total', 'num'], ['']]
    .map(([t, cls]) => el('th', { text: t, class: cls || '' })));
  const tps = (v) => `${v.toFixed(1)} tok/s`;
  const rows = bench.runs.map((r) => {
    const del = el('button', { class: 'bench-del', type: 'button', 'aria-label': 'Delete this result', title: 'Delete' });
    del.innerHTML = svg('trash');
    del.addEventListener('click', () => {
      bench.runs = bench.runs.filter((x) => x !== r);
      store.set('dynalm.bench', bench.runs);
      renderBench();
    });
    const when = new Date(r.date);
    return el('tr', { class: r.id === bench.fresh ? 'is-new' : '' },
      el('td', {}, el('div', { text: when.toLocaleDateString() }), el('div', { class: 'muted small', text: when.toLocaleTimeString() })),
      el('td', {}, el('div', { class: 'strong', text: `${r.model} (${r.quant})` }), el('div', { class: 'muted small', text: `${r.device} · DynaLM ${r.version} · ${r.prompt} prompt tokens` })),
      el('td', { class: 'num', text: fmtMs(r.one.ttft) }),
      el('td', { class: 'num', text: tps(r.one.speed) }),
      el('td', { class: 'num', text: tps(r.four.speed) }),
      el('td', { class: 'num', text: tps(r.four.total) }),
      el('td', {}, del));
  });
  $('#bench-table').replaceChildren(head, ...(rows.length ? rows : [el('tr', { class: 'empty-row' }, el('td', { colspan: '7', text: 'No results yet. Run a speed test.' }))]));
  $('#bench-count').textContent = rows.length ? `${rows.length} result${rows.length === 1 ? '' : 's'} in this browser` : '';
  $('#bench-clear').hidden = !rows.length;
}
$('#bench-start').addEventListener('click', runBench);
$('#bench-clear').addEventListener('click', () => {
  if (!confirm('Delete all speed test results kept in this browser?')) return;
  bench.runs = [];
  store.set('dynalm.bench', bench.runs);
  renderBench();
});

// ---------------------------------------------------------------- API page
function renderApi() {
  const base = `${location.origin}/v1`;
  const keyNote = session.get('dynalm.key') ? ' -H "Authorization: Bearer $DYNALM_API_KEY"' : '';
  $('#api-base').textContent = base;
  $('#api-curl').textContent =
`curl ${base}/chat/completions${keyNote} \\
  -H "Content-Type: application/json" \\
  -d '{"messages":[{"role":"user","content":"Hello"}],"stream":true}'`;
  $('#api-py').textContent =
`from openai import OpenAI

client = OpenAI(base_url="${base}", api_key="${session.get('dynalm.key') ? 'YOUR_KEY' : 'not-needed'}")
reply = client.chat.completions.create(
    model="${state.status ? state.status.model.id : 'local'}",
    messages=[{"role": "user", "content": "Hello"}],
)
print(reply.choices[0].message.content)`;
}
document.querySelectorAll('[data-copy]').forEach((b) => b.addEventListener('click', async () => {
  try { await navigator.clipboard.writeText($(`#${b.dataset.copy}`).textContent); toast('Copied'); } catch { toast('Copy failed: select the text instead'); }
}));

// ---------------------------------------------------------------- settings
$('#open-settings').addEventListener('click', () => {
  $('#set-key').value = session.get('dynalm.key');
  $('#set-poll').value = String(store.get('dynalm.poll', 1000));
  $('#settings').showModal();
});
$('#health').addEventListener('click', () => { location.hash = '#dashboard'; });
$('#settings').addEventListener('close', () => {
  if ($('#settings').returnValue !== 'save') return;
  session.set('dynalm.key', $('#set-key').value.trim());
  store.set('dynalm.poll', Number($('#set-poll').value));
  state.authFailed = false;
  renderApi();
  startPolling();
  toast('Saved');
});

// ---------------------------------------------------------------- start
chat.current = chat.convs[0] || null;
bindOpts();
renderConvs();
renderMessages();
route();
startPolling();
setInterval(renderApi, 5000);
renderApi();
