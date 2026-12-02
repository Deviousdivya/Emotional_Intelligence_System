const HISTORY_KEY = 'still-checkins-v1';
const ACTIONS = {
  box_breathing: ['Box breathing', 'Breathe in for 4, hold for 4, breathe out for 4, then hold for 4. Repeat gently for a minute.', '◌'],
  grounding: ['Grounding', 'Notice five things you see, four you feel, three you hear, two you smell, and one you taste.', '⌂'],
  deep_work: ['A focused work block', 'Choose one small task, set a gentle timer for 20 minutes, and give it your attention.', '↗'],
  journaling: ['A few lines of journaling', 'Write down what feels most present, without needing to solve it right away.', '✎'],
  rest: ['A real pause', 'Step away for a few minutes, get comfortable, and let your energy come back at its own pace.', '◷'],
  movement: ['Gentle movement', 'Take a short walk or stretch your shoulders and legs. Keep it easy and notice how you feel.', '↝'],
  sound_therapy: ['A calming sound', 'Try a quiet, familiar sound or a few minutes of silence as you wind down.', '♫'],
  light_planning: ['Light planning', 'Write down one or two things that matter today. Leave the rest for another moment.', '☰'],
};
const TIMINGS = { now: 'When you’re ready', within_15_min: 'In the next 15 min', later_today: 'Later today', tonight: 'Tonight' };
const INTENSITY_WORDS = ['', 'very gentle', 'gentle', 'moderate', 'strong', 'very strong'];
// Two colours only: states that carry tension use the coral tone, the rest use the indigo tone.
const CORAL_STATES = new Set(['restless', 'overwhelmed', 'stressed']);
const tone = (state) => (CORAL_STATES.has(state) ? 'coral' : 'ink');
const RING = 326.7; // circumference of the confidence ring (r = 52)

const $ = (selector) => document.querySelector(selector);
const $$ = (selector) => Array.from(document.querySelectorAll(selector));
const reduceMotion = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
const form = $('#checkin-form');

/* ---------------- storage ---------------- */
function readHistory() {
  try { return JSON.parse(localStorage.getItem(HISTORY_KEY) || '[]'); } catch { return []; }
}
function saveHistory(item) {
  const items = [item, ...readHistory()].slice(0, 40);
  try { localStorage.setItem(HISTORY_KEY, JSON.stringify(items)); } catch { /* private mode: the result still shows */ }
  return items;
}
const pretty = (value) => String(value || '').replaceAll('_', ' ');
function formatDate(dateString, includeTime = false) {
  const date = new Date(dateString);
  if (Number.isNaN(date.getTime())) return 'Just now';
  const options = includeTime ? { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' } : { month: 'short', day: 'numeric' };
  return new Intl.DateTimeFormat(undefined, options).format(date);
}

/* ---------------- small helpers ---------------- */
function countUp(el, to, ms = 1100, format = (v) => String(Math.round(v))) {
  if (reduceMotion || !Number.isFinite(to)) { el.textContent = format(to); return; }
  const t0 = performance.now();
  const tick = (now) => {
    const k = Math.min(1, (now - t0) / ms);
    el.textContent = format(to * (1 - Math.pow(1 - k, 3)));
    if (k < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}
function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

/* ---------------- navigation ---------------- */
const nav = $('#nav');
const onScroll = () => nav.classList.toggle('scrolled', window.scrollY > 8);
window.addEventListener('scroll', onScroll, { passive: true });
onScroll();
const menuBtn = $('#menu-btn');
function setMenu(open) {
  nav.classList.toggle('open', open);
  menuBtn.setAttribute('aria-expanded', String(open));
  menuBtn.textContent = open ? 'Close' : 'Menu';
  $('#menu-sheet').setAttribute('aria-hidden', String(!open));
}
menuBtn.addEventListener('click', () => setMenu(!nav.classList.contains('open')));
$$('#menu-sheet a').forEach((a) => a.addEventListener('click', () => setMenu(false)));
document.addEventListener('keydown', (e) => { if (e.key === 'Escape') setMenu(false); });

// highlight the section you are in
const links = $$('.nav-links a');
const sectionObserver = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (!entry.isIntersecting) return;
    links.forEach((a) => a.classList.toggle('on', a.getAttribute('href') === '#' + entry.target.id));
  });
}, { rootMargin: '-45% 0px -50% 0px' });
['how', 'checkin', 'patterns', 'model'].forEach((id) => { const s = document.getElementById(id); if (s) sectionObserver.observe(s); });

/* ---------------- scroll reveal ---------------- */
const revealObserver = new IntersectionObserver((entries) => {
  entries.forEach((entry) => {
    if (!entry.isIntersecting) return;
    entry.target.classList.add('in');
    revealObserver.unobserve(entry.target);
  });
}, { threshold: 0.12, rootMargin: '0px 0px -6% 0px' });
$$('.reveal').forEach((node, i) => {
  // stagger items that sit side by side
  const siblings = node.parentElement ? Array.from(node.parentElement.children).filter((c) => c.classList.contains('reveal')) : [];
  node.style.setProperty('--d', `${Math.max(0, siblings.indexOf(node)) * 90}ms`);
  revealObserver.observe(node);
});

/* ---------------- the guided check-in ---------------- */
let step = 1;
function goTo(n, { focus = true } = {}) {
  step = n;
  $$('.pane').forEach((pane) => { const on = Number(pane.dataset.pane) === n; pane.hidden = !on; pane.classList.toggle('on', on); });
  $$('#progress li').forEach((li) => {
    const k = Number(li.dataset.step);
    li.classList.toggle('on', k === n);
    li.classList.toggle('done', k < n);
  });
  const card = $('.checkin');
  const top = card.getBoundingClientRect().top;
  if (top < 70 || top > window.innerHeight * 0.5) window.scrollTo({ top: window.scrollY + top - 90, behavior: reduceMotion ? 'auto' : 'smooth' });
  if (focus) {
    const target = n === 1 ? $('#journal-text') : n === 2 ? $('#sleep-hours') : $('#state-name');
    if (target) { if (n === 3) target.setAttribute('tabindex', '-1'); setTimeout(() => target.focus({ preventScroll: true }), 80); }
  }
}

// starter sentences
const journal = $('#journal-text');
const starters = $$('.starters .chip');
starters.forEach((chip) => chip.addEventListener('click', () => {
  const used = starters.some((c) => c.dataset.text === journal.value.trim());
  journal.value = !journal.value.trim() || used ? chip.dataset.text : `${journal.value.trim()} ${chip.dataset.text}`;
  starters.forEach((c) => c.classList.toggle('on', c === chip));
  journal.dispatchEvent(new Event('input'));
  journal.focus();
}));

journal.addEventListener('input', () => {
  const words = journal.value.trim().split(/\s+/).filter(Boolean).length;
  $('#word-count').textContent = `${words} ${words === 1 ? 'word' : 'words'}`;
  $('#error-1').hidden = true;
});

$('#next-1').addEventListener('click', () => {
  if (journal.value.trim().length < 3) {
    const err = $('#error-1');
    err.textContent = 'Write at least a few words, or tap one of the starters above.';
    err.hidden = false;
    journal.focus();
    return;
  }
  goTo(2);
});
journal.addEventListener('keydown', (e) => { if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') $('#next-1').click(); });
$('#back-2').addEventListener('click', () => goTo(1));

// sliders: live value and a filled track
const RANGE_OUTPUTS = { 'sleep-hours': 'sleep-value', 'energy-level': 'energy-value', 'stress-level': 'stress-value', 'duration-min': 'duration-value' };
function paintRange(input) {
  const min = Number(input.min), max = Number(input.max);
  input.style.setProperty('--p', `${((Number(input.value) - min) / (max - min)) * 100}%`);
  const out = $(`#${RANGE_OUTPUTS[input.id]}`);
  if (out) out.textContent = input.value;
}
$$('.range').forEach((input) => { paintRange(input); input.addEventListener('input', () => paintRange(input)); });

function setTimeOfDay() {
  const hour = new Date().getHours();
  $('#time-of-day').value = hour < 6 ? 'early_morning' : hour < 12 ? 'morning' : hour < 17 ? 'afternoon' : hour < 21 ? 'evening' : 'night';
}

function showError(message) {
  const error = $('#form-error');
  error.textContent = message;
  error.hidden = false;
  error.style.animation = 'none'; void error.offsetWidth; error.style.animation = '';
}

/* ---------------- result ---------------- */
function renderResult(result) {
  const name = $('#state-name');
  name.textContent = pretty(result.predicted_state);
  name.dataset.tone = tone(result.predicted_state);

  const confidence = Math.max(0, Math.min(100, Math.round(result.confidence * 100)));
  $('#confidence-note').textContent = result.uncertain_flag ? 'The signals point in a few directions.' : 'The signals agree fairly well.';
  const circle = $('#conf-circle');
  circle.style.transition = 'none';
  circle.style.strokeDashoffset = RING;
  requestAnimationFrame(() => requestAnimationFrame(() => {
    circle.style.transition = '';
    circle.style.strokeDashoffset = RING * (1 - confidence / 100);
  }));
  countUp($('#conf-num'), confidence, 1200);

  const level = result.predicted_intensity;
  $('#intensity-value').textContent = level;
  $('#intensity-word').textContent = INTENSITY_WORDS[level] || '';
  const dots = $('#intensity-dots');
  dots.replaceChildren(...Array.from({ length: 5 }, () => el('span')));
  Array.from(dots.children).forEach((dot, i) => { if (i < level) setTimeout(() => dot.classList.add('filled'), reduceMotion ? 0 : 500 + i * 130); });

  $('#support-message').textContent = result.support_message;
  const [title, description, icon] = ACTIONS[result.what_to_do] || ACTIONS.light_planning;
  $('#action-name').textContent = title;
  $('#action-description').textContent = description;
  $('#action-icon').textContent = icon;
  $('#timing-label').textContent = TIMINGS[result.when_to_do] || pretty(result.when_to_do);
  $('#uncertain-note').hidden = !result.uncertain_flag;

  $('#state-score-list').replaceChildren(...Object.entries(result.state_scores).map(([state, score]) => {
    const row = el('div', 'score');
    const track = el('i'); const fill = el('span'); fill.style.width = `${score}%`; track.append(fill);
    row.append(el('span', '', pretty(state)), track, el('b', '', `${score}%`));
    return row;
  }));

  const pane = $('#pane-3');
  pane.classList.remove('show'); void pane.offsetWidth; pane.classList.add('show');
}

form.addEventListener('submit', async (event) => {
  event.preventDefault();
  $('#form-error').hidden = true;
  if (journal.value.trim().length < 3) { goTo(1); $('#next-1').click(); return; }
  const button = $('#analyze-button');
  button.disabled = true;
  $('#button-label').textContent = 'Listening to the signals…';
  const payload = Object.fromEntries(new FormData(form).entries());
  for (const key of ['sleep_hours', 'energy_level', 'stress_level', 'duration_min']) payload[key] = Number(payload[key]);
  try {
    const response = await fetch('/api/analyze', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload) });
    const result = await response.json();
    if (!response.ok) throw new Error(result.error || 'The check-in could not be analyzed. Please try again.');
    goTo(3, { focus: false });
    renderResult(result);
    setTimeout(() => $('#state-name').focus({ preventScroll: true }), 120);
    saveHistory({ state: result.predicted_state, intensity: result.predicted_intensity, confidence: result.confidence, date: new Date().toISOString() });
    renderHistory();
  } catch (error) {
    showError(error.message || 'Could not reach the model. Check your connection and try again.');
  } finally {
    button.disabled = false;
    $('#button-label').textContent = 'Find my next step';
  }
});

$('#again').addEventListener('click', () => {
  journal.value = '';
  starters.forEach((c) => c.classList.remove('on'));
  journal.dispatchEvent(new Event('input'));
  goTo(1);
});

/* ---------------- history + patterns ---------------- */
function historyItem(item) {
  const row = el('div', 'history-item');
  const mark = el('span', 'history-mark'); mark.dataset.tone = tone(item.state);
  const copy = el('span', 'history-copy');
  copy.append(el('strong', '', pretty(item.state)), el('span', '', formatDate(item.date, true)));
  row.append(mark, copy, el('span', 'history-int', `${item.intensity}/5`));
  return row;
}

function renderTrail(items) {
  const box = $('#trail');
  box.replaceChildren();
  if (items.length < 2) return;
  const pts = items.slice(0, 10).reverse();
  const W = 600, H = 90, pad = 10;
  const x = (i) => pad + (i * (W - pad * 2)) / (pts.length - 1);
  const y = (v) => H - pad - ((v - 1) / 4) * (H - pad * 2);
  const ns = 'http://www.w3.org/2000/svg';
  const svg = document.createElementNS(ns, 'svg');
  svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
  svg.setAttribute('preserveAspectRatio', 'none');
  const path = document.createElementNS(ns, 'path');
  path.setAttribute('d', pts.map((p, i) => `${i ? 'L' : 'M'}${x(i).toFixed(1)} ${y(p.intensity).toFixed(1)}`).join(' '));
  svg.append(path);
  pts.forEach((p, i) => { const c = document.createElementNS(ns, 'circle'); c.setAttribute('cx', x(i)); c.setAttribute('cy', y(p.intensity)); c.setAttribute('r', 4.5); svg.append(c); });
  box.append(svg);
}

function renderHistory() {
  const items = readHistory();
  $('#insight-checkin-total').textContent = items.length;
  const counts = items.reduce((total, item) => { total[item.state] = (total[item.state] || 0) + 1; return total; }, {});
  const top = Object.entries(counts).sort((a, b) => b[1] - a[1])[0];
  $('#insight-top-state').textContent = top ? pretty(top[0]) : '—';
  $('#insight-last-time').textContent = items.length ? formatDate(items[0].date) : '—';
  const full = $('#full-history');
  full.replaceChildren();
  if (items.length) items.forEach((item) => full.append(historyItem(item)));
  else full.append(el('div', 'history-empty', 'Your check-ins will show up here. The words you write are never saved.'));
  $('#clear-history').hidden = !items.length;
  renderTrail(items);
}
$('#clear-history').addEventListener('click', () => { try { localStorage.removeItem(HISTORY_KEY); } catch { /* ignore */ } renderHistory(); });

function renderDataset(data) {
  const total = Number(data.training_samples);
  countUp($('#training-samples'), total, 1400, (v) => Math.round(v).toLocaleString());
  $('#state-total').textContent = data.states.length;
  $('#chart-total').textContent = total.toLocaleString();
  const chart = $('#training-state-chart');
  chart.replaceChildren();
  const max = Math.max(...Object.values(data.state_counts));
  Object.entries(data.state_counts).forEach(([state, count]) => {
    const row = el('div', 'bar'); row.dataset.tone = tone(state);
    const track = el('i'); const fill = el('span'); fill.style.width = `${(count / max) * 100}%`; track.append(fill);
    row.append(el('span', '', pretty(state)), track, el('b', '', Number(count).toLocaleString()));
    chart.append(row);
  });
  const barObserver = new IntersectionObserver((entries) => entries.forEach((e) => { if (e.isIntersecting) { chart.classList.add('in'); barObserver.disconnect(); } }), { threshold: 0.3 });
  barObserver.observe(chart);
}

/* ---------------- start ---------------- */
setTimeOfDay();
renderHistory();
fetch('/api/overview')
  .then((response) => { if (!response.ok) throw new Error(); return response.json(); })
  .then(renderDataset)
  .catch(() => { $('#training-samples').textContent = '—'; $('#chart-total').textContent = '—'; });
