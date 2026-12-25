import { plan, schedule, clock, km, estimateLeg, isRoadTrip, isFood } from './planner.js';
import { CATS } from './categories.js';
import { createWorld } from './world.js';
import { foodArt } from './food.js';
import { play, music } from './sound.js';
import { routeLeg, driveTimes, path, bearing, lookAround } from './geo.js';

const STARTERS = ['y9Cy7rdeV7A_dwZdTjlQZomgWFcCwQ', 'Z9lgCUI3Pzps8s0sR39vZjMfObcNuw', 'TJ-4mhSbbEYiVCfp-VW4vA', 'DK3cn4SrcqaO-hhbCzixlJ-k-WBAdQ', 'uABJXd7ot4FOV2hyqpwmf_7xupUf7w'];
const $ = id => document.getElementById(id);
const still = matchMedia('(prefers-reduced-motion: reduce)');
const store = {
  get(k, d) { try { return JSON.parse(localStorage.getItem('wander.' + k)) ?? d; } catch { return d; } },
  set(k, v) { try { localStorage.setItem('wander.' + k, JSON.stringify(v)); } catch {} },
};
// List contents come from other people's lists: only ever insert them as text.
function h(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) if (v != null && v !== false) k in e && k !== 'list' ? e[k] = v : e.setAttribute(k, v === true ? '' : v);
  e.append(...kids.flat().filter(k => k != null && k !== false)); return e;
}
const plural = (n, w) => `${n} ${w}${n === 1 ? '' : 's'}`;
const lasts = m => m < 60 ? `${Math.round(m)} min` : `${Math.floor(m / 60)} h${Math.round(m % 60) ? ` ${Math.round(m % 60)} min` : ''}`;

// ---------- drawings ----------
const ICONS = {
  coffee: '<path d="M-10-6H7V5a6 6 0 0 1-6 6H-4A6 6 0 0 1-10 5zM7-3h3a4 4 0 0 1 0 8H7" fill="#fff"/>',
  meal: '<path d="M-6-12V-4a3 3 0 0 0 6 0V-12M-3-2V12M8-12V12M8-12q-5 4-3 12h3" fill="none" stroke="#fff"/>',
  quick: '<path d="M-12-9Q0-16 12-9L0 13z" fill="#ffd34d"/><circle cx="-3" cy="-4" r="2.4" fill="#e4483b" stroke-width="1.5"/><circle cx="3" cy="1" r="2.4" fill="#e4483b" stroke-width="1.5"/>',
  sweet: '<path d="M-7 0L0 14L7 0z" fill="#e6a15a"/><circle cy="-6" r="8.5" fill="#fff"/>',
  sight: '<path d="M-11 11H11V7H-11zM-8 7V-4M0 7V-4M8 7V-4M-12-4H12L0-13z" fill="#fff"/>',
  look: '<path d="M-5 11L-3-7L0-13L3-7L5 11z" fill="#fff"/><path d="M-9 11H9" fill="none"/>',
  museum: '<rect x="-12" y="-10" width="24" height="20" fill="#fff"/><path d="M-9 7L-2-3L3 3L6 0L9 7z" fill="#7df0d0" stroke-width="2"/>',
  view: '<path d="M-14 10L-4-8L2 2L6-4L14 10z" fill="#fff"/>',
  nature: '<path d="M0-13L-9 2H-4L-11 9H11L4 2H9zM0 9V13" fill="#fff"/>',
  shop: '<path d="M-10-4H10L8 12H-8zM-5-4a5 6 0 0 1 10 0" fill="#fff"/>',
  fun: '<circle r="11" fill="#fff"/><path d="M0-11V11M-11 0H11M-8-8L8 8M8-8L-8 8" stroke-width="2"/>',
  evening: '<path d="M4-12A12 12 0 1 0 12 5A10 10 0 0 1 4-12z" fill="#fff"/>',
  area: '<path d="M-13 11V-1L-6-8L1-1V11zM1 11V-6H12V11z" fill="#fff"/>',
};
const inkG = (body, t = '') => `<g ${t} stroke="#1d2150" stroke-width="3" stroke-linejoin="round" stroke-linecap="round">${body}</g>`;
const pinSvg = (cat, done) => `<svg viewBox="-26 -65 52 66" aria-hidden="true">${inkG(`<path d="M0-1L-13-20H13z" fill="${done ? '#ffe14d' : CATS[cat].color}"/><circle cy="-38" r="24" fill="${done ? '#ffe14d' : CATS[cat].color}"/><g transform="translate(0,-38)">${done ? '<path d="M-10 0L-3 8L11-8" fill="none" stroke-width="5"/>' : ICONS[cat]}</g>`)}</svg>`;
const findSvg = done => `<svg viewBox="-22 -22 44 44" aria-hidden="true">${inkG(`<rect x="-13.500" y="-13.500" width="27" height="27" rx="7" transform="rotate(45)" fill="${done ? '#ffe14d' : '#7df0d0'}"/>${done ? '<path d="M0-9L3-3L9-2L4 2L6 9L0 5L-6 9L-4 2L-9-2L-3-3z" fill="#fff" stroke-width="2"/>' : '<path d="M-5-5a5.500 5.500 0 1 1 7 6c-2 1-2 2-2 4M0 10v.5" fill="none" stroke-width="4"/>'}`)}</svg>`;
const stampSvg = cat => `<svg viewBox="-24 -24 48 48" aria-hidden="true">${inkG(`<circle r="21" fill="${CATS[cat].color}"/>${ICONS[cat]}`)}</svg>`;

/** Little route sketch for the home cards. */
function sketch(pts) {
  const W = 320, H = 200, lats = pts.map(p => p[1]), lons = pts.map(p => p[0]), c = Math.cos(lats[0] * Math.PI / 180);
  const x0 = Math.min(...lons), x1 = Math.max(...lons), y0 = Math.min(...lats), y1 = Math.max(...lats);
  const s = Math.min((W - 70) / ((x1 - x0) * c || 1e-4), (H - 70) / ((y1 - y0) || 1e-4));
  const xy = pts.map(p => [W / 2 + (p[0] - (x0 + x1) / 2) * c * s, H / 2 - (p[1] - (y0 + y1) / 2) * s]);
  let grid = ''; for (let i = -1; i < 12; i++) grid += `<path d="M${i * 38 - 40} 0L${i * 38 + 30} 200M0 ${i * 30 - 20}L320 ${i * 30 - 60}" stroke="#4a5196" stroke-width="5"/>`;
  return `<svg viewBox="0 0 ${W} ${H}" aria-hidden="true"><rect width="${W}" height="${H}" fill="#353b78"/>${grid}<polyline points="${xy.map(p => p.map(n => n.toFixed(1)).join()).join(' ')}" fill="none" stroke="#ffe14d" stroke-width="4" stroke-linejoin="round"/>${xy.map((p, i) => `<circle cx="${p[0].toFixed(1)}" cy="${p[1].toFixed(1)}" r="8" fill="${CATS[pts[i][2]]?.color || '#ff4f5e'}" stroke="#1d2150" stroke-width="3"/>`).join('')}</svg>`;
}

// ---------- home ----------
async function fetchList(url) {
  let res; try { res = await fetch('api/list?url=' + encodeURIComponent(url)); } catch { throw new Error("Can't reach Wander just now. Check your connection and try again."); }
  const d = await res.json(); if (!res.ok) throw new Error(d.error); return d;
}
const memo = new Map();
// Starter lists stay on the home page even in a browser that has older saved lists.
const myLists = () => [...new Set([...store.get('lists', []), ...STARTERS])];
const remember = l => { memo.set(l.id, l); const ids = myLists().filter(i => i !== l.id); store.set('lists', [l.id, ...ids].slice(0, 24)); };

function showHome() {
  leaveTrip(); music(false); $('trip').hidden = true; $('home').hidden = false; document.title = 'Wander';
  $('lists').replaceChildren(...myLists().map(id => {
    const li = h('li'), draw = l => {
      const b = h('button', { type: 'button', onclick: () => open(l) }); b.innerHTML = sketch(plan0(l));
      const got = new Set(store.get('trip.' + l.id, {}).visited || []).size;
      b.append(h('span', { className: 'cap' }, h('b', {}, l.title), h('span', {}, plural(l.places.length, 'place') + (got ? `, ${got} stamped` : '')))); li.replaceChildren(b);
    };
    if (memo.has(id)) draw(memo.get(id));
    else { li.append(h('button', { type: 'button', disabled: true }, h('span', { className: 'cap' }, h('span', {}, 'Reading list…'))));
      fetchList(id).then(l => { memo.set(id, l); draw(l); }).catch(e => li.replaceChildren(h('button', { type: 'button', onclick: showHome }, h('span', { className: 'cap' }, h('b', {}, 'Not loading'), h('span', {}, e.message + ' Tap to retry.'))))); }
    return li;
  }));
}
function plan0(l) { // nearest-neighbour order is plenty for a thumbnail
  const left = [...l.places], out = [left.shift()];
  while (left.length) { left.sort((a, b) => km(out.at(-1), a) - km(out.at(-1), b)); out.push(left.shift()); }
  return out.map(p => [p.lon, p.lat, p.cat]);
}
$('paste').addEventListener('submit', async e => {
  e.preventDefault(); const btn = e.submitter || $('paste').querySelector('button'); btn.disabled = true; $('paste-msg').textContent = 'Reading your list…';
  try { const l = await fetchList($('url').value); $('paste-msg').textContent = ''; $('url').value = ''; open(l); }
  catch (err) { $('paste-msg').textContent = err.message; } finally { btn.disabled = false; }
});
function open(l) { music(true); remember(l); history.pushState({}, '', '?list=' + l.id); startTrip(l); }
async function route() {
  const id = new URLSearchParams(location.search).get('list');
  if (!id) return showHome();
  if (memo.has(id)) return startTrip(memo.get(id));
  $('home').hidden = true; $('trip').hidden = false; loading('Reading your list…');
  try { const l = await fetchList(id); remember(l); startTrip(l); }
  catch (e) { history.replaceState({}, '', location.pathname); showHome(); $('paste-msg').textContent = e.message; }
}
addEventListener('popstate', route);
$('home-btn').onclick = () => { history.pushState({}, '', location.pathname); showHome(); };

// ---------- trip ----------
let T = null; // everything about the open trip
// Phones get their own layouts: upright (panels above and below the map) and sideways (panels left and right).
const upright = matchMedia('(max-width: 560px), (max-width: 760px) and (min-height: 501px)'), sideways = matchMedia('(min-width: 561px) and (max-height: 500px)');
const onPhone = () => upright.matches || sideways.matches;
const loading = msg => { $('loading').hidden = !msg; $('loading').textContent = msg || ''; };
const save = () => store.set('trip.' + T.list.id, { visited: [...T.visited], finds: [...T.found], cats: T.cats, out: [...T.out], days: T.force, day: T.day });
const pair = (a, b) => a.id + '>' + b.id;
const legFor = (a, b) => T.real.get(pair(a, b)) || T.drive(a, b);
const today = () => T.plan.days[T.day];
const stops = () => today().stops;
const active = t => t === T;

function leaveTrip() { if (!T) return; const t = T; T = null; cancelAnimationFrame(t.raf); t.dispose?.(); $('card').hidden = true; }

function replan() {
  const places = T.list.places.filter(p => !T.out.has(p.id)).map(p => ({ ...p, cat: T.cats[p.id] || p.cat }));
  T.plan = plan(places, { days: T.force, leg: T.drive }); T.road = T.plan.road;
}

async function startTrip(list) {
  leaveTrip();
  const s = store.get('trip.' + list.id, {});
  const t = T = { list, visited: new Set(s.visited), found: new Set(s.finds), cats: s.cats || {}, out: new Set(s.out), force: s.days, day: 0, real: new Map(), markers: [], look: {}, keys: new Set(), at: -1, follow: true };
  if (t.out.size >= list.places.length) t.out.clear();
  $('home').hidden = true; $('trip').hidden = false; $('city').textContent = list.title; document.title = list.title + ' · Wander';
  $('days').replaceChildren(); $('stops').replaceChildren(); $('summary').textContent = ''; $('clock').textContent = ''; $('where').textContent = ''; $('tally').textContent = ''; $('walk').hidden = true;
  loading('Planning your days…'); $('strip').hidden = true;
  const road = isRoadTrip(list.places), use = x => { t.drive = x.leg; if (x.table) store.set('drive.' + list.id, x.table); };
  const asked = driveTimes(list.places, road, store.get('drive.' + list.id));
  // Don't hold the trip up for a busy router: start on estimates, then improve if you haven't set off yet.
  const quick = await Promise.race([asked, new Promise(r => setTimeout(r, 2500))]); if (!active(t)) return;
  if (quick) use(quick);
  else { t.drive = (a, b) => estimateLeg(a, b, road); asked.then(x => { if (!active(t) || !x.table) return; use(x); if (t.world && !t.visited.size && !t.move && !t.roaming) rebuild(); }); }
   $('strip').hidden = false;
  replan(); t.day = Math.min(s.day || 0, t.plan.days.length - 1); t.mins = stops()[0].start;
  drawHead(); drawStrip(); loading('Drawing the city…');
  try {
    $('walk').disabled = true;
    const world = createWorld($('map'), { places: list.places, road: isRoadTrip(list.places), minutes: t.mins, compact: onPhone() });
    const { map } = world; t.dispose = world.destroy; map.setPadding(pad());
    map.on('dragstart', () => t.follow = false); map.on('rotatestart', e => e.originalEvent && (t.follow = false));
    map.on('click', e => wanderTo([e.lngLat.lng, e.lngLat.lat]));
    await world.ready; if (active(t)) t.world = world;
  } catch (e) { if (active(t)) { console.error(e); loading("The map didn't load, but your plan is below. Check your connection and reload."); } return; } finally { if (active(t)) $('walk').disabled = false; }
  if (!active(t)) return;
  loading(''); let last = performance.now();
  const tick = now => { if (!active(t)) return; t.raf = requestAnimationFrame(tick); step(Math.min(.05, (now - last) / 1000)); last = now; };
  t.raf = requestAnimationFrame(tick);
  openDay(t.day);
}
/** The part of the map the panels leave uncovered, so the camera can aim at the middle of it. */
function pad() {
  if (!onPhone()) return { top: 20, bottom: 110, left: 0, right: 0 };
  const box = id => $(id).getBoundingClientRect(), head = box('head'), foot = box('strip'), open = !$('card').hidden, c = box('card');
  if (upright.matches) return { top: head.bottom, bottom: innerHeight - (open ? c.top : foot.top), left: 0, right: 0 };
  return { top: 0, bottom: innerHeight - foot.top, left: head.right, right: open ? innerWidth - c.left : 0 };
}
/** Slide the camera to suit when panels open, close or resize. */
function settle(dt) {
  const { map } = T.world, now = map.getPadding(), to = T.pad ||= pad(), sides = Object.keys(to);
  if (sides.every(k => Math.abs(now[k] - to[k]) < .5) || !T.move && !T.fly && map.isMoving()) return;
  const f = still.matches ? 1 : 1 - Math.exp(-dt * 9);
  map.setPadding(Object.fromEntries(sides.map(k => [k, Math.abs(now[k] - to[k]) < 1 ? to[k] : now[k] + (to[k] - now[k]) * f])));
}
/** Phones show one thing at a time: details, or the day's plan. */
function arrange() {
  const open = !$('card').hidden, was = $('trip').className;
  $('trip').className = (open ? 'carded ' : '') + (T?.move ? 'moving' : '');
  if (T) T.pad = null;
  if (was.includes('carded') && !open) showNext();
}
const showNext = () => $('stops').children[Math.min(T.at + 1, stops().length - 1)]?.scrollIntoView({ block: 'nearest', inline: 'center' });

async function openDay(i) {
  const t = T; t.day = i; t.move = null; t.wrapped = false; t.look = { photos: t.look.photos || {}, finds: [] }; save();
  const token = t.token = {}; const ok = () => active(t) && t.token === token;
  closeCard(); t.at = -1; while (t.at + 1 < stops().length && t.visited.has(stops()[t.at + 1].place.id)) t.at++;
  const list = stops(), from = today().from, here = t.at >= 0 ? list[t.at].place : from || list[0].place;
  t.mins = t.at >= 0 ? list[t.at].end : list[0].depart;
  drawHead(); drawStrip(); if (!t.world) return;
  const { hero, map } = t.world;
  Object.assign(hero, { pos: [here.lon, here.lat], shown: true, moving: false, mode: list[Math.min(t.at + 1, list.length - 1)].leg?.mode === 'walk' || !from && t.at < 0 ? 'walk' : 'car', heading: 150 });
  t.world.setTime(t.mins); drawPins(); t.legs = list.map(s => s.leg && { ...s.leg, coords: [] }); drawRoute();
  t.world.setLine('walked', []); frameDay();
  const all = []; let prev = from;
  for (const s of list) { if (prev) all.push([prev, s.place]); prev = s.place; }
  const got = await Promise.all(all.map(([a, b]) => routeLeg(a, b, t.road))); if (!ok()) return;
  got.forEach((l, k) => { if (l.real) t.real.set(pair(...all[k]), l); });
  for (const p of list.map(s => s.place)) if (p.offroad) t.list.places.find(q => q.id === p.id).offroad = p.offroad;
  retime(); const off = from ? 0 : 1; t.legs = list.map((_, k) => k < off ? null : got[k - off]);
  if (!t.move) t.mins = t.at >= 0 ? stops()[t.at].end : stops()[0].depart;
  drawRoute(); drawStrip(); drawHead();
  const look = await lookAround(list.map(s => s.place), t.legs.filter(Boolean), t.road, {
    places: t.list.places.map(p => ({ ...p, cat: t.cats[p.id] || p.cat })), city: t.list.title, alive: ok, early: found => { if (active(t)) Object.assign(t.look.photos, found); } }); if (!ok()) return;
  t.look = { ...look, photos: { ...t.look.photos, ...look.photos } }; drawPins(); drawHead();
}
function retime() { // same order, real street times
  T.plan.days = schedule(T.plan.days.map(d => d.stops.map(s => s.place)), T.road, legFor);
}
function drawRoute() { T.world.setLine('route', T.legs.filter(Boolean).flatMap(l => l.coords)); T.world.setLine('walked', T.legs.slice(0, T.at + 1).filter(Boolean).flatMap(l => l.coords)); }
function frameDay() {
  const { map, hero } = T.world, pts = [...stops().map(s => [s.place.lon, s.place.lat]), hero.pos]; T.fly = null; T.follow = true;
  arrange(); map.setPadding(T.pad = pad());
  const was = { center: map.getCenter(), zoom: map.getZoom(), pitch: map.getPitch(), bearing: map.getBearing() };
  // The space the pins may use: clear of the panels, with room for the pin above each point and the traveler beside it.
  const p = T.pad, phone = onPhone(), W = innerWidth, H = innerHeight, side = $('head').getBoundingClientRect().right;
  const box = phone ? { l: p.left + 36, r: W - p.right - 72, t: p.top + 64, b: H - p.bottom - 24 } : { l: side + 40, r: W - 110, t: 90, b: $('strip').getBoundingClientRect().top - 40 };
  const b = new maplibregl.LngLatBounds(); pts.forEach(x => b.extend(x));
  map.jumpTo({ ...map.cameraForBounds(b, { maxZoom: 16.6, bearing: 0 }), pitch: 52, bearing: 0 });
  // The tilt spreads out whatever is near the viewer, so measure where the pins land and adjust.
  for (let i = 0; i < 12; i++) {
    const at = pts.map(x => map.project(x)), xs = at.map(q => q.x), ys = at.map(q => q.y), x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
    const over = Math.max((x1 - x0) / Math.max(60, box.r - box.l), (y1 - y0) / Math.max(40, box.b - box.t)), dx = (x0 + x1 - box.l - box.r) / 2, dy = (y0 + y1 - box.t - box.b) / 2;
    if (over <= 1 && over > .9 && Math.hypot(dx, dy) < 3) break;
    const c = map.project(map.getCenter());
    map.jumpTo({ center: map.unproject([c.x + dx, c.y + dy]) });
    map.jumpTo({ zoom: Math.min(16.6, map.getZoom() - Math.max(-.5, Math.min(1.5, Math.log2(over / .95)))) });
  }
  const to = { center: map.getCenter(), zoom: map.getZoom(), pitch: 52, bearing: 0 };
  if (still.matches) return; map.jumpTo(was); map.easeTo({ ...to, duration: 1600 });
}

// ---------- panels ----------
function drawHead() {
  const n = T.plan.days.length, d = today(), places = T.plan.days.reduce((s, x) => s + x.stops.length, 0);
  const how = T.road ? 'by car' : d.stops.some(s => s.leg?.mode === 'ride') ? 'on foot, with a few rides' : 'on foot';
  $('summary').replaceChildren(`${plural(places, 'place')} over ${plural(n, 'day')}. Day ${T.day + 1} is ${plural(d.stops.length, 'stop')} ${how}.` + (T.plan.tight ? ' It\'s a squeeze: add a day to breathe.' : ''),
    ...(T.out.size ? [' ', h('button', { className: 'quiet', type: 'button', onclick: () => { T.out.clear(); rebuild(); } }, `Put back ${T.out.size} left out`)] : []));
  const day = (x, i) => h('button', { type: 'button', 'aria-pressed': String(i === T.day), className: x.stops.every(s => T.visited.has(s.place.id)) ? 'done' : '', onclick: () => openDay(i) }, n > 4 ? String(i + 1) : `Day ${i + 1}`);
  $('days').className = n > 4 ? 'many' : '';
  $('days').replaceChildren(...T.plan.days.map(day),
    h('button', { type: 'button', 'aria-label': 'One day fewer', title: 'One day fewer', className: 'step', disabled: n <= 1, onclick: () => { T.force = n - 1; rebuild(); } }, '−'),
    h('button', { type: 'button', 'aria-label': 'One day more', title: 'One day more', className: 'step', disabled: n >= places, onclick: () => { T.force = n + 1; rebuild(); } }, '+'));
  drawMeta();
}
function whereabouts() {
  const list = stops(), next = list[T.at + 1]?.place.name, here = list[T.at]?.place.name;
  if (T.move?.time) return `, heading to ${next}`;
  if (T.move || T.roaming) return ', exploring';
  return here ? `, at ${here}` : today().from ? `, setting off for ${next}` : `, starting at ${next}`;
}
function drawMeta() {
  $('clock').textContent = clock(T.mins); $('where').textContent = whereabouts();
  const all = T.plan.days.flatMap(d => d.stops), seen = all.filter(s => T.visited.has(s.place.id)).length, f = T.found.size;
  const text = performance.now() < T.copied ? 'Link copied' : `${seen} of ${plural(all.length, 'place')} stamped` + (f ? `, ${plural(f, 'surprise')} found` : '');
  if ($('tally').textContent !== text) $('tally').textContent = text;   // only real changes, so screen readers aren't told every frame
}
function drawStrip() {
  $('stops').replaceChildren(...stops().map((s, i) => h('li', {}, h('button', { type: 'button', title: s.place.name,
    className: T.visited.has(s.place.id) ? 'visited' : i === T.at + 1 ? 'next' : '', onclick: () => look(i) },
    h('small', {}, `${clock(s.start)} · ${CATS[s.place.cat].short}`), h('span', {}, s.place.name)))));
  showNext(); drawWalk();
}
/** The next day with something left to see, or -1 once the whole trip is stamped. */
function nextDay() {
  const n = T.plan.days.length, left = i => T.plan.days[i].stops.some(s => !T.visited.has(s.place.id));
  for (let k = 1; k < n; k++) if (left((T.day + k) % n)) return (T.day + k) % n;
  return -1;
}
function again() { stops().forEach(s => T.visited.delete(s.place.id)); save(); openDay(T.day); }
function drawWalk() {
  arrange();
  const s = stops()[T.at + 1], b = $('walk'); b.hidden = false;
  b.textContent = T.move ? (T.fast ? 'Slower' : 'Faster') : !s ? (!T.wrapped ? 'Finish the day' : nextDay() < 0 ? 'Walk it again' : `On to day ${nextDay() + 1}`) : T.at < 0 && !today().from ? 'Start the day' : { walk: 'Keep walking', ride: 'Take a ride', drive: 'Drive on' }[s.leg.mode];
}
function rebuild() { replan(); T.day = Math.min(T.day, T.plan.days.length - 1); T.real.size && retime(); openDay(T.day); }

function drawPins() {
  T.markers.forEach(m => m.remove()); T.markers = [];
  const add = (el, p, anchor) => T.markers.push(new maplibregl.Marker({ element: el, anchor }).setLngLat([p.lon, p.lat]).addTo(T.world.map));
  const tap = fn => e => { e.stopPropagation(); fn(); };
  T.plan.days.forEach((d, di) => d.stops.forEach((s, i) => {
    const p = s.place;
    if (di !== T.day) { const e = h('button', { type: 'button', className: 'pin other', title: `Day ${di + 1}: ${p.name}`, 'aria-label': `${p.name}, day ${di + 1}`, onclick: tap(() => openDay(di)) }); e.innerHTML = `<i style="background:${CATS[p.cat].color}"></i>`; return add(e, p, 'center'); }
    const done = T.visited.has(p.id), e = h('button', { type: 'button', className: `pin${i === T.at + 1 ? ' next' : ''}${T.fresh === p.id ? ' fresh' : ''}`, 'aria-label': `${p.name}, ${clock(s.start)}${done ? ', stamped' : ''}`, onclick: tap(() => look(i)) });
    e.innerHTML = pinSvg(p.cat, done); e.append(h('span', { className: 'tag' }, p.name)); add(e, p, 'bottom');
  }));
  for (const f of T.look.finds || []) {
    const got = T.found.has(f.id), e = h('button', { type: 'button', className: 'find', 'aria-label': got ? f.name : 'Something to discover', onclick: tap(() => got ? findCard(f) : mystery()) });
    e.innerHTML = findSvg(got); add(e, f, 'center');
  }
  T.fresh = null;
}

function card(...kids) { const c = $('card'); c.replaceChildren(h('button', { type: 'button', className: 'close', 'aria-label': 'Close', onclick: closeCard }, '✕'), ...kids.filter(Boolean)); c.hidden = true; void c.offsetWidth; c.hidden = false; c.scrollTop = 0; clearTimeout(T?.cardTimer); arrange(); }
function closeCard() { $('card').hidden = true; if (T) { clearTimeout(T.cardTimer); arrange(); } }
const photo = w => w?.img ? h('img', { src: w.img, alt: w.name, onerror() { this.remove(); arrange(); } }) : null;

const drawn = p => { const d = h('div', { className: 'art' }); d.setAttribute('aria-hidden', 'true'); d.innerHTML = foodArt(p); return d; };

function look(i) {
  const s = stops()[i], p = s.place; stopCard(i);
  if (T.world && !T.move) { T.follow = true; fly(p); }
}
function stopCard(i, arrived = false) {
  const s = stops()[i], p = s.place, w = T.look.photos?.[p.id], done = T.visited.has(p.id);
  const by = s.leg && `${lasts(Math.max(1, s.leg.mins))} ${{ walk: 'on foot', ride: 'by taxi or transit', drive: 'by car' }[s.leg.mode]} (${s.leg.km < 10 ? s.leg.km.toFixed(1) : Math.round(s.leg.km)} km)`;
  const pick = h('select', { onchange: e => { T.cats[p.id] = e.target.value; save(); rebuild(); } }, ...Object.entries(CATS).map(([k, c]) => h('option', { value: k, selected: k === p.cat }, c.label)));
  card(photo(w) || isFood(p.cat) && drawn(p), h('div', { className: 'body' + (w?.img || isFood(p.cat) ? '' : ' noimg') },
    arrived && h('p', {}, 'Stamped!'), h('h2', {}, p.name), h('p', {}, `${clock(s.start)} to ${clock(s.end)}. ${by ? by + ' to get here.' : 'First stop of the day.'}`),
    p.note.length > 1 && h('p', { className: 'note' }, p.note), w?.about && h('p', { className: arrived ? 'extra' : '' }, w.about), p.offroad && h('p', {}, `This pin is ${Math.round(p.offroad)} km from the nearest road, so travel times to and from it are a rough guess.`), p.address && h('p', { className: arrived ? 'extra' : '' }, p.address),
    h('div', { className: 'actions' }, h('a', { className: 'btn', href: p.url, target: '_blank', rel: 'noopener' }, 'Google Maps'),
      done && !arrived && h('button', { type: 'button', onclick: () => { T.visited.delete(p.id); save(); openDay(T.day); } }, 'Undo stamp'),
      !arrived && T.plan.days.flatMap(d => d.stops).length > 1 && h('button', { type: 'button', onclick: () => { T.out.add(p.id); save(); rebuild(); } }, 'Leave out')),
    !arrived && h('label', {}, p.guessed && !T.cats[p.id] ? 'Kind of place (our guess)' : 'Kind of place', pick),
    w?.img && h('p', { className: 'credit' + (arrived ? ' extra' : '') }, h('a', { href: w.url, target: '_blank', rel: 'noopener' }, 'Photo from Wikipedia'))));
}
function findCard(f, fresh) {
  if (fresh) play('find');
  card(photo(f), h('div', { className: 'body' }, h('h2', {}, fresh ? `You found ${f.name}` : f.name), f.about && h('p', {}, f.about[0].toUpperCase() + f.about.slice(1) + '.'), fresh && h('p', { className: 'extra' }, 'Not on your list, but right on your way.'),
    h('div', { className: 'actions' }, h('a', { className: 'btn', href: f.url, target: '_blank', rel: 'noopener' }, 'Read more'))));
  if (fresh) T.cardTimer = setTimeout(closeCard, 7000);
}
/** The phone's own share menu, or a copied link on computers. Resolves true when the link was copied. */
async function share() {
  const t = T, url = `${location.origin}${location.pathname}?list=${t.list.id}`, title = `${t.list.title} · Wander`;
  if (navigator.share && matchMedia('(pointer: coarse)').matches) {
    try { await navigator.share({ title, text: `Walk through ${t.list.title} in 3D`, url }); return false; } catch (e) { if (e.name === 'AbortError') return false; }
  }
  try { await navigator.clipboard.writeText(url); } catch { prompt('Copy this link to share the trip:', url); return false; }
  if (active(t)) { t.copied = performance.now() + 2500; drawMeta(); setTimeout(() => active(t) && drawMeta(), 2600); }
  return true;
}
$('share').onclick = share;
const mystery = () => card(h('div', { className: 'body noimg' }, h('h2', {}, 'What could this be?'), h('p', {}, 'A sight that isn\'t on your list. Pass by to find out.')));
function dayCard() {
  play('done');
  const list = stops(), i = T.day, total = list.reduce((s, x) => s + (x.leg?.km || 0), 0), next = nextDay(), ll = p => `${p.lat},${p.lon}`, ps = list.map(s => s.place);
  const dir = new URL('https://www.google.com/maps/dir/'); const q = { api: 1, origin: ll(ps[0]), destination: ll(ps.at(-1)), travelmode: list.every(s => !s.leg || s.leg.mode === 'walk') ? 'walking' : 'driving' };
  if (ps.length > 2) q.waypoints = ps.slice(1, -1).slice(0, 9).map(ll).join('|'); dir.search = new URLSearchParams(q);
  const ul = h('ul', { className: 'stamps' }); ul.innerHTML = list.map(s => `<li>${stampSvg(s.place.cat)}</li>`).join('');
  const f = (T.look.finds || []).filter(x => T.found.has(x.id));
  card(h('div', { className: 'body' }, h('h2', { className: 'big' }, `Day ${i + 1} done`), ul,
    h('p', {}, `${plural(list.length, 'stop')}, ${total < 10 ? total.toFixed(1) : Math.round(total)} km, home by ${clock(list.at(-1).end)}.`), f.length > 0 && h('p', {}, `Found on the way: ${f.map(x => x.name).join(', ')}.`),
    h('div', { className: 'actions' }, next >= 0 && h('button', { type: 'button', className: 'go', onclick: () => openDay(next) }, `On to day ${next + 1}`), ps.length > 1 && h('a', { className: 'btn', href: dir.href, target: '_blank', rel: 'noopener' }, 'Directions in Google Maps'),
      h('button', { type: 'button', onclick: async e => { const b = e.currentTarget; if (await share()) { b.textContent = 'Link copied'; setTimeout(() => b.textContent = 'Share', 2500); } } }, 'Share'),
      h('button', { type: 'button', onclick: again }, 'Walk it again'))));
  T.wrapped = true; drawWalk(); if (T.world) frameDay();
}

// ---------- moving ----------
$('walk').onclick = go;
async function go() {
  const t = T; if (!t) return; music(true);
  if (t.move) { t.fast = !t.fast; return drawWalk(); }
  const i = t.at + 1, s = stops()[i]; if (!s) return !t.wrapped ? dayCard() : nextDay() < 0 ? again() : openDay(nextDay());
  closeCard(); t.follow = true; t.fast = false;
  if (!t.world) return collect(i);
  const pos = t.world.hero.pos, here = { lon: pos[0], lat: pos[1] }, prev = i ? stops()[i - 1].place : today().from;
  let leg = t.legs[i];
  if (!prev || km(here, prev) > .06 || !leg?.coords.length) { // wandered off, or routes still loading
    if (km(here, s.place) < .04) { fly(s.place); return collect(i); }
    $('walk').disabled = true; $('walk').textContent = 'Finding the way…';
    // A slow router shouldn't strand anyone: after a few seconds, go straight there.
    const straight = { ...estimateLeg(here, s.place, t.road), coords: [pos, [s.place.lon, s.place.lat]] };
    leg = await Promise.race([routeLeg({ id: 'here', ...here }, s.place, t.road), new Promise(r => setTimeout(r, 4000, straight))]);
    $('walk').disabled = false; if (active(t)) drawWalk();
    if (!active(t) || t.move || stops()[i] !== s && stops()[i]?.place.id !== s.place.id) return;
  }
  const cur = stops()[i]; travel(leg, () => collect(i), { from: t.mins, to: Math.max(t.mins, cur.arrive) });
}
function fly(p) { // stepped by hand: built-in easing ignores ground height until it lands
  const { map } = T.world, c = map.getCenter(); map.stop();
  T.fly = { a: [c.lng, c.lat, map.getZoom(), map.getPitch()], b: [p.lon, p.lat, T.road ? 12.8 : 16.8, 60], f: 0 };
}
function flyStep(dt) {
  const y = T.fly; y.f = still.matches ? 1 : Math.min(1, y.f + dt / 1.3); const e = 1 - (1 - y.f) ** 3, v = y.a.map((n, i) => n + (y.b[i] - n) * e);
  T.world.look({ center: [v[0], v[1]], zoom: v[2], pitch: v[3] }); if (y.f === 1 && (y.rest = (y.rest || 0) + 1) > (T.road ? 40 : 0)) T.fly = null; // let the height settle
}
async function wanderTo(pt) {
  const t = T; if (!t?.world || t.move || t.busy) return;
  const pos = t.world.hero.pos, a = { lon: pos[0], lat: pos[1] }, b = { lon: pt[0], lat: pt[1] }, d = km(a, b);
  if (d < .015 || d > (t.road ? 80 : 4)) return;
  t.busy = true; const leg = await routeLeg(a, b, t.road); t.busy = false;
  if (active(t) && !t.move) { t.follow = true; travel(leg, () => {}, null); }
}
function travel(leg, done, time) {
  const p = path(leg.coords), walk = leg.mode === 'walk', hero = T.world.hero;
  if (p.total < .002) return done();
  hero.mode = walk ? 'walk' : 'car'; hero.moving = true;
  const secs = still.matches ? .05 : walk ? Math.min(20, Math.max(4, p.total * 16)) : Math.min(16, 6 + p.total * .35);
  // Pull back on long legs so the scenery keeps moving at a readable pace.
  const view = Math.max(.35, p.total / (walk ? 2.2 : 3)) * 1000, z = Math.log2(78271.517 * Math.cos(p.coords[0][1] * Math.PI / 180) * 900 / view);
  T.move = { p, d: 0, v: p.total / secs, done, time, zoom: Math.min(T.road ? 14.2 : 17.1, Math.max(9.6, z)), planned: !!time }; drawWalk(); drawMeta();
}
const turn = (a, b, f) => a + ((((b - a) % 360) + 540) % 360 - 180) * f;

function step(dt) {
  const t = T, m = t.move, { hero, map } = t.world;
  settle(dt);
  if (m || !t.follow) t.fly = null;
  if (t.fly) flyStep(dt);
  if (m) {
    m.d = Math.min(m.p.total, m.d + m.v * dt * (t.fast ? 3.5 : performance.now() < t.gaze ? .35 : 1)); const { pos, i } = m.p.at(m.d), f = m.d / m.p.total;
    const ahead = m.p.at(m.d + m.p.total * .02 + .004).pos; hero.pos = pos;
    if (m.d < m.p.total) hero.heading = turn(hero.heading, bearing(pos, ahead), 1 - Math.exp(-dt * 10));
    if (m.time) {
      t.mins = m.time.from + (m.time.to - m.time.from) * f; drawMeta(); t.world.setTime(t.mins);
      if (!m.drawn || performance.now() - m.drawn > 90) { m.drawn = performance.now(); t.world.setLine('walked', [...t.legs.slice(0, t.at + 1).filter(Boolean).flatMap(l => l.coords), ...m.p.coords.slice(0, i + 1), pos]); }
    }
    if (t.follow) {
      const far = m.p.at(m.d + m.p.total * .12 + .03).pos, k = 1 - Math.exp(-dt * 2.6), c = map.getCenter(), g = still.matches ? 1 : 1 - Math.exp(-dt * 5);
      t.world.look({ center: [c.lng + (pos[0] - c.lng) * g, c.lat + (pos[1] - c.lat) * g], zoom: map.getZoom() + (m.zoom - map.getZoom()) * k,
        bearing: still.matches ? map.getBearing() : turn(map.getBearing(), bearing(pos, far), 1 - Math.exp(-dt * .9)), pitch: map.getPitch() + (60 - map.getPitch()) * k });
    }
    discover(); if (!m.time) bump();
    if (m.d >= m.p.total && t.move === m) { t.move = null; t.fast = false; hero.moving = false; m.done(); drawWalk(); drawMeta(); }
    if (t.move || t.world) map.triggerRepaint(); return;
  }
  // Arrow keys or WASD: roam freely, relative to the camera.
  const K = t.keys, x = (K.has('right') ? 1 : 0) - (K.has('left') ? 1 : 0), y = (K.has('up') ? 1 : 0) - (K.has('down') ? 1 : 0);
  if (!x && !y) { if (t.roaming) { t.roaming = hero.moving = false; drawMeta(); map.triggerRepaint(); } return; }
  if (!t.roaming) { t.roaming = true; drawMeta(); } hero.moving = true; if (hero.mode !== 'walk' && !t.road) hero.mode = 'walk';
  const lat = hero.pos[1] * Math.PI / 180, speed = 130 * 78271.517 * Math.cos(lat) / 2 ** map.getZoom() * dt, a = map.getBearing() * Math.PI / 180 + Math.atan2(x, y);
  hero.pos = [hero.pos[0] + Math.sin(a) * speed / (111320 * Math.cos(lat)), hero.pos[1] + Math.cos(a) * speed / 110540];
  hero.heading = turn(hero.heading, a * 180 / Math.PI, 1 - Math.exp(-dt * 12));
  t.world.look({ center: hero.pos, bearing: map.getBearing() + x * dt * 22 }); discover(); bump();
}
function discover() {
  const [lon, lat] = T.world.hero.pos;
  for (const f of T.look.finds || []) if (!T.found.has(f.id) && km({ lon, lat }, f) < T.look.reach * 1.1) { T.found.add(f.id); T.gaze = performance.now() + 1800; save(); drawPins(); drawMeta(); findCard(f, true); return; }
}
function bump() { // walked into one of today's stops
  const [lon, lat] = T.world.hero.pos, i = stops().findIndex(s => !T.visited.has(s.place.id) && km({ lon, lat }, s.place) < (T.road ? .4 : .025));
  if (i >= 0) collect(i);
}
function collect(i) {
  const s = stops()[i], first = !T.visited.has(s.place.id); if (first) play('stamp'); T.visited.add(s.place.id);
  while (T.at + 1 < stops().length && T.visited.has(stops()[T.at + 1].place.id)) T.at++;
  if (i === T.at) T.mins = s.start; T.fresh = s.place.id; save();
  if (T.world) { drawPins(); drawRoute(); T.world.setTime(T.mins); } drawHead(); drawStrip(); stopCard(i, first);
  if (i === T.at) T.mins = s.start;
}

const KEY = { ArrowUp: 'up', ArrowDown: 'down', ArrowLeft: 'left', ArrowRight: 'right', KeyW: 'up', KeyS: 'down', KeyA: 'left', KeyD: 'right' };
addEventListener('keydown', e => {
  if (!T?.world || e.metaKey || e.ctrlKey || e.altKey || e.target.closest?.('input, select')) return;
  if (e.key === 'Escape') return closeCard();
  if (e.code === 'Space' && !e.target.closest?.('button, a')) { e.preventDefault(); return go(); }
  if (KEY[e.code]) { e.preventDefault(); T.keys.add(KEY[e.code]); }
});
addEventListener('keyup', e => T?.keys.delete(KEY[e.code]));
addEventListener('blur', () => T?.keys.clear());
addEventListener('resize', () => { if (T) T.pad = null; });

route();
