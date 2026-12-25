// Turns a bag of places into days. Pure functions, no DOM: used by the app and the tests.
import { CATS } from './categories.js';

const FOOD = new Set(['coffee', 'meal', 'quick', 'sweet']);
export const isFood = c => FOOD.has(c);
const FAR_KM = 25;          // further than this between days means changing base
const COMFY = 10 * 60;      // visiting plus moving, before we'd rather add a day
const DAY_START = 9 * 60, EARLY_START = 8.5 * 60, DAY_END = 22.75 * 60;

export function km(a, b) {
  const r = Math.PI / 180, dLat = (b.lat - a.lat) * r, dLon = (b.lon - a.lon) * r;
  const s = Math.sin(dLat / 2) ** 2 + Math.cos(a.lat * r) * Math.cos(b.lat * r) * Math.sin(dLon / 2) ** 2;
  return 12742 * Math.asin(Math.sqrt(s));
}

export function isRoadTrip(places) {
  return places.some(a => places.some(b => km(a, b) > 60));
}

/** Straight-line estimate of a leg; real street routes replace it once loaded. */
export function estimateLeg(a, b, road = false) {
  const d = km(a, b);
  if (d <= 1.6) return { mode: 'walk', km: d * 1.3, mins: d * 1.3 / 4.6 * 60 };
  if (road) { // pins far from a road mean a long way round
    const w = a.offroad || b.offroad ? 1.6 : 1;
    return { mode: 'drive', km: d * 1.3 * w, mins: 5 + d * 1.3 * w / (d < 25 ? 45 : 85) * 60 };
  }
  return { mode: 'ride', km: d * 1.35, mins: 6 + d * 1.35 / 28 * 60 };
}

const stayMins = p => /parking|\bsign\b/i.test(p.name) ? 10 : CATS[p.cat].mins;

// Appetite: how long after one bite before the next is welcome.
function foodGap(prev, next) {
  if (next === 'sweet' || next === 'coffee') return 25;
  return prev === 'meal' ? 150 : prev === 'quick' ? 90 : 45;
}

/**
 * Walk one day through the clock.
 * `from` is where last night ended, given only when it's far away.
 */
export function simulateDay(stops, { from = null, leg = estimateLeg, road = false } = {}) {
  const out = [];
  let t = from || (stops[0]?.cat === 'coffee') ? EARLY_START : DAY_START;
  let prev = from, cost = 0, hard = 0, lastFood = null, meals = 0, food = 0, coffees = 0, travel = 0;
  for (const p of stops) {
    const c = CATS[p.cat], l = prev ? leg(prev, p, road) : null;
    let depart = t;
    if (l) { t += l.mins; travel += l.mins; }
    const arrive = t;
    let earliest = arrive;
    if (isFood(p.cat)) {
      if (lastFood) earliest = Math.max(earliest, lastFood.end + foodGap(lastFood.cat, p.cat));
      food++; if (p.cat === 'meal') meals++; if (p.cat === 'coffee') coffees++;
    }
    const w = c.windows.find(([, close]) => earliest <= close);
    let start;
    if (w) start = Math.max(earliest, w[0]);
    else { start = earliest; hard++; cost += (earliest - c.windows.at(-1)[1]) * 2; }
    const wait = start - arrive;
    if (prev) cost += wait * 0.3 + Math.max(0, wait - 90) * 0.6;
    start = Math.ceil(start / 5) * 5;
    if (!l) { depart = start; cost += Math.max(0, start - 9.5 * 60) * 0.5; }   // a lazy start is fine, a lost morning isn't
    t = start + stayMins(p);
    if (isFood(p.cat)) lastFood = { cat: p.cat, end: t };
    out.push({ place: p, leg: l, depart, arrive, start, end: t });
    prev = p;
  }
  if (t > DAY_END) { hard++; cost += (t - DAY_END) * 2; }
  hard += Math.max(0, meals - 2) + Math.max(0, food - 5) + Math.max(0, coffees - 1);
  // A day on the road with most of it behind the wheel isn't much of a day.
  if (travel > 300) hard++;
  const busy = stops.length ? t - (out[0]?.depart ?? DAY_START) : 0;
  return { stops: out, cost: cost + travel * 2.2, hard, busy, travel, end: t, active: travel + out.reduce((s, x) => s + x.end - x.start, 0) };
}

function evaluate(days, road, leg, comfy) {
  let cost = 0, hard = 0, prevLast = null;
  for (const d of days) {
    if (!d.length) { hard++; continue; }
    const jump = prevLast ? km(prevLast, d[0]) : 0;
    const r = simulateDay(d, { from: jump > FAR_KM ? prevLast : null, road, leg });
    if (comfy && r.active > COMFY) hard++;
    if (jump > 3 && jump <= FAR_KM) cost += jump * 1.5;
    cost += r.cost + (r.busy / 60) ** 2 * 0.5 + (days.length > 1 ? Math.max(0, 7 - r.busy / 60) * 22 : 0); // prefer even days
    hard += r.hard;
    prevLast = d.at(-1);
  }
  return { cost, hard, total: cost + hard * 500 };
}

function mulberry(a) { return () => { a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }

function nearestOrder(places) {
  const west = [...places].sort((a, b) => a.lat - b.lat)[0], left = new Set(places), out = [west];
  left.delete(west);
  while (left.size) {
    let best, bd = Infinity;
    for (const p of left) { const d = km(out.at(-1), p); if (d < bd) bd = d, best = p; }
    out.push(best); left.delete(best);
  }
  return out;
}

function anneal(places, n, road, iters, seed, leg, comfy) {
  const rand = mulberry(seed), pick = k => Math.floor(rand() * k), order = nearestOrder(places);
  let cur = Array.from({ length: n }, (_, i) => order.slice(Math.floor(i * order.length / n), Math.floor((i + 1) * order.length / n)));
  let e = evaluate(cur, road, leg, comfy), best = cur, be = e;
  for (let i = 0; i < iters; i++) {
    const T = 160 * (1 - i / iters) ** 2 + 0.5, next = cur.map(d => d.slice()), r = rand();
    if (r < 0.5) {
      const a = next[pick(n)]; if (!a.length) continue;
      const [p] = a.splice(pick(a.length), 1), b = next[pick(n)]; b.splice(pick(b.length + 1), 0, p);
    } else if (r < 0.75) {
      const a = next[pick(n)], b = next[pick(n)]; if (!a.length || !b.length) continue;
      const x = pick(a.length), y = pick(b.length); [a[x], b[y]] = [b[y], a[x]];
    } else if (r < 0.92 || n < 2) {
      const a = next[pick(n)]; if (a.length < 2) continue;
      const x = pick(a.length), y = x + 1 + pick(a.length - x); a.splice(x, y - x, ...a.slice(x, y).reverse());
    } else { const x = pick(n), y = pick(n); [next[x], next[y]] = [next[y], next[x]]; }
    const ne = evaluate(next, road, leg, comfy);
    if (ne.total < e.total || rand() < Math.exp((e.total - ne.total) / T)) {
      cur = next; e = ne;
      if (e.total < be.total) best = cur, be = e;
    }
  }
  return { days: best, ...be };
}

/** Plan `places` ({lat, lon, cat}). Pass `days` to force a length; otherwise the shortest comfortable trip wins. */
export function plan(places, { days, leg = estimateLeg } = {}) {
  if (!places.length) return { days: [], road: false, tight: false };
  const road = isRoadTrip(places), iters = 6000 + places.length * 500;
  // Look every leg up once: the search asks for them hundreds of thousands of times.
  const table = new Map(places.map(a => [a, new Map(places.map(b => [b, leg(a, b, road)]))])), quick = (a, b) => table.get(a).get(b);
  const solve = n => [1, 2, 3].map(s => anneal(places, n, road, iters, s * 7919, quick, !days)).sort((a, b) => a.total - b.total)[0];
  let sol;
  if (days) sol = solve(Math.max(1, Math.min(days, places.length)));
  else {
    const mins = places.reduce((s, p) => s + stayMins(p), 0);
    const lower = Math.max(1, Math.ceil(mins / (13 * 60)));
    let best = null;
    for (let n = lower; n <= Math.min(places.length, 21); n++) {
      sol = solve(n);
      if (!best || sol.hard < best.hard) best = sol;
      if (!sol.hard) break;
      if (n > lower + 3 && n > best.days.length + 2) break;
    }
    sol = best;
  }
  return { days: schedule(sol.days, road, leg), road, tight: sol.hard > 0 };
}

/** Clock times for ordered days; call again with real leg durations once routes are known. */
export function schedule(days, road, leg = estimateLeg) {
  let prev = null;
  return days.filter(d => d.length).map(d => {
    const from = prev && km(prev, d[0]) > FAR_KM ? prev : null;
    prev = d.at(-1);
    return { ...simulateDay(d, { from, leg, road }), from };
  });
}

export const clock = m => { m = Math.round(m); const h = Math.floor(m / 60) % 24; return `${h % 12 || 12}:${String(m % 60).padStart(2, '0')} ${h < 12 ? 'AM' : 'PM'}`; };
