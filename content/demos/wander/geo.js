// Real street routes (OSRM) and nearby sights (Wikipedia). Both are optional: the trip works without them.
import { km, estimateLeg, isFood } from './planner.js';

const OFFROAD = 3000; // metres from a pin to the nearest road before we stop trusting routes
const cache = new Map();
let queue = Promise.resolve();   // one request at a time: it's a shared community server
// Real routes are kept in the browser, so a trip that loaded once draws the same streets next time.
const keep = globalThis.localStorage;
const saved = k => { try { return JSON.parse(keep.getItem('wander.route.' + k)); } catch { return null; } };
const save = (k, r) => { try { keep.setItem('wander.route.' + k, JSON.stringify(r)); } catch {} };
function polite(fn) { const r = queue.then(fn); queue = r.catch(() => {}); return r; }

/** Real driving times between every pair of places, in one request. Returns a leg function for the planner. */
export async function driveTimes(places, road, saved) {
  const at = new Map(places.map((p, i) => [p.id, i])), ids = places.map(p => p.id).join(); let t = saved?.ids === ids ? saved : null;
  if (!t && places.length > 1 && places.length <= 90) try {
    const res = await fetch(`https://routing.openstreetmap.de/routed-car/table/v1/driving/${places.map(p => `${p.lon},${p.lat}`).join(';')}?annotations=duration,distance`, { signal: AbortSignal.timeout(30000) });
    const d = await res.json(); if (d.code === 'Ok') t = { ids, durations: d.durations, distances: d.distances, off: d.sources.map(s => s.distance) };
  } catch {}
  // A pin far from any road can't be routed to honestly, so those legs stay estimates.
  if (t) places.forEach((p, i) => { const m = t.off[i]; if (m > OFFROAD) p.offroad = m / 1000; });
  const leg = (a, b) => {
    const est = estimateLeg(a, b, road), i = at.get(a.id), j = at.get(b.id), s = t?.durations[i]?.[j];
    if (est.mode === 'walk' || s == null || a.offroad || b.offroad) return est;
    return { mode: est.mode, km: t.distances[i][j] / 1000, mins: carMins(s, est.mode) };
  };
  return { leg, table: t };
}
const carMins = (secs, mode) => mode === 'ride' ? secs / 60 * 1.15 + 6 : secs / 60 + 3;

/** -> { mode, km, mins, coords, real } */
export function routeLeg(a, b, road) {
  const est = estimateLeg(a, b, road), key = [est.mode, a.lon, a.lat, b.lon, b.lat].join();
  const straight = { ...est, coords: [[a.lon, a.lat], [b.lon, b.lat]], real: false };
  if (km(a, b) < 0.02 || a.offroad || b.offroad) return Promise.resolve(straight);
  if (!cache.has(key)) { const old = saved(key); if (old) cache.set(key, Promise.resolve(old)); }
  if (!cache.has(key)) {
    const kind = est.mode === 'walk' ? 'routed-foot' : 'routed-car';
    const ask = async () => {
      const res = await fetch(`https://routing.openstreetmap.de/${kind}/route/v1/driving/${a.lon},${a.lat};${b.lon},${b.lat}?overview=full&geometries=geojson`, { signal: AbortSignal.timeout(9000) });
      const data = await res.json(), r = data.routes?.[0];
      if (!r) throw new Error('no route');
      [a, b].forEach((p, i) => { const m = data.waypoints?.[i]?.distance; if (m > OFFROAD) p.offroad = m / 1000; });
      if (a.offroad || b.offroad) return { ...straight, ...estimateLeg(a, b, road) };
      const d = r.distance / 1000;
      if (d > km(a, b) * 6 + 3) throw new Error('silly detour');
      const mins = est.mode === 'walk' ? d / 4.6 * 60 : carMins(r.duration, est.mode);
      const round = r.geometry.coordinates.map(c => c.map(n => +n.toFixed(6)));
      const out = { mode: est.mode, km: d, mins, coords: [[a.lon, a.lat], ...round, [b.lon, b.lat]], real: true };
      save(key, out); return out;
    };
    const again = async e => { if (e.message === 'silly detour') throw e; await new Promise(r => setTimeout(r, 700)); return ask(); };
    cache.set(key, polite(() => ask().catch(again)).catch(() => { cache.delete(key); return straight; }));
  }
  return cache.get(key);
}

export function path(coords) {
  const cum = [0];
  for (let i = 1; i < coords.length; i++) cum.push(cum[i - 1] + km({ lon: coords[i - 1][0], lat: coords[i - 1][1] }, { lon: coords[i][0], lat: coords[i][1] }));
  const total = cum.at(-1);
  return {
    coords, total,
    at(d) {
      d = Math.max(0, Math.min(total, d));
      let lo = 0, hi = cum.length - 1;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (cum[m] <= d) lo = m; else hi = m; }
      const f = cum[hi] > cum[lo] ? (d - cum[lo]) / (cum[hi] - cum[lo]) : 0, A = coords[lo], B = coords[hi];
      return { pos: [A[0] + (B[0] - A[0]) * f, A[1] + (B[1] - A[1]) * f], i: lo };
    },
  };
}
export function bearing(a, b) {
  return Math.atan2((b[0] - a[0]) * Math.cos(a[1] * Math.PI / 180), b[1] - a[1]) * 180 / Math.PI;
}

const DULL = /\b(station|school|college|university|company|corporation|newspaper|embassy|ministry|agency|hotel|street|road|highway|motorway|airport|football|club|event|riots?|attack|bombing|battle|crash|fire|election|assassination|disaster|bank|hospital|programme|television|festival|constituency|council|census|town|city|capital|village|county|district|ward|parish|rione|community|settlement|locality|neighbou?rhood|organi[sz]ation|court|parliament|former|proposed|demolished|destroyed|unbuilt)\b/i;
const norm = s => s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/[^a-z0-9]+/g, ' ').trim();
function sameName(a, b) {
  a = norm(a.replace(/\(.*?\)/g, '')); b = norm(b.replace(/\(.*?\)/g, ''));
  if (!a || !b) return false;
  return a === b || (Math.min(a.length, b.length) > 5 && (` ${a} `.includes(` ${b} `) || ` ${b} `.includes(` ${a} `)));
}

/** Ask Wikipedia, one request at a time: it refuses bursts. Answers are kept in the browser for a month. */
let wikiQueue = Promise.resolve();
function wiki(ask, alive = () => true) {
  const key = 'wander.wiki.' + Object.values(ask).join(); let old;
  try { old = JSON.parse(keep.getItem(key)); } catch {}
  if (old && Date.now() - old.at < 30 * 864e5) return Promise.resolve(old);
  const run = async () => {
    const q = new URLSearchParams({ action: 'query', format: 'json', formatversion: 2, origin: '*', ...ask, prop: 'pageimages|coordinates|description|info', pithumbsize: 480, pilimit: 50, colimit: 50 });
    for (const last of [false, false, true]) {
      if (!alive()) return null;
      let wait = 2;
      try {
        const res = await fetch(`https://en.wikipedia.org/w/api.php?${q}`, { signal: AbortSignal.timeout(9000) });
        if (res.ok) {
          const d = (await res.json()).query || {}, out = { at: Date.now(), moves: [...d.normalized || [], ...d.redirects || []].map(m => ({ from: m.from, to: m.to })),
            // Only pages with a picture and a place on the map are any use here.
            pages: (d.pages || []).filter(p => p.coordinates && p.thumbnail).map(p => ({ id: 'w' + p.pageid, name: p.title.replace(/ \(.*\)$/, ''), title: p.title, lat: p.coordinates[0].lat, lon: p.coordinates[0].lon,
              img: p.thumbnail.source, about: p.description || '', size: p.length || 0, url: `https://en.wikipedia.org/wiki/${encodeURIComponent(p.title.replace(/ /g, '_'))}` })) };
          try { keep.setItem(key, JSON.stringify(out)); } catch {}
          return out;
        }
        if (res.status !== 429 && res.status < 500) return null;
        wait = Math.min(20, +res.headers.get('retry-after') || 5);
      } catch {}
      if (!last) await new Promise(r => setTimeout(r, wait * 1000));
    }
    return null;
  };
  const r = wikiQueue.then(run); wikiQueue = r; return r;
}

/** Photos for the day's stops, and sights the route passes that aren't on the list. */
export async function lookAround(stops, legs, road, { places, city, early, alive = () => true }) {
  const line = legs.flatMap(l => l.coords), sights = stops.filter(p => !isFood(p.cat)), pages = new Map(), photos = {};
  const add = list => list?.forEach(p => pages.set(p.id, p));
  // One request looks up the whole trip by name; only what's left needs a search nearby.
  const known = places.filter(p => !isFood(p.cat));
  if (known.length) {
    // "Natural History Museum" is many places; "Natural History Museum, London" is one.
    const asked = known.map(p => p.name.split(/ [|–-] /)[0].replace(/[|#<>[\]{}]/g, ' ').trim()), full = asked.map(n => `${n}, ${city}`);
    // "Museum of The Future" is filed as "Museum of the Future", and an overlook is best shown by what it looks over.
    const tidy = asked.map(n => n.replace(/(?<=\S )(The|Of|And|At|In|On)(?= )/g, w => w.toLowerCase()).replace(/( (Overlook|Lookout|Viewpoint|Parking Lot|Parking|Trailhead|Sign))+$/i, ''));
    const found = await wiki({ titles: [...new Set([...tidy, ...full, ...asked])].slice(0, 50).join('|'), redirects: 1 });
    add(found?.pages);
    known.forEach((s, i) => {
      for (let t of [full[i], asked[i], tidy[i]]) {
        for (const m of found?.moves || []) if (m.from === t) t = m.to;
        const w = found?.pages.find(p => p.title === t && km(p, s) < (road ? 30 : 3)); if (w) return photos[s.id] = w;
      }
    });
    early?.({ ...photos });
  }
  const spots = [], near2 = (a, r) => spots.some(b => km(a, b) < r);
  if (line.length > 1) {
    const p = path(line), n = Math.min(3, Math.max(2, Math.ceil(p.total / (road ? 40 : 1.2))));
    for (let i = 0; i < n; i++) { const [lon, lat] = p.at(p.total * (i + .5) / n).pos; if (!near2({ lon, lat }, road ? 5 : .5)) spots.push({ lon, lat }); }
  } else if (stops[0]) spots.push(stops[0]);
  for (const s of sights) if (spots.length < 4 && !photos[s.id] && !near2(s, road ? 3 : .25)) spots.push(s);
  for (const p of spots) if (alive()) add((await wiki({ generator: 'geosearch', ggscoord: `${p.lat.toFixed(3)}|${p.lon.toFixed(3)}`, ggsradius: road ? 10000 : 900, ggslimit: 50 }, alive))?.pages);
  const all = [...pages.values()];
  for (const s of sights) if (!photos[s.id]) {
    // A pub called "Waxy O'Connor's London" is not London.
    const m = all.filter(w => sameName(w.name, s.name) && norm(w.name) !== norm(city) && !/\b(capital|city|town|borough|district)\b/i.test(w.about) && km(w, s) < (road ? 8 : 1)).sort((a, b) => b.size - a.size)[0];
    if (m) photos[s.id] = m;
  }
  const reach = road ? 2.5 : 0.11, near = [];
  const sample = path(line.length > 1 ? line : [[0, 0], [0, 0]]), step = road ? .5 : .03, pts = [];
  if (line.length > 1) for (let d = 0; d <= sample.total; d += Math.max(step, sample.total / 1500)) pts.push(sample.at(d).pos);
  for (const w of all) {
    if (w.size < 7000 || DULL.test(w.about) || DULL.test(w.name) || /\b\d{4}\b/.test(w.name) || places.some(p => sameName(p.name, w.name))) continue;
    if (pts.some(p => km({ lon: p[0], lat: p[1] }, w) < reach)) near.push(w);
  }
  near.sort((a, b) => b.size - a.size);
  const finds = [];
  for (const w of near) if (finds.length < 7 && finds.every(f => km(f, w) > (road ? 3 : .1))) finds.push(w);
  return { photos, finds, reach };
}
