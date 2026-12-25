// Reads shared Google Maps lists. Browsers can't do this themselves (no CORS).
import { poisNear } from './tiles.mjs';
import { categorize } from '../../../content/demos/wander/categories.js';

const LIST_ID = /^[\w-]{16,64}$/;

export class UserError extends Error {}

const isGoogleHost = h => /^(maps\.app\.goo\.gl|goo\.gl|(www\.|maps\.)?google\.(com|[a-z]{2}|com?\.[a-z]{2}))$/.test(h);

function idFromUrl(u) {
  const s = decodeURIComponent(u);
  return s.match(/placelists\/list\/([\w-]{16,64})/)?.[1] ?? s.match(/!11m\d+!2s([\w-]{16,64})/)?.[1];
}

/** Accepts a share link, a full Maps URL or a bare list id. Only ever requests Google hosts. */
export async function resolveListId(input) {
  input = String(input || '').trim();
  if (LIST_ID.test(input)) return input;
  let url;
  try { url = new URL(/^https?:/.test(input) ? input : `https://${input}`); }
  catch { throw new UserError("That doesn't look like a link."); }
  for (let hop = 0; hop < 6; hop++) {
    if (!isGoogleHost(url.hostname)) throw new UserError('Paste a Google Maps list link. They usually start with maps.app.goo.gl.');
    const id = idFromUrl(url.href);
    if (id) return id;
    url.protocol = 'https:';
    const res = await fetch(url, { redirect: 'manual', headers: { 'user-agent': 'curl/8' }, signal: AbortSignal.timeout(15000) });
    await res.body?.cancel();
    const next = res.headers.get('location');
    if (!next) break;
    url = new URL(next, url);
  }
  throw new UserError('That link opens a single place or a map view, not a saved list. In Google Maps, open the list and use Share.');
}

export function parseList(text) {
  const d = JSON.parse(text.slice(text.indexOf('\n') + 1))[0];
  if (!d?.[8]) throw new UserError('That list is empty or private. Set it to "Anyone with the link" in Google Maps.');
  return {
    id: d[0][0], title: d[4] || 'Untitled list', description: d[5] || '',
    places: d[8].filter(i => i?.[1]?.[5]).map(i => {
      const fid = i[1][6] || [];
      const cid = fid[1] ? BigInt.asUintN(64, BigInt(fid[1])).toString() : null;
      return {
        id: cid || `${i[1][5][2]},${i[1][5][3]}`, name: i[2], note: (i[3] || '').trim(),
        address: i[1][4] || '', lat: i[1][5][2], lon: i[1][5][3],
        url: cid ? `https://www.google.com/maps?cid=${cid}` : `https://www.google.com/maps/search/?api=1&query=${i[1][5][2]},${i[1][5][3]}`,
      };
    }),
  };
}

// OpenStreetMap knows what kind of place most of these are; Google's list doesn't say.
const words = s => new Set(s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/\(.*?\)/g, ' ')
  .split(/[^\p{L}\p{N}]+/u).filter(w => w.length > 2 && !/^(the|and|roma|rome|dubai|london|edinburgh|restaurant|cafe|trattoria|ristorante|osteria|pizzeria|dei|del|alla|con)$/.test(w)));

/** Best-named map label near each place -> { placeId: ["ice_cream", ...] }. */
const TRANSIT = new Set(['bus', 'bus_stop', 'railway', 'subway', 'station', 'tram_stop', 'halt', 'bicycle_parking', 'bicycle_rental', 'parking', 'entrance', 'ferry_terminal']);
export function matchKinds(places, pois) {
  const out = {};
  // Stops and stations are often named after the landmark next to them.
  pois = pois.filter(e => !e.kinds.some(k => TRANSIT.has(k)));
  for (const p of places) {
    const want = words(p.name.replace(/(\S{4,}.*?)\s[-|–]\s.*$/, '$1')); const first = [...want][0]; let best = 0;
    for (const e of pois) {
      if (Math.hypot((e.lat - p.lat) * 111, (e.lon - p.lon) * 111 * Math.cos(p.lat * Math.PI / 180)) > 0.25) continue;
      const have = words(`${e.name} ${e.alt}`);
      const hits = [...want].filter(w => have.has(w)).length;
      // One shared word only counts if it's the name itself, not the area ("L'ETO Soho" is not "Soho Barbers").
      if (hits === 1 && !have.has(first)) continue;
      const score = hits / Math.max(1, Math.min(want.size, have.size));
      if (score >= 0.5 && score > best) { best = score; out[p.id] = e.kinds; }
    }
  }
  return out;
}

/** `store` optionally remembers place types between calls: { read(id), write(id, tags) }. */
export async function getList(id, store) {
  const u = `https://www.google.com/maps/preview/entitylist/getlist?authuser=0&hl=en&gl=us&pb=!1m4!1s${id}!2e1!3m1!1e1!2e2!3e2!4i500!16b1`;
  const res = await fetch(u, { signal: AbortSignal.timeout(15000) });
  if (!res.ok) throw new UserError("Google wouldn't open that list. Check that sharing is set to \"Anyone with the link\".");
  const list = parseList(await res.text());
  // `tags` holds an entry (maybe empty) for every place already looked up.
  const tags = await store?.read(id).catch(() => null) || {};
  const todo = list.places.filter(p => !(p.id in tags));
  const found = todo.length ? await poisNear(todo).then(pois => matchKinds(todo, pois)).catch(e => {
    console.warn('Place types unavailable, using names only:', e.message); return null;
  }) : null;
  if (found) {
    for (const p of todo) tags[p.id] = found[p.id] || [];
    await store?.write(id, tags).catch(() => {});
  }
  const cats = list.places.map(p => categorize(p, tags[p.id] || []));
  // If we can't tell what something is, assume it's like the rest of the list.
  const known = cats.filter(Boolean);
  const food = known.filter(c => ['meal', 'quick', 'coffee', 'sweet'].includes(c)).length;
  const fallback = known.length && food / known.length > 0.6 ? 'meal' : 'sight';
  list.places.forEach((p, i) => { p.cat = cats[i] || fallback; p.guessed = !cats[i]; });
  return list;
}

/** What both servers answer: [status, body]. */
export async function answer(link, store) {
  try { return [200, await getList(await resolveListId(link), store)]; }
  catch (e) {
    if (e instanceof UserError) return [400, { error: e.message }];
    console.error(e);
    return [502, { error: "Couldn't read that list from Google just now. Try again in a moment." }];
  }
}
