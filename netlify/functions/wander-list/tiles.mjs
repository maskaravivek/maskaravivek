// Reads points of interest out of OpenFreeMap vector tiles (Mapbox Vector Tile format).
// Just enough protobuf to get the "poi" layer: names, kinds and positions.
function reader(buf, pos = 0, end = buf.length) {
  const varint = () => { let r = 0, m = 1, b; do { b = buf[pos++]; r += (b & 127) * m; m *= 128; } while (b & 128); return r; };
  return {
    varint, more: () => pos < end,
    bytes() { const n = varint(); pos += n; return buf.subarray(pos - n, pos); },
    skip(wire) { if (wire === 0) varint(); else if (wire === 1) pos += 8; else if (wire === 2) pos += varint(); else if (wire === 5) pos += 4; else throw new Error('bad tile'); },
  };
}
function* fields(buf) {
  const r = reader(buf);
  while (r.more()) {
    const tag = r.varint(), wire = tag & 7;
    if (wire === 2) yield [tag >> 3, r.bytes()];
    else if (wire === 0) yield [tag >> 3, r.varint()];
    else r.skip(wire);
  }
}
const text = new TextDecoder(), zig = n => n % 2 ? -(n + 1) / 2 : n / 2;

export function decodePois(buf, z, x, y) {
  const out = [];
  for (const [f, layer] of fields(buf)) {
    if (f !== 3) continue;
    const keys = [], vals = [], feats = []; let name = '', extent = 4096;
    for (const [k, v] of fields(layer)) {
      if (k === 1) name = text.decode(v); else if (k === 2) feats.push(v); else if (k === 3) keys.push(text.decode(v));
      else if (k === 4) { const s = [...fields(v)].find(e => e[0] === 1); vals.push(s ? text.decode(s[1]) : null); }
      else if (k === 5) extent = v;
    }
    if (name !== 'poi') continue;
    for (const feat of feats) {
      const p = {}; let g = null;
      for (const [k, v] of fields(feat)) {
        if (k === 2) { const r = reader(v); while (r.more()) { const key = keys[r.varint()]; p[key] = vals[r.varint()]; } }
        if (k === 4) { const r = reader(v); r.varint(); g = [zig(r.varint()), zig(r.varint())]; }
      }
      if (!g || !p.name) continue;
      const n = 2 ** z, ty = (y + g[1] / extent) / n;
      out.push({ name: p.name, alt: p['name:en'] || p['name:latin'] || '', kinds: [p.subclass, p.class].filter(Boolean),
        lon: (x + g[0] / extent) / n * 360 - 180, lat: Math.atan(Math.sinh(Math.PI * (1 - 2 * ty))) * 180 / Math.PI });
    }
  }
  return out;
}

let template;
export async function poisNear(places) {
  const get = (u, ms = 8000) => fetch(u, { signal: AbortSignal.timeout(ms) });
  template ??= (await (await get('https://tiles.openfreemap.org/planet')).json()).tiles[0];
  const Z = 14, tiles = new Set(places.map(p => {
    const s = Math.sin(p.lat * Math.PI / 180), n = 2 ** Z;
    return `${Math.floor((p.lon + 180) / 360 * n)}/${Math.floor((0.5 - Math.log((1 + s) / (1 - s)) / (4 * Math.PI)) * n)}`;
  }));
  const lists = await Promise.all([...tiles].map(async t => {
    const [x, y] = t.split('/').map(Number);
    const res = await get(template.replace('{z}', Z).replace('{x}', x).replace('{y}', y));
    if (res.status === 404) return [];
    if (!res.ok) throw new Error(`tile ${res.status}`);
    return decodePois(new Uint8Array(await res.arrayBuffer()), Z, x, y);
  }));
  return lists.flat();
}
