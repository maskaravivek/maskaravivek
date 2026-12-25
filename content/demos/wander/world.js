// The 3D city: map style, light through the day, terrain, and the little traveler.
import * as THREE from 'three';

const ROOFS = {
  coral: ['#ff9d7a', '#ffb68c', '#f98d83', '#ffc79a', '#ee7f86', '#ffa98f'],
  sand: ['#ffd18a', '#ffc27a', '#f7a978', '#ffe0a8', '#ee9c70', '#ffcf9e'],
  slate: ['#d3b4d6', '#eab3b8', '#b3b6e0', '#f3c9b0', '#c2a5cf', '#e6c6de'],
};
const LIGHT = { // [ground, road, water, park, sky, roof tint]
  city: {
    morning: ['#5f7cc9', '#83a0e0', '#46c8d8', '#53b48b', '#bfe3ff', '#fff0df', .28],
    day:     ['#4c66b8', '#6d87d2', '#31b7ca', '#42a07f', '#9fd4f5', '#ffffff', .25],
    golden:  ['#3f4590', '#5b63b0', '#1c9fb0', '#2f7f6d', '#ffb28a', '#ffc9a8', .38],
    night:   ['#262b5e', '#3e4688', '#15798c', '#22604f', '#1d2150', '#a79be8', .5],
  },
  wild: {
    morning: ['#eba468', '#fff0c9', '#2fb3b0', '#7fa35c', '#bfe3ff', '#fff0df', .28],
    day:     ['#e28b50', '#ffe9bd', '#25a6a0', '#729a55', '#8fd3f2', '#ffffff', .25],
    golden:  ['#cf6444', '#ffd3a0', '#1f8f93', '#63814f', '#ffb28a', '#ffc9a8', .38],
    night:   ['#5b3463', '#a3789b', '#1b6a7c', '#41594f', '#1d2150', '#a79be8', .5],
  },
};
export const phaseAt = m => m < 11 * 60 ? 'morning' : m < 16 * 60 ? 'day' : m < 18.75 * 60 ? 'golden' : 'night';

// A tinted lamp turns shaded walls plum, like the sketch.
const lamp = p => ({ anchor: 'viewport', color: { morning: '#ffd9e2', day: '#ffc4d6', golden: '#ff9cc2', night: '#a08cff' }[p], intensity: .55, position: [1.3, 215, 35] });

const roofExpr = (set, tint, k) => {
  const mix = c => { const a = new THREE.Color(c), b = new THREE.Color(tint); if (tint !== '#ffffff') a.lerp(a.clone().multiply(b), k + .3); return '#' + a.getHexString(); };
  const c = ROOFS[set].map(mix);
  const key = ['%', ['+', ['to-number', ['id'], 0], ['round', ['*', 7, ['to-number', ['get', 'render_height'], 5]]]], 6];
  return ['match', key, 0, c[0], 1, c[1], 2, c[2], 3, c[3], 4, c[4], c[5]];
};

const DEM = { type: 'raster-dem', tiles: ['https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png'], encoding: 'terrarium', tileSize: 256, maxzoom: 13, attribution: 'Terrain: Mapzen / AWS' };
function style(road, roofs, p) {
  const [ground, street, water, park, sky, tint, k] = LIGHT[road ? 'wild' : 'city'][p];
  const src = { source: 'omt' };
  const wide = (a, b, c) => ['interpolate', ['exponential', 1.6], ['zoom'], 8, a, 14, b, 18, c];
  return {
    version: 8,
    glyphs: 'https://tiles.openfreemap.org/fonts/{fontstack}/{range}.pbf',
    sources: {
      omt: { type: 'vector', url: 'https://tiles.openfreemap.org/planet' },
      ...(road && { dem: DEM, dem2: { ...DEM } }),
    },
    sky: { 'sky-color': sky, 'horizon-color': sky, 'fog-color': ground, 'fog-ground-blend': .75, 'horizon-fog-blend': .6, 'sky-horizon-blend': .8 },
    light: lamp(p),
    ...(road && { terrain: { source: 'dem', exaggeration: 1.5 } }),
    layers: [
      { id: 'ground', type: 'background', paint: { 'background-color': ground } },
      { id: 'green', type: 'fill', ...src, 'source-layer': 'landcover', filter: ['in', 'class', 'wood', 'grass', 'wetland'], paint: { 'fill-color': park, 'fill-opacity': road ? .55 : 1 } },
      { id: 'park', type: 'fill', ...src, 'source-layer': 'landuse', filter: ['in', 'class', 'cemetery', 'pitch', 'zoo', 'park'], paint: { 'fill-color': park } },
      ...(road ? [{ id: 'shade', type: 'hillshade', source: 'dem2', paint: { 'hillshade-shadow-color': '#7a2f45', 'hillshade-highlight-color': '#ffdf9e', 'hillshade-accent-color': '#a8433f', 'hillshade-exaggeration': .55 } }] : []),
      { id: 'water', type: 'fill', ...src, 'source-layer': 'water', paint: { 'fill-color': water } },
      { id: 'river', type: 'line', ...src, 'source-layer': 'waterway', paint: { 'line-color': water, 'line-width': wide(1, 2, 8) } },
      { id: 'street', type: 'line', ...src, 'source-layer': 'transportation', minzoom: 12, filter: ['!in', 'class', 'motorway', 'trunk', 'primary', 'ferry', 'rail', 'transit'], layout: { 'line-cap': 'round' }, paint: { 'line-color': street, 'line-opacity': .7, 'line-width': wide(.3, 1.2, 9) } },
      { id: 'avenue', type: 'line', ...src, 'source-layer': 'transportation', filter: ['in', 'class', 'motorway', 'trunk', 'primary'], layout: { 'line-cap': 'round' }, paint: { 'line-color': street, 'line-width': wide(1.2, 4, 22) } },
      { id: 'building', type: 'fill-extrusion', ...src, 'source-layer': 'building', minzoom: 13, filter: ['!=', ['get', 'hide_3d'], true], paint: {
        'fill-extrusion-color': roofExpr(roofs, tint, k), 'fill-extrusion-vertical-gradient': true,
        'fill-extrusion-height': ['interpolate', ['linear'], ['zoom'], 13, 0, 14, ['max', 4, ['to-number', ['get', 'render_height'], 6]]],
        'fill-extrusion-base': ['to-number', ['get', 'render_min_height'], 0] } },
      { id: 'names', type: 'symbol', ...src, 'source-layer': 'place', filter: ['in', 'class', 'city', 'town', 'village', 'suburb', 'quarter', 'neighbourhood'],
        layout: { 'text-field': ['coalesce', ['get', 'name:en'], ['get', 'name']], 'text-font': ['Noto Sans Bold'], 'text-size': 13, 'text-max-width': 7 },
        paint: { 'text-color': '#ffffff', 'text-halo-color': '#1d2150', 'text-halo-width': 1.6, 'text-opacity': .9 } },
    ],
  };
}

function toon(color) { return new THREE.MeshLambertMaterial({ color }); }
const INK = new THREE.MeshBasicMaterial({ color: '#1d2150', side: THREE.BackSide });
function part(geo, color, x, y, z, grow = 1.6) { // mesh with an ink outline
  const g = new THREE.Group(), m = new THREE.Mesh(geo, toon(color)), o = new THREE.Mesh(geo, INK);
  geo.computeBoundingBox(); const s = geo.boundingBox.getSize(new THREE.Vector3());
  o.scale.set(1 + grow * 2 / s.x, 1 + grow * 2 / s.y, 1 + grow * 2 / s.z);
  g.add(m, o); g.position.set(x, y, z); return g;
}
// Models face +y, stand on z = 0, and are about 60 units tall.
function person() {
  const g = new THREE.Group(), cap = (r, l) => new THREE.CapsuleGeometry(r, l, 6, 14).rotateX(Math.PI / 2);
  const limb = (x, z, l, r, c) => { const pivot = new THREE.Group(); pivot.position.set(x, 0, z); pivot.add(part(cap(r, l), c, 0, 0, -l / 2 - r / 2, 1.2)); g.add(pivot); return pivot; };
  const legs = [limb(-5, 20, 10, 3.6, '#1d2150'), limb(5, 20, 10, 3.6, '#1d2150')];
  const arms = [limb(-12, 36, 9, 3, '#ff4f5e'), limb(12, 36, 9, 3, '#ff4f5e')];
  g.add(part(cap(10, 10), '#ff4f5e', 0, 0, 28));
  g.add(part(new THREE.BoxGeometry(15, 9, 18), '#2bc4ae', 0, -11, 30));
  g.add(part(new THREE.SphereGeometry(10.5, 20, 16), '#ffd9b3', 0, 0, 50));
  g.add(part(new THREE.SphereGeometry(11, 20, 10, 0, Math.PI * 2, 0, Math.PI / 2).rotateX(Math.PI / 2), '#ffe14d', 0, 0, 53, .8));
  g.add(part(new THREE.CylinderGeometry(16, 16, 2, 24).rotateX(Math.PI / 2), '#ffe14d', 0, 0, 53, 1.2));
  g.userData.step = (t, on) => { const s = on ? Math.sin(t * 11) * .75 : 0; legs[0].rotation.x = s; legs[1].rotation.x = -s; arms[0].rotation.x = -s; arms[1].rotation.x = s; g.position.z = on ? Math.abs(Math.cos(t * 11)) * 2.5 : 0; };
  return g;
}
function car() {
  const g = new THREE.Group(), box = (x, y, z) => new THREE.BoxGeometry(x, y, z);
  g.add(part(box(30, 60, 14), '#ffe14d', 0, 0, 14), part(box(26, 32, 13), '#fff3b0', 0, -4, 27), part(box(27, 25, 8), '#7fd0ee', 0, -4, 27, 0), part(box(22, 14, 6), '#ff4f5e', 0, -5, 37));
  const wheel = new THREE.CylinderGeometry(7.5, 7.5, 6, 18).rotateZ(Math.PI / 2);
  for (const x of [-15, 15]) for (const y of [-18, 18]) g.add(part(wheel, '#3a3f6e', x, y, 7.5, 1));
  g.userData.step = (t, on) => { g.position.z = on ? Math.abs(Math.sin(t * 16)) * 1.5 : 0; };
  return g;
}

export function createWorld(container, { places, road, minutes, compact = false }) {
  const midLat = places[0].lat, phase0 = phaseAt(minutes);
  const roofs = Math.abs(midLat) < 31 ? 'sand' : Math.abs(midLat) > 50 ? 'slate' : 'coral';
  const bounds = new maplibregl.LngLatBounds(); places.forEach(p => bounds.extend([p.lon, p.lat]));
  const map = new maplibregl.Map({
    container, style: style(road, roofs, phase0), bounds, fitBoundsOptions: { padding: 80 }, pitch: 50, maxPitch: 75, attributionControl: false,
    canvasContextAttributes: { antialias: true }, keyboard: false,
  });
  map.addControl(new maplibregl.AttributionControl({ compact, customAttribution: 'Routes: FOSSGIS OSRM · Sights: Wikipedia' }), 'bottom-right');

  // On phones the credits show for a few seconds, then fold into the "i" button.
  if (compact) map.once('idle', () => setTimeout(() => { const c = container.querySelector('.maplibregl-compact-show'); c?.classList.remove('maplibregl-compact-show'); c?.removeAttribute('open'); }, 6000));

  const hero = { pos: [places[0].lon, places[0].lat], heading: 0, mode: 'walk', moving: false, shown: false, aside: 0 };
  const layer = {
    id: 'hero', type: 'custom', renderingMode: '3d',
    onAdd(_, gl) {
      this.scene = new THREE.Scene(); this.camera = new THREE.Camera();
      const sun = new THREE.DirectionalLight('#fff', 2); sun.position.set(-60, -90, 120);
      this.scene.add(new THREE.HemisphereLight('#fff', '#8a7fd0', 2), sun);
      this.models = { walk: person(), car: car() };
      this.shadow = new THREE.Mesh(new THREE.CircleGeometry(16, 24), new THREE.MeshBasicMaterial({ color: '#1d2150', transparent: true, opacity: .4 }));
      this.root = new THREE.Group(); this.root.add(this.shadow, this.models.walk, this.models.car); this.scene.add(this.root);
      this.renderer = new THREE.WebGLRenderer({ canvas: map.getCanvas(), context: gl, antialias: true });
      this.renderer.autoClear = false;
    },
    render(gl, args) {
      if (!hero.shown) return;
      const walking = hero.mode === 'walk', m = walking ? this.models.walk : this.models.car, t = performance.now() / 1000;
      this.models.walk.visible = walking; this.models.car.visible = !walking;
      m.userData.step(t, hero.moving);
      const alt = road ? map.queryTerrainElevation(hero.pos) || 0 : 0;
      const o = maplibregl.MercatorCoordinate.fromLngLat(hero.pos, alt), s = o.meterInMercatorCoordinateUnits();
      // Constant size on screen: a traveler you can always find, at any zoom.
      const mpp = 78271.517 * Math.cos(hero.pos[1] * Math.PI / 180) / 2 ** map.getZoom();
      const k = s * mpp * (walking ? 1.15 : 1.05);
      // When standing still, step out from behind the pin.
      hero.aside += ((hero.moving ? 0 : 1) - hero.aside) * .12; if (hero.aside > .01 && hero.aside < .99) map.triggerRepaint();
      const b = map.getBearing() * Math.PI / 180; this.root.position.set(Math.cos(b) * 36 * hero.aside, -Math.sin(b) * 36 * hero.aside, 0);
      this.root.rotation.z = -hero.heading * Math.PI / 180;
      this.camera.projectionMatrix.fromArray(args.defaultProjectionData.mainMatrix)
        .multiply(new THREE.Matrix4().makeTranslation(o.x, o.y, o.z)).multiply(new THREE.Matrix4().makeScale(k, -k, k));
      this.renderer.resetState(); this.renderer.clearDepth();
      this.renderer.render(this.scene, this.camera); this.renderer.resetState();
    },
  };

  let phase = phase0;
  const ready = new Promise((ok, fail) => {
    map.once('style.load', () => {
      const line = d => ({ type: 'geojson', data: { type: 'Feature', geometry: { type: 'LineString', coordinates: d } } });
      map.addSource('route', line([])); map.addSource('walked', line([]));
      const round = { 'line-cap': 'round', 'line-join': 'round' };
      map.addLayer({ id: 'route-ink', type: 'line', source: 'route', layout: round, paint: { 'line-color': '#1d2150', 'line-width': 11 } }, 'names');
      map.addLayer({ id: 'route', type: 'line', source: 'route', layout: round, paint: { 'line-color': '#fff6c2', 'line-width': 5 } }, 'names');
      map.addLayer({ id: 'walked', type: 'line', source: 'walked', layout: round, paint: { 'line-color': '#ffc400', 'line-width': 6 } }, 'names');
      map.addLayer(layer); ok();
    });
    setTimeout(() => fail(new Error('map timeout')), 25000);
  });
  // Keep the camera aimed at the ground, not at sea level: canyon rims sit 2 km up.
  let ground = null; if (road) map.setCenterClampedToGround(false);
  const look = view => {
    if (road) { const e = map.queryTerrainElevation(view.center); if (e != null) ground = ground == null ? e : ground + (e - ground) * .15; view.elevation = ground ?? 0; }
    map.jumpTo(view);
  };
  const setLine = (id, coords) => map.getSource(id)?.setData({ type: 'Feature', properties: {}, geometry: { type: 'LineString', coordinates: coords.length > 1 ? coords : [] } });
  return {
    map, hero, ready, setLine, look,
    setTime(mins) {
      const p = phaseAt(mins); if (p === phase) return; phase = p;
      const [ground, street, water, park, sky, tint, k] = LIGHT[road ? 'wild' : 'city'][p];
      const set = (l, prop, v) => { map.setPaintProperty(l, prop + '-transition', { duration: 1500 }); map.setPaintProperty(l, prop, v); };
      set('ground', 'background-color', ground); set('green', 'fill-color', park); set('park', 'fill-color', park);
      set('water', 'fill-color', water); set('river', 'line-color', water); set('street', 'line-color', street); set('avenue', 'line-color', street);
      map.setPaintProperty('building', 'fill-extrusion-color', roofExpr(roofs, tint, k));
      map.setLight(lamp(p));
      map.setSky({ 'sky-color': sky, 'horizon-color': sky, 'fog-color': ground, 'fog-ground-blend': .75, 'horizon-fog-blend': .6, 'sky-horizon-blend': .8 });
    },
    destroy() { map.remove(); },
  };
}
