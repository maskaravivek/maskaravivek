// The tune and the little sounds. Browsers only allow sound after a tap, so everything waits for one.
const CLIPS = { click: [.5, .3], key: [1.5, .2], stamp: [2.5, 2.2], find: [5, 2.2], find2: [7.5, 2.2], find3: [10, 2.2], done: [12.5, 2.4] }; // start and length in effects.m4a
const LOOP = [.25, 40.25];   // music.m4a repeats itself every 40 s and has a little spare at each end
const MUSIC = .55, EFFECTS = .8;

let on = true, ctx = null, out, tune, fx, playing = null, wanted = false, finds = 0;
try { on = localStorage.getItem('wander.sound') !== 'off'; } catch {}

const files = {};
/** Fetch and unpack a sound file once. A failure just means silence, and a later try starts afresh. */
const load = name => files[name] ||= fetch(new URL(name, import.meta.url)).then(r => { if (!r.ok) throw new Error(r.status); return r.arrayBuffer(); })
  .then(b => new Promise((yes, no) => ctx.decodeAudioData(b, yes, no))).catch(() => { files[name] = null; return null; });

/** Call from a tap or key press. */
function wake() {
  if (!on) return;
  if (!ctx) {
    const Ctx = window.AudioContext || window.webkitAudioContext; if (!Ctx) return;
    try { if (navigator.audioSession) navigator.audioSession.type = 'ambient'; } catch {}   // iPhones: obey the silent switch, and don't stop the visitor's own music
    ctx = new Ctx(); out = ctx.createGain(); tune = ctx.createGain(); fx = ctx.createGain();
    tune.gain.value = MUSIC; fx.gain.value = EFFECTS; tune.connect(out); fx.connect(out); out.connect(ctx.destination);
    load('effects.m4a').then(b => fx.buffer = b);
  }
  if (ctx.state !== 'running' && !document.hidden) ctx.resume().catch(() => {});
}

export function play(name) {
  if (!on || !fx?.buffer || ctx.state !== 'running') return;
  if (name === 'find') name = ['find', 'find2', 'find3'][finds++ % 3];
  const s = ctx.createBufferSource(), [at, len] = CLIPS[name]; s.buffer = fx.buffer; s.connect(fx); s.start(0, at, len);
  if (name === 'stamp' || name === 'done') {   // let it stand out from the tune
    const g = tune.gain, t = ctx.currentTime; g.cancelScheduledValues(t); g.setTargetAtTime(MUSIC * .55, t, .02); g.setTargetAtTime(MUSIC, t + .45, .15);
  }
}

export async function music(want) {
  wanted = want;
  if (!want) {
    if (!playing) return; const { s, g } = playing, t = ctx.currentTime; playing = null;
    g.gain.setTargetAtTime(0, t, .15); s.stop(t + 1); return;
  }
  wake(); if (!on || !ctx || playing) return;
  const b = await load('music.m4a'); if (!b || !wanted || !on || playing) return;
  const s = ctx.createBufferSource(), g = ctx.createGain(); s.buffer = b; s.loop = true; [s.loopStart, s.loopEnd] = LOOP;
  s.connect(g); g.connect(tune); s.start(0, LOOP[0]); playing = { s, g };
}

const buttons = document.querySelectorAll('.sound');
const draw = () => buttons.forEach(b => { b.setAttribute('aria-pressed', String(on)); b.title = on ? 'Sound is on' : 'Sound is off'; });
buttons.forEach(b => b.onclick = () => {
  on = !on; try { localStorage.setItem('wander.sound', on ? 'on' : 'off'); } catch {}
  draw();
  if (on) { wake(); if (b.closest('#trip')) music(true); } else { playing?.s.stop(); playing = null; ctx?.suspend(); }
});
draw();

for (const type of ['pointerup', 'click', 'keydown']) addEventListener(type, wake, true);
addEventListener('click', e => { if (e.target.closest?.('button, a')) play('click'); }, true);
document.addEventListener('input', e => { if (e.target.id === 'url') play('key'); });
document.addEventListener('visibilitychange', () => { if (!ctx) return; if (document.hidden) ctx.suspend(); else if (on) ctx.resume().catch(() => {}); });
