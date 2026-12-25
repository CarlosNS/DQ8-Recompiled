// Lo que el menú dibuja: pergamino, mapa, ventana azul, daga, iconos y botones.
// Todo se genera aquí; no hay nada sacado del disco del juego.
'use strict';

const INK = '#2c1a0c', INK2 = '#4a2c12', WAX = '#8e2417', GOLD = '#f3cf72', SKY = '#eef4fb', SKY2 = '#a9bdd2';

function rng(seed) {
  return () => { seed = (seed + 0x6D2B79F5) | 0; let t = Math.imul(seed ^ (seed >>> 15), 1 | seed);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function sheet(w, h) { const c = document.createElement('canvas'); c.width = Math.max(1, Math.round(w)); c.height = Math.max(1, Math.round(h)); return c; }

// Manchas suaves: ruido en rejillas pequeñas, ampliado.
function mottle(g, w, h, seed, cells, color, strength) {
  const r = rng(seed);
  for (const n of cells) {
    const c = sheet(n, Math.max(2, Math.round(n * h / w))), k = c.getContext('2d'), d = k.createImageData(c.width, c.height);
    for (let i = 0; i < d.data.length; i += 4) { d.data[i] = color[0]; d.data[i + 1] = color[1]; d.data[i + 2] = color[2]; d.data[i + 3] = 255 * strength * r(); }
    k.putImageData(d, 0, 0); g.imageSmoothingEnabled = true; g.imageSmoothingQuality = 'high'; g.drawImage(c, 0, 0, w, h);
  }
}
// Grano fino, repetido.
function grain(g, w, h, seed, alpha) {
  const c = sheet(128, 128), k = c.getContext('2d'), d = k.createImageData(128, 128), r = rng(seed);
  for (let i = 0; i < d.data.length; i += 4) { const v = r() < .5 ? 0 : 255; d.data[i] = d.data[i + 1] = d.data[i + 2] = v; d.data[i + 3] = 255 * alpha * r(); }
  k.putImageData(d, 0, 0); g.fillStyle = g.createPattern(c, 'repeat'); g.fillRect(0, 0, w, h);
}

function paper(g, w, h, seed, light, dark) {
  g.fillStyle = light; g.fillRect(0, 0, w, h);
  mottle(g, w, h, seed, [5, 11, 26], dark, .3); mottle(g, w, h, seed + 9, [60, 140], dark, .16);
  grain(g, w, h, seed + 1, .09);
}
function vignette(g, w, h, color, inner) {
  const v = g.createRadialGradient(w / 2, h / 2, Math.min(w, h) * inner, w / 2, h / 2, Math.hypot(w, h) * .54);
  v.addColorStop(0, 'rgba(0,0,0,0)'); v.addColorStop(1, color); g.fillStyle = v; g.fillRect(0, 0, w, h);
}

// Un mapa antiguo inventado. Se dibuja por la forma de cada pantalla.
function makeMap(w, h) {
  const c = sheet(w, h), g = c.getContext('2d'), r = rng(21), s = Math.min(w, h) / 720;
  paper(g, w, h, 5, '#c69c62', [92, 52, 18]);
  g.lineJoin = g.lineCap = 'round';
  g.strokeStyle = 'rgba(70,40,14,.24)'; g.lineWidth = s;
  for (let x = 45 * s; x < w; x += 98 * s) line(g, [[x, 0], [x + 3 * s, h]]);
  for (let y = 38 * s; y < h; y += 98 * s) line(g, [[0, y], [w, y - 3 * s]]);
  const lands = [[.13, .20, 190, 105], [.62, .16, 230, 100], [.95, .42, 150, 210], [.42, .55, 180, 130], [.74, .72, 240, 125], [.10, .84, 200, 120], [.45, .97, 120, 60]];
  for (const [fx, fy, rx, ry] of lands) land(g, fx * w, fy * h, rx * s, ry * s, r, s);
  compass(g, w * .30, h * .79, 58 * s, s);
  // La ruta y su destino.
  g.strokeStyle = WAX; g.lineWidth = 3.4 * s; g.setLineDash([11 * s, 9 * s]);
  g.beginPath(); g.moveTo(w * .42, h * .55); g.bezierCurveTo(w * .50, h * .40, w * .57, h * .82, w * .72, h * .68); g.stroke(); g.setLineDash([]);
  g.lineWidth = 5 * s; const X = w * .735, Y = h * .665, q = 10 * s; line(g, [[X - q, Y - q], [X + q, Y + q]]); line(g, [[X + q, Y - q], [X - q, Y + q]]);
  g.strokeStyle = 'rgba(60,34,12,.45)'; g.lineWidth = 1.6 * s;
  for (let i = 0; i < 46; i++) { const x = r() * w, y = r() * h; if (lands.some(([a, b, p, q2]) => ((x - a * w) / (p * s * 1.35)) ** 2 + ((y - b * h) / (q2 * s * 1.4)) ** 2 < 1)) continue;
    g.beginPath(); for (let j = 0; j < 3; j++) { g.moveTo(x + j * 11 * s, y); g.quadraticCurveTo(x + (j * 11 + 5.5) * s, y - 7 * s, x + (j * 11 + 11) * s, y); } g.stroke(); }
  vignette(g, w, h, 'rgba(38,18,5,.72)', .32);
  return c;
}
function line(g, p) { g.beginPath(); p.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.stroke(); }
function land(g, cx, cy, rx, ry, r, s) {
  const n = 64, ph = [r() * 6, r() * 6, r() * 6, r() * 6], pts = [];
  for (let i = 0; i < n; i++) { const a = i / n * Math.PI * 2, k = .86 + .16 * Math.sin(2 * a + ph[0]) + .11 * Math.sin(3 * a + ph[1]) + .07 * Math.sin(7 * a + ph[2]) + .05 * Math.sin(13 * a + ph[3]) + (r() - .5) * .07;
    pts.push([Math.cos(a) * k, Math.sin(a) * k]); }
  const shape = (e) => { g.beginPath(); pts.forEach(([x, y], i) => { const px = cx + x * (rx + e), py = cy + y * (ry + e); i ? g.lineTo(px, py) : g.moveTo(px, py); }); g.closePath(); };
  g.strokeStyle = 'rgba(66,36,12,.17)'; for (const e of [22, 14, 7]) { g.lineWidth = 2 * s; shape(e * s); g.stroke(); }
  shape(0); g.fillStyle = 'rgba(232,200,138,.5)'; g.fill(); g.strokeStyle = 'rgba(52,28,9,.85)'; g.lineWidth = 2.4 * s; g.stroke();
  const inside = () => { const a = r() * 6.283, d = Math.sqrt(r()) * .66; return [cx + Math.cos(a) * d * rx, cy + Math.sin(a) * d * ry]; };
  const things = []; const count = Math.round(rx * ry / (s * s) / 700);
  const ridge = r() * 6.283;
  for (let i = 0; i < count; i++) { const [x, y] = inside(); const side = Math.cos(ridge) * (x - cx) / rx + Math.sin(ridge) * (y - cy) / ry; things.push([x, y, side > .08 ? 1 : r() < .75 ? 0 : 2]); }
  things.sort((a, b) => a[1] - b[1]);
  for (const [x, y, kind] of things) {
    if (kind === 1) { const m = (11 + r() * 8) * s; g.fillStyle = '#d3aa6c'; g.beginPath(); g.moveTo(x - m, y); g.lineTo(x - m * .1, y - m * 1.35); g.lineTo(x + m, y); g.fill();
      g.strokeStyle = 'rgba(50,26,8,.85)'; g.lineWidth = 1.7 * s; g.stroke(); g.fillStyle = 'rgba(60,32,10,.5)'; g.beginPath(); g.moveTo(x - m * .1, y - m * 1.35); g.lineTo(x + m, y); g.lineTo(x + m * .2, y); g.fill(); }
    else if (kind === 0) { g.fillStyle = 'rgba(78,46,16,.62)'; g.beginPath(); g.ellipse(x, y - 6 * s, 4.4 * s, 6 * s, 0, 0, 7); g.fill(); g.strokeStyle = 'rgba(50,26,8,.8)'; g.lineWidth = 1.3 * s; line(g, [[x, y - 2 * s], [x, y + 3 * s]]); }
    else { g.strokeStyle = 'rgba(50,26,8,.4)'; g.lineWidth = 1.3 * s; line(g, [[x - 4 * s, y], [x - 5 * s, y - 5 * s]]); line(g, [[x, y], [x, y - 6 * s]]); }
  }
}
function compass(g, x, y, R, s) {
  g.save(); g.translate(x, y); g.strokeStyle = 'rgba(52,28,9,.75)'; g.lineWidth = 1.8 * s;
  for (const k of [.62, .7]) { g.beginPath(); g.arc(0, 0, R * k, 0, 7); g.stroke(); }
  for (let i = 0; i < 8; i++) { g.save(); g.rotate(i * Math.PI / 4); const L = i % 2 ? R * .68 : R * 1.12, b = R * .13;
    g.fillStyle = '#4a2a0f'; g.beginPath(); g.moveTo(0, -L); g.lineTo(b, -b); g.lineTo(0, 0); g.fill();
    g.fillStyle = '#e6c78d'; g.beginPath(); g.moveTo(0, -L); g.lineTo(-b, -b); g.lineTo(0, 0); g.closePath(); g.fill(); g.stroke(); g.restore(); }
  g.restore();
}

// Cuero oscuro para detrás del pergamino.
function makeLeather(w, h, s) {
  const c = sheet(w, h), g = c.getContext('2d'); g.fillStyle = '#38241a'; g.fillRect(0, 0, w, h);
  mottle(g, w, h, 40, [30, 90], [10, 4, 2], .45); g.strokeStyle = 'rgba(150,104,66,.2)'; g.lineWidth = 2 * s;
  const d = 74 * s; for (let j = 0; j * d < h + d; j++) for (let i = 0; i * d < w + d; i++) { const x = i * d + (j % 2) * d / 2, y = j * d;
    g.beginPath(); g.arc(x - 9 * s, y, 12 * s, .6, 5.2); g.stroke(); g.beginPath(); g.arc(x + 11 * s, y + 5 * s, 9 * s, 3.8, 8.4); g.stroke(); }
  vignette(g, w, h, 'rgba(8,3,1,.7)', .3); return c;
}

// La hoja, con el borde roto y tostado.
function makeParchment(w, h, u) {
  const c = sheet(w, h), g = c.getContext('2d'), r = rng(77), m = u * .34, p = [], step = u * .26;
  const j = () => (r() - .5) * u * .13 + (r() < .05 ? u * .2 : 0);
  for (let x = m; x < w - m; x += step) p.push([x, m + j()]);
  for (let y = m; y < h - m; y += step) p.push([w - m - j(), y]);
  for (let x = w - m; x > m; x -= step) p.push([x, h - m - j()]);
  for (let y = h - m; y > m; y -= step) p.push([m + j(), y]);
  const path = () => { g.beginPath(); p.forEach(([x, y], i) => i ? g.lineTo(x, y) : g.moveTo(x, y)); g.closePath(); };
  g.save(); g.shadowColor = 'rgba(0,0,0,.65)'; g.shadowBlur = u * .5; g.shadowOffsetY = u * .16; path(); g.fillStyle = '#d6b377'; g.fill(); g.restore();
  g.save(); path(); g.clip(); paper(g, w, h, 12, '#dcbc83', [120, 74, 28]);
  for (const [lw, a] of [[2.6, .09], [1.6, .12], [.9, .2], [.4, .42]]) { path(); g.strokeStyle = `rgba(74,38,10,${a})`; g.lineWidth = u * lw; g.stroke(); }
  g.restore(); path(); g.strokeStyle = '#3a2008'; g.lineWidth = Math.max(1.5, u * .07); g.stroke();
  return c;
}

// La ventana azul: tela oscura, borde claro entre dos líneas oscuras.
const cloths = new Map();
function blueWindow(g, x, y, w, h, u) {
  x = Math.round(x); y = Math.round(y); w = Math.round(w); h = Math.round(h);
  const key = w + 'x' + h; let c = cloths.get(key);
  if (!c) { c = sheet(w, h); const k = c.getContext('2d'); const f = k.createLinearGradient(0, 0, 0, h); f.addColorStop(0, '#1b3158'); f.addColorStop(1, '#0c1a35'); k.fillStyle = f; k.fillRect(0, 0, w, h);
    mottle(k, w, h, 31, [Math.max(6, Math.round(w / u * 1.6)), Math.max(12, Math.round(w / u * 4))], [4, 10, 28], .42); grain(k, w, h, 8, .05); cloths.set(key, c); }
  const t = Math.max(2, Math.round(u * .1));
  g.fillStyle = 'rgba(0,0,0,.35)'; g.fillRect(x + t, y + t * 1.5, w + t, h + t);
  g.fillStyle = '#0a1428'; g.fillRect(x - t, y - t, w + 2 * t, h + 2 * t);
  g.fillStyle = '#b9cfdf'; g.fillRect(x, y, w, h);
  g.fillStyle = '#5d7f9c'; g.fillRect(x + t, y + t, w - t, h - t);
  g.fillStyle = '#0a1428'; g.fillRect(x + t, y + t, w - 2 * t, h - 2 * t);
  g.drawImage(c, 0, 0, w - 4 * t, h - 4 * t, x + 2 * t, y + 2 * t, w - 4 * t, h - 4 * t);
}

// El cursor: una daga que apunta a la derecha; (x, y) es la punta.
function dagger(g, x, y, u) {
  g.save(); g.translate(x, y); const k = u / 30; g.scale(k, k); g.lineJoin = 'round';
  g.fillStyle = 'rgba(0,0,0,.4)'; g.beginPath(); g.moveTo(2, 3); g.lineTo(-24, 10); g.lineTo(-24, -3); g.fill();
  const part = (color, pts) => { g.beginPath(); pts.forEach(([a, b], i) => i ? g.lineTo(a, b) : g.moveTo(a, b)); g.closePath(); g.fillStyle = color; g.fill(); };
  g.strokeStyle = '#2a1605'; g.lineWidth = 3.4;
  g.beginPath(); g.moveTo(0, 0); g.lineTo(-22, -5.5); g.lineTo(-25, 0); g.lineTo(-22, 5.5); g.closePath(); g.stroke();
  part('#f4f7fa', [[0, 0], [-22, -5.5], [-25, 0]]); part('#93a5b5', [[0, 0], [-22, 5.5], [-25, 0]]);
  g.fillStyle = '#e0a93a'; for (const [a, b, c, d] of [[-27, -10, 5, 20], [-39, -3, 13, 6]]) { g.strokeRect(a, b, c, d); g.fillRect(a, b, c, d); }
  g.fillStyle = '#8a5a16'; g.fillRect(-39, 0, 12, 3); g.fillStyle = '#fbe3a0'; g.fillRect(-27, -10, 2, 20);
  g.beginPath(); g.arc(-42, 0, 5, 0, 7); g.stroke(); g.fillStyle = '#e0a93a'; g.fill(); g.fillStyle = '#fbe3a0'; g.beginPath(); g.arc(-43.5, -1.5, 1.8, 0, 7); g.fill();
  g.restore();
}

// Los botones se dicen por su sitio: cuatro puntos y uno encendido, o la cruceta.
function sign(g, kind, x, y, u, dark) {
  const off = dark ? '#7a5a36' : '#5a7391', edge = dark ? '#3a2008' : '#0a1428', on = dark ? '#ffd766' : GOLD;
  if (kind === 'L1' || kind === 'R1') { const w = u * 1.35, h = u * .85; g.fillStyle = dark ? '#3a2008' : '#0a1428'; round(g, x, y - h / 2, w, h, u * .2); g.fill();
    g.strokeStyle = '#d9b77c'; g.lineWidth = Math.max(1, u * .05); g.stroke(); return w; }
  const R = u * .34, q = u * .155, cx = x + u * .5;
  if (kind === 'lr') { g.fillStyle = edge; const a = u * .15, b = u * .46; g.fillRect(cx - b, y - a, 2 * b, 2 * a); g.fillRect(cx - a, y - b, 2 * a, 2 * b);
    g.fillStyle = off; g.fillRect(cx - a * .6, y - b * .87, a * 1.2, b * 1.74); g.fillStyle = on; g.fillRect(cx - b * .87, y - a * .6, b * 1.74, a * 1.2); return u; }
  for (const [n, a, b] of [['top', 0, -1], ['right', 1, 0], ['bottom', 0, 1], ['left', -1, 0]]) { g.beginPath(); g.arc(cx + a * R, y + b * R, q, 0, 7); g.fillStyle = n === kind ? on : off; g.fill(); g.strokeStyle = edge; g.lineWidth = Math.max(1, u * .06); g.stroke(); }
  return u;
}
function round(g, x, y, w, h, r) { g.beginPath(); g.roundRect(x, y, w, h, r); }

// Iconos de las pestañas, en tinta: pluma, bandera, catalejo y bota.
function icon(g, name, x, y, s, color) {
  g.save(); g.translate(x, y); g.scale(s / 24, s / 24); g.strokeStyle = g.fillStyle = color; g.lineWidth = 2.2; g.lineCap = g.lineJoin = 'round'; g.beginPath();
  if (name === 'pluma') { g.moveTo(3, 22); g.lineTo(9, 14); g.stroke(); g.beginPath(); g.moveTo(7, 17); g.quadraticCurveTo(6, 6, 21, 2); g.quadraticCurveTo(21, 13, 11, 17); g.closePath(); g.fill(); }
  if (name === 'bandera') { g.moveTo(5, 22); g.lineTo(5, 2); g.stroke(); g.beginPath(); g.moveTo(6, 3); g.quadraticCurveTo(12, 0, 15, 4); g.quadraticCurveTo(18, 7, 22, 4); g.lineTo(20, 14); g.quadraticCurveTo(16, 17, 13, 13); g.quadraticCurveTo(10, 10, 6, 13); g.fill(); }
  if (name === 'catalejo') { g.moveTo(1, 17); g.lineTo(3, 21); g.lineTo(9, 18); g.lineTo(7, 14); g.fill(); g.beginPath(); g.moveTo(8, 13); g.lineTo(10.5, 18); g.lineTo(17, 14.5); g.lineTo(14, 9); g.fill(); g.beginPath(); g.moveTo(15, 7); g.lineTo(19, 15); g.lineTo(24, 11.5); g.lineTo(20, 3); g.fill(); }
  if (name === 'bota') { g.moveTo(7, 2); g.lineTo(16, 2); g.lineTo(15.5, 12); g.quadraticCurveTo(23, 14, 23, 19); g.lineTo(23, 21); g.lineTo(6, 21); g.quadraticCurveTo(8, 12, 7, 2); g.fill(); g.beginPath(); g.moveTo(5, 7); g.lineTo(0, 5); g.moveTo(5, 11); g.lineTo(1, 11); g.moveTo(5, 15); g.lineTo(2, 17); g.stroke(); }
  g.restore();
}
