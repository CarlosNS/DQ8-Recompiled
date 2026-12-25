// Draws the pictures of the port's menu (art.js) and saves them in res/menu,
// with the place of each in src/runtime/game_menu_art.inl. All of them are ours: nothing
// comes from the game's disc. Needs Node with Playwright, and Python with Pillow:
//   node tools/menu-art/bake.js
const { chromium } = require('playwright');
const { execFileSync } = require('child_process');
const fs = require('fs'), path = require('path');
const root = path.join(__dirname, '..', '..'), out = path.join(root, 'res', 'menu');

(async () => {
  const browser = await chromium.launch(), page = await browser.newPage();
  await page.setContent('<body></body>');
  await page.addScriptTag({ path: path.join(__dirname, 'art.js') });
  const result = await page.evaluate(() => {
    const url = c => c.toDataURL('image/png'), S = 48; // pixels in a unit, one line of text
    const files = { map: url(makeMap(1280, 960)), leather: url(makeLeather(640, 480, .67)), sheet: url(makeParchment(1206, 618, 36)) };
    const atlas = sheet(1024, 640), all = atlas.getContext('2d'), places = {};
    let x = 2, y = 2, row = 0;
    const add = (name, w, h, draw) => {
      if (x + w + 2 > atlas.width) { x = 2; y += row + 4; row = 0; }
      if (y + h + 2 > atlas.height) throw new Error('the atlas is full at ' + name);
      const c = sheet(w, h), g = c.getContext('2d'); draw(g, w, h); all.drawImage(c, x, y); places[name] = [x, y, c.width, c.height]; x += w + 4; row = Math.max(row, h);
    };
    // The window without its shadow; 6 pixels of margin hold the dark line around it.
    add('Window', 560, 400, (g, w, h) => blueWindow(g, 5, 5, w - 10, h - 10, S));
    for (const [name, on] of [['TabOn', true], ['Tab', false]]) add(name, 400, 116, (g, w, h) => {
      const k = .42 * S, X = k * .5, W = w - k, T = 3, B = h - 2; g.beginPath(); g.moveTo(X - k * .4, B); g.lineTo(X + k * .6, T + k * .5); g.quadraticCurveTo(X + k * .8, T, X + k * 1.5, T);
      g.lineTo(X + W - k * 1.5, T); g.quadraticCurveTo(X + W - k * .8, T, X + W - k * .6, T + k * .5); g.lineTo(X + W + k * .4, B);
      const f = g.createLinearGradient(0, T, 0, B); f.addColorStop(0, on ? '#efd6a2' : '#8f6f47'); f.addColorStop(1, on ? '#d9b67a' : '#63482c'); g.fillStyle = f; g.fill(); g.strokeStyle = '#2c1706'; g.lineWidth = S * .07; g.stroke(); });
    add('Band', 256, 8, (g, w, h) => { const f = g.createLinearGradient(0, 0, w, 0); f.addColorStop(0, 'rgba(110,62,20,.42)'); f.addColorStop(1, 'rgba(110,62,20,.2)'); g.fillStyle = f; g.fillRect(0, 0, w, h); });
    add('Dagger', 84, 40, (g, w, h) => dagger(g, w - 6, h / 2, S));
    // White, to be coloured as they are drawn.
    for (const [name, what] of [['Quill', 'pluma'], ['Flag', 'bandera'], ['Spyglass', 'catalejo'], ['Boot', 'bota']]) add(name, 52, 52, g => icon(g, what, 2, 2, S, '#fff'));
    add('Arrow', 30, 44, (g, w, h) => { g.fillStyle = '#fff'; g.beginPath(); g.moveTo(w - 3, h / 2); g.lineTo(3, 4); g.lineTo(3, h - 4); g.fill(); });
    add('Ring', 32, 32, g => { g.strokeStyle = '#fff'; g.lineWidth = 3; g.beginPath(); g.arc(16, 16, 11, 0, 7); g.stroke(); });
    add('Disc', 32, 32, g => { g.fillStyle = '#fff'; g.beginPath(); g.arc(16, 16, 12.5, 0, 7); g.fill(); });
    add('Plate', 72, 48, g => { round(g, 3, 3, 66, 42, 10); g.fillStyle = '#3a2008'; g.fill(); g.strokeStyle = '#d9b77c'; g.lineWidth = 2.5; g.stroke(); });
    for (const dark of [false, true]) for (const [name, kind] of [['Bottom', 'bottom'], ['Left', 'left'], ['Top', 'top'], ['Sides', 'lr']])
      add((dark ? 'Ink' : 'Blue') + name, 54, 54, g => sign(g, kind, 3, 27, S, dark));
    files.sprites = url(atlas); return { files, places };
  });
  await browser.close();
  fs.mkdirSync(out, { recursive: true });
  for (const [name, data] of Object.entries(result.files)) fs.writeFileSync(path.join(out, name + '.png'), Buffer.from(data.split(',')[1], 'base64'));
  // 256 colours are enough for the three large ones, and take a third of the space.
  execFileSync('python3', ['-c', `
import sys
from PIL import Image
for name in ('map', 'leather'):
    path = sys.argv[1] + '/' + name + '.png'
    Image.open(path).convert('RGB').quantize(256, dither=Image.Dither.NONE).save(path, optimize=True)
path = sys.argv[1] + '/sheet.png'
Image.open(path).quantize(256, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.FLOYDSTEINBERG).save(path, optimize=True)
`, out]);
  fs.writeFileSync(path.join(root, 'src', 'runtime', 'game_menu_art.inl'),
    '// Made by tools/menu-art/bake.js: the pieces of res/menu/sprites.png, in pixels (x, y, width, height).\n' +
    Object.entries(result.places).map(([n, p]) => `constexpr MenuBox kArt${n}{${p.join(', ')}};`).join('\n') + '\n');
})();
