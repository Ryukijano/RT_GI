{
const $ = id => document.getElementById(id);
const calm = matchMedia('(prefers-reduced-motion: reduce)').matches;

// Comparison: one video holds both renders, standard cache on top and ours below, so they can never drift apart.
const film = $('film'), view = $('view'), stage = $('stage'), handle = $('handle'), pen = view.getContext('2d');
const still = new Image();
let split = 0.5;
const drawStage = () => {
  const source = film.readyState > 1 ? film : still;
  const w = source.videoWidth || source.naturalWidth, h = (source.videoHeight || source.naturalHeight) / 2;
  if (!w) return;
  const scale = Math.min(devicePixelRatio || 1, 2), W = stage.clientWidth * scale, H = stage.clientHeight * scale;
  if (view.width !== Math.round(W) || view.height !== Math.round(H)) { view.width = W; view.height = H; }
  const fit = Math.max(W / w, H / h), sw = W / fit, sh = H / fit, sx = (w - sw) * 0.42, sy = (h - sh) * 0.6, cut = split * W;
  pen.drawImage(source, sx, sy + h, sw, sh, 0, 0, W, H);
  if (cut > 1) pen.drawImage(source, sx, sy, cut / fit, sh, 0, 0, cut, H);
};
const setSplit = value => {
  split = Math.min(1, Math.max(0, value));
  handle.style.left = split * 100 + '%';
  handle.setAttribute('aria-valuenow', Math.round(split * 100));
  $('left').style.opacity = split > 0.12 ? 1 : 0;
  $('right').style.opacity = split < 0.88 ? 1 : 0;
  drawStage();
};
const drag = e => setSplit((e.clientX - stage.getBoundingClientRect().left) / stage.clientWidth);
stage.addEventListener('pointerdown', e => { if (e.target.id === 'play') return; stage.setPointerCapture(e.pointerId); drag(e); });
stage.addEventListener('pointermove', e => { if (stage.hasPointerCapture(e.pointerId)) drag(e); });
handle.addEventListener('keydown', e => {
  const step = { ArrowLeft: -0.05, ArrowRight: 0.05, Home: -1, End: 1 }[e.key];
  if (step) { e.preventDefault(); setSplit(split + step); }
});
$('play').addEventListener('click', () => { film.paused ? film.play() : film.pause(); });
film.addEventListener('play', () => { $('play').textContent = 'Pause'; });
film.addEventListener('pause', () => { $('play').textContent = 'Play'; });
still.onload = drawStage;
still.src = 'poster.jpg';
const loop = () => { drawStage(); requestAnimationFrame(loop); };
if (calm) { film.removeAttribute('autoplay'); film.pause(); $('play').textContent = 'Play'; film.addEventListener('play', () => requestAnimationFrame(loop), { once: true }); } else {
  film.addEventListener('loadedmetadata', () => { film.currentTime = 2.4; }, { once: true });
  film.play?.().catch(() => {});
  requestAnimationFrame(loop);
}
new ResizeObserver(drawStage).observe(stage);
setSplit(0.5);

// Mixer: the three images were rendered with one lamp each. The room is their weighted sum in linear light, then tone mapped.
const mix = $('mix'), out = mix.getContext('2d'), sliders = ['sun', 'ceiling', 'floor'].map($);
const decode = Float32Array.from({ length: 256 }, (_, v) => (v / 255) ** DATA.gamma);
const tone = Uint8ClampedArray.from({ length: 4096 }, (_, i) => {
  const x = i / 256, y = x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), z = Math.min(1, y);
  return 255 * (z <= 0.0031308 ? 12.92 * z : 1.055 * z ** (1 / 2.4) - 0.055);
});
const load = lamp => new Promise((done, fail) => {
  const image = new Image();
  image.onload = () => {
    const c = document.createElement('canvas'), p = c.getContext('2d', { willReadFrequently: true });
    c.width = mix.width; c.height = mix.height; p.drawImage(image, 0, 0);
    done(p.getImageData(0, 0, c.width, c.height).data);
  };
  image.onerror = fail;
  image.src = lamp.image;
});
Promise.all(DATA.lamps.map(load)).then(layers => {
  const frame = out.createImageData(mix.width, mix.height), pixels = frame.data;
  let queued = false;
  const draw = () => {
    queued = false;
    const tables = sliders.map((s, k) => decode.map(v => v * DATA.lamps[k].peak * s.value / 100)), [a, b, c] = tables, [A, B, C] = layers;
    let sum = 0, n = 0;
    for (let i = 0; i < pixels.length; i += 388) { sum += Math.log(1e-4 + (a[A[i]] + b[B[i]] + c[C[i]] + a[A[i + 1]] + b[B[i + 1]] + c[C[i + 1]]) / 2); n++; }
    const exposure = Math.min(60, 0.2 / Math.exp(sum / n)) * 256;
    for (let i = 0; i < pixels.length; i++) pixels[i] = (i & 3) === 3 ? 255 : tone[Math.min(4095, (a[A[i]] + b[B[i]] + c[C[i]]) * exposure | 0)];
    out.putImageData(frame, 0, 0);
  };
  sliders.forEach(s => s.addEventListener('input', () => { if (!queued) { queued = true; requestAnimationFrame(draw); } }));
  draw();
});

// Recovery chart
const names = { 'sharc (RTXPT 1.9)': ['Standard cache', 3.7], 'no cache': ['No cache', 3.8], 'ours: one memory per lamp': ['One memory per lamp', 4.0] };
const look = { 'sharc (RTXPT 1.9)': ['#5b2c12', 4], 'no cache': ['#8a817a', 3], 'ours: one memory per lamp': ['#f2b705', 7] };
const chart = $('chart');
const drawChart = () => {
  const W = chart.clientWidth, H = chart.clientHeight, L = 52, R = W < 620 ? 16 : 190, T = 16, B = 44, F = DATA.frames;
  const x = f => L + Math.log2(f) / 6 * (W - L - R), y = e => T + (3 - Math.log10(e)) / 5 * (H - T - B);
  let s = '';
  for (let p = -2; p <= 3; p++) s += `<line x1="${L}" x2="${W - R}" y1="${y(10 ** p)}" y2="${y(10 ** p)}" stroke="#1b1512" stroke-opacity=".14"/><text x="${L - 10}" y="${y(10 ** p) + 5}" text-anchor="end">${10 ** p >= 1 ? 10 ** p : (10 ** p).toFixed(-p)}</text>`;
  F.forEach(f => { s += `<text x="${x(f)}" y="${H - 20}" text-anchor="middle">${f}</text>`; });
  s += `<text x="${L}" y="${H - 1}">Frames after the switch</text>`;
  for (const [key, e] of Object.entries(DATA.curves)) {
    const [colour, width] = look[key], end = y(e.at(-1)), wide = W >= 620;
    const points = e.map((v, i) => x(F[i]) + ',' + y(v)).join(' ');
    if (key[0] === 'o') s += `<polyline fill="none" stroke="#1b1512" stroke-width="10" points="${points}"/>`;
    s += `<polyline fill="none" stroke="${colour}" stroke-width="${width}" stroke-linejoin="round" points="${e.map((v, i) => x(F[i]) + ',' + y(v)).join(' ')}"/>`;
    const at = wide ? [W - R + 12, end + (key === 'no cache' ? -4 : key[0] === 'o' ? 16 : 5)] : [x(1) + 4, y(e[0]) + (key[0] === 's' ? 24 : key[0] === 'n' ? -12 : 26)];
    s += `<text x="${at[0]}" y="${at[1]}" style="font-weight:700">${names[key][0]}</text>`;
  }
  chart.innerHTML = s;
};
new ResizeObserver(drawChart).observe(chart);
const show = v => v >= 100 ? v.toFixed(0) : v >= 1 ? v.toFixed(1) : v.toFixed(3);
$('table').innerHTML = `<thead><tr><th>Method</th><th>1 frame</th><th>8 frames</th><th>64 frames</th><th>GPU time per frame</th></tr></thead><tbody>` +
  Object.keys(names).map(k => `<tr class="${k[0] === 'o' ? 'ours' : ''}"><td>${names[k][0]}</td>${[0, 2, 5].map(i => `<td>${show(DATA.curves[k][i])}</td>`).join('')}<td>${names[k][1].toFixed(1)} ms</td></tr>`).join('') + '</tbody>';
}
