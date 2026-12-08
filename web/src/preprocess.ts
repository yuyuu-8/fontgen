// Предобработка загруженных букв — порт fontgen/preprocess.py (должна совпадать с Python: см. web/tests).
// Изображение — Float32Array оттенков серого в [0, 1] (1 — белый), размер h × w.

export type Gray = { data: Float32Array; h: number; w: number };
export type GlyphStats = { top: number[]; bottom: number[]; height: number[]; width: number[] };

const SIZE = 64;
const MAX_WIDTH = 60;

/** round() из Python: половины округляются к чётному. */
export function pyRound(x: number): number {
  const f = Math.floor(x);
  const d = x - f;
  if (Math.abs(d - 0.5) < 1e-9) return f % 2 === 0 ? f : f + 1;
  return Math.round(x);
}

/** Порог Оцу как в skimage.filters.threshold_otsu (256 бинов по диапазону [min, max]). */
export function otsu(a: Float32Array): number {
  let lo = Infinity, hi = -Infinity;
  for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const nb = 256;
  const hist = new Float64Array(nb);
  const width = (hi - lo) / nb;
  for (const v of a) {
    let b = Math.floor((v - lo) / width);
    if (b >= nb) b = nb - 1;
    hist[b]++;
  }
  const centers = Array.from({ length: nb }, (_, i) => lo + width * (i + 0.5));
  // weight1 — накопленная сумма слева, weight2 — справа (как в skimage)
  const w1 = new Float64Array(nb), m1 = new Float64Array(nb), w2 = new Float64Array(nb), m2 = new Float64Array(nb);
  let cw = 0, cm = 0;
  for (let i = 0; i < nb; i++) { cw += hist[i]; cm += hist[i] * centers[i]; w1[i] = cw; m1[i] = cw ? cm / cw : 0; }
  cw = 0; cm = 0;
  for (let i = nb - 1; i >= 0; i--) { cw += hist[i]; cm += hist[i] * centers[i]; w2[i] = cw; m2[i] = cw ? cm / cw : 0; }
  let best = -1, idx = 0;
  for (let i = 0; i < nb - 1; i++) {
    const v = w1[i] * w2[i + 1] * (m1[i] - m2[i + 1]) ** 2;
    if (v > best) { best = v; idx = i; }
  }
  return centers[idx];
}

function median(v: number[]): number {
  const s = [...v].sort((a, b) => a - b);
  const n = s.length;
  return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2;
}

function percentile(v: number[], q: number): number {
  const s = [...v].sort((a, b) => a - b);
  const pos = (q / 100) * (s.length - 1);
  const i = Math.floor(pos);
  return i + 1 < s.length ? s[i] + (s[i + 1] - s[i]) * (pos - i) : s[i];
}

/** → штрих в [0, 1] (1 — штрих). Тёмный фон определяется по рамке и инвертируется. */
export function binarize(img: Gray): Gray {
  const { data: a, h, w } = img;
  let lo = Infinity, hi = -Infinity;
  for (const v of a) { if (v < lo) lo = v; if (v > hi) hi = v; }
  if (hi - lo < 1e-3) throw new Error("изображение пустое (одного цвета)");
  const t = otsu(a);
  let bs = 0, bn = 0;
  for (let x = 0; x < w; x++) { bs += a[x] + a[(h - 1) * w + x]; bn += 2; }
  for (let y = 0; y < h; y++) { bs += a[y * w] + a[y * w + w - 1]; bn += 2; }
  const dark = bs / bn < t;
  const ink = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++) ink[i] = dark ? a[i] : 1 - a[i];
  const tInk = dark ? t : 1 - t;
  const below: number[] = [], above: number[] = [];
  for (const v of ink) (v < tInk ? below : above).push(v);
  const bg = below.length ? median(below) : 0;
  const fg = above.length ? percentile(above, 95) : 1;
  for (let i = 0; i < ink.length; i++) {
    let v = Math.min(1, Math.max(0, (ink[i] - bg) / Math.max(1e-6, fg - bg)));
    if (v < 0.15) v = 0;
    ink[i] = v;
  }
  return { data: ink, h, w };
}

export function crop(ink: Gray): Gray {
  let y0 = Infinity, y1 = -1, x0 = Infinity, x1 = -1;
  for (let y = 0; y < ink.h; y++)
    for (let x = 0; x < ink.w; x++)
      if (ink.data[y * ink.w + x] > 0.5) { y0 = Math.min(y0, y); y1 = Math.max(y1, y); x0 = Math.min(x0, x); x1 = Math.max(x1, x); }
  if (y1 < 0) throw new Error("на изображении не найден штрих");
  const h = y1 - y0 + 1, w = x1 - x0 + 1;
  const out = new Float32Array(h * w);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) out[y * w + x] = ink.data[(y + y0) * ink.w + x + x0];
  return { data: out, h, w };
}

/** Усреднение по площади (как Image.Resampling.BOX в Pillow), раздельно по осям. */
function boxResize(src: Gray, nw: number, nh: number): Float32Array {
  const tmp = new Float32Array(src.h * nw);
  const sx = src.w / nw;
  for (let x = 0; x < nw; x++) {
    const a = x * sx, b = (x + 1) * sx;
    for (let y = 0; y < src.h; y++) {
      let s = 0;
      for (let i = Math.floor(a); i < Math.ceil(b); i++) s += src.data[y * src.w + i] * (Math.min(b, i + 1) - Math.max(a, i));
      tmp[y * nw + x] = Math.round((s / sx) * 255) / 255;  // Pillow хранит промежуточный проход в 8 битах
    }
  }
  const out = new Float32Array(nh * nw);
  const sy = src.h / nh;
  for (let y = 0; y < nh; y++) {
    const a = y * sy, b = (y + 1) * sy;
    for (let x = 0; x < nw; x++) {
      let s = 0;
      for (let i = Math.floor(a); i < Math.ceil(b); i++) s += tmp[i * nw + x] * (Math.min(b, i + 1) - Math.max(a, i));
      out[y * nw + x] = s / sy;
    }
  }
  return out;
}

/** items: [символ_id, изображение] → глифы 64×64 (uint8, 255 — штрих), как в датасете. */
export function preprocessLetters(items: { charId: number; img: Gray }[], stats: GlyphStats): Uint8Array[] {
  const crops = items.map((it) => crop(binarize(it.img)));
  const ratios = items.map((it, k) => stats.height[it.charId] / crops[k].h);
  const s = median(ratios);
  return items.map((it, k) => {
    const cr = crops[k];
    // Python: crop → uint8 (усечение), затем BOX-ресайз
    const q: Gray = { data: cr.data.map((v) => Math.floor(v * 255) / 255), h: cr.h, w: cr.w };
    const nh = Math.max(1, pyRound(cr.h * s));
    const nw = Math.min(Math.max(1, pyRound(cr.w * s)), MAX_WIDTH);
    const small = boxResize(q, nw, nh);
    const y0 = pyRound(stats.bottom[it.charId] - nh + 1);
    const x0 = Math.floor((SIZE - nw) / 2);
    const out = new Uint8Array(SIZE * SIZE);
    for (let y = 0; y < nh; y++) {
      const yy = y + y0;
      if (yy < 0 || yy >= SIZE) continue;
      for (let x = 0; x < nw; x++) out[yy * SIZE + x0 + x] = Math.round(small[y * nw + x] * 255);
    }
    return out;
  });
}
