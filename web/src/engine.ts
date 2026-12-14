// Генерация прямо в браузере: ONNX-модели (onnxruntime-web, WASM), тестовые шрифты — статические атласы.
// Интерфейс повторяет прежний REST API (server/app.py), поэтому UI не зависит от того, где идёт вычисление.
import * as ort from "onnxruntime-web/wasm";
import JSZip from "jszip";
import { preprocessLetters, type GlyphStats, type Gray } from "./preprocess";
import { vectorize } from "./vectorize";
import { buildTTF } from "./ttf";

export type Font = { id: number; name: string; category: string; has_cyrillic: boolean; preview: string };
export type Target = "latin" | "cyrillic" | "all";
export type Glyphs = Record<string, string>; // символ → data URL PNG (чёрный штрих на белом)
export type StylePoint = { id: number; name: string; category: string; x: number; y: number };

const BASE = import.meta.env.BASE_URL;
const LATIN = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
const CYRILLIC = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯІЎ";
const CHARSET = LATIN + CYRILLIC;
const TARGETS: Record<Target, string> = { latin: LATIN, cyrillic: CYRILLIC, all: CHARSET };
const K_MAX = 5;
const N = 64 * 64;

ort.env.wasm.wasmPaths = `${BASE}ort/`;
ort.env.wasm.numThreads = 1; // GitHub Pages не отдаёт COOP/COEP — многопоточность недоступна

type FontMeta = { id: number; name: string; category: string; has_cyrillic: boolean; mask: string };
let fontsMeta: Promise<FontMeta[]> | null = null;
let stats: Promise<GlyphStats> | null = null;
let sessions: Promise<[ort.InferenceSession, ort.InferenceSession]> | null = null;
const atlasCache = new Map<number, Promise<Float32Array[]>>();

const getJson = async <T>(p: string): Promise<T> => {
  const r = await fetch(`${BASE}assets/${p}`);
  if (!r.ok) throw new Error(`не удалось загрузить ${p}`);
  return r.json();
};
// неудачная загрузка не кешируется: следующий вызов попробует снова
const retry = <T,>(p: Promise<T>, reset: () => void) => p.catch((e) => { reset(); throw e; });
const meta = () => (fontsMeta ??= retry(getJson<{ fonts: FontMeta[] }>("fonts.json").then((j) => j.fonts), () => (fontsMeta = null)));
const glyphStats = () => (stats ??= retry(getJson<GlyphStats>("glyph_stats.json"), () => (stats = null)));
type StyleData = { prior: { n_fonts: number; mean: number[]; chol: number[][] }; directions: Record<string, number[]>; fonts: { id: number; x: number; y: number; mu: number[] }[] };
let style: Promise<StyleData> | null = null;
let current: Float32Array | null = null; // вектор стиля последнего результата — для ползунков
let shown: Float32Array | null = null; // вектор стиля букв на экране (с учётом ползунков) — для диффузии
let flowSession: Promise<ort.InferenceSession> | null = null;
const styleData = () => (style ??= retry(getJson<StyleData>("style.json"), () => (style = null)));

/** Генератор N(0, 1) с зерном (mulberry32 + Бокс — Мюллер): одно зерно — один и тот же «случайный» шрифт. */
function gaussian(seed: number): () => number {
  let a = seed >>> 0;
  const u = () => { a = (a + 0x6d2b79f5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => Math.sqrt(-2 * Math.log(1 - u())) * Math.cos(2 * Math.PI * u());
}

export function loadModels(onProgress?: (msg: string) => void) {
  sessions ??= (async () => {
    onProgress?.("Загрузка модели (≈20 МБ, один раз)…");
    const opts: ort.InferenceSession.SessionOptions = { executionProviders: ["wasm"] };
    const enc = await ort.InferenceSession.create(`${BASE}assets/encoder.onnx`, opts);
    const dec = await ort.InferenceSession.create(`${BASE}assets/decoder.onnx`, opts);
    onProgress?.("");
    return [enc, dec] as [ort.InferenceSession, ort.InferenceSession];
  })();
  sessions = retry(sessions, () => (sessions = null));
  return sessions;
}

// --- изображения ------------------------------------------------------------------------------
function loadImage(src: string): Promise<HTMLImageElement> {
  return new Promise((res, rej) => {
    const img = new Image();
    img.onload = () => res(img);
    img.onerror = () => rej(new Error("не удалось прочитать изображение"));
    img.src = src;
  });
}

/** Изображение → оттенки серого [0, 1]; прозрачность накладывается на белый фон. */
async function toGray(src: string): Promise<Gray> {
  const img = await loadImage(src);
  const c = document.createElement("canvas");
  c.width = img.naturalWidth;
  c.height = img.naturalHeight;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, c.width, c.height);
  ctx.drawImage(img, 0, 0);
  const d = ctx.getImageData(0, 0, c.width, c.height).data;
  const g = new Float32Array(c.width * c.height);
  // как PIL .convert("L"): L = R·299/1000 + G·587/1000 + B·114/1000
  for (let i = 0; i < g.length; i++) g[i] = Math.round((d[4 * i] * 299 + d[4 * i + 1] * 587 + d[4 * i + 2] * 114) / 1000) / 255;
  return { data: g, h: c.height, w: c.width };
}

/** Штрих [0, 1] (1 — штрих) → data URL PNG, чёрный по белому. */
function inkToUrl(ink: ArrayLike<number>, w = 64, h = 64): string {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  const im = ctx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const s = ink[i] < 0.04 ? 0 : ink[i]; // фон сигмоиды ≈ 0.01 — делаем чисто белым
    const v = Math.round(255 * (1 - Math.min(1, Math.max(0, s))));
    im.data.set([v, v, v, 255], 4 * i);
  }
  ctx.putImageData(im, 0, 0);
  return c.toDataURL("image/png");
}

/** Атлас шрифта: 61 глиф в строку 64×(61·64) → массивы штриха по символам. */
function atlas(id: number): Promise<Float32Array[]> {
  if (!atlasCache.has(id)) {
    atlasCache.set(id, (async () => {
      const g = await toGray(`${BASE}assets/fonts/${id}.png`);
      return Array.from(CHARSET, (_, k) => {
        const out = new Float32Array(N);
        for (let y = 0; y < 64; y++) for (let x = 0; x < 64; x++) out[y * 64 + x] = 1 - g.data[y * g.w + k * 64 + x];
        return out;
      });
    })().catch((e) => { atlasCache.delete(id); throw e; }));
  }
  return atlasCache.get(id)!;
}

// --- модель -----------------------------------------------------------------------------------
async function encode(glyphs: ArrayLike<number>[], charIds: number[]): Promise<Float32Array> {
  const [enc] = await loadModels();
  const refs = new Float32Array(K_MAX * N);
  const ids = new BigInt64Array(K_MAX);
  const mask = new Float32Array(K_MAX);
  glyphs.slice(0, K_MAX).forEach((g, k) => {
    refs.set(Array.from(g), k * N);
    ids[k] = BigInt(charIds[k]);
    mask[k] = 1;
  });
  const out = await enc.run({
    refs: new ort.Tensor("float32", refs, [1, K_MAX, 1, 64, 64]),
    ref_ids: new ort.Tensor("int64", ids, [1, K_MAX]),
    ref_mask: new ort.Tensor("float32", mask, [1, K_MAX]),
  });
  return out.mu.data as Float32Array;
}

async function decode(zs: Float32Array[], chars: string): Promise<Float32Array[][]> {
  const [, dec] = await loadModels();
  const zd = zs[0].length, t = chars.length;
  const z = new Float32Array(zs.length * t * zd);
  const ids = new BigInt64Array(zs.length * t);
  zs.forEach((zz, s) => [...chars].forEach((c, j) => {
    z.set(zz, (s * t + j) * zd);
    ids[s * t + j] = BigInt(CHARSET.indexOf(c));
  }));
  const out = await dec.run({ z: new ort.Tensor("float32", z, [zs.length * t, zd]), char_ids: new ort.Tensor("int64", ids, [zs.length * t]) });
  const img = out.img.data as Float32Array;
  return zs.map((_, s) => [...chars].map((_, j) => img.subarray((s * t + j) * N, (s * t + j + 1) * N)));
}

// плавная бинаризация выхода модели (k выбран на val, см. model.json → sharpen_k)
let sharpK: Promise<number> | null = null;
const getSharpK = () => (sharpK ??= getJson<{ sharpen_k?: number }>("model.json").then((m) => m.sharpen_k ?? 0).catch(() => 0));
function sharpen(img: ArrayLike<number>, k: number): Float32Array {
  const out = new Float32Array(img.length);
  if (!k) { out.set(Array.from(img)); return out; }
  const sg = (x: number) => 1 / (1 + Math.exp(-x));
  const lo = sg(-0.5 * k), hi = sg(0.5 * k);
  for (let i = 0; i < img.length; i++) out[i] = (sg((img[i] - 0.5) * k) - lo) / (hi - lo);
  return out;
}
async function toGlyphs(chars: string, imgs: ArrayLike<number>[]): Promise<Glyphs> {
  const k = await getSharpK();
  return Object.fromEntries([...chars].map((c, j) => [c, inkToUrl(sharpen(imgs[j], k))]));
}

function slerp(a: Float32Array, b: Float32Array, t: number): Float32Array {
  const norm = (v: Float32Array) => Math.hypot(...v);
  let dot = 0;
  for (let i = 0; i < a.length; i++) dot += (a[i] / norm(a)) * (b[i] / norm(b));
  const om = Math.acos(Math.min(1, Math.max(-1, dot)));
  const out = new Float32Array(a.length);
  for (let i = 0; i < a.length; i++)
    out[i] = om < 1e-4 ? (1 - t) * a[i] + t * b[i] : (Math.sin((1 - t) * om) * a[i] + Math.sin(t * om) * b[i]) / Math.sin(om);
  return out;
}

// --- API ---------------------------------------------------------------------------------------
export const api = {
  async fonts(): Promise<Font[]> {
    const m = await meta();
    return m.map((f) => ({ ...f, preview: `${BASE}assets/fonts/${f.id}.png` }));
  },

  async fromFont(fontId: number, refs: string, target: Target) {
    const f = (await meta()).find((x) => x.id === fontId);
    if (!f) throw new Error("шрифт не найден");
    const letters = [...new Set(refs.toUpperCase())].filter((c) => LATIN.includes(c)).slice(0, K_MAX);
    if (!letters.length) throw new Error("укажите 1–5 латинских букв-образцов");
    if (letters.some((c) => f.mask[CHARSET.indexOf(c)] !== "1")) throw new Error("в шрифте нет одной из букв-образцов");
    const a = await atlas(fontId);
    const ids = letters.map((c) => CHARSET.indexOf(c));
    const mu = await encode(ids.map((i) => a[i]), ids);
    current = mu.slice(); shown = current;
    const chars = TARGETS[target];
    const [gen] = await decode([mu], chars);
    const real = Object.fromEntries([...chars].map((c) => [c, f.mask[CHARSET.indexOf(c)] === "1" ? inkToUrl(a[CHARSET.indexOf(c)]) : null]));
    // настоящие латинские буквы шрифта — чтобы файл шрифта содержал и латиницу, если генерируется только кириллица
    const latin = Object.fromEntries([...LATIN].filter((c) => !chars.includes(c) && f.mask[CHARSET.indexOf(c)] === "1").map((c) => [c, inkToUrl(a[CHARSET.indexOf(c)])]));
    return { glyphs: await toGlyphs(chars, gen), real, latin, refs: letters.join("") };
  },

  async fromImages(images: { char: string; data: string }[], target: Target) {
    const st = await glyphStats();
    const items = [];
    for (const im of images.slice(0, K_MAX)) {
      const c = im.char.toUpperCase();
      if (!CHARSET.includes(c) || c.length !== 1) throw new Error(`символ «${im.char}» не входит в набор (только заглавные)`);
      items.push({ charId: CHARSET.indexOf(c), img: await toGray(im.data) });
    }
    const glyphs = preprocessLetters(items, st).map((g) => Float32Array.from(g, (v) => v / 255));
    const mu = await encode(glyphs, items.map((i) => i.charId));
    current = mu.slice(); shown = current;
    const chars = TARGETS[target];
    const [gen] = await decode([mu], chars);
    return { glyphs: await toGlyphs(chars, gen), preprocessed: Object.fromEntries(items.map((it, k) => [CHARSET[it.charId], inkToUrl(glyphs[k])])) };
  },

  async interpolate(fontA: number, fontB: number, steps: number, chars: string) {
    const refs = "AHORS";
    const ids = [...refs].map((c) => CHARSET.indexOf(c));
    const [a, b] = await Promise.all([atlas(fontA), atlas(fontB)]);
    const za = await encode(ids.map((i) => a[i]), ids);
    const zb = await encode(ids.map((i) => b[i]), ids);
    const ok = [...chars.toUpperCase()].filter((c) => CHARSET.includes(c)).join("");
    const ts = Array.from({ length: steps }, (_, i) => i / (steps - 1));
    const out = await decode(ts.map((t) => slerp(za, zb, t)), ok);
    return { steps: ts, chars: ok, grid: await Promise.all(out.map((row) => toGlyphs(ok, row))) };
  },

  /** Карта стилей: тестовые шрифты на плоскости t-SNE векторов стиля. */
  async styleMap(): Promise<StylePoint[]> {
    const [st, m] = await Promise.all([styleData(), meta()]);
    const byId = new Map(m.map((f) => [f.id, f]));
    return st.fonts.map((f) => ({ id: f.id, x: f.x, y: f.y, name: byId.get(f.id)?.name ?? "", category: byId.get(f.id)?.category ?? "" }));
  },

  /** Точка карты → смесь стилей трёх ближайших шрифтов (веса обратно пропорциональны расстоянию) → весь алфавит. */
  async fromMap(x: number, y: number) {
    const [st, m] = await Promise.all([styleData(), meta()]);
    const near = st.fonts.map((f) => ({ f, d: Math.hypot(f.x - x, f.y - y) })).sort((a, b) => a.d - b.d).slice(0, 3);
    const w = near.map((n) => 1 / Math.max(n.d, 1e-3) ** 2), sw = w.reduce((a, b) => a + b, 0);
    const z = new Float32Array(near[0].f.mu.length);
    near.forEach((n, k) => n.f.mu.forEach((v, i) => (z[i] += (w[k] / sw) * v)));
    current = z.slice(); shown = current;
    const [gen] = await decode([z], CHARSET);
    return { glyphs: await toGlyphs(CHARSET, gen), mix: near.map((n, k) => ({ name: m.find((f) => f.id === n.f.id)?.name ?? "", w: w[k] / sw })) };
  },

  /** «Несуществующий» шрифт: z ~ N(μ̄, Σ) по стилям обучающих шрифтов; temperature сужает или расширяет разброс. */
  async random(seed: number, temperature = 1) {
    const { prior } = await styleData();
    const g = gaussian(seed), eps = prior.mean.map(() => g());
    const z = Float32Array.from(prior.mean, (mu, i) => mu + temperature * prior.chol[i].reduce((a, l, j) => (j <= i ? a + l * eps[j] : a), 0));
    current = z.slice(); shown = current;
    const [gen] = await decode([z], CHARSET);
    return { glyphs: await toGlyphs(CHARSET, gen) };
  },

  /** Ползунки стиля: z + Σ α·d по смысловым направлениям (жирность, засечки, рукописность) → те же буквы. */
  async editStyle(alphas: Record<string, number>, chars: string) {
    if (!current) throw new Error("сначала сгенерируйте алфавит");
    const { directions } = await styleData();
    const z = current.slice();
    for (const [k, a] of Object.entries(alphas)) if (a && directions[k]) directions[k].forEach((v, i) => (z[i] += a * v));
    const ok = [...chars].filter((c) => CHARSET.includes(c)).join("");
    shown = z;
    const [gen] = await decode([z], ok);
    return { glyphs: await toGlyphs(ok, gen) };
  },

  /** Диффузионный доводчик (flow matching): из шума за steps шагов Эйлера — чёткие буквы. Условия — черновик VAE,
   *  вектор стиля и номер символа. onStep вызывается после каждого шага с промежуточными буквами. */
  async refine(chars: string, onStep?: (glyphs: Glyphs, step: number, steps: number) => void, seed = 0) {
    if (!shown) throw new Error("сначала сгенерируйте алфавит");
    const info = await getJson<{ flow?: { steps: number } }>("model.json");
    const steps = info.flow?.steps ?? 8;
    flowSession ??= retry(ort.InferenceSession.create(`${BASE}assets/flow.onnx`, { executionProviders: ["wasm"] }), () => (flowSession = null));
    const sess = await flowSession;
    const ok = [...chars].filter((c) => CHARSET.includes(c)).join("");
    const n = ok.length, zd = shown.length;
    const [draft] = await decode([shown], ok);
    const d = new Float32Array(n * N);
    draft.forEach((g, j) => d.set(g, j * N));
    const z = new Float32Array(n * zd);
    for (let j = 0; j < n; j++) z.set(shown, j * zd);
    const ids = BigInt64Array.from([...ok], (c) => BigInt(CHARSET.indexOf(c)));
    const g = gaussian(seed + 1);
    const x = Float32Array.from({ length: n * N }, () => g());
    const show = () => Object.fromEntries([...ok].map((c, j) => [c, inkToUrl(Float32Array.from(x.subarray(j * N, (j + 1) * N), (v) => Math.min(1, Math.max(0, (v + 1) / 2))))]));
    for (let i = 0; i < steps; i++) {
      const out = await sess.run({
        x: new ort.Tensor("float32", x, [n, 1, 64, 64]), t: new ort.Tensor("float32", new Float32Array(n).fill(i / steps), [n]),
        draft: new ort.Tensor("float32", d, [n, 1, 64, 64]), z: new ort.Tensor("float32", z, [n, zd]), char_ids: new ort.Tensor("int64", ids, [n]),
      });
      const v = out.v.data as Float32Array;
      for (let k = 0; k < x.length; k++) x[k] += v[k] / steps;
      onStep?.(show(), i + 1, steps);
    }
    return { glyphs: show() };
  },

  /** Векторизует буквы и собирает установочный файл шрифта .ttf (только заглавные; строчные коды → те же глифы). */
  async makeFont(glyphs: Glyphs, family: string): Promise<Blob> {
    const st = await glyphStats();
    const h = CHARSET.indexOf("H");
    const geo = { baseline: st.bottom[h] + 0.5, capTop: st.top[h] + 0.5 };
    const specs = [];
    for (const [char, url] of Object.entries(glyphs)) {
      const g = await toGray(url);
      specs.push({ char, contours: vectorize(Array.from(g.data, (v) => 1 - v), { w: g.w, h: g.h }) });
    }
    return new Blob([buildTTF(family, specs, geo)], { type: "font/ttf" });
  },

  async renderText(glyphs: Glyphs, text: string): Promise<{ png: string }> {
    const cells: { img: HTMLImageElement | null; x0: number; w: number }[] = [];
    for (const ch of text.toUpperCase()) {
      if (ch === " ") { cells.push({ img: null, x0: 0, w: 24 }); continue; }
      if (!glyphs[ch]) throw new Error(`нет глифа для «${ch}»`);
      const g = await toGray(glyphs[ch]);
      let lo = g.w, hi = -1;
      for (let x = 0; x < g.w; x++) for (let y = 0; y < g.h; y++) if (1 - g.data[y * g.w + x] > 0.1) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
      const x0 = hi < 0 ? 0 : Math.max(0, lo - 2), x1 = hi < 0 ? 16 : Math.min(g.w, hi + 3);
      cells.push({ img: await loadImage(glyphs[ch]), x0, w: x1 - x0 });
    }
    const height = 96, scale = height / 64;
    const c = document.createElement("canvas");
    c.width = Math.max(1, Math.round(cells.reduce((s, x) => s + x.w, 0) * scale));
    c.height = height;
    const ctx = c.getContext("2d")!;
    ctx.fillStyle = "#fff";
    ctx.fillRect(0, 0, c.width, c.height);
    let x = 0;
    for (const cell of cells) {
      if (cell.img) ctx.drawImage(cell.img, cell.x0, 0, cell.w, 64, x * scale, 0, cell.w * scale, height);
      x += cell.w;
    }
    return { png: c.toDataURL("image/png") };
  },

  async zip(glyphs: Glyphs): Promise<Blob> {
    const z = new JSZip();
    for (const [ch, url] of Object.entries(glyphs)) {
      const code = ch.codePointAt(0)!.toString(16).toUpperCase().padStart(4, "0");
      z.file(`U+${code}_${ch}.png`, url.split(",", 2)[1], { base64: true });
    }
    return z.generateAsync({ type: "blob" });
  },
};

export const png = (src: string) => (src.startsWith("data:") || src.startsWith("/") || src.startsWith("http") ? src : `data:image/png;base64,${src}`);
