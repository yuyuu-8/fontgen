// Минимальный сборщик шрифта TrueType (.ttf) без зависимостей: таблицы head, hhea, maxp, OS/2, name, cmap, post,
// glyf, loca, hmtx. Контуры — квадратичные, как в vectorize.ts. Буквы только заглавные: строчные коды
// отображаются на те же глифы, поэтому шрифтом можно набирать обычный текст.
import type { Contour } from "./vectorize";

export type GlyphSpec = { char: string; contours: Contour[] };
export type FontGeometry = { baseline: number; capTop: number }; // в пикселях растра (ось y вниз)

const EM = 1000, CAP = 700;

class Buf {
  bytes: number[] = [];
  u8(v: number) { this.bytes.push(v & 0xff); return this; }
  u16(v: number) { return this.u8(v >> 8).u8(v); }
  i16(v: number) { return this.u16(v < 0 ? v + 0x10000 : v); }
  u32(v: number) { return this.u16(Math.floor(v / 0x10000) & 0xffff).u16(v & 0xffff); }
  tag(s: string) { for (const c of s) this.u8(c.charCodeAt(0)); return this; }
  pad4() { while (this.bytes.length % 4) this.u8(0); return this; }
  push(b: ArrayLike<number>) { for (let i = 0; i < b.length; i++) this.bytes.push(b[i]); return this; }
  get length() { return this.bytes.length; }
}

function checksum(b: number[]): number {
  let s = 0;
  for (let i = 0; i < b.length; i += 4) s = (s + ((b[i] << 24) >>> 0) + ((b[i + 1] ?? 0) << 16) + ((b[i + 2] ?? 0) << 8) + (b[i + 3] ?? 0)) >>> 0;
  return s;
}

type Glyph = { pts: [number, number][]; on: boolean[]; ends: number[]; adv: number; box: [number, number, number, number] };

/** Контуры в пикселях → точки в единицах шрифта; внешние контуры — по часовой стрелке (требование TrueType). */
function toGlyph(contours: Contour[], geo: FontGeometry, sb: number, spaceAdv: number): Glyph {
  const s = CAP / (geo.baseline - geo.capTop);
  const xs = contours.flatMap((c) => c.pts.map((p) => p[0]));
  if (!xs.length) return { pts: [], on: [], ends: [], adv: spaceAdv, box: [0, 0, 0, 0] };
  const x0 = Math.min(...xs);
  const tr = (p: [number, number]): [number, number] => [Math.round((p[0] - x0) * s + sb), Math.round((geo.baseline - p[1]) * s)];
  let cs = contours.map((c) => ({ pts: c.pts.map(tr), on: [...c.on] }));
  // знак площади самого большого контура задаёт ориентацию внешних; в TrueType внешние — по часовой (площадь < 0)
  const sgn = (p: [number, number][]) => p.reduce((a, q, i) => { const r = p[(i + 1) % p.length]; return a + q[0] * r[1] - r[0] * q[1]; }, 0);
  const big = cs.reduce((m, c) => (Math.abs(sgn(c.pts)) > Math.abs(sgn(m.pts)) ? c : m));
  if (sgn(big.pts) > 0) cs = cs.map((c) => ({ pts: [...c.pts].reverse(), on: [...c.on].reverse() }));
  const pts = cs.flatMap((c) => c.pts), on = cs.flatMap((c) => c.on);
  const ends: number[] = [];
  cs.reduce((n, c) => { ends.push(n + c.pts.length - 1); return n + c.pts.length; }, 0);
  const X = pts.map((p) => p[0]), Y = pts.map((p) => p[1]);
  const box: [number, number, number, number] = [Math.min(...X), Math.min(...Y), Math.max(...X), Math.max(...Y)];
  return { pts, on, ends, adv: box[2] + sb, box };
}

function glyfData(g: Glyph): number[] {
  if (!g.pts.length) return [];
  const b = new Buf().i16(g.ends.length).i16(g.box[0]).i16(g.box[1]).i16(g.box[2]).i16(g.box[3]);
  g.ends.forEach((e) => b.u16(e));
  b.u16(0); // без инструкций хинтинга
  g.on.forEach((o) => b.u8(o ? 1 : 0)); // координаты — 16-битные приращения
  let px = 0, py = 0;
  g.pts.forEach(([x]) => { b.i16(x - px); px = x; });
  g.pts.forEach(([, y]) => { b.i16(y - py); py = y; });
  return b.pad4().bytes;
}

function utf16be(s: string): number[] {
  const out: number[] = [];
  for (let i = 0; i < s.length; i++) { const c = s.charCodeAt(i); out.push(c >> 8, c & 0xff); }
  return out;
}

/** Собирает .ttf. geo — где в растре 64×64 базовая линия и верх прописных. */
export function buildTTF(family: string, specs: GlyphSpec[], geo: FontGeometry): Uint8Array {
  const s = CAP / (geo.baseline - geo.capTop);
  const sb = Math.round(0.08 * CAP), spaceAdv = Math.round(0.28 * EM);
  const ascender = Math.round(geo.baseline * s), descender = -Math.round((64 - geo.baseline) * s);
  // 0 — .notdef (рамка), 1 — пробел, дальше буквы
  const notdef: Glyph = (() => {
    const o = [[50, 0], [50, 700], [450, 700], [450, 0]] as [number, number][], i = [[100, 50], [400, 50], [400, 650], [100, 650]] as [number, number][];
    return { pts: [...o, ...i], on: Array(8).fill(true), ends: [3, 7], adv: 500, box: [50, 0, 450, 700] };
  })();
  const glyphs: Glyph[] = [notdef, { pts: [], on: [], ends: [], adv: spaceAdv, box: [0, 0, 0, 0] }];
  const cmap = new Map<number, number>([[0x20, 1], [0xa0, 1]]);
  for (const sp of specs) {
    const gid = glyphs.length;
    glyphs.push(toGlyph(sp.contours, geo, sb, spaceAdv));
    for (const ch of new Set([sp.char, sp.char.toLowerCase()])) cmap.set(ch.codePointAt(0)!, gid);
  }
  const N = glyphs.length;

  const glyf = new Buf(), loca = new Buf();
  for (const g of glyphs) { loca.u32(glyf.length); glyf.push(glyfData(g)); }
  loca.u32(glyf.length);
  const all = glyphs.filter((g) => g.pts.length);
  const fb = [Math.min(...all.map((g) => g.box[0])), Math.min(...all.map((g) => g.box[1])), Math.max(...all.map((g) => g.box[2])), Math.max(...all.map((g) => g.box[3]))];

  const macTime = Math.floor(Date.now() / 1000) + 2082844800;
  const head = new Buf().u32(0x00010000).u32(0x00010000).u32(0).u32(0x5f0f3cf5).u16(0x000b).u16(EM)
    .u32(0).u32(macTime).u32(0).u32(macTime) // даты создания и изменения (секунды с 1904 года)
    .i16(fb[0]).i16(fb[1]).i16(fb[2]).i16(fb[3]).u16(0).u16(8).i16(2).i16(1).i16(0);
  const hhea = new Buf().u32(0x00010000).i16(ascender).i16(descender).i16(0).u16(Math.max(...glyphs.map((g) => g.adv)))
    .i16(Math.min(...all.map((g) => g.box[0]))).i16(Math.min(...all.map((g) => g.adv - g.box[2]))).i16(Math.max(...all.map((g) => g.box[2])))
    .i16(1).i16(0).i16(0).i16(0).i16(0).i16(0).i16(0).i16(0).u16(N);
  const maxp = new Buf().u32(0x00010000).u16(N).u16(Math.max(...glyphs.map((g) => g.pts.length))).u16(Math.max(...glyphs.map((g) => g.ends.length)))
    .u16(0).u16(0).u16(2).u16(0).u16(0).u16(0).u16(0).u16(0).u16(0).u16(0).u16(0);
  const hmtx = new Buf();
  glyphs.forEach((g) => hmtx.u16(g.adv).i16(g.box[0]));
  const codes = [...cmap.keys()].sort((a, b) => a - b);
  const os2 = new Buf().u16(4).i16(Math.round(glyphs.reduce((a, g) => a + g.adv, 0) / N)).u16(400).u16(5).u16(0)
    .i16(650).i16(600).i16(0).i16(75).i16(650).i16(600).i16(0).i16(350).i16(50).i16(300).i16(0);
  for (let i = 0; i < 10; i++) os2.u8(0); // PANOSE
  os2.u32(1 | (1 << 9)).u32(0).u32(0).u32(0).tag("NONE").u16(0x40).u16(Math.min(...codes)).u16(Math.min(0xffff, Math.max(...codes)))
    .i16(ascender).i16(descender).i16(0).u16(ascender).u16(-descender).u32(1 | (1 << 2)).u32(0)
    .i16(CAP).i16(CAP).u16(0).u16(0x20).u16(1);

  const ps = family.replace(/[^A-Za-z0-9-]/g, "").slice(0, 60) || "Fontgen";
  const names: [number, string][] = [[1, family], [2, "Regular"], [3, `${ps}-Regular`], [4, family], [5, "Version 1.000"], [6, `${ps}-Regular`]];
  const nameStr = names.map(([, v]) => utf16be(v));
  const name = new Buf().u16(0).u16(names.length).u16(6 + 12 * names.length);
  let off = 0;
  names.forEach(([id], i) => { name.u16(3).u16(1).u16(0x409).u16(id).u16(nameStr[i].length).u16(off); off += nameStr[i].length; });
  nameStr.forEach((b) => name.push(b));

  // cmap формат 4: по сегменту на код (их немного) + завершающий 0xFFFF
  const seg = [...codes, 0xffff], n2 = seg.length * 2;
  const es = Math.floor(Math.log2(seg.length));
  const sub = new Buf().u16(4).u16(16 + 8 * seg.length).u16(0).u16(n2).u16(2 * 2 ** es).u16(es).u16(n2 - 2 * 2 ** es);
  seg.forEach((c) => sub.u16(c));
  sub.u16(0);
  seg.forEach((c) => sub.u16(c));
  seg.forEach((c) => sub.u16(c === 0xffff ? 1 : (((cmap.get(c)! - c) % 0x10000) + 0x10000) % 0x10000));
  seg.forEach(() => sub.u16(0));
  const cmapT = new Buf().u16(0).u16(1).u16(3).u16(1).u32(12);
  cmapT.push(sub.bytes);
  const post = new Buf().u32(0x00030000).u32(0).i16(-100).i16(50).u32(0).u32(0).u32(0).u32(0).u32(0);

  const tables: [string, Buf][] = [["OS/2", os2], ["cmap", cmapT], ["glyf", glyf], ["head", head], ["hhea", hhea], ["hmtx", hmtx],
    ["loca", loca], ["maxp", maxp], ["name", name], ["post", post]];
  const nt = tables.length, e = Math.floor(Math.log2(nt));
  const font = new Buf().u32(0x00010000).u16(nt).u16(16 * 2 ** e).u16(e).u16(nt * 16 - 16 * 2 ** e);
  let offset = 12 + 16 * nt;
  const body = new Buf();
  let headOffset = 0;
  for (const [tag, t] of tables) {
    const len = t.length;
    const data = [...t.bytes];
    while (data.length % 4) data.push(0);
    font.tag(tag).u32(checksum(data)).u32(offset).u32(len);
    if (tag === "head") headOffset = offset;
    body.push(data);
    offset += data.length;
  }
  const bytes = font.push(body.bytes).bytes;
  const adj = (0xb1b0afba - checksum(bytes) + 0x100000000) % 0x100000000;
  const at = headOffset + 8;
  bytes[at] = adj >>> 24; bytes[at + 1] = (adj >>> 16) & 0xff; bytes[at + 2] = (adj >>> 8) & 0xff; bytes[at + 3] = adj & 0xff;
  return Uint8Array.from(bytes);
}
