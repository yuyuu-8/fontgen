// Сборка .ttf из растров (проверка векторизации и сборщика шрифта из Python):
//   node web/tests/font.test.ts <fixture.json> <out_dir>
// fixture: { geo: {baseline, capTop}, fonts: [{ name, glyphs: { символ: [4096 чисел 0–255, 255 — штрих] } }] }.
// Пишет <out_dir>/<i>.ttf и печатает JSON: левая граница каждой буквы в пикселях (x0) и число точек/контуров.
import { readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { vectorize } from "../src/vectorize.ts";
import { buildTTF, type FontGeometry } from "../src/ttf.ts";

const fx = JSON.parse(readFileSync(process.argv[2], "utf-8")) as { geo: FontGeometry; fonts: { name: string; glyphs: Record<string, number[]> }[] };
const report = fx.fonts.map((f, i) => {
  const specs = Object.entries(f.glyphs).map(([char, px]) => ({ char, contours: vectorize(px.map((v) => v / 255)) }));
  writeFileSync(join(process.argv[3], `${i}.ttf`), buildTTF(f.name, specs, fx.geo));
  return Object.fromEntries(specs.map((s) => {
    const xs = s.contours.flatMap((c) => c.pts.map((p) => p[0]));
    return [s.char, { x0: xs.length ? Math.min(...xs) : null, contours: s.contours.length, points: s.contours.reduce((a, c) => a + c.pts.length, 0) }];
  }));
});
console.log(JSON.stringify(report));
