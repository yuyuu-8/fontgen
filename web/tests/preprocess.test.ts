// Сверка TypeScript-предобработки с Python: node web/tests/preprocess.test.ts <fixture.json>
// Печатает JSON со средней и максимальной абсолютной разницей по случаям.
import { readFileSync } from "node:fs";
import { preprocessLetters, type GlyphStats } from "../src/preprocess.ts";

type Case = { items: { charId: number; h: number; w: number; data: number[] }[]; expected: number[][] };
const fx = JSON.parse(readFileSync(process.argv[2], "utf-8")) as { stats: GlyphStats; cases: Case[] };
const diffs: number[] = [];
for (const c of fx.cases) {
  const out = preprocessLetters(c.items.map((it) => ({ charId: it.charId, img: { data: Float32Array.from(it.data), h: it.h, w: it.w } })), fx.stats);
  out.forEach((o, k) => {
    let s = 0;
    for (let i = 0; i < o.length; i++) s += Math.abs(o[i] - c.expected[k][i]) / 255;
    diffs.push(s / o.length);
  });
}
console.log(JSON.stringify({ n: diffs.length, mean: diffs.reduce((a, b) => a + b, 0) / diffs.length, max: Math.max(...diffs) }));
