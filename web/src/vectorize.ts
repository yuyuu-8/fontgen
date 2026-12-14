// Векторизация растровой буквы 64×64: изолиния штриха (marching squares с линейной интерполяцией),
// упрощение Дугласа — Пекера и сглаживание квадратичными кривыми в духе TrueType (точки вне кривой).
// Чистые функции без DOM — их проверяет web/tests/font.test.ts.

export type Pt = [number, number];
/** Контур TrueType: точки и признак «на кривой» (углы); между соседними точками вне кривой — неявная середина. */
export type Contour = { pts: Pt[]; on: boolean[] };

/** Изолинии уровня thr поля ink (h × w, 1 — штрих). Координаты — в пикселях, центр пикселя (i, j) = (j + 0.5, i + 0.5).
 *  Все контуры обходятся в одном направлении относительно штриха, поэтому дырки (О, Б) идут в обратную сторону. */
export function traceContours(ink: ArrayLike<number>, w = 64, h = 64, thr = 0.5): Pt[][] {
  const W = w + 2, H = h + 2; // поле с рамкой из нулей — все контуры замкнуты
  const v = (x: number, y: number) => (x < 1 || y < 1 || x > w || y > h ? 0 : ink[(y - 1) * w + (x - 1)]);
  const next = new Map<string, { to: string; p: Pt }>();
  const cross = (x0: number, y0: number, x1: number, y1: number): Pt => {
    const a = v(x0, y0), b = v(x1, y1);
    const t = Math.abs(b - a) < 1e-9 ? 0.5 : Math.min(1, Math.max(0, (thr - a) / (b - a)));
    return [x0 + t * (x1 - x0) - 0.5, y0 + t * (y1 - y0) - 0.5];
  };
  for (let y = 0; y < H - 1; y++) {
    for (let x = 0; x < W - 1; x++) {
      const tl = v(x, y), tr = v(x + 1, y), br = v(x + 1, y + 1), bl = v(x, y + 1);
      const ins = [tl >= thr, tr >= thr, br >= thr, bl >= thr];
      // рёбра ячейки: 0 — верх, 1 — право, 2 — низ, 3 — лево; ключ ребра общий у двух соседних ячеек
      const edges: { key: string; p: Pt }[] = [
        { key: `h${x},${y}`, p: cross(x, y, x + 1, y) },
        { key: `v${x + 1},${y}`, p: cross(x + 1, y, x + 1, y + 1) },
        { key: `h${x},${y + 1}`, p: cross(x, y + 1, x + 1, y + 1) },
        { key: `v${x},${y}`, p: cross(x, y, x, y + 1) },
      ];
      const crossing = [ins[0] !== ins[1], ins[1] !== ins[2], ins[3] !== ins[2], ins[0] !== ins[3]];
      const idx = crossing.flatMap((c, i) => (c ? [i] : []));
      // пары рёбер и опорный угол ячейки: по его стороне от отрезка определяется, где штрих
      const corners: Pt[] = [[x - 0.5, y - 0.5], [x + 0.5, y - 0.5], [x + 0.5, y + 0.5], [x - 0.5, y + 0.5]]; // tl tr br bl
      let pairs: [number, number, number][] = [];
      if (idx.length === 2) pairs = [[idx[0], idx[1], -1]];
      else if (idx.length === 4) {
        // седло: соединяем рёбра вокруг углов того типа, который в центре ячейки «отрезан»
        const centerIn = (tl + tr + br + bl) / 4 >= thr;
        const cutTlBr = ins[0] !== centerIn; // углы tl и br отделены от центра
        pairs = cutTlBr ? [[0, 3, 0], [1, 2, 2]] : [[0, 1, 1], [2, 3, 3]];
      }
      for (const [i, j, ref] of pairs) {
        let a = edges[i], b = edges[j];
        const dx = b.p[0] - a.p[0], dy = b.p[1] - a.p[1];
        const side = (k: number) => dx * (corners[k][1] - a.p[1]) - dy * (corners[k][0] - a.p[0]);
        // для обычной ячейки все углы по одну сторону отрезка однотипны — берём самый удалённый от него
        const k = ref >= 0 ? ref : [0, 1, 2, 3].reduce((m, q) => (Math.abs(side(q)) > Math.abs(side(m)) ? q : m), 0);
        if ((side(k) > 0) !== ins[k]) [a, b] = [b, a];
        next.set(a.key, { to: b.key, p: a.p });
      }
    }
  }
  const out: Pt[][] = [];
  const used = new Set<string>();
  for (const start of next.keys()) {
    if (used.has(start)) continue;
    const loop: Pt[] = [];
    let k = start;
    while (!used.has(k) && next.has(k)) {
      used.add(k);
      const s = next.get(k)!;
      loop.push(s.p);
      k = s.to;
    }
    if (loop.length >= 3) out.push(loop);
  }
  return out;
}

export function area(p: Pt[]): number {
  let s = 0;
  for (let i = 0; i < p.length; i++) {
    const [x0, y0] = p[i], [x1, y1] = p[(i + 1) % p.length];
    s += x0 * y1 - x1 * y0;
  }
  return s / 2;
}

function dpOpen(p: Pt[], eps: number): Pt[] {
  if (p.length < 3) return p;
  const [ax, ay] = p[0], [bx, by] = p[p.length - 1];
  const L = Math.hypot(bx - ax, by - ay);
  let best = -1, bi = 0;
  for (let i = 1; i < p.length - 1; i++) {
    const d = L < 1e-9 ? Math.hypot(p[i][0] - ax, p[i][1] - ay) : Math.abs((bx - ax) * (ay - p[i][1]) - (ax - p[i][0]) * (by - ay)) / L;
    if (d > best) { best = d; bi = i; }
  }
  if (best <= eps) return [p[0], p[p.length - 1]];
  return [...dpOpen(p.slice(0, bi + 1), eps).slice(0, -1), ...dpOpen(p.slice(bi), eps)];
}

/** Упрощение замкнутого контура: разрез в двух самых далёких друг от друга точках. */
export function simplify(p: Pt[], eps: number): Pt[] {
  if (p.length < 4) return p;
  let far = 0, fd = -1;
  for (let i = 1; i < p.length; i++) {
    const d = Math.hypot(p[i][0] - p[0][0], p[i][1] - p[0][1]);
    if (d > fd) { fd = d; far = i; }
  }
  const a = dpOpen(p.slice(0, far + 1), eps), b = dpOpen([...p.slice(far), p[0]], eps);
  return [...a.slice(0, -1), ...b.slice(0, -1)];
}

/** Углы (поворот больше cornerDeg) — точки на кривой; остальные — управляющие точки квадратичных сплайнов. */
export function smooth(p: Pt[], cornerDeg = 50): Contour {
  const n = p.length;
  const on = p.map((q, i) => {
    const a = p[(i - 1 + n) % n], b = p[(i + 1) % n];
    const u = [q[0] - a[0], q[1] - a[1]], v = [b[0] - q[0], b[1] - q[1]];
    const cos = (u[0] * v[0] + u[1] * v[1]) / ((Math.hypot(u[0], u[1]) * Math.hypot(v[0], v[1])) || 1);
    return Math.acos(Math.max(-1, Math.min(1, cos))) > (cornerDeg * Math.PI) / 180;
  });
  return { pts: p, on };
}

/** Растровая буква → контуры TrueType (в пикселях исходного растра). Мелкие пятна (шум) отбрасываются. */
export function vectorize(ink: ArrayLike<number>, opts: { w?: number; h?: number; thr?: number; eps?: number; minArea?: number } = {}): Contour[] {
  const { w = 64, h = 64, thr = 0.5, eps = 0.2, minArea = 2 } = opts;
  return traceContours(ink, w, h, thr)
    .filter((c) => Math.abs(area(c)) >= minArea)
    .map((c) => simplify(c, eps))
    .filter((c) => c.length >= 3)
    .map((c) => smooth(c));
}
