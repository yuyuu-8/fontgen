"""Буква как последовательность штрихов (ТЗ, модуль «LSTM»).

Контуры глифов (outlines.pkl: {(font_id, char_id): [float32 [n, 2], ...]}, кривые Безье уже выпрямлены
по 12 точек, координаты в единицах em/2: x от середины ширины глифа (advance), y от середины высоты
прописных (cap height), ось y направлена вверх) переводятся в формат stroke-3.

1. Упрощение ломаной — алгоритм Рамера — Дугласа — Пекера (Ramer–Douglas–Peucker, РДП). Допуск по ТЗ
   0.01 em; так как координаты нормированы на em/2, это EPS = 0.02 в единицах данных. При 64 px на
   букву (≈ 31 px на единицу) это ≈ 0.6 px — упрощение не видно на растре 64×64, а число точек
   падает в 5–10 раз (кривые по 12 точек превращаются в 2–4 отрезка).
   Контур замкнутый, поэтому РДП применяется к двум дугам: от первой точки до самой дальней от неё и
   обратно — так у контура всегда остаются хотя бы три вершины, если он не меньше допуска.
2. Формат stroke-3 (как в SketchRNN, Ha & Eck 2017): каждая строка — шаг (Δx, Δy, p), где (Δx, Δy) —
   смещение к очередной вершине от предыдущей (первая — от начала координат), p — состояние пера:
     p = 0 — вершина внутри контура, перо остаётся опущенным;
     p = 1 — последняя вершина контура: перо поднимается, следующий шаг — перелёт к началу нового контура;
     p = 2 — терминатор: отдельный последний шаг (0, 0, 2) — «буква закончена».
   Замыкающий отрезок контура (последняя вершина → первая) не хранится: при растеризации контур
   замыкается автоматически. Терминатор — третий класс пера (вместо отдельного флага), так генеративная
   модель предсказывает перо одной категориальной величиной (аналог stroke-5 в SketchRNN).
3. Последовательности длиннее MAX_LEN = 250 шагов (с терминатором) сначала прореживаются: РДП
   повторяется с допуском ×2 и ×4 (0.02 em, 0.04 em); если и этого мало — глиф отбрасывается.
   Контуры, вырождающиеся после упрощения (< 3 вершин, т. е. меньше допуска), удаляются.
4. Растеризация stroke-3 → изображение 64×64: каждый контур рисуется PIL ImageDraw.polygon в отдельную
   маску; рисуем с 4-кратной передискретизацией и усредняем — получаем сглаженный растр, как в датасете.
   Правило заливки (fill):
     "evenodd" — чёт-нечет (как в ТЗ): маски складываются по XOR; не зависит от направления обхода;
     "nonzero" (по умолчанию) — ненулевое число оборотов (так растеризуют шрифты FreeType и сам датасет):
       маска контура входит со знаком его ориентированной площади, точка закрашена, если сумма ≠ 0.
     Почему не чёт-нечет по умолчанию: во многих шрифтах (особенно вариативных) контуры перекрываются —
     штрихи «Ф», «Ц», «A», «K» нарисованы отдельными пересекающимися контурами. Чёт-нечет вырезает дырки
     в местах перекрытия: на 3000 случайных глифах ≈ 9 % отличаются более чем на 5 px от правила
     ненулевого числа оборотов, и именно ненулевое совпадает с растрами датасета. Для сгенерированных
     контуров правило то же (одинаковое нормирование); в оценке считаем и вариант чёт-нечет.
   Нормирование (одинаковое для настоящих и сгенерированных контуров):
     raster="fixed" (по умолчанию) — фиксированное аффинное преобразование единиц em/2 в пиксели:
       31 px на единицу, (0, 0) → (32, 35). Средняя высота прописных ≈ 1.4 ед. ≈ 44 px, верх на ≈ 13-й
       строке — примерно как в растровом датасете, поэтому судья видит привычный масштаб;
     raster="bbox" — вписать рамку глифа в 64×64 с полями 4 px и сохранением пропорций.
"""

from __future__ import annotations

import pickle
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

from fontgen.data.loaders import DEFAULT_ROOT, load_arrays
from fontgen.utils import CKPT_ROOT

EPS = 0.02  # 0.01 em в единицах em/2
MAX_LEN = 250
PEN_DOWN, PEN_UP, PEN_END = 0, 1, 2
CACHE_DIR = CKPT_ROOT / "stroke_lstm" / "cache"

# фиксированное нормирование для растеризации (см. п. 4 в описании модуля)
FIXED_SCALE = 31.0
FIXED_CENTER = (32.0, 35.0)


# --- 1. РДП ------------------------------------------------------------------------------------
def rdp(points: np.ndarray, eps: float = EPS) -> np.ndarray:
    """Упрощение открытой ломаной [n, 2] (итеративно, без рекурсии). Концы всегда сохраняются."""
    points = np.asarray(points, dtype=np.float64)
    n = len(points)
    if n < 3:
        return points.astype(np.float32)
    keep = np.zeros(n, dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = points[i], points[j]
        seg = points[i + 1:j] - a
        d = b - a
        length = np.hypot(d[0], d[1])
        if length < 1e-12:
            dist = np.hypot(seg[:, 0], seg[:, 1])
        else:
            dist = np.abs(d[0] * seg[:, 1] - d[1] * seg[:, 0]) / length
        k = int(np.argmax(dist))
        if dist[k] > eps:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return points[keep].astype(np.float32)


def rdp_closed(contour: np.ndarray, eps: float = EPS) -> np.ndarray:
    """РДП для замкнутого контура: две дуги через самую дальнюю от первой вершины точку."""
    p = np.asarray(contour, dtype=np.float64)
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 3:
        return p.astype(np.float32)
    k = int(np.argmax(np.hypot(*(p - p[0]).T)))
    if k == 0:
        return p[:1].astype(np.float32)
    a = rdp(p[:k + 1], eps)
    b = rdp(np.concatenate([p[k:], p[:1]]), eps)
    return np.concatenate([a, b[1:-1]]).astype(np.float32)


def simplify_glyph(contours: list[np.ndarray], eps: float = EPS) -> list[np.ndarray]:
    out = [rdp_closed(c, eps) for c in contours]
    return [c for c in out if len(c) >= 3]


# --- 2. stroke-3 --------------------------------------------------------------------------------
def contours_to_stroke3(contours: list[np.ndarray]) -> np.ndarray:
    """Список абсолютных контуров → stroke-3 [N + 1, 3] (последняя строка — терминатор)."""
    rows, prev = [], np.zeros(2, dtype=np.float64)
    for c in contours:
        c = np.asarray(c, dtype=np.float64)
        d = np.diff(np.concatenate([prev[None], c]), axis=0)
        p = np.zeros(len(c))
        p[-1] = PEN_UP
        rows.append(np.column_stack([d, p]))
        prev = c[-1]
    rows.append(np.array([[0.0, 0.0, PEN_END]]))
    return np.concatenate(rows).astype(np.float32)


def stroke3_to_contours(s: np.ndarray) -> list[np.ndarray]:
    """stroke-3 → список абсолютных контуров. Читает до терминатора; хвост без p = 1 — тоже контур."""
    s = np.asarray(s, dtype=np.float64)
    pen = np.rint(s[:, 2]).astype(int) if len(s) else np.zeros(0, int)
    end = np.flatnonzero(pen == PEN_END)
    n = int(end[0]) if len(end) else len(s)
    xy = np.cumsum(s[:n, :2], axis=0)
    out, start = [], 0
    for i in range(n):
        if pen[i] == PEN_UP:
            out.append(xy[start:i + 1].astype(np.float32))
            start = i + 1
    if start < n:
        out.append(xy[start:n].astype(np.float32))
    return out


def glyph_to_stroke3(contours: list[np.ndarray], eps: float = EPS, max_len: int = MAX_LEN):
    """Упрощение + stroke-3 с прореживанием. Возвращает (stroke3 | None, использованный допуск)."""
    for mult in (1, 2, 4):
        simp = simplify_glyph(contours, eps * mult)
        if not simp:
            return None, eps * mult
        s = contours_to_stroke3(simp)
        if len(s) <= max_len:
            return s, eps * mult
    return None, eps * 4


# --- 3. кэш последовательностей ------------------------------------------------------------------
def _cache_path(root: Path, eps: float, max_len: int) -> Path:
    return CACHE_DIR / f"strokes_{root.name}_eps{eps:g}_L{max_len}.npz"


@lru_cache(maxsize=4)
def load_strokes(root: str | Path = DEFAULT_ROOT, eps: float = EPS, max_len: int = MAX_LEN,
                 use_cache: bool = True) -> dict:
    """Все глифы корпуса в stroke-3. Возвращает dict:
      steps [S, 3] float32 (все последовательности подряд), offsets [G + 1], keys [G, 2] (font_id, char_id),
      eps_used [G], stats (сколько глифов прорежено / отброшено).
    """
    root = Path(root)
    cp = _cache_path(root, eps, max_len)
    src = root / "outlines.pkl"
    if use_cache and cp.exists() and cp.stat().st_mtime >= src.stat().st_mtime:
        z = np.load(cp, allow_pickle=True)
        return {k: z[k] for k in ("steps", "offsets", "keys", "eps_used")} | {"stats": z["stats"].item()}
    with open(src, "rb") as f:
        outlines = pickle.load(f)
    seqs, keys, eps_used = [], [], []
    stats = {"total": len(outlines), "thinned": 0, "dropped_long": 0, "dropped_empty": 0}
    for key in sorted(outlines):
        conts = outlines[key]
        s, e = glyph_to_stroke3(conts, eps, max_len)
        if s is None:
            stats["dropped_empty" if not simplify_glyph(conts, e) else "dropped_long"] += 1
            continue
        if e > eps:
            stats["thinned"] += 1
        seqs.append(s)
        keys.append(key)
        eps_used.append(e)
    lens = np.array([len(s) for s in seqs])
    out = {"steps": np.concatenate(seqs).astype(np.float32), "offsets": np.concatenate([[0], np.cumsum(lens)]),
           "keys": np.array(keys, dtype=np.int64), "eps_used": np.array(eps_used, dtype=np.float32),
           "stats": stats | {"kept": len(seqs), "len_median": float(np.median(lens)),
                             "len_p95": float(np.percentile(lens, 95))}}
    if use_cache:
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez(cp, **{k: v for k, v in out.items() if k != "stats"}, stats=np.array(out["stats"], dtype=object))
    return out


def get_sequence(data: dict, i: int) -> np.ndarray:
    return data["steps"][data["offsets"][i]:data["offsets"][i + 1]]


class StrokeDataset(Dataset):
    """Глифы разбиения split в stroke-3, дополненные нулями до max_len.

    Возвращает dict: seq [max_len, 3] float32 (Δx, Δy, p; дополнение — нули), mask [max_len] bool,
    length, char_id, font_id. include_extra — брать ли доп. начертания (is_extra) в train.
    char_ids — ограничить набором символов.
    """

    def __init__(self, root=DEFAULT_ROOT, split: str | None = "train", eps: float = EPS, max_len: int = MAX_LEN,
                 include_extra: bool = True, char_ids: list[int] | None = None, max_items: int | None = None,
                 seed: int = 0):
        self.root, self.max_len = str(root), max_len
        self.data = load_strokes(self.root, eps, max_len)
        _, _, df = load_arrays(self.root)
        sel = df if split in (None, "all") else df[df.split == split]
        if not include_extra and "is_extra" in sel:
            sel = sel[~sel.is_extra.astype(bool)]
        fonts = set(sel.font_id.tolist())
        keys = self.data["keys"]
        ok = np.array([f in fonts for f in keys[:, 0]], dtype=bool)
        if char_ids is not None:
            ok &= np.isin(keys[:, 1], char_ids)
        self.index = np.flatnonzero(ok)
        if max_items is not None and len(self.index) > max_items:
            rng = np.random.default_rng(seed)
            self.index = np.sort(rng.choice(self.index, max_items, replace=False))

    def __len__(self) -> int:
        return len(self.index)

    def lengths(self) -> np.ndarray:
        o = self.data["offsets"]
        return (o[self.index + 1] - o[self.index]).astype(int)

    def __getitem__(self, idx: int) -> dict:
        g = self.index[idx]
        s = get_sequence(self.data, g)
        seq = np.zeros((self.max_len, 3), dtype=np.float32)
        seq[:len(s)] = s
        f, c = self.data["keys"][g]
        return {"seq": torch.from_numpy(seq), "mask": torch.arange(self.max_len) < len(s), "length": len(s),
                "char_id": int(c), "font_id": int(f)}


    def batch(self, idx) -> dict:
        """Быстрая сборка батча без DataLoader: дополнение нулями до самой длинной последовательности батча."""
        items = [self.index[i] for i in idx]
        o = self.data["offsets"]
        lens = np.array([o[g + 1] - o[g] for g in items])
        seq = np.zeros((len(items), int(lens.max()), 3), dtype=np.float32)
        for j, g in enumerate(items):
            seq[j, :lens[j]] = get_sequence(self.data, g)
        keys = self.data["keys"][items]
        return {"seq": torch.from_numpy(seq), "length": torch.from_numpy(lens), "char_id": torch.from_numpy(keys[:, 1]),
                "font_id": torch.from_numpy(keys[:, 0])}


def bucket_batches(lengths: np.ndarray, batch_size: int, rng: np.random.Generator | None = None,
                   drop_last: bool = False) -> list[np.ndarray]:
    """Батчи из последовательностей близкой длины (меньше дополнения нулями); порядок батчей случайный.

    Без rng — детерминированный порядок (для валидации)."""
    order = np.argsort(lengths + (rng.random(len(lengths)) if rng is not None else 0), kind="stable")
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if drop_last and len(batches) > 1 and len(batches[-1]) < batch_size:
        batches = batches[:-1]
    if rng is not None:
        rng.shuffle(batches)
    return batches


def delta_scale(root=DEFAULT_ROOT, eps: float = EPS, max_len: int = MAX_LEN) -> float:
    """Ст. отклонение (Δx, Δy) по train — нормировка входов и выходов сетей (как в SketchRNN)."""
    ds = StrokeDataset(root, "train", eps, max_len)
    d = np.concatenate([get_sequence(ds.data, g)[:-1, :2] for g in ds.index])
    return float(d.std())


# --- 4. растеризация ----------------------------------------------------------------------------
def _to_pixels(contours: list[np.ndarray], size: int, raster: str) -> list[np.ndarray]:
    if raster == "fixed":
        k = FIXED_SCALE * size / 64.0
        cx, cy = FIXED_CENTER[0] * size / 64.0, FIXED_CENTER[1] * size / 64.0
        return [np.column_stack([cx + k * c[:, 0], cy - k * c[:, 1]]) for c in contours]
    if raster == "bbox":
        allp = np.concatenate(contours)
        lo, hi = allp.min(0), allp.max(0)
        margin = 4.0 * size / 64.0
        k = (size - 2 * margin) / max(float((hi - lo).max()), 1e-6)
        mid = (lo + hi) / 2
        return [np.column_stack([size / 2 + k * (c[:, 0] - mid[0]), size / 2 - k * (c[:, 1] - mid[1])])
                for c in contours]
    raise ValueError(raster)


def signed_area(c: np.ndarray) -> float:
    """Ориентированная площадь контура (формула шнурования): > 0 — обход против часовой стрелки."""
    x, y = c[:, 0], c[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def rasterize_contours(contours: list[np.ndarray], size: int = 64, raster: str = "fixed", fill: str = "nonzero",
                       supersample: int = 4) -> np.ndarray:
    """Заливка контуров (fill = nonzero | evenodd) → float32 [size, size] в [0, 1] (1 — штрих)."""
    contours = [np.asarray(c, dtype=np.float64) for c in contours if len(c) >= 3]
    contours = [c for c in contours if np.isfinite(c).all()]
    if not contours:
        return np.zeros((size, size), dtype=np.float32)
    big = size * supersample
    acc = np.zeros((big, big), dtype=np.int16 if fill == "nonzero" else bool)
    for c0, c in zip(contours, _to_pixels(contours, size, raster), strict=True):
        c = np.clip(c * supersample, -4 * big, 5 * big)  # защита от «улетевших» сгенерированных точек
        img = Image.new("1", (big, big), 0)
        ImageDraw.Draw(img).polygon([tuple(p) for p in c], fill=1)
        m = np.asarray(img, dtype=bool)
        if fill == "nonzero":
            acc += np.int16(1 if signed_area(c0) >= 0 else -1) * m
        elif fill == "evenodd":
            acc ^= m
        else:
            raise ValueError(fill)
    acc = acc != 0
    return acc.reshape(size, supersample, size, supersample).mean((1, 3)).astype(np.float32)


def rasterize_stroke3(s: np.ndarray, size: int = 64, raster: str = "fixed", fill: str = "nonzero") -> np.ndarray:
    return rasterize_contours(stroke3_to_contours(s), size, raster, fill)
