"""Сборка датасета глифов из репозитория google/fonts.

Шаги (ТЗ, модуль «Подготовка датасета»):
  1. метаданные METADATA.pb каждого семейства (категория, subsets, файлы);
  2. выбор одного файла на семейство;
  3. выборочная загрузка выбранных файлов (git sparse-checkout);
  4. проверка наличия символов через cmap (а не по растеризации);
  5. растеризация 64×64 с единым масштабом на шрифт по латинице;
  6. фильтрация с записью причины;
  7. контуры через fontTools (для LSTM и аппроксимации контура);
  8. разбиение 80/10/10 по семействам со стратификацией.

Запуск:  python -m fontgen.data.build_dataset --fonts-root data/raw/fonts --out data/processed/v1
"""

from __future__ import annotations

import argparse
import json
import logging
import pickle
import re
import subprocess
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from fontTools.pens.basePen import BasePen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw, ImageFont

from fontgen.data.charsets import CATEGORIES, CHARSET, CYRILLIC_IDS, LATIN_IDS, N_CHARS, RUSSIAN
from fontgen.utils import PROJECT_ROOT, get_logger

# --- параметры растеризации -------------------------------------------------------
SIZE = 64
RENDER_PT = 128
CANVAS = 512
ORIGIN = (128, 320)  # точка начала базовой линии на холсте рендера
LATIN_HEIGHT = 44  # высота объединённой рамки латиницы после масштабирования, px
LATIN_TOP = 13  # строка, на которую ложится верх рамки латиницы
MAX_WIDTH = 60
MIN_LATIN = 20
CURVE_POINTS = 12  # точек на кривую Безье при выпрямлении контуров

SKIP_NAME_WORDS = ("icons", "symbol", "emoji", "barcode", "ornament", "dingbat", "jsmath", "redacted",
                   "flow block", "flow circular", "flow rounded", "blokk")
CJK_SCRIPTS = {"Hani", "Hans", "Hant", "Jpan", "Kore"}


# --- 1. метаданные -----------------------------------------------------------------------------
@dataclass
class FamilyMeta:
    family: str
    directory: str
    category: str
    subsets: list[str]
    primary_script: str
    fonts: list[dict] = field(default_factory=list)


_FONT_BLOCK = re.compile(r"^fonts\s*\{(.*?)^\}", re.S | re.M)


def parse_metadata(path: Path) -> FamilyMeta:
    text = path.read_text(encoding="utf-8", errors="replace")
    name = re.search(r'^name:\s*"(.*)"', text, re.M)
    cats = re.findall(r'^category:\s*"(\w+)"', text, re.M)
    subsets = re.findall(r'^subsets:\s*"([\w-]+)"', text, re.M)
    script = re.search(r'^primary_script:\s*"(\w+)"', text, re.M)
    fonts = []
    for block in _FONT_BLOCK.findall(text):
        get = lambda key: (re.search(rf'^\s*{key}:\s*"?([^"\n]*)"?', block, re.M) or [None, None])[1]  # noqa: E731
        fonts.append({"style": get("style"), "weight": int(get("weight") or 400), "filename": get("filename")})
    return FamilyMeta(
        family=name.group(1) if name else path.parent.name,
        directory=str(path.parent),
        category=cats[0] if cats else "UNKNOWN",
        subsets=subsets,
        primary_script=script.group(1) if script else "",
        fonts=fonts,
    )


# --- 2. выбор файла ----------------------------------------------------------------------------
def choose_file(meta: FamilyMeta) -> tuple[str | None, str]:
    """Возвращает (имя файла, причина отказа)."""
    low = meta.family.lower()
    if any(w in low for w in SKIP_NAME_WORDS):
        return None, "символьный/пиктограммный шрифт (по названию)"
    if meta.primary_script in CJK_SCRIPTS:
        return None, f"основная письменность {meta.primary_script}"
    if "latin" not in meta.subsets:
        return None, "нет subset latin"
    if meta.category not in CATEGORIES:
        return None, f"неизвестная категория {meta.category}"
    normal = [f for f in meta.fonts if f["style"] == "normal" and f["filename"]]
    if not normal:
        return None, "нет прямого начертания"
    best = min(normal, key=lambda f: (abs(f["weight"] - 400), "[" not in f["filename"]))
    return best["filename"], ""


# --- 3. загрузка -------------------------------------------------------------------------------
def _escape_glob(p: str) -> str:
    return re.sub(r"([\[\]*?\\])", r"\\\1", p)


def fetch_files(fonts_root: Path, rel_paths: list[str], log) -> None:
    patterns = ["/ofl/*/METADATA.pb", "/apache/*/METADATA.pb", "/ufl/*/METADATA.pb"]
    patterns += ["/" + _escape_glob(p) for p in rel_paths]
    t0 = time.time()
    subprocess.run(["git", "sparse-checkout", "set", "--no-cone", "--stdin"], cwd=fonts_root,
                   input="\n".join(patterns) + "\n", text=True, check=True)
    missing = [p for p in rel_paths if not (fonts_root / p).exists()]
    log.info("загрузка файлов: %d запрошено, %d нет на диске, %.0f с", len(rel_paths), len(missing),
             time.time() - t0)


# --- 4–7. обработка одного шрифта (выполняется в отдельном процессе) ---------------------------
class FlattenPen(BasePen):
    """Переводит контуры глифа в ломаные: кривые Безье → CURVE_POINTS точек."""

    def __init__(self, glyphset):
        super().__init__(glyphset)
        self.contours: list[list[tuple[float, float]]] = []
        self.cur: list[tuple[float, float]] = []

    def _moveTo(self, pt):
        self.cur = [pt]

    def _lineTo(self, pt):
        self.cur.append(pt)

    def _curveToOne(self, p1, p2, p3):
        p0 = self.cur[-1]
        for t in np.linspace(0, 1, CURVE_POINTS + 1)[1:]:
            mt = 1 - t
            x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
            y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
            self.cur.append((x, y))

    def _qCurveToOne(self, p1, p2):
        p0 = self.cur[-1]
        for t in np.linspace(0, 1, CURVE_POINTS + 1)[1:]:
            mt = 1 - t
            self.cur.append((mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0],
                             mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]))

    def _closePath(self):
        if len(self.cur) > 2:
            if self.cur[0] == self.cur[-1]:
                self.cur.pop()
            self.contours.append(self.cur)
        self.cur = []

    _endPath = _closePath


def _render_char(pil_font, ch: str) -> Image.Image:
    img = Image.new("L", (CANVAS, CANVAS), 0)
    ImageDraw.Draw(img).text(ORIGIN, ch, font=pil_font, fill=255, anchor="ls")
    return img


def process_font(path: str, wght: float | None = None) -> dict:
    """Растеризация и контуры одного шрифта (wght — экземпляр вариативного шрифта).

    Возвращает dict с images/mask/outlines/warn или {"reject": причина}.
    """
    logging.getLogger("fontTools").setLevel(logging.ERROR)
    warn: list[str] = []
    clips: list[tuple[str, str, int]] = []  # (буква, вид, px) — обрезка по вертикали / сжатие по ширине
    try:
        tt = TTFont(path, lazy=True)
        cmap = tt.getBestCmap() or {}
        upm = tt["head"].unitsPerEm
        present = np.array([ord(c) in cmap for c in CHARSET], dtype=bool)
        n_lat = int(present[LATIN_IDS].sum())
        if n_lat < MIN_LATIN:
            return {"reject": f"латиница: {n_lat} из 26 в cmap"}

        pil = ImageFont.truetype(path, RENDER_PT)
        location = None
        if wght is not None:
            axes = pil.get_variation_axes()
            names = [a["name"] if isinstance(a["name"], str) else a["name"].decode() for a in axes]
            fvar = {a.axisTag: a for a in tt["fvar"].axes}
            vals = [wght if fvar_tag == "wght" else fvar[fvar_tag].defaultValue
                    for fvar_tag in fvar]
            if len(vals) != len(names):
                return {"reject": "оси вариативного шрифта не совпадают"}
            pil.set_variation_by_axes(vals)
            location = {"wght": wght}
        renders: dict[int, tuple[Image.Image, tuple]] = {}
        for i in np.flatnonzero(present):
            img = _render_char(pil, CHARSET[i])
            bbox = img.getbbox()
            if bbox is None:
                present[i] = False
                warn.append(f"{CHARSET[i]}: в cmap есть, но глиф пустой")
                continue
            renders[i] = (img, bbox)
        lat_boxes = [renders[i][1] for i in LATIN_IDS if i in renders]
        if len(lat_boxes) < MIN_LATIN:
            return {"reject": f"непустых латинских глифов: {len(lat_boxes)}"}
        top = min(b[1] for b in lat_boxes)
        bottom = max(b[3] for b in lat_boxes)
        scale = LATIN_HEIGHT / max(1, bottom - top)

        images = np.zeros((N_CHARS, SIZE, SIZE), dtype=np.uint8)
        for i, (img, (x0, y0, x1, y1)) in renders.items():
            crop = img.crop((x0, y0, x1, y1))
            nw, nh = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
            if nw > MAX_WIDTH:
                warn.append(f"{CHARSET[i]}: ширина {nw}px > {MAX_WIDTH}, сжата")
                clips.append((CHARSET[i], "ширина", nw - MAX_WIDTH))
                nw = MAX_WIDTH
            small = np.asarray(crop.resize((nw, nh), Image.Resampling.BOX))
            dy = round(LATIN_TOP + (y0 - top) * scale)
            dx = (SIZE - nw) // 2
            ys, ye = max(0, dy), min(SIZE, dy + nh)
            if ye - ys < nh:
                warn.append(f"{CHARSET[i]}: обрезано {nh - (ye - ys)}px по вертикали")
                clips.append((CHARSET[i], "сверху" if dy < 0 else "снизу", nh - (ye - ys)))
            if ye > ys:
                images[i, ys:ye, dx:dx + nw] = small[ys - dy:ye - dy]

        # одинаковые картинки у многих латинских букв = заглушки, а не настоящие глифы
        lat_imgs = [images[i].tobytes() for i in LATIN_IDS if present[i]]
        if len(set(lat_imgs)) < len(lat_imgs) - 5:
            return {"reject": "много одинаковых латинских глифов (заглушки)"}

        # контуры
        gs = tt.getGlyphSet(location=location) if location else tt.getGlyphSet()
        os2 = tt["OS/2"] if "OS/2" in tt else None
        cap = getattr(os2, "sCapHeight", 0) or int(0.7 * upm)
        hmtx = tt["hmtx"]
        outlines = {}
        for i in np.flatnonzero(present):
            gname = cmap[ord(CHARSET[i])]
            pen = FlattenPen(gs)
            try:
                gs[gname].draw(pen)
            except Exception as e:  # noqa: BLE001
                warn.append(f"{CHARSET[i]}: контур не извлечён ({e})")
                continue
            adv = hmtx[gname][0] if gname in hmtx.metrics else upm
            half = upm / 2
            outlines[int(i)] = [
                np.array([((x - adv / 2) / half, (y - cap / 2) / half) for x, y in c], dtype=np.float32)
                for c in pen.contours
            ]
        n_cyr = int(present[CYRILLIC_IDS].sum())
        n_rus = sum(present[CHARSET.index(c)] for c in RUSSIAN)
        return {"images": images, "mask": present, "outlines": outlines, "warn": warn, "clips": clips,
                "n_latin": int(present[LATIN_IDS].sum()), "n_cyr": n_cyr, "n_rus": int(n_rus),
                "scale": float(scale), "upm": upm}
    except Exception as e:  # noqa: BLE001
        return {"reject": f"ошибка обработки: {type(e).__name__}: {e}"}


# --- 8. дубликаты, кластеры и разбиение -----------------------------------------------
MIN_TEST_CYR = 30
DUP_THR = 0.01  # средняя абс. разница пикселей по общим буквам, ниже — «одинаковые»
MIN_COMMON = {"lat": 15, "cyr": 20}
BIG_CLUSTER = 5
NAME_SUFFIXES = {"sc", "display", "text", "caption", "unjoined", "pro", "ui"}


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def name_root(name: str) -> str:
    toks = name.lower().split()
    while len(toks) > 1 and toks[-1] in NAME_SUFFIXES:
        toks.pop()
    return " ".join(toks)


def similar_pairs(images: np.ndarray, mask: np.ndarray, ids: list[int], min_common: int,
                  cand_thr: float = 0.03) -> list[tuple[int, int, float, int]]:
    """Пары шрифтов с почти одинаковыми глифами по набору ids: (i, j, разница, общих букв)."""
    import torch

    f = len(images)
    small = images[:, ids].reshape(f, len(ids), 16, 4, 16, 4).mean((3, 5), dtype=np.float32) / 255.0
    x = torch.from_numpy(small.reshape(f, -1))
    d = torch.cdist(x, x, p=1) / x.shape[1]
    cand = torch.nonzero(torch.triu(d < cand_thr, diagonal=1)).numpy()
    out = []
    for i, j in cand:
        common = mask[i, ids] & mask[j, ids]
        if common.sum() < min_common:
            continue
        a = images[i, ids][common].astype(np.float32) / 255.0
        b = images[j, ids][common].astype(np.float32) / 255.0
        diff = float(np.abs(a - b).mean())
        if diff < DUP_THR:
            out.append((int(i), int(j), diff, int(common.sum())))
    return out


def dedup_and_cluster(df: pd.DataFrame, images: np.ndarray, mask: np.ndarray):
    """удалить дубликаты (латиница совпадает, и кириллица совпадает или её нет у одного из пары),
    оставшиеся похожие пары (по латинице ИЛИ кириллице) и общий корень названия — в один кластер."""
    n = len(df)
    hc = df.has_cyrillic.to_numpy()
    lat = similar_pairs(images, mask, LATIN_IDS, MIN_COMMON["lat"])
    ci = np.flatnonzero(hc)
    cyr = [(int(ci[i]), int(ci[j]), d, c) for i, j, d, c in
           similar_pairs(images[ci], mask[ci], CYRILLIC_IDS, MIN_COMMON["cyr"])]
    cyr_set = {(i, j) for i, j, _, _ in cyr}
    dup = UnionFind(n)
    for i, j, _, _ in lat:
        if not (hc[i] and hc[j]) or (i, j) in cyr_set:
            dup.union(i, j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(dup.find(i), []).append(i)
    keep = np.ones(n, bool)
    dropped = []
    nchars = mask.sum(1)
    for g in groups.values():
        if len(g) < 2:
            continue
        g = sorted(g, key=lambda i: (not hc[i], -nchars[i], df.family.iat[i]))
        for i in g[1:]:
            keep[i] = False
            dropped.append({"family": df.family.iat[i], "file": df.file.iat[i],
                            "reason": f"дубликат: глифы совпадают с «{df.family.iat[g[0]]}»"})
    uf = UnionFind(n)
    for i, j, _, _ in lat + cyr:
        if keep[i] and keep[j]:
            uf.union(i, j)
    first_of_root: dict[str, int] = {}
    for i in np.flatnonzero(keep):
        r = name_root(df.family.iat[i])
        if r in first_of_root:
            uf.union(first_of_root[r], int(i))
        else:
            first_of_root[r] = int(i)
    cluster = np.array([uf.find(i) for i in range(n)])
    stats = {"pairs_latin": len(lat), "pairs_cyrillic": len(cyr), "duplicates_dropped": len(dropped)}
    return keep, cluster, dropped, stats


def split_clusters(df: pd.DataFrame, seed: int = 0, frac=(0.8, 0.1, 0.1), frac_cyr=(0.77, 0.10, 0.13),
                   min_test_cyr: int = MIN_TEST_CYR, big: int = BIG_CLUSTER) -> pd.Series:
    """Разбиение по кластерам семейств, стратификация по (есть кириллица, категория).

    Без кириллицы 80/10/10, с кириллицей 77/10/13; кластеры крупнее big — целиком в train;
    если в test меньше min_test_cyr кириллических семейств — добор одиночными кластерами из train.
    """
    rng = np.random.default_rng(seed)
    cl = df.groupby("cluster").agg(has_cyrillic=("has_cyrillic", "max"),
                                   category=("category", lambda x: x.mode().iat[0]),
                                   size=("family", "nunique"),
                                   n_cyr_fam=("has_cyrillic", "sum"))
    split = {c: "train" for c in cl.index[cl["size"] > big]}
    small = cl[cl["size"] <= big]
    for (cyr, _), grp in small.groupby(["has_cyrillic", "category"]):
        f = frac_cyr if cyr else frac
        ids_ = list(grp.index)
        rng.shuffle(ids_)
        n_test, n_val = int(round(len(ids_) * f[2])), int(round(len(ids_) * f[1]))
        for j, c in enumerate(ids_):
            split[c] = "test" if j < n_test else "val" if j < n_test + n_val else "train"
    test_cyr = sum(cl.n_cyr_fam[c] for c in cl.index if split[c] == "test")
    pool = [c for c in small.index if split[c] == "train" and cl.n_cyr_fam[c] == 1 and cl["size"][c] == 1]
    rng.shuffle(pool)
    while test_cyr < min_test_cyr and pool:
        split[pool.pop()] = "test"
        test_cyr += 1
    return df["cluster"].map(split)


# --- сборка ------------------------------------------------------------------------------------
def extra_jobs(fonts_root: Path, train_cyr: pd.DataFrame, fam_meta: dict) -> list[tuple[str, str, float | None]]:
    """Список (семейство, файл, wght|None) доп. начертаний: wght 300/700 у вариативных, иначе статические файлы."""
    jobs = []
    for fam in train_cyr.family:
        m, rel = fam_meta[fam]
        tt = TTFont(fonts_root / rel, lazy=True)
        if "fvar" in tt:
            ax = {a.axisTag: a for a in tt["fvar"].axes}.get("wght")
            if ax is None:
                continue
            base_w = min(max(400.0, ax.minValue), ax.maxValue)
            for target in (300, 700):
                w = float(min(max(target, ax.minValue), ax.maxValue))
                if abs(w - base_w) >= 100 and all(j[2] != w for j in jobs if j[0] == fam):
                    jobs.append((fam, rel, w))
        else:
            chosen_fn = Path(rel).name
            cands = [f for f in m.fonts if f["style"] == "normal" and f["filename"] != chosen_fn
                     and f["weight"] != 400]
            picked = []
            for target in (300, 700):
                if cands:
                    best = min(cands, key=lambda f: abs(f["weight"] - target))
                    if best not in picked:
                        picked.append(best)
            d = Path(rel).parent
            jobs += [(fam, str(d / f["filename"]), None) for f in picked]
    return jobs


def main_weight(path: Path) -> float | None:
    """Вариативный шрифт с осью wght → экземпляр 400 (в пределах оси), если по умолчанию не 400."""
    tt = TTFont(path, lazy=True)
    if "fvar" not in tt:
        return None
    ax = {a.axisTag: a for a in tt["fvar"].axes}.get("wght")
    if ax is None:
        return None
    w = float(min(max(400.0, ax.minValue), ax.maxValue))
    return None if abs(w - ax.defaultValue) < 1 else w


def build(fonts_root: Path, out: Path, workers: int = 8, limit: int | None = None,
          skip_fetch: bool = False, seed: int = 0, extras: bool = True) -> None:
    out.mkdir(parents=True, exist_ok=True)
    log = get_logger("build_dataset", PROJECT_ROOT / "logs" / "runs" / f"build_dataset_{time.strftime('%Y%m%d_%H%M%S')}.log")
    log.info("старт: fonts_root=%s out=%s", fonts_root, out)

    metas = [parse_metadata(p) for p in sorted(fonts_root.glob("*/*/METADATA.pb"))]
    log.info("семейств в METADATA.pb: %d", len(metas))
    dropped, chosen = [], []
    for m in metas:
        fn, why = choose_file(m)
        if fn is None:
            dropped.append({"family": m.family, "file": "", "reason": why})
        else:
            rel = str(Path(m.directory).relative_to(fonts_root) / fn)
            chosen.append((m, rel))
    if limit:
        chosen = chosen[:limit]
    log.info("выбрано файлов: %d, отброшено на этапе метаданных: %d", len(chosen), len(dropped))

    if not skip_fetch:
        fetch_files(fonts_root, [rel for _, rel in chosen], log)

    rows, images, masks, outlines, clip_rows = [], [], [], {}, []
    warn_counter = Counter()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {}
        for m, rel in chosen:
            p = fonts_root / rel
            if not p.exists():
                dropped.append({"family": m.family, "file": rel, "reason": "файл не загружен"})
                continue
            w = main_weight(p)
            futs[ex.submit(process_font, str(p), w)] = (m, rel, w)
        for k, fut in enumerate(as_completed(futs), 1):
            m, rel, w = futs[fut]
            res = fut.result()
            if "reject" in res:
                dropped.append({"family": m.family, "file": rel, "reason": res["reject"]})
            else:
                fid = len(rows)
                rows.append({
                    "font_id": fid, "family": m.family, "file": rel + (f"@wght={w:g}" if w is not None else ""),
                    "category": m.category, "max_clip_px": max([c[2] for c in res["clips"] if c[1] != "ширина"],
                                                               default=0),
                    "subset_cyrillic": "cyrillic" in m.subsets,
                    "n_latin": res["n_latin"], "n_cyr": res["n_cyr"], "n_rus": res["n_rus"],
                    "scale": round(res["scale"], 5), "upm": res["upm"], "n_warn": len(res["warn"]),
                })
                images.append(res["images"])
                masks.append(res["mask"])
                for cid, cont in res["outlines"].items():
                    outlines[(fid, cid)] = cont
                for ch, kind, px in res["clips"]:
                    clip_rows.append({"family": m.family, "char": ch, "kind": kind, "px": px})
                for wmsg in res["warn"]:
                    warn_counter[wmsg.split(":", 1)[1].split("(")[0].strip()[:40]] += 1
            if k % 200 == 0:
                log.info("обработано %d/%d (%.0f с)", k, len(futs), time.time() - t0)

    df = pd.DataFrame(rows)
    # кириллица «есть», если в cmap не меньше 30 из 35 букв (включая все 33 русских не обязательно)
    df["has_cyrillic"] = df["n_cyr"] >= 30
    # дубликаты и кластеры похожих семейств
    im_arr, mk_arr = np.stack(images), np.stack(masks)
    keep, cluster, dup_dropped, dup_stats = dedup_and_cluster(df, im_arr, mk_arr)
    dropped += dup_dropped
    log.info("дубликаты/кластеры: %s", dup_stats)
    old2new = {int(o): n for n, o in enumerate(np.flatnonzero(keep))}
    df = df[keep].reset_index(drop=True)
    df["font_id"] = np.arange(len(df))
    df["cluster"] = [old2new.get(int(c), -1) for c in cluster[keep]]
    images, masks = list(im_arr[keep]), list(mk_arr[keep])
    outlines = {(old2new[f], c): v for (f, c), v in outlines.items() if f in old2new}
    sizes = df.groupby("cluster").family.nunique()
    log.info("кластеров: %d, из них >1 семейства: %d, крупнейшие: %s", len(sizes), int((sizes > 1).sum()),
             sizes.sort_values(ascending=False).head(5).to_dict())
    df["split"] = split_clusters(df, seed=seed)
    df["is_extra"] = False

    # до 2 доп. начертаний (другая насыщенность, без курсива) для train-семейств с кириллицей
    if extras:
        fam_meta = {m.family: (m, rel) for m, rel in chosen}
        jobs = extra_jobs(fonts_root, df[df.has_cyrillic & (df.split == "train")], fam_meta)
        static = sorted({rel for _, rel, w in jobs if w is None})
        if static and not skip_fetch:
            fetch_files(fonts_root, [rel for _, rel in chosen] + static, log)
        log.info("доп. начертаний к обработке: %d (вариативных %d, статических %d)", len(jobs),
                 sum(w is not None for _, _, w in jobs), len(static))
        extra_rows = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(process_font, str(fonts_root / rel), w): (fam, rel, w) for fam, rel, w in jobs
                    if (fonts_root / rel).exists()}
            for fut in as_completed(futs):
                fam, rel, w = futs[fut]
                res = fut.result()
                if "reject" in res or res["n_cyr"] < 30:
                    dropped.append({"family": fam, "file": f"{rel}@{w}", "reason": "доп. начертание: "
                                    + res.get("reject", "нет кириллицы")})
                    continue
                base = df[df.family == fam].iloc[0]
                fid = len(df) + len(extra_rows)
                extra_rows.append({
                    "font_id": fid, "family": fam, "file": rel + (f"@wght={w:g}" if w is not None else ""),
                    "cluster": int(base.cluster), "max_clip_px": max([c[2] for c in res["clips"] if c[1] != "ширина"],
                                                                     default=0),
                    "category": base.category, "has_cyrillic": True, "split": "train", "is_extra": True,
                    "subset_cyrillic": True, "n_latin": res["n_latin"], "n_cyr": res["n_cyr"],
                    "n_rus": res["n_rus"], "scale": round(res["scale"], 5), "upm": res["upm"],
                    "n_warn": len(res["warn"]),
                })
                images.append(res["images"])
                masks.append(res["mask"])
                for cid, cont in res["outlines"].items():
                    outlines[(fid, cid)] = cont
        df = pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)
    order = ["font_id", "family", "file", "category", "has_cyrillic", "split", "is_extra", "cluster",
             "max_clip_px", "subset_cyrillic", "n_latin", "n_cyr", "n_rus", "scale", "upm", "n_warn"]
    df = df[order]
    np.savez_compressed(out / "glyphs64.npz", images=np.stack(images), mask=np.stack(masks))
    df.to_csv(out / "fonts.csv", index=False)
    with open(out / "outlines.pkl", "wb") as f:
        pickle.dump(outlines, f, protocol=pickle.HIGHEST_PROTOCOL)
    pd.DataFrame(dropped).to_csv(out / "dropped.csv", index=False)
    clips_df = pd.DataFrame(clip_rows, columns=["family", "char", "kind", "px"])
    clips_df.to_csv(out / "clipped.csv", index=False)

    report = {
        "dataset_version": out.name,
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "families_in_metadata": len(metas),
        "fonts_kept": len(df),
        "fonts_dropped": len(dropped),
        "drop_reasons": Counter(d["reason"].split(":")[0] for d in dropped).most_common(),
        "by_split": df[~df.is_extra]["split"].value_counts().to_dict(),
        "cyrillic_by_split": df[df.has_cyrillic & ~df.is_extra]["split"].value_counts().to_dict(),
        "extra_styles": int(df.is_extra.sum()),
        "by_category": df["category"].value_counts().to_dict(),
        "duplicates": dup_stats,
        "clusters_multi": int((df[~df.is_extra].groupby("cluster").family.nunique() > 1).sum()),
        "clipped_by_char": clips_df[clips_df.kind != "ширина"].groupby("char").size()
        .sort_values(ascending=False).head(12).to_dict(),
        "fonts_clip_over_3px": int((df[~df.is_extra].max_clip_px > 3).sum()),
        "warnings_top": warn_counter.most_common(15),
        "seconds": round(time.time() - t0),
    }
    (out / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("готово: %s", json.dumps(report, ensure_ascii=False))


def make_mini(src: Path, dst: Path, per_category: int = 6, seed: int = 0) -> None:
    """Мини-датасет: по per_category шрифтов каждой категории, половина с кириллицей, все выборки сохранены."""
    rng = np.random.default_rng(seed)
    df = pd.read_csv(src / "fonts.csv")
    df = df[~df.is_extra]
    picks = []
    for _, grp in df.groupby("category"):
        cyr, lat = grp[grp.has_cyrillic], grp[~grp.has_cyrillic]
        k = per_category // 2
        picks += list(rng.choice(cyr.font_id, min(k, len(cyr)), replace=False))
        picks += list(rng.choice(lat.font_id, min(per_category - k, len(lat)), replace=False))
    picks = sorted(int(p) for p in picks)
    data = np.load(src / "glyphs64.npz")
    with open(src / "outlines.pkl", "rb") as f:
        outl = pickle.load(f)
    remap = {old: new for new, old in enumerate(picks)}
    dst.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst / "glyphs64.npz", images=data["images"][picks], mask=data["mask"][picks])
    sub = df.set_index("font_id").loc[picks].reset_index()
    sub["font_id"] = sub["font_id"].map(remap)
    sub.to_csv(dst / "fonts.csv", index=False)
    with open(dst / "outlines.pkl", "wb") as f:
        pickle.dump({(remap[a], b): v for (a, b), v in outl.items() if a in remap}, f)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts-root", default=str(PROJECT_ROOT / "data/raw/fonts"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "data/processed/v1"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--mini", default=str(PROJECT_ROOT / "data/mini"))
    ap.add_argument("--no-extras", action="store_true")
    a = ap.parse_args()
    build(Path(a.fonts_root), Path(a.out), workers=a.workers, limit=a.limit, skip_fetch=a.skip_fetch,
          extras=not a.no_extras)
    if a.mini:
        make_mini(Path(a.out), Path(a.mini))


if __name__ == "__main__":
    main()
