"""Экспорт ресурсов статического веб-демо (GitHub Pages): ONNX-модели, тестовые шрифты, статистика предобработки.

Запуск:  python -m fontgen.export_web [--model checkpoints/cvae_base/best.pt] [--out web/public/assets]
Энкодер всегда получает 5 слотов образцов и маску (реальное K = числу единиц в маске).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fontgen.data.charsets import CHARSET, EVAL_REFS, ids
from fontgen.data.loaders import load_arrays
from fontgen.models.cvae import FontCVAE
from fontgen.preprocess import glyph_stats
from fontgen.utils import CKPT_ROOT, PROJECT_ROOT, load_checkpoint


class _Enc(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, refs, ref_ids, ref_mask):
        return self.m.encode(refs, ref_ids, ref_mask > 0.5)[0]


class _Dec(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, z, char_ids):
        return torch.sigmoid(self.m.decoder(z, char_ids))


class _FlowStep(torch.nn.Module):
    """Один шаг диффузионного доводчика: скорость v(x, t | черновик, z, символ); черновик — в [0, 1]."""

    def __init__(self, unet):
        super().__init__()
        self.unet = unet

    def forward(self, x, t, draft, z, char_ids):
        return self.unet(x, t, draft * 2 - 1, z, char_ids)


def export_flow(ckpt: Path, out: Path) -> dict:
    """flow.onnx — U-Net доводчика (flow matching); цикл Эйлера выполняется в браузере (engine.ts, refine)."""
    import onnxruntime as ort

    from fontgen.train_flow import load_refiner

    fr = load_refiner(ckpt)
    step = _FlowStep(fr.unet).eval()
    n = 35
    args = (torch.randn(n, 1, 64, 64), torch.rand(n), torch.rand(n, 1, 64, 64), torch.randn(n, fr.vae.z_dim),
            torch.arange(26, 61))
    names = ["x", "t", "draft", "z", "char_ids"]
    dim = torch.export.Dim("n", min=1, max=128)
    torch.onnx.export(step, args, out / "flow.onnx", input_names=names, output_names=["v"], dynamo=True,
                      external_data=False, dynamic_shapes={k: {0: dim} for k in names})
    strip_onnx_metadata(out / "flow.onnx")
    sess = ort.InferenceSession(str(out / "flow.onnx"))
    with torch.no_grad():
        ref = step(*args).numpy()
    got = sess.run(None, {k: v.numpy() for k, v in zip(names, args)})[0]
    diff = float(np.abs(got - ref).max())
    assert diff < 1e-3, f"ONNX доводчика расходится с PyTorch: {diff}"
    return {"checkpoint": str(ckpt.relative_to(PROJECT_ROOT)) if ckpt.is_relative_to(PROJECT_ROOT) else ckpt.name,
            "steps": fr.steps, "max_abs_diff": diff, "mb": round((out / "flow.onnx").stat().st_size / 1e6, 1)}


def strip_onnx_metadata(path: Path) -> None:
    """Убирает из ONNX служебные метаданные экспорта (stack trace с абсолютными путями к исходникам, doc_string)."""
    import onnx

    model = onnx.load(str(path))

    def clean(graph) -> None:
        graph.doc_string = ""
        del graph.metadata_props[:]
        for node in graph.node:
            node.doc_string = ""
            del node.metadata_props[:]
            for attr in node.attribute:
                if attr.g is not None and attr.HasField("g"):
                    clean(attr.g)
                for g in attr.graphs:
                    clean(g)
        for v in list(graph.input) + list(graph.output) + list(graph.value_info) + list(graph.initializer):
            v.doc_string = ""
            if hasattr(v, "metadata_props"):
                del v.metadata_props[:]

    model.doc_string = ""
    del model.metadata_props[:]
    clean(model.graph)
    for fn in model.functions:
        fn.doc_string = ""
        for node in fn.node:
            node.doc_string = ""
            del node.metadata_props[:]
    onnx.save(model, str(path))


def export_models(ckpt: Path, out: Path) -> dict:
    import onnxruntime as ort

    ck = load_checkpoint(ckpt)
    cfg = ck["config"]
    m = FontCVAE(z_dim=cfg.get("z_dim", 128), inject_char=cfg.get("inject_char", False)).eval()
    m.load_state_dict(ck["state_dict"])
    warnings.filterwarnings("ignore")
    refs, rid = torch.rand(1, 5, 1, 64, 64), torch.tensor([ids(EVAL_REFS)])
    msk = torch.tensor([[1.0, 1, 1, 0, 0]])
    torch.onnx.export(_Enc(m), (refs, rid, msk), out / "encoder.onnx", input_names=["refs", "ref_ids", "ref_mask"],
                      output_names=["mu"], dynamo=True, external_data=False)
    n = torch.export.Dim("n", min=1, max=1024)
    torch.onnx.export(_Dec(m), (torch.randn(35, m.z_dim), torch.arange(26, 61)), out / "decoder.onnx",
                      input_names=["z", "char_ids"], output_names=["img"],
                      dynamic_shapes={"z": {0: n}, "char_ids": {0: n}}, dynamo=True, external_data=False)
    for name in ("encoder.onnx", "decoder.onnx"):
        strip_onnx_metadata(out / name)
    # проверка совпадения с PyTorch
    se, sd = ort.InferenceSession(str(out / "encoder.onnx")), ort.InferenceSession(str(out / "decoder.onnx"))
    worst = 0.0
    for mk in ([1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 1, 1, 0, 0]):
        r, mm = torch.rand(1, 5, 1, 64, 64), torch.tensor([mk], dtype=torch.float32)
        with torch.no_grad():
            mu = _Enc(m)(r, rid, mm)
            img = _Dec(m)(mu.repeat(61, 1), torch.arange(61)).numpy()
        o = se.run(None, {"refs": r.numpy(), "ref_ids": rid.numpy(), "ref_mask": mm.numpy()})[0]
        oi = sd.run(None, {"z": np.repeat(o, 61, 0), "char_ids": np.arange(61)})[0]
        worst = max(worst, float(np.abs(oi - img).max()))
    assert worst < 1e-3, f"ONNX расходится с PyTorch: {worst}"
    return {"checkpoint": str(ckpt.relative_to(PROJECT_ROOT)) if ckpt.is_relative_to(PROJECT_ROOT) else ckpt.name,
            "z_dim": m.z_dim, "max_abs_diff": worst, "epoch": ck.get("epoch")}


@torch.no_grad()
def style_vectors(m: FontCVAE, images: np.ndarray, font_ids: np.ndarray, batch: int = 256) -> np.ndarray:
    """μ энкодера по образцам A H O R S для каждого шрифта → [n, z_dim]."""
    rid = ids(EVAL_REFS)
    mus = []
    for i in range(0, len(font_ids), batch):
        r = torch.from_numpy(images[font_ids[i:i + batch]][:, rid].astype(np.float32) / 255)[:, :, None]
        mus.append(m.encode(r, torch.tensor([rid] * len(r)))[0].numpy())
    return np.concatenate(mus)


def tsne_2d(x: np.ndarray, seed: int = 0) -> np.ndarray:
    """Двумерная карта (t-SNE), нормированная в [0, 1] по большей стороне."""
    from sklearn.manifold import TSNE

    e = TSNE(n_components=2, init="pca", random_state=seed, perplexity=min(30, (len(x) - 1) // 3)).fit_transform(x)
    e = e - e.min(0)
    return e / e.max()


def export_style(ckpt: Path, out: Path) -> dict:
    """Карта стилей для веб-демо: μ тестовых шрифтов и их t-SNE-координаты; распределение стилей обучающих
    шрифтов (среднее и множитель Холецкого ковариации) — для генерации «несуществующих» шрифтов; смысловые
    направления (жирность, засечки, рукописность) — для ползунков редактирования стиля."""
    ck = load_checkpoint(ckpt)
    m = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False)).eval()
    m.load_state_dict(ck["state_dict"])
    images, mask, df = load_arrays()
    from fontgen.style_directions import compute_directions

    has_refs = mask[np.ix_(df.font_id, ids(EVAL_REFS))].all(1)
    ok = ~df.is_extra.astype(bool) & has_refs
    tr_all = df[has_refs & (df.split == "train")].reset_index(drop=True)  # с доп. начертаниями — для жирности
    mu_all = style_vectors(m, images, tr_all.font_id.to_numpy())
    mu_tr = mu_all[~tr_all.is_extra.astype(bool).to_numpy()]
    test = df[ok & (df.split == "test")].sort_values("family").font_id.to_numpy()
    mu_te = style_vectors(m, images, test)
    dirs, _ = compute_directions(mu_all, tr_all)
    cov = np.cov(mu_tr.T) + 1e-4 * np.eye(mu_tr.shape[1])
    xy = tsne_2d(mu_te)
    r4 = lambda a: np.round(a.astype(float), 4).tolist()  # noqa: E731
    data = {"prior": {"n_fonts": int(len(mu_tr)), "mean": r4(mu_tr.mean(0)), "chol": r4(np.linalg.cholesky(cov))},
            "directions": {k: r4(v) for k, v in dirs.items() if k != "monospace"},  # моноширинность не работает
            "fonts": [{"id": int(f), "x": round(float(p[0]), 4), "y": round(float(p[1]), 4), "mu": r4(mu)}
                      for f, p, mu in zip(test, xy, mu_te)]}
    (out / "style.json").write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
    return {"style_map_fonts": len(test), "style_prior_fonts": int(len(mu_tr))}


def export_fonts(out: Path) -> int:
    """Тестовые шрифты (без доп. начертаний, есть A H O R S): атлас 61 глифа в строку, PNG, белый фон."""
    images, mask, df = load_arrays()
    t = df[(df.split == "test") & ~df.is_extra.astype(bool)]
    t = t[mask[np.ix_(t.font_id, ids(EVAL_REFS))].all(1)].sort_values("family")
    (out / "fonts").mkdir(parents=True, exist_ok=True)
    meta = []
    for r in t.itertuples():
        strip = np.concatenate(list(255 - images[r.font_id]), axis=1)  # [64, 61*64], чёрный штрих на белом
        Image.fromarray(strip).save(out / "fonts" / f"{r.font_id}.png", optimize=True)
        meta.append({"id": int(r.font_id), "name": r.family, "category": r.category, "has_cyrillic": bool(r.has_cyrillic),
                     "mask": "".join("1" if x else "0" for x in mask[r.font_id])})
    (out / "fonts.json").write_text(json.dumps({"charset": CHARSET, "fonts": meta}, ensure_ascii=False), encoding="utf-8")
    return len(meta)


BLIND_PROTOCOL = "v5-style: A H O R S + 2 кириллические (обе модели: свой/чужой шрифт той же категории или другой категории той же группы; контроль — обе настоящие); только уникальные буквы; render_blind"
SHARPEN_K = 8.0  # плавная бинаризация выхода генератора; k выбран на val (reports/sharpen_val.json)
TEXT_CATEGORIES = {"SERIF", "SANS_SERIF", "MONOSPACE"}


def render_blind(ink: np.ndarray, sigma: float = 0.6, hair: float = 0.3, min_len: int = 3) -> np.ndarray:
    """Одинаковая отрисовка обеих букв пары: порог 0.5, плюс тонкие линии — пиксели ярче hair, светлее
    соседей с обеих сторон поперёк линии (волосяные засечки и перекладины, которые порог стёр бы), только
    цепочки длиной ≥ min_len (короткие обрывки — рябь размытого выхода модели, а не линии); затем гауссово
    сглаживание с одинаковой σ."""
    from scipy.ndimage import gaussian_filter, label

    p = np.pad(ink, 1)
    up, down, left, right = p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]
    faint = (ink >= hair) & (ink < 0.5)
    ridge = faint & ((((ink > up) & (ink >= down)) | ((ink >= up) & (ink > down)))
                     | (((ink > left) & (ink >= right)) | ((ink >= left) & (ink > right))))
    lab, n = label(ridge, structure=np.ones((3, 3)))
    if n:
        keep = np.bincount(lab.ravel()) >= min_len
        keep[0] = False
        ridge = keep[lab]
    return gaussian_filter(((ink >= 0.5) | ridge).astype(np.float32), sigma)


def export_blind(ckpt: Path, out: Path, n_same: int = 12, n_diff: int = 12, n_control: int = 6, seed: int = 0) -> int:
    """Слепой тест переноса стиля. Респонденту показаны настоящие латинские A H O R S шрифта и две кириллические
    буквы; вопрос — какая из этого же шрифта.

    Основные пары: обе буквы нарисованы моделью — по образцам этого шрифта и по образцам чужого тестового шрифта
    (артефакты генерации одинаковы, сравнивается только стиль). Чужой шрифт — из той же категории (n_same,
    трудные пары) или из другой категории той же группы (n_diff: засечки ↔ рубленые/моноширинные, акцидентные ↔
    рукописные), чтобы качество генерации у обоих вариантов было сопоставимым. Контроль (n_control): обе буквы настоящие (этот шрифт против чужого
    той же категории) — для сравнения с узнаваемостью настоящих букв. Только уникальные кириллические буквы (без латинских двойников).
    Все буквы проходят одинаковую отрисовку render_blind."""
    import base64
    import hashlib
    import io

    from fontgen.data.charsets import UNIQUE_CYR_IDS

    ck = load_checkpoint(ckpt)
    m = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False)).eval()
    m.load_state_dict(ck["state_dict"])
    images, mask, df = load_arrays()
    t = df[(df.split == "test") & ~df.is_extra.astype(bool) & df.has_cyrillic]
    t = t[mask[np.ix_(t.font_id, ids(EVAL_REFS))].all(1)]
    cat = dict(zip(t.font_id, t.category))
    fonts = t.font_id.to_numpy()
    rng = np.random.default_rng(seed)

    def b64(a):
        buf = io.BytesIO()
        Image.fromarray(np.clip(255 * (1 - a), 0, 255).astype(np.uint8)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    @torch.no_grad()
    def gen(f, c):
        r = torch.from_numpy(images[f, ids(EVAL_REFS)].astype(np.float32) / 255)[None, :, None]
        g = m.complete_alphabet(r, torch.tensor([ids(EVAL_REFS)]), [c])[0, 0, 0].numpy()
        return render_blind(g / max(float(g.max()), 1e-6))

    real = lambda f, c: render_blind(images[f, c].astype(np.float32) / 255)  # noqa: E731
    rows, used = [], set()
    for kind, n in (("same", n_same), ("diff", n_diff), ("control", n_control)):
        for _ in range(n):
            while True:
                f, c = int(rng.choice(fonts)), int(rng.choice(UNIQUE_CYR_IDS))
                same_cat = kind in ("same", "control")
                grp = lambda x: cat[x] in TEXT_CATEGORIES  # noqa: E731 — текстовые / декоративные
                # чужой шрифт — из той же группы: иначе плохо сгенерированный декоративный вариант выдаёт ответ
                pool = [g for g in fonts if g != f and (cat[g] == cat[f]) == same_cat and grp(g) == grp(f) and mask[g, c]]
                if mask[f, c] and pool and (f, c) not in used:
                    break
            used.add((f, c))
            d = int(rng.choice(pool))
            target, other = (real(f, c), real(d, c)) if kind == "control" else (gen(f, c), gen(d, c))
            refs = np.concatenate([render_blind(images[f, k].astype(np.float32) / 255) for k in ids(EVAL_REFS)], axis=1)
            rows.append({"char": CHARSET[c], "kind": kind, "group": "text" if cat[f] in TEXT_CATEGORIES else "deco",
                         "refs": b64(refs), "_target": b64(target), "_other": b64(other)})
    rng.shuffle(rows)
    sides = rng.permutation([True] * (len(rows) // 2) + [False] * (len(rows) - len(rows) // 2))  # ровно поровну
    for r, left in zip(rows, sides):
        t_, o_ = r.pop("_target"), r.pop("_other")
        r.update(left=t_ if left else o_, right=o_ if left else t_, correct="left" if left else "right")
    version = hashlib.sha256(ckpt.read_bytes() + BLIND_PROTOCOL.encode()).hexdigest()[:8]
    (out / "blind.json").write_text(json.dumps({"version": version, "task": "style", "pairs": rows}, ensure_ascii=False),
                                    encoding="utf-8")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "web" / "public" / "assets"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    # модель демо — условный VAE с плавной бинаризацией (на ней же построен слепой тест 79996b66);
    # VAE-GAN устойчивого выигрыша не дал (reports/REPORT.md §4.3)
    ckpt = Path(a.model) if a.model else CKPT_ROOT / "cvae_base" / "best.pt"
    info = export_models(ckpt.resolve(), out)
    info["sharpen_k"] = SHARPEN_K
    info["fonts"] = export_fonts(out)
    info["blind_pairs"] = export_blind(ckpt.resolve(), out)
    info.update(export_style(ckpt.resolve(), out))
    flow = CKPT_ROOT / "flow_refiner" / "best.pt"
    if flow.exists():  # диффузионный доводчик — необязательная часть демо
        info["flow"] = export_flow(flow.resolve(), out)
    (out / "glyph_stats.json").write_text(json.dumps(glyph_stats()), encoding="utf-8")
    (out / "model.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
