"""Самоорганизующаяся карта Кохонена (self-organizing map, SOM) — собственная реализация на NumPy.

Алгоритм (онлайн-вариант, по одному примеру):
  1. веса w_j нейронов сетки rows × cols инициализируются на плоскости первых двух главных
     компонент (PCA) данных: w_ij = x̄ + a_i·s·√λ₁·v₁ + b_j·s·√λ₂·v₂, a, b ∈ [−1, 1];
  2. для примера x ищется нейрон-победитель (best matching unit, BMU) c = argmin_j ‖x − w_j‖;
  3. все нейроны сдвигаются к x: w_j ← w_j + η(t)·h_j(t)·(x − w_j), где
     h_j(t) = exp(−‖r_j − r_c‖² / (2σ(t)²)) — гауссово соседство по координатам r на сетке;
  4. η и σ убывают экспоненциально: η(t) = η₀·(η_T/η₀)^(t/T), σ(t) = σ₀·(σ_T/σ₀)^(t/T).

Качество: ошибка квантования (quantization error, QE) — среднее ‖x − w_BMU‖; топографическая
ошибка (topographic error, TE) — доля примеров, у которых первый и второй BMU не соседи на сетке;
U-матрица (unified distance matrix) — среднее расстояние от весов нейрона до весов его соседей.

Топология: "rect" — прямоугольная, соседи — 8 окружающих клеток (как в MiniSom);
"hex" — шестиугольная (нечётные строки сдвинуты на ½), соседи — 6 клеток на расстоянии 1.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

_EPS = 1e-9


class SOM:
    def __init__(self, rows: int = 15, cols: int = 15, dim: int = 64, topology: str = "rect",
                 lr: tuple[float, float] = (0.5, 0.01), sigma: tuple[float, float] = (7.0, 1.0),
                 seed: int = 0):
        if topology not in ("rect", "hex"):
            raise ValueError(topology)
        self.rows, self.cols, self.dim, self.topology = rows, cols, dim, topology
        self.lr0, self.lr1 = lr
        self.sigma0, self.sigma1 = sigma
        self.rng = np.random.default_rng(seed)
        ii, jj = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        if topology == "rect":
            x, y = jj.astype(float), ii.astype(float)
            self._nb_radius = np.sqrt(2) + 1e-6
        else:
            x, y = jj + 0.5 * (ii % 2), ii * np.sqrt(3) / 2
            self._nb_radius = 1.0 + 1e-6
        self.coords = np.stack([x.ravel(), y.ravel()], axis=1)  # [N, 2], нейрон k = i·cols + j
        d = self.coords[:, None, :] - self.coords[None]
        self.grid_d2 = (d ** 2).sum(-1)  # квадраты расстояний на сетке [N, N]
        self.neighbors = (self.grid_d2 <= self._nb_radius ** 2) & ~np.eye(len(self.coords), dtype=bool)
        self.weights = self.rng.normal(size=(rows * cols, dim)) * 0.01
        self.history: dict[str, list] = {"epoch": [], "qe": [], "te": [], "lr": [], "sigma": []}
        self.snapshots: dict[int, np.ndarray] = {}

    @property
    def n_units(self) -> int:
        return self.rows * self.cols

    # --- инициализация ------------------------------------------------------------------------
    def init_pca(self, X: np.ndarray, scale: float = 2.0) -> SOM:
        """Сетка на плоскости двух первых главных компонент; s = scale стандартных отклонений."""
        mean = X.mean(0)
        _, s, vt = np.linalg.svd(X - mean, full_matrices=False)
        std = s[:2] / np.sqrt(max(len(X) - 1, 1))
        a = np.linspace(-1, 1, self.rows)  # строки ↔ 1-я компонента
        b = np.linspace(-1, 1, self.cols)  # столбцы ↔ 2-я компонента
        A, B = np.meshgrid(a, b, indexing="ij")
        self.weights = (mean[None] + scale * (A.ravel()[:, None] * std[0] * vt[0][None]
                                              + B.ravel()[:, None] * std[1] * vt[1][None]))
        return self

    def init_random(self, X: np.ndarray) -> SOM:
        self.weights = X[self.rng.choice(len(X), self.n_units, replace=len(X) < self.n_units)].astype(float)
        return self

    # --- поиск BMU ----------------------------------------------------------------------------
    def distances(self, X: np.ndarray) -> np.ndarray:
        """‖x − w_j‖ для всех пар: [n, N]."""
        X = np.atleast_2d(X)
        d2 = (X ** 2).sum(1)[:, None] - 2 * X @ self.weights.T + (self.weights ** 2).sum(1)[None]
        return np.sqrt(np.maximum(d2, 0.0))

    def bmu(self, X: np.ndarray) -> np.ndarray:
        """Индексы нейронов-победителей (минимум ‖x − w‖) для каждой строки X."""
        return self.distances(X).argmin(1)

    def bmu_rc(self, X: np.ndarray) -> np.ndarray:
        """BMU как (строка, столбец) [n, 2]."""
        k = self.bmu(X)
        return np.stack([k // self.cols, k % self.cols], axis=1)

    # --- расписание и обучение ----------------------------------------------------------------
    def schedule(self, frac: float) -> tuple[float, float]:
        """η(t), σ(t) при доле пройденных итераций frac ∈ [0, 1] — экспоненциальное убывание."""
        lr = self.lr0 * (self.lr1 / self.lr0) ** frac
        sigma = self.sigma0 * (self.sigma1 / self.sigma0) ** frac
        return lr, sigma

    def train(self, X: np.ndarray, epochs: int = 60, snapshot_epochs=(), log: bool = True,
              shuffle: bool = True) -> SOM:
        """Онлайн-обучение: в каждой эпохе все примеры по одному в случайном порядке.

        snapshot_epochs — номера эпох, после которых сохраняется копия весов (0 — до обучения).
        В history пишутся QE и TE после каждой эпохи.
        """
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        total = epochs * n
        snap = set(snapshot_epochs)
        if 0 in snap:
            self.snapshots[0] = self.weights.copy()
        if log:
            self._log(X, 0, *self.schedule(0.0))
        w = self.weights
        w2 = (w ** 2).sum(1)
        it = 0
        for ep in range(1, epochs + 1):
            order = self.rng.permutation(n) if shuffle else np.arange(n)
            for i in order:
                x = X[i]
                lr, sigma = self.schedule(it / max(total - 1, 1))
                c = int(np.argmin(w2 - 2 * (w @ x)))  # = argmin ‖x − w‖² (‖x‖² общий)
                h = np.exp(-self.grid_d2[c] / (2 * sigma * sigma))
                m = h > 1e-4  # дальние нейроны почти не двигаются — пропускаем ради скорости
                hm = (lr * h[m])[:, None]
                w[m] += hm * (x - w[m])
                w2[m] = (w[m] ** 2).sum(1)
                it += 1
            if ep in snap:
                self.snapshots[ep] = w.copy()
            if log:
                self._log(X, ep, *self.schedule(min(it / max(total - 1, 1), 1.0)))
        return self

    def _log(self, X, ep, lr, sigma):
        self.history["epoch"].append(ep)
        self.history["qe"].append(self.quantization_error(X))
        self.history["te"].append(self.topographic_error(X))
        self.history["lr"].append(lr)
        self.history["sigma"].append(sigma)

    # --- качество -----------------------------------------------------------------------------
    def quantization_error(self, X: np.ndarray) -> float:
        return float(self.distances(X).min(1).mean())

    def topographic_error(self, X: np.ndarray) -> float:
        d = self.distances(X)
        two = np.argsort(d, axis=1)[:, :2]
        return float(1.0 - self.neighbors[two[:, 0], two[:, 1]].mean())

    def u_matrix(self) -> np.ndarray:
        """[rows, cols]: среднее расстояние между весами нейрона и весами соседних нейронов."""
        diff = np.linalg.norm(self.weights[:, None] - self.weights[None], axis=-1)
        u = (diff * self.neighbors).sum(1) / self.neighbors.sum(1)
        return u.reshape(self.rows, self.cols)

    def hit_map(self, X: np.ndarray) -> np.ndarray:
        return np.bincount(self.bmu(X), minlength=self.n_units).reshape(self.rows, self.cols)

    def nearest_samples(self, X: np.ndarray) -> np.ndarray:
        """Для каждого нейрона — индекс ближайшего к его весам примера X: [rows·cols]."""
        d2 = (self.weights ** 2).sum(1)[:, None] - 2 * self.weights @ X.T + (X ** 2).sum(1)[None]
        return d2.argmin(1)


# --- признаки шрифтов --------------------------------------------------------------------------


def _eligible_fonts(mask: np.ndarray, df, char_ids: list[int]) -> np.ndarray:
    extra = df["is_extra"].to_numpy(bool) if "is_extra" in df else np.zeros(len(df), bool)
    fid = df["font_id"].to_numpy()
    ok = (~extra) & mask[np.ix_(fid, char_ids)].all(1)
    return fid[ok]


def font_features(kind: str = "pixels", root: str | Path | None = None, n_components: int = 64,
                  ckpt: str | Path | None = None, device: str = "cpu", seed: int = 0) -> dict:
    """Векторы признаков шрифтов для карты Кохонена.

    kind="pixels": глифы 8 букв ABEGOQRS, уменьшенные до 16×16 (усреднение блоков 4×4) и сцепленные
      (8·256 = 2048), затем PCA до n_components и стандартизация. Берутся шрифты без is_extra,
      у которых есть все 8 букв.
    kind="style": μ (128) энкодера условного VAE (FontCVAE) по 5 латинским буквам A H O R S;
      шрифты без is_extra, у которых есть все 5 букв; стандартизация.

    Возвращает dict: X [n, d], font_ids [n], meta (строки df), info (описание).
    """
    from fontgen.data.charsets import EVAL_REFS, STYLE_LETTERS_LAT, ids
    from fontgen.data.loaders import DEFAULT_ROOT, load_arrays

    root = Path(root) if root is not None else DEFAULT_ROOT
    images, mask, df = load_arrays(root)
    info: dict = {"kind": kind, "root": str(root)}
    if kind == "pixels":
        chars = ids(STYLE_LETTERS_LAT)
        fonts = _eligible_fonts(mask, df, chars)
        g = images[np.ix_(fonts, chars)].astype(np.float32) / 255.0  # [n, 8, 64, 64]
        g = g.reshape(len(fonts), len(chars), 16, 4, 16, 4).mean(axis=(3, 5))
        raw = g.reshape(len(fonts), -1)
        from sklearn.decomposition import PCA

        k = min(n_components, len(fonts) - 1, raw.shape[1])
        pca = PCA(n_components=k, random_state=seed)
        Z = pca.fit_transform(raw)
        info.update(letters=STYLE_LETTERS_LAT, raw_dim=int(raw.shape[1]), pca_dim=int(k),
                    explained_variance=float(pca.explained_variance_ratio_.sum()))
    elif kind == "style":
        import torch

        from fontgen.models.cvae import FontCVAE
        from fontgen.utils import CKPT_ROOT, load_checkpoint

        ckpt = Path(ckpt) if ckpt is not None else CKPT_ROOT / "cvae_base" / "best.pt"
        if not ckpt.exists():
            raise FileNotFoundError(f"нет чекпойнта условного VAE: {ckpt}")
        ck = load_checkpoint(ckpt)
        cfg = ck.get("config", {})
        model = FontCVAE(z_dim=cfg.get("z_dim", 128), inject_char=cfg.get("inject_char", False))
        model.load_state_dict(ck["state_dict"])
        model.eval().to(device)
        chars = ids(EVAL_REFS)
        fonts = _eligible_fonts(mask, df, chars)
        mus = []
        with torch.no_grad():
            for i in range(0, len(fonts), 128):
                f = fonts[i:i + 128]
                refs = torch.from_numpy(images[np.ix_(f, chars)].astype(np.float32) / 255.0)[:, :, None]
                rid = torch.as_tensor(chars).expand(len(f), -1)
                mu, _ = model.encode(refs.to(device), rid.to(device))
                mus.append(mu.cpu().numpy())
        Z = np.concatenate(mus).astype(np.float64)
        info.update(letters=EVAL_REFS, ckpt=str(ckpt), ckpt_epoch=int(ck.get("epoch", -1)),
                    ckpt_saved_at=ck.get("saved_at", ""), dim=int(Z.shape[1]))
    else:
        raise ValueError(f"неизвестный kind: {kind}")
    std = Z.std(0)
    X = (Z - Z.mean(0)) / np.where(std > _EPS, std, 1.0)
    meta = df.set_index("font_id").loc[fonts].reset_index()
    info["n_fonts"] = len(fonts)
    return {"X": X, "font_ids": fonts, "meta": meta, "info": info}
