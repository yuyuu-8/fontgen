"""Сеть Хопфилда (Hopfield network) и сеть Хэмминга (Hamming network) на NumPy, без библиотек нейросетей.

Глиф 64×64 уменьшается до 16×16 и бинаризуется в ±1 (штрих +1, фон −1), N = 256 нейронов.

Обучение:
  * правило Хебба (Hebbian rule): W = (1/N) Σ_μ ξ^μ ξ^μᵀ, диагональ обнуляется;
  * правило псевдоинверсии (pseudo-inverse / projection rule): W = Ξ (ΞᵀΞ)⁻¹ Ξᵀ, Ξ — матрица N×P
    из образов-столбцов. Это проектор на линейную оболочку образов, поэтому W ξ^μ = ξ^μ для любых
    линейно независимых образов, даже сильно коррелированных.

Восстановление — асинхронное обновление (asynchronous update): нейроны обходятся в случайном порядке,
s_i ← sign(Σ_j w_ij s_j); при нулевом поле нейрон сохраняет состояние. Останов — полный проход без
изменений (или max_sweeps проходов). Энергия E = −½ sᵀ W s после каждого прохода не растёт: нейрон
переворачивается, только если поле h_i = Σ_j w_ij s_j направлено против s_i (s_i h_i < 0), и тогда
ΔE = 2 s_i h_i − 2 w_ii = −2|h_i| − 2 w_ii < 0 при w_ii ≥ 0 (у Хебба w_ii = 0, у проектора
0 ≤ w_ii ≤ 1).
"""

from __future__ import annotations

import numpy as np


# --- подготовка образов ---------------------------------------------------------------------------
def glyphs_to_bipolar(images: np.ndarray, size: int = 16, threshold: float = 0.3) -> np.ndarray:
    """images uint8 [..., 64, 64] (255 — штрих) → float32 [..., size*size] со значениями ±1.

    Уменьшение — усреднением блоков (area); пиксель +1, если доля штриха в блоке > threshold.
    """
    x = np.asarray(images, dtype=np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    h = x.shape[-1]
    f = h // size
    lead = x.shape[:-2]
    x = x.reshape(*lead, size, f, size, f).mean(axis=(-3, -1))
    return np.where(x > threshold, 1.0, -1.0).astype(np.float32).reshape(*lead, size * size)


def flip_noise(patterns: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    """Инвертирует ровно round(frac·N) случайных пикселей в каждом образе [B, N]."""
    s = np.array(patterns, dtype=np.float32, copy=True).reshape(-1, patterns.shape[-1])
    n = s.shape[1]
    k = int(round(frac * n))
    for b in range(len(s)):
        idx = rng.choice(n, size=k, replace=False)
        s[b, idx] *= -1
    return s.reshape(patterns.shape)


def erase_half(patterns: np.ndarray, side: str = "bottom", size: int = 16) -> np.ndarray:
    """Стирает половину буквы (заливает фоном −1). side: bottom / top / left / right."""
    s = np.array(patterns, dtype=np.float32, copy=True).reshape(-1, size, size)
    h = size // 2
    if side == "bottom":
        s[:, h:, :] = -1
    elif side == "top":
        s[:, :h, :] = -1
    elif side == "left":
        s[:, :, :h] = -1
    else:
        s[:, :, h:] = -1
    return s.reshape(patterns.shape)


def overlap_matrix(patterns: np.ndarray) -> np.ndarray:
    """Нормированные попарные скалярные произведения m_ab = ξ^a·ξ^b / N (1 — совпадают)."""
    p = np.asarray(patterns, dtype=np.float64)
    return p @ p.T / p.shape[1]


def select_dissimilar(patterns: np.ndarray, k: int) -> list[int]:
    """Жадный выбор k наименее похожих образов: старт — пара с минимальным |m_ab|, затем каждый раз
    добавляется образ с минимальным максимумом |m| до уже выбранных (минимакс)."""
    m = np.abs(overlap_matrix(patterns))
    np.fill_diagonal(m, np.inf)
    a, b = np.unravel_index(np.argmin(m), m.shape)
    chosen = [int(a), int(b)]
    while len(chosen) < k:
        rest = [i for i in range(len(patterns)) if i not in chosen]
        worst = m[np.ix_(rest, chosen)].max(axis=1)
        chosen.append(rest[int(np.argmin(worst))])
    return chosen[:k]


# --- сеть Хопфилда --------------------------------------------------------------------------------
class HopfieldNetwork:
    def __init__(self, n: int = 256, rule: str = "hebb", pinv_zero_diag: bool = False):
        if rule not in ("hebb", "pinv"):
            raise ValueError(f"неизвестное правило обучения: {rule}")
        self.n, self.rule, self.pinv_zero_diag = n, rule, pinv_zero_diag
        self.W = np.zeros((n, n), dtype=np.float64)
        self.patterns: np.ndarray | None = None

    # обучение
    def fit(self, patterns: np.ndarray) -> "HopfieldNetwork":
        """patterns [P, N] со значениями ±1."""
        xi = np.asarray(patterns, dtype=np.float64).reshape(-1, self.n)
        self.patterns = xi.astype(np.float32)
        if self.rule == "hebb":
            W = xi.T @ xi / self.n
            np.fill_diagonal(W, 0.0)
        else:
            X = xi.T  # N×P, образы — столбцы
            C = X.T @ X  # P×P матрица корреляций
            W = X @ np.linalg.pinv(C) @ X.T  # pinv — на случай совпадающих образов
            if self.pinv_zero_diag:
                np.fill_diagonal(W, 0.0)
        self.W = W
        return self

    def energy(self, s: np.ndarray) -> np.ndarray:
        """E = −½ sᵀ W s; s [N] или [B, N]."""
        s = np.asarray(s, dtype=np.float64)
        return -0.5 * np.einsum("...i,ij,...j->...", s, self.W, s)

    def recall(self, states: np.ndarray, max_sweeps: int = 100, rng: np.random.Generator | None = None) -> dict:
        """Асинхронное восстановление пачки состояний [B, N] (или одного [N]).

        Порядок обхода нейронов — новая случайная перестановка на каждом проходе, общая для пачки
        (каждое состояние всё равно обновляется по одному нейрону — это асинхронная динамика).
        Возвращает dict: states [B,N], energies [B, sweeps+1] (E до первого прохода и после каждого,
        после остановки повторяется последнее значение), sweeps [B] — число проходов до прохода без
        изменений включительно, converged [B] bool.
        """
        rng = rng or np.random.default_rng()
        single = np.ndim(states) == 1
        S = np.array(states, dtype=np.float64, copy=True).reshape(-1, self.n)
        B = len(S)
        active = np.ones(B, dtype=bool)  # ещё не было полного прохода без изменений
        sweeps = np.zeros(B, dtype=int)
        energies = [self.energy(S)]
        for _ in range(max_sweeps):
            if not active.any():
                break
            idx = np.flatnonzero(active)
            Sa = S[idx]
            changed = np.zeros(len(idx), dtype=bool)
            for i in rng.permutation(self.n):
                h = Sa @ self.W[:, i]
                new = np.where(h > 0, 1.0, np.where(h < 0, -1.0, Sa[:, i]))
                changed |= new != Sa[:, i]
                Sa[:, i] = new
            S[idx] = Sa
            sweeps[idx] += 1
            active[idx[~changed]] = False
            energies.append(self.energy(S))
        E = np.stack(energies, axis=1)
        out = {"states": S.astype(np.float32), "energies": E, "sweeps": sweeps, "converged": ~active}
        if single:
            out = {"states": out["states"][0], "energies": E[0], "sweeps": int(sweeps[0]),
                   "converged": bool(out["converged"][0])}
        return out

    def is_fixed_point(self, s: np.ndarray) -> bool:
        h = self.W @ np.asarray(s, dtype=np.float64)
        s = np.asarray(s)
        return bool(np.all((h * s > 0) | (h == 0)))

    def classify(self, states: np.ndarray, tol: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
        """Для каждого состояния: индекс ближайшего образа и доля несовпадающих пикселей.

        Инвертированный образ −ξ тоже аттрактор (энергия чётна по s); такие состояния получают
        индекс −(μ+1). Если расстояние больше tol и до образа, и до его инверсии — это ложный аттрактор
        (spurious attractor), но индекс ближайшего всё равно возвращается.
        """
        S = np.asarray(states, dtype=np.float64).reshape(-1, self.n)
        xi = self.patterns.astype(np.float64)
        m = S @ xi.T / self.n  # перекрытия [B, P]
        d_pos = (1 - m) / 2  # доля несовпадений с ξ
        d_neg = (1 + m) / 2  # с −ξ
        best_pos, best_neg = d_pos.argmin(1), d_neg.argmin(1)
        dp, dn = d_pos.min(1), d_neg.min(1)
        idx = np.where(dp <= dn, best_pos, -(best_neg + 1))
        return idx, np.minimum(dp, dn)


# --- сеть Хэмминга (для сравнения) ----------------------------------------------------------------
class HammingNetwork:
    """Первый слой — число совпадающих пикселей с каждым образом: y_μ = (N + ξ^μ·s)/2.
    Второй слой MAXNET (латеральное торможение, lateral inhibition): y_μ ← relu(y_μ − ε Σ_{ν≠μ} y_ν),
    ε < 1/P, до одного ненулевого нейрона. Выход — образ-победитель. Память O(P·N) вместо O(N²),
    ложных аттракторов нет, но выход — всегда один из запомненных образов."""

    def __init__(self, n: int = 256):
        self.n = n
        self.patterns: np.ndarray | None = None

    def fit(self, patterns: np.ndarray) -> "HammingNetwork":
        self.patterns = np.asarray(patterns, dtype=np.float64).reshape(-1, self.n)
        return self

    def recall(self, states: np.ndarray, max_iter: int = 1000) -> dict:
        S = np.asarray(states, dtype=np.float64).reshape(-1, self.n)
        P = len(self.patterns)
        y = (self.n + S @ self.patterns.T) / 2  # [B, P]
        eps = 1.0 / (P + 1) if P > 1 else 0.0
        iters = np.zeros(len(S), dtype=int)
        for _ in range(max_iter):
            alive = (y > 0).sum(1) > 1
            if not alive.any():
                break
            ya = y[alive]
            ya = np.maximum(0.0, ya - eps * (ya.sum(1, keepdims=True) - ya))
            y[alive] = ya
            iters[alive] += 1
        # если несколько нейронов погибли одновременно (ничья) — берём максимум первого слоя
        winner = np.where((y > 0).any(1), y.argmax(1), (S @ self.patterns.T).argmax(1))
        return {"states": self.patterns[winner].astype(np.float32), "winner": winner, "iters": iters}
