"""Согласование прогнозов крупных товаров и долей спроса внутри групп."""

import numpy as np

import crest
import early
import panel
import profiles


def reconcile(sales, pred, *, partial=False):
    """Вернуть месячные суммы, распределив изменение по крупным товарам."""
    raw = crest.proposed_levels(sales, pred)
    # От 1% продаж ассортимента за год используем поправку полностью.
    annual = sales[:, -12:].sum(axis=1, keepdims=True)
    weight = (100 * annual / max(1., annual.sum())).clip(0, 1)
    estimate = pred + weight * (raw - pred)
    target = pred.sum(axis=0)
    actual = estimate.sum(axis=0)
    if partial:
        target = np.sqrt(target * actual)
    capacity = weight * estimate
    total = capacity.sum(axis=0)
    delta = np.divide(target - actual, total, out=np.zeros_like(total), where=total > 0)
    return estimate + capacity * delta


def by_size(sales, pred):
    """Различать всплески, изменение доли и возврат к обычному уровню."""
    def mean(x):
        return x.mean(axis=1, keepdims=True)

    def signal(x):
        dev = x - np.median(x, axis=0, keepdims=True)
        scale = np.median(abs(dev), axis=0, keepdims=True).clip(min=.05)
        return np.tanh(.60 * dev / scale)

    _, z = crest._relative(sales, pred)
    known, future = z[:, :-3], z[:, -3:]
    peak = known[:, -1:] - np.median(known[:, -5:-1], axis=1, keepdims=True)
    small = signal(peak.clip(min=0))
    medium = signal(future - mean(known[:, -3:]))
    large = .75 * signal(mean(known[:, -12:]) - mean(future))
    volume = mean(sales[:, -12:])
    size = volume / (volume.mean() + 1)
    correction = np.where(size < 3, small, np.where(size > 24, large, medium))
    return pred * (1 + .06 * correction)


def _profiles(y, index):
    """Форма продаж без общего индекса и линейного тренда, изменения по месяцам."""
    def normalize(x):
        centered = x - x.mean(axis=1, keepdims=True)
        return centered / np.linalg.norm(centered, axis=1, keepdims=True).clip(min=.01)

    relative = y / index
    scale = relative[:, -12:].mean(axis=1, keepdims=True).clip(min=.1)
    sales = np.log(relative / scale + .10)
    time = np.linspace(-1., 1., y.shape[1])
    flat = sales - np.outer((sales @ time) / (time @ time), time)
    moves = np.diff(sales, axis=1)
    cap = 2.7 * np.median(abs(moves), axis=1, keepdims=True).clip(.09, .50)
    return np.column_stack((normalize(flat), normalize(moves.clip(-cap, cap))))


def _allocate(past, pred, trust, similarity):
    """Возможна частичная принадлежность одного товара нескольким группам."""
    weights = np.exp((similarity - similarity.max(axis=1, keepdims=True)) / .04)
    weights /= weights.sum(axis=1, keepdims=True)
    total = weights.T @ past
    forecast = weights.T @ pred

    # Средняя доля за полгода с тройным весом последнего месяца.
    inverse = np.divide(1., total, out=np.zeros_like(total), where=total > 0)
    share = (past * [1, 1, 1, 1, 1, 3]) @ inverse.T / 8
    raw = share[:, :, None] * forecast
    base = pred[:, None, :]
    adjusted = np.clip(base + trust * (raw - base), .40 * base, 1.60 * base)
    parts = weights[:, :, None] * adjusted
    mass = parts.sum(axis=0)
    scale = np.divide(forecast, mass, out=np.ones_like(mass), where=mass > 0)
    return (parts * scale).sum(axis=1)


def group_shares(sales, pred):
    """Сгладить долю товара среди похожих рядов в месяцы сезонного спада."""
    y = np.asarray(sales, dtype=float).clip(min=0)
    base = np.asarray(pred, dtype=float)
    if y.ndim != 2 or y.shape[1] < 18 or base.shape != (len(y), 3):
        raise ValueError("Нужно от 18 месяцев истории и три прогноза на каждый товар.")
    volume = y[:, -12:].mean(axis=1)
    if len(y) <= 1 or volume.sum() == 0:
        return base.copy()
    index, future = panel._index(y, base)
    low = ((1.05 - future / index[-12:].mean()) / .35).clip(0, 1)
    if not low.any():
        return base.copy()
    patterns = _profiles(y, index)
    # При равных объёмах порядок задаётся самой историей ряда.
    order = np.lexsort(np.vstack((y.T, -volume)))
    similarity = (patterns @ patterns[order[:48]].T).round(12)
    trust = np.sqrt(volume[:, None, None] / volume.sum() / .005).clip(.05, 1)
    estimates = [_allocate(y[:, -6:], base, trust, similarity[:, :k]) for k in (12, 24, 48)]
    return base + .60 * low * (np.mean(estimates, axis=0) - base)


def forecast(history, *, variant):
    """Построить прогноз с переносом по общему индексу или по стабильным рядам."""
    if variant not in ("relay", "basket"):
        raise ValueError(f"Unknown group model: {variant}")
    stable = variant == "basket"
    sales, _, base = early.project(history, variant="crest" if stable else "rise")
    reconciled = reconcile(sales, base, partial=stable)
    sized = by_size(sales, reconciled)
    grouped = group_shares(sales, sized)
    index, projected = panel._index(sales, grouped)
    return profiles.persistence(sales, grouped, index, projected)
