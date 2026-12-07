"""Метрические алгоритмы бинарной классификации."""

import numpy as np
from scipy.spatial.distance import cdist


def distances(queries, train, p=1):
    """Расстояние Минковского, в том числе L1 и L2."""
    metric = {1: "cityblock", 2: "euclidean"}.get(p)
    if metric:
        return cdist(queries, train, metric)
    return cdist(queries, train, "minkowski", p=p)


def vote(labels, weights):
    """При равенстве голосов выбирается класс 0."""
    return (np.sum((2 * labels - 1) * weights, axis=1) > 0).astype(int)


def knn_vote(d, labels, weight):
    rank = np.arange(d.shape[1])
    if weight == "uniform":
        weights = np.ones_like(d)
    elif weight == "linear":
        weights = (len(rank) - rank) / len(rank)
    elif weight == "exponential":
        weights = 0.5**rank
    elif weight == "distance":
        zero = d == 0
        weights = np.divide(1, d, out=np.zeros_like(d), where=~zero)
        weights = np.where(zero.any(axis=1, keepdims=True), zero, weights)
    else:
        raise ValueError(f"Неизвестный тип весов: {weight}")
    return vote(labels, weights)


def knn_classify(x, train, labels, k, weight="uniform", p=1):
    d = distances(x, train, p)
    order = np.argsort(d, axis=1, kind="stable")[:, :k]
    return knn_vote(np.take_along_axis(d, order, axis=1), labels[order], weight)


def kernel_values(r, kernel):
    r = np.abs(r)
    if kernel == "gaussian":
        return np.exp(-2 * r**2)
    if kernel == "rectangular":
        return (r <= 1).astype(float)
    if kernel == "triangular":
        return np.maximum(1 - r, 0)
    if kernel == "epanechnikov":
        return np.maximum(1 - r**2, 0)
    if kernel == "quartic":
        return np.maximum(1 - r**2, 0)**2
    raise ValueError(f"Неизвестное ядро: {kernel}")


def window_weights(d, h, kernel):
    # При нулевом радиусе учитываем все точные совпадения.
    h = np.asarray(h)
    r = np.divide(d, h, out=np.full_like(d, np.inf), where=h > 0)
    r[(d == 0) & (h == 0)] = 0
    return kernel_values(r, kernel)


def parzen_vote(d, labels, h, kernel):
    weights = window_weights(d, h, kernel)
    pred = vote(labels, weights)
    empty = ~weights.any(axis=1)
    pred[empty] = labels[d[empty].argmin(axis=1)]
    return pred, float(empty.mean())


def parzen_classify(x, train, labels, *, h=None, k=None, kernel="quartic", p=1):
    if (h is None) == (k is None):
        raise ValueError("Укажите либо h, либо k.")
    d = distances(x, train, p)
    if k is not None:
        h = np.partition(d, k - 1, axis=1)[:, [k - 1]]
    return parzen_vote(d, labels, h, kernel)[0]


def learn_potentials(d, labels, h, kernel, seed, epochs=3):
    """Повышаем потенциал объекта при ошибке на нём, исключая его вклад."""
    influence = window_weights(d, h, kernel)
    np.fill_diagonal(influence, 0)
    signed_labels = 2 * labels - 1
    strengths = np.zeros(len(labels))
    scores = np.zeros(len(labels))
    rng = np.random.default_rng(seed)
    for _ in range(epochs):
        for i in rng.permutation(len(labels)):
            if signed_labels[i] * scores[i] <= 0:
                strengths[i] += 1
                scores += signed_labels[i] * influence[:, i]
    return strengths


def potential_vote(d, labels, strengths, h, kernel):
    weights = window_weights(d, h, kernel) * strengths
    pred = vote(labels, weights)
    empty = ~weights.any(axis=1)
    pred[empty] = labels[d[empty].argmin(axis=1)]
    return pred, float(empty.mean())


def potential_classify(x, train, labels, strengths, h, kernel="quartic", p=1):
    return potential_vote(distances(x, train, p), labels, strengths, h, kernel)[0]


def greedy_prototypes(d, y):
    """Удаляем эталон, если LOO accuracy на исходном train не падает."""
    order = np.argsort(d, axis=1, kind="stable")
    active = np.ones(len(y), dtype=bool)
    nearest_rank = np.zeros(len(y), dtype=int)
    rows = np.arange(len(y))
    nearest = order[rows, nearest_rank]
    correct = y[nearest] == y
    history = [(len(y), float(correct.mean()))]
    class_counts = np.bincount(y)
    # Сначала пробуем удалить объекты, которые реже служат ближайшими.
    candidates = np.argsort(np.bincount(nearest, minlength=len(y)), kind="stable")
    for candidate in candidates:
        if active.sum() <= 2 or class_counts[y[candidate]] <= 1:
            continue
        active[candidate] = False
        affected = rows[nearest == candidate]
        ranks = nearest_rank[affected] + 1
        while len(ranks):
            removed = ~active[order[affected, ranks]]
            if not removed.any():
                break
            ranks[removed] += 1
        replacement = order[affected, ranks]
        new_correct = y[replacement] == y[affected]
        if new_correct.sum() >= correct[affected].sum():
            nearest[affected] = replacement
            nearest_rank[affected] = ranks
            correct[affected] = new_correct
            class_counts[y[candidate]] -= 1
            history.append((int(active.sum()), float(correct.mean())))
        else:
            active[candidate] = True
    return active, history
