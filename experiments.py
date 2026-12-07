"""Эксперименты поиска соседей и построение графиков."""

from bisect import bisect_left
from time import perf_counter_ns

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from annoy import AnnoyIndex
from sklearn.datasets import make_moons
from sklearn.decomposition import PCA

from models import distances, parzen_classify, vote


def save(fig, folder, name):
    fig.savefig(folder / f"{name}.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def curves(folder, name, title, xlabel, series):
    fig, axis = plt.subplots(figsize=(7.1, 2.75), layout="constrained")
    for label, x, y in series:
        axis.plot(x, y, marker=".", label=label)
    axis.set(title=title, xlabel=xlabel, ylabel="Значение метрики")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=8, loc="best")
    save(fig, folder, name)


def moons_plot(folder, hs, seed, kernel, p):
    x, y = make_moons(n_samples=240, noise=0.19, random_state=seed)
    xx, yy = np.meshgrid(np.linspace(-1.6, 2.6, 200), np.linspace(-1.15, 1.65, 150))
    grid = np.column_stack([xx.ravel(), yy.ravel()])
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3), sharex=True, sharey=True,
                             layout="constrained")
    colors = ["#4c78a8", "#e45756"]
    for h, axis in zip(hs, axes):
        prediction = parzen_classify(grid, x, y, h=h, kernel=kernel, p=p)
        axis.contourf(xx, yy, prediction.reshape(xx.shape),
                      levels=[-0.5, 0.5, 1.5], colors=colors, alpha=0.22)
        for label in (0, 1):
            axis.scatter(*x[y == label].T, s=8, color=colors[label], label=f"Класс {label}")
        axis.set(title=f"h = {h:.3f}", xlabel="x₁", ylabel="x₂")
    axes[-1].legend(fontsize=7)
    fig.suptitle("Окно Парзена на make_moons")
    save(fig, folder, "moons")


def prototype_plot(folder, x, y, mask, history, profile, validation):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3), layout="constrained")
    axes[0].plot(np.arange(1, len(profile) + 1), profile, label="Π(m)")
    axes[0].set(title="Профиль компактности", xlabel="Ранг m", ylabel="Доля другого класса")
    axes[0].legend(fontsize=8)
    sizes, scores = np.asarray(history).T
    axes[1].plot(sizes, scores, label="LOO train")
    axes[1].scatter([sizes[0], sizes[-1]], validation, label="Validation", s=18, zorder=5)
    axes[1].set(title="Отбор эталонов 1NN", xlabel="Размер Ω", ylabel="Accuracy")
    axes[1].invert_xaxis()
    axes[1].legend(fontsize=8)
    projected = PCA(n_components=2, svd_solver="full").fit_transform(x)
    axes[2].scatter(*projected[~mask].T, s=6, c="#a7adb3", alpha=0.45, label="Удалён")
    for label, color in [(0, "#4c78a8"), (1, "#e45756")]:
        axes[2].scatter(*projected[mask & (y == label)].T, s=12, c=color, label=f"Эталон {label}")
    axes[2].set(title="Эталоны в проекции PCA", xlabel="PC1", ylabel="PC2")
    axes[2].legend(fontsize=7)
    save(fig, folder, "prototypes")


def annoy_index(x, trees, seed):
    index = AnnoyIndex(x.shape[1], "manhattan")
    index.set_seed(seed)
    for i, vector in enumerate(x):
        index.add_item(i, vector)
    index.build(trees, n_jobs=1)
    return index


def timed_query(query, vectors, repetitions):
    durations = []
    for _ in range(repetitions):
        for vector in vectors:
            start = perf_counter_ns()
            query(vector)
            durations.append((perf_counter_ns() - start) / 1000)
    return float(np.median(durations))


def ann_experiment(source, external, x_all, x_train, val, y, y_val, seed, trees, k, name,
                   metric_row, folder):
    names = source["name"].str.casefold()
    alphabetical = names.sort_values(kind="stable")
    position = bisect_left(alphabetical.tolist(), name.casefold())
    query_id = alphabetical.index[min(position, len(source) - 1)]
    pool = np.arange(len(source)) != query_id
    def exact(vector, reference):
        return np.argsort(distances(vector[None, :], reference)[0], kind="stable")[:k]

    def recall(observed, expected):
        return len(set(observed).intersection(expected)) / k

    exact_val = [exact(v, x_train) for v in val]
    exact_times = timed_query(lambda v: exact(v, x_train), val, 5)
    exact_pred = vote(y[np.asarray(exact_val)], 1)
    rows = []
    for n_trees in sorted({1, 3, trees, 18, 36}):
        start = perf_counter_ns()
        val_index = annoy_index(x_train, n_trees, seed)
        build_ms = (perf_counter_ns() - start) / 1e6
        val_prediction = [val_index.get_nns_by_vector(v, k) for v in val]
        prediction = vote(y[np.asarray(val_prediction)], 1)
        row = metric_row(y_val, prediction)
        row.update(n_trees=n_trees, build_ms=build_ms,
                   recall=float(np.mean([recall(a, b) for a, b in zip(val_prediction, exact_val)])),
                   query_us=timed_query(lambda v: val_index.get_nns_by_vector(v, k), val, 5))
        rows.append(row)

    queries = []
    for query_name, vector, eligible in [
        (source.iloc[query_id]["name"], x_all[query_id], pool),
        (name, external, np.ones(len(source), dtype=bool)),
    ]:
        index_x = x_all[eligible]
        index_names = source.loc[eligible, "name"].to_numpy()
        char_index = annoy_index(index_x, trees, seed)
        expected = exact(vector, index_x)
        observed = char_index.get_nns_by_vector(vector, k)
        d = distances(vector[None, :], index_x)[0]
        queries.append({
            "name": query_name,
            "ann": [(index_names[i], float(d[i])) for i in observed],
            "exact": [(index_names[i], float(d[i])) for i in expected],
            "recall": recall(observed, expected),
            "ann_us": timed_query(lambda v: char_index.get_nns_by_vector(v, k), [vector], 200),
            "exact_us": timed_query(lambda v: exact(v, index_x), [vector], 200),
        })

    counts = [row["n_trees"] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(7.7, 2.75), layout="constrained")
    for label, key in [("Recall@k", "recall"), ("Accuracy", "accuracy"), ("F1", "f1")]:
        axes[0].plot(counts, [row[key] for row in rows], marker="o", label=label)
    axes[1].plot(counts, [row["query_us"] for row in rows], marker="o", label="Annoy")
    axes[1].axhline(exact_times, ls="--", color="gray", label="Точный поиск")
    axes[0].set(title="Качество на validation", xlabel="Число деревьев", ylabel="Значение")
    axes[1].set(title="Медианное время запроса", xlabel="Число деревьев", ylabel="мкс")
    for axis in axes:
        axis.legend(fontsize=8)
        axis.grid(alpha=0.22)
    save(fig, folder, "ann")
    return {"queries": queries, "sweep": rows, "exact_us": exact_times,
            "exact_metrics": metric_row(y_val, exact_pred)}
