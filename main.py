"""Лабораторная № 2. Метрические методы классификации, вариант 5."""

import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits

from data_prep import ROOT, Preprocessor, feature_frame, load_data
from experiments import ann_experiment, annoy_index, curves, moons_plot, prototype_plot
from models import (distances, greedy_prototypes, knn_classify, knn_vote, learn_potentials,
                    parzen_classify, parzen_vote, potential_classify, potential_vote, vote)


SEED = 5
K_MAX = 19
H_MAX = 1.4
P = 1
WEIGHT = "uniform"
KERNEL = "quartic"
TREES = 9
ANN_K = 9
QUERY = "Sansa Stark"
WEIGHTS = ("uniform", "distance", "linear", "exponential")
H_GRID = np.linspace(0.05, H_MAX, 28)
K_GRID = list(range(1, K_MAX + 1))
GAMMAS = (0.01, 0.1, 1, 10, 100)


def metrics(y, pred):
    return {"accuracy": float(accuracy_score(y, pred)),
            "f1": float(f1_score(y, pred, zero_division=0))}


def fit_logistic(x, y, gamma):
    return LogisticRegression(C=1 / gamma, penalty="l2", solver="lbfgs",
                              random_state=SEED, max_iter=1000).fit(x, y)


def loo_inputs(frame, y):
    # В каждом фолде границы qcut, категории и числовые параметры учатся заново.
    n = len(y)
    d = np.full((n, n), np.inf)
    logistic = np.zeros((len(GAMMAS), n), dtype=int)
    positions = np.arange(n)
    for i in positions:
        rest = positions != i
        pipeline = Preprocessor().fit(frame.iloc[rest])
        features = pipeline.transform(frame)
        train, held_out = features[rest], features[[i]]
        d[i, rest] = distances(held_out, train, P)[0]
        for g, gamma in enumerate(GAMMAS):
            logistic[g, i] = fit_logistic(train, y[rest], gamma).predict(held_out)[0]
    return d, [metrics(y, pred) for pred in logistic]


def choose(values, scores):
    # При равной accuracy сохраняется первый кандидат в заданном порядке.
    return values[int(np.argmax([score["accuracy"] for score in scores]))]


def parzen_sweep(d, y_train, y_true, windows):
    rows = []
    for h in windows:
        pred, empty = parzen_vote(d, y_train, h, KERNEL)
        rows.append(dict(metrics(y_true, pred), fallback=empty))
    return rows


def predictors(k, h_fixed, k_adaptive, h_potential, gamma, trees):
    def potential(train, y, query):
        strengths = learn_potentials(distances(train, train, P), y, h_potential, KERNEL, SEED)
        return potential_classify(query, train, y, strengths, h_potential, KERNEL, P)

    def ann(train, y, query):
        index = annoy_index(train, trees, SEED)
        ids = np.asarray([index.get_nns_by_vector(vector, ANN_K) for vector in query])
        return vote(y[ids], 1)

    def prototypes(train, y, query):
        d = distances(train, train, P)
        np.fill_diagonal(d, np.inf)
        mask, _ = greedy_prototypes(d, y)
        return knn_classify(query, train[mask], y[mask], 1, p=P)

    def sklearn_knn(train, y, query):
        model = KNeighborsClassifier(n_neighbors=k, weights=WEIGHT, p=P, algorithm="brute")
        return model.fit(train, y).predict(query)

    return {
        **{f"kNN {w}": (lambda x, y, z, weight=w: knn_classify(z, x, y, k, weight, P))
           for w in WEIGHTS},
        "kNN sklearn": sklearn_knn,
        "Парзен, фикс.": lambda x, y, z: parzen_classify(z, x, y, h=h_fixed, kernel=KERNEL, p=P),
        "Парзен, адапт.": lambda x, y, z: parzen_classify(z, x, y, k=k_adaptive, kernel=KERNEL, p=P),
        "Потенциалы": potential,
        "Логистическая L2": lambda x, y, z: fit_logistic(x, y, gamma).predict(z),
        "1NN, эталоны": prototypes,
        "Annoy": ann,
    }


def run():
    np.random.seed(SEED)
    output = ROOT / "results"
    output.mkdir(exist_ok=True)
    labeled, hidden = load_data()
    all_features, hidden_features = feature_frame(labeled), feature_frame(hidden)
    target = labeled["isAlive"].to_numpy(dtype=int)
    ids, holdout = train_test_split(np.arange(len(target)), test_size=0.30,
                                   random_state=SEED, stratify=target)
    val_ids, test_ids = train_test_split(holdout, test_size=0.50, random_state=SEED,
                                        stratify=target[holdout])
    fit_frame, val_frame = all_features.iloc[ids], all_features.iloc[val_ids]
    y, y_val = target[ids], target[val_ids]
    encoder = Preprocessor().fit(fit_frame)
    train, val = encoder.transform(fit_frame), encoder.transform(val_frame)
    d_val = distances(val, train, P)

    print("LOO: подбор k, h и γ", flush=True)
    d_loo, logistic = loo_inputs(fit_frame, y)
    order = np.argsort(d_loo, axis=1, kind="stable")[:, :K_MAX]
    ordered_distances = np.take_along_axis(d_loo, order, axis=1)
    loo_knn = [metrics(y, knn_vote(ordered_distances[:, :k], y[order[:, :k]], WEIGHT))
               for k in K_GRID]
    val_knn = [metrics(y_val, knn_classify(val, train, y, k, WEIGHT, P)) for k in K_GRID]
    k = choose(K_GRID, loo_knn)
    curves(output, "knn", "Качество kNN с равными весами", "Число соседей k",
           [(f"{split} {metric}", K_GRID, [row[key] for row in rows])
            for split, rows in [("LOO", loo_knn), ("Validation", val_knn)]
            for metric, key in [("accuracy", "accuracy"), ("F1", "f1")]])

    fixed = parzen_sweep(d_loo, y, y, H_GRID)
    adaptive = parzen_sweep(d_loo, y, y, [ordered_distances[:, [i]] for i in range(K_MAX)])
    h_fixed, k_adaptive = choose(H_GRID, fixed), choose(K_GRID, adaptive)
    gamma = choose(GAMMAS, logistic)
    window_val = {
        "fixed": parzen_sweep(d_val, y, y_val, [h_fixed])[0],
        "adaptive": parzen_sweep(d_val, y, y_val,
                                 [np.partition(d_val, k_adaptive - 1, axis=1)[:, [k_adaptive - 1]]])[0],
    }
    for name, title, xlabel, grid, rows in [
        ("parzen_fixed", "Фиксированное окно Парзена, LOO", "Ширина окна h", H_GRID, fixed),
        ("parzen_adaptive", "Переменное окно Парзена, LOO", "Ранг соседа k", K_GRID, adaptive),
    ]:
        curves(output, name, title, xlabel,
               [(label, grid, [row[key] for row in rows])
                for label, key in [("Accuracy", "accuracy"), ("F1", "f1"),
                                   ("Доля переходов к 1NN", "fallback")]])
    moon_h = [float(H_GRID[i]) for i in (0, len(H_GRID) // 2, -1)]
    moons_plot(output, moon_h, SEED, KERNEL, P)

    print("Эталоны и потенциальные функции", flush=True)
    d_train = distances(train, train, P)
    d_proto = d_train.copy()
    np.fill_diagonal(d_proto, np.inf)
    compact = (y[np.argsort(d_proto, axis=1, kind="stable")[:, :-1]] != y[:, None]).mean(axis=0)
    mask, history = greedy_prototypes(d_proto, y)
    validation = [metrics(y_val, knn_classify(val, train[m], y[m], 1, p=P))
                  for m in (np.ones(len(y), dtype=bool), mask)]
    prototype_plot(output, train, y, mask, history, compact, [m["accuracy"] for m in validation])

    potential = []
    for h in H_GRID:
        strengths = learn_potentials(d_train, y, h, KERNEL, SEED)
        predicted, empty = potential_vote(d_val, y, strengths, h, KERNEL)
        potential.append(dict(metrics(y_val, predicted), fallback=empty))
    h_potential = choose(H_GRID, potential)
    curves(output, "potential", "Потенциальные функции на validation", "Ширина окна h",
           [(label, H_GRID, [row[key] for row in potential])
            for label, key in [("Accuracy", "accuracy"), ("F1", "f1"),
                               ("Доля переходов к 1NN", "fallback")]])

    print("Сравнение Annoy, моделей и признаков", flush=True)
    sansa = hidden_features.loc[hidden["name"].str.casefold() == QUERY.casefold()]
    ann = ann_experiment(labeled, encoder.transform(sansa)[0], encoder.transform(all_features),
                         train, val, y, y_val, SEED, TREES, ANN_K, QUERY, metrics, output)
    tree_row = max(ann["sweep"], key=lambda row: (row["accuracy"], row["f1"]))
    best_trees = tree_row["n_trees"]
    models = predictors(k, h_fixed, k_adaptive, h_potential, gamma, best_trees)
    model_scores = {name: metrics(y_val, predict(train, y, val)) for name, predict in models.items()}
    winner = max(model_scores, key=lambda name: (model_scores[name]["accuracy"],
                                                 model_scores[name]["f1"]))
    predict = models[winner]
    ablations = {}
    settings = {
        "Без popularity": {"drop": ("popularity",)},
        "Без culture": {"drop": ("culture",)},
        "Без house": {"drop": ("house",)},
        "Без появления в книгах": {"drop": ("book1", "book2", "book3", "book4", "book5")},
        "Без числа погибших родственников": {"drop": ("numDeadRelations",)},
        "Popularity raw": {"popularity_mode": "raw"},
        "Culture без группировки": {"culture_mode": "full"},
        "House ordinal": {"house_mode": "ordinal"},
    }
    for name, setting in settings.items():
        prep = Preprocessor(**setting).fit(fit_frame)
        pred = predict(prep.transform(fit_frame), y, prep.transform(val_frame))
        ablations[name] = metrics(y_val, pred)

    # Оценка победителя на внутреннем тесте, затем обучение на всех размеченных данных.
    test_metrics = metrics(target[test_ids], predict(train, y, encoder.transform(all_features.iloc[test_ids])))
    final = Preprocessor().fit(all_features)
    predictions = predict(final.transform(all_features), target, final.transform(hidden_features))
    pd.DataFrame({"S.No": hidden["S.No"], "isAlive": predictions}).to_csv(ROOT / "submission.csv", index=False)
    assert set(predictions) <= {0, 1} and len(predictions) == len(hidden)

    result = {
        "data": {"source_shape": list(labeled.shape), "external_shape": list(hidden.shape),
                 "split_sizes": [len(ids), len(val_ids), len(test_ids)],
                 "alive_counts": [int(target[i].sum()) for i in (ids, val_ids, test_ids)],
                 "features": train.shape[1], "qcut_bins": len(encoder.edges) + 1,
                 "cultures": encoder.cultures.tolist()},
        "k": k, "h_fixed": float(h_fixed), "k_adaptive": k_adaptive, "h_potential": float(h_potential),
        "gamma": gamma, "best_trees": best_trees, "winner": winner, "validation": model_scores,
        "majority": metrics(y_val, np.full(len(y_val), np.bincount(y).argmax())),
        "internal_test": test_metrics,
        "loo_knn": loo_knn, "val_knn": val_knn, "fixed": fixed, "adaptive": adaptive,
        "window_val": window_val, "potential": potential, "h_grid": H_GRID.tolist(),
        "moon_h": moon_h, "gammas": GAMMAS, "logistic_loo": logistic, "ann": ann,
        "prototypes": {"initial": history[0], "final": history[-1], "validation": validation,
                       "profile": {m: float(compact[m - 1]) for m in (1, 5, 10, 19, 100)}},
        "ablations": ablations,
        "submission_counts": np.bincount(predictions, minlength=2).tolist(),
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"winner": winner, "validation": model_scores[winner], "test": test_metrics},
                     ensure_ascii=False))


def main():
    with threadpool_limits(limits=1):
        run()


if __name__ == "__main__":
    main()


# Итог по варианту 5.
# Validation accuracy / F1: kNN uniform 0.8077 / 0.8883, kNN distance
# 0.8205 / 0.8945, фиксированный Парзен 0.8077 / 0.8787, адаптивный
# Парзен 0.8120 / 0.8854, потенциалы 0.8120 / 0.8804, логистическая
# регрессия L2 0.8120 / 0.8860, Annoy (3 дерева) 0.8248 / 0.8978.
# LOO при L1 выбрал k=18 для kNN, h=0.05 и k=15 для двух режимов Парзена
# с quartic, gamma=0.01 для L2. На validation веса 1/d оказались лучшими
# для собственного kNN при k=18, а для потенциалов лучшее h=1.05.
# Долю пустых окон следует учитывать вместе с LOO accuracy: фиксированный
# Парзен часто переходит к 1NN, а адаптивное окно реже требует такого перехода.
# При росте n_trees с 1 до 36 recall@9 вырос с 0.77 до 0.96, поиск
# замедлился. По accuracy и F1 для итоговой модели выбраны 3 дерева.
# Исключение house сильнее всего снижало accuracy победителя (−2.99 п. п.).
# One-Hot для house и qcut для popularity дали более высокую accuracy
# при тех же настройках, чем порядковый код house и исходный popularity.
# Локальные методы выигрывают при однородных окрестностях, L2 помогает
# при разреженных признаках и слабой локальной компактности классов.
# Пустые окна обработаны переходом к 1NN, неизвестные категории — нулевым
# блоком One-Hot. Основной запрос для ANN — Sargon Botley. Для Сансы,
# присутствующей во внешних данных, выполнен отдельный поиск.
# На Windows использован готовый пакет Annoy из conda-forge.
# Итоговый Annoy обучен на всех 1557 размеченных строках. На внутреннем
# test до переобучения результат составил 0.8162 accuracy и 0.8906 F1.
