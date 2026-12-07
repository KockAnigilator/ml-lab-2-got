"""Подготовка признаков GoT без использования меток и тестовой выборки."""

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


ROOT = Path(__file__).resolve().parent
SOURCE = "https://raw.githubusercontent.com/EvADarya/Data_processing-DLS-/refs/heads/main/"
NUMERIC = ["age", "dateOfBirth", "numDeadRelations"]
BINARY = ["male", "book1", "book2", "book3", "book4", "book5", "isMarried", "isNoble"]
RELATIONS = ["isAliveMother", "isAliveFather", "isAliveHeir", "isAliveSpouse"]


def load_data():
    folder = ROOT / "data"
    folder.mkdir(exist_ok=True)
    frames = []
    for split in ("train", "test"):
        path = folder / f"game_of_thrones_{split}.csv"
        if not path.exists():
            temporary = path.with_suffix(".download")
            urlretrieve(SOURCE + path.name, temporary)
            temporary.replace(path)
        frames.append(pd.read_csv(path))
    return frames


def feature_frame(frame):
    features = frame[NUMERIC + BINARY + RELATIONS + ["popularity", "culture", "house"]].copy()
    features["culture"] = features["culture"].str.strip().str.lower().fillna("culture_no_data")
    features["house"] = features["house"].str.strip().fillna("house_no_data")
    return features


class Preprocessor:
    def __init__(self, *, drop=(), culture_mode="top10", house_mode="onehot",
                 popularity_mode="qcut", bins=10):
        self.drop = drop
        self.culture_mode = culture_mode
        self.house_mode = house_mode
        self.popularity_mode = popularity_mode
        self.bins = bins

    def _categories(self, frame):
        result = frame.copy()
        if self.culture_mode == "top10":
            culture = result["culture"]
            known = culture.isin(self.cultures) | culture.eq("culture_no_data")
            result["culture"] = culture.where(known, "other")
        pop = result["popularity"].fillna(self.pop_median)
        if self.popularity_mode == "qcut":
            result["popularity"] = np.searchsorted(self.edges, pop, side="left").astype(str)
        elif self.popularity_mode == "log":
            result["popularity"] = np.log10(pop * 100 + 1)
        else:
            result["popularity"] = pop
        return result

    def fit(self, frame):
        counts = frame.loc[frame["culture"] != "culture_no_data", "culture"].value_counts()
        self.cultures = counts.sort_index().sort_values(ascending=False, kind="stable").head(10).index
        self.pop_median = frame["popularity"].median()
        _, edges = pd.qcut(frame["popularity"].fillna(self.pop_median),
                           self.bins, retbins=True, duplicates="drop")
        self.edges = edges[1:-1]
        numeric = NUMERIC + (["popularity"] if self.popularity_mode != "qcut" else [])
        categories = ["culture"] + (["popularity"] if self.popularity_mode == "qcut" else [])
        if self.house_mode == "onehot":
            categories.append("house")
        transformers = [
            ("numeric", make_pipeline(SimpleImputer(strategy="median", add_indicator=True),
                                      StandardScaler()), numeric),
            ("binary", SimpleImputer(strategy="most_frequent"), BINARY),
            ("relations", SimpleImputer(strategy="constant", fill_value=-1), RELATIONS),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
        ]
        if self.house_mode == "ordinal":
            ordinal = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
            transformers.append(("ordinal", make_pipeline(ordinal, StandardScaler()), ["house"]))
        selected = [(name, transformer, [col for col in columns if col not in self.drop])
                    for name, transformer, columns in transformers]
        self.encoder = ColumnTransformer([(n, t, cols) for n, t, cols in selected if cols])
        self.encoder.fit(self._categories(frame))
        return self

    def transform(self, frame):
        return np.ascontiguousarray(self.encoder.transform(self._categories(frame)))
