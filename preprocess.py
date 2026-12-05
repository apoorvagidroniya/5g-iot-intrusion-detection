"""
Preprocessing and feature engineering.

Steps (all fitted on the training data only, to avoid data leakage):
  1. clean   : remove infinite values, duplicates and constant columns
  2. encode  : text columns (protocol, service, state ...) -> integer codes
  3. scale   : Min-Max scaling to [0, 1]
  4. select  : keep the k most informative features (mutual information)
  5. reduce  : optional PCA
"""
from functools import partial

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, mutual_info_classif
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, OrdinalEncoder

TARGETS = ["label", "attack_cat", "split"]


def clean(df):
    df = df.replace([np.inf, -np.inf], np.nan)
    before = len(df)
    df = df.drop_duplicates()
    print(f"Removed {before - len(df):,} duplicate rows")
    return df.reset_index(drop=True)


def make_target(df, task, min_class_size=20):
    """task = 'binary' (normal vs attack) or 'multi' (attack type)."""
    if task == "binary":
        y = df["label"].values.astype(int)
        return df, y, ["Normal", "Attack"], 0
    counts = df["attack_cat"].value_counts()
    rare = counts[counts < min_class_size].index
    if len(rare):
        print(f"Dropping very rare classes (< {min_class_size} rows): {list(rare)}")
        df = df[~df["attack_cat"].isin(rare)].reset_index(drop=True)
    enc = LabelEncoder()
    y = enc.fit_transform(df["attack_cat"])
    names = list(enc.classes_)
    return df, y, names, names.index("Normal")


def sample(df, n, seed=42):
    """Stratified down-sampling so big datasets fit in memory (e.g. Colab)."""
    if n is None or n <= 0 or len(df) <= n:
        return df
    # keep every class: stratify on attack type, but classes with 1 row can't be stratified
    counts = df["attack_cat"].value_counts()
    strat = df["attack_cat"].where(df["attack_cat"].map(counts) > 1, "_rare")
    out, _ = train_test_split(df, train_size=n, stratify=strat, random_state=seed)
    print(f"Sampled {len(out):,} of {len(df):,} rows (stratified)")
    return out.reset_index(drop=True)


def split(df, y, test_size=0.3, seed=42):
    """Use the official train/test split if present (UNSW-NB15), else a stratified split."""
    if "split" in df.columns and set(df["split"].dropna()) == {"train", "test"}:
        tr = (df["split"] == "train").values
        print("Using the official training-set / testing-set split")
        return df[tr], df[~tr], y[tr], y[~tr]
    return train_test_split(df, y, test_size=test_size, stratify=y, random_state=seed)


class Preprocessor:
    def __init__(self, k_features=30, pca_components=0, seed=42):
        self.k = k_features
        self.pca_n = pca_components
        self.seed = seed

    def fit_transform(self, X, y):
        X = X.drop(columns=[c for c in TARGETS if c in X.columns])
        self.cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
        self.num_cols = [c for c in X.columns if c not in self.cat_cols]

        self.enc = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
        if self.cat_cols:
            self.enc.fit(X[self.cat_cols].fillna("NA").astype(str))
        self.medians = X[self.num_cols].median()

        Xn = self._encode(X)
        keep = Xn.std(axis=0) > 0                       # drop constant columns
        self.columns = Xn.columns[keep]
        Xn = Xn[self.columns]

        self.scaler = MinMaxScaler().fit(Xn)
        Xs = self.scaler.transform(Xn)

        k = min(self.k, Xs.shape[1]) if self.k else Xs.shape[1]
        n_mi = min(len(Xs), 50_000)                    # MI on a subset is enough and much faster
        idx = np.random.RandomState(self.seed).choice(len(Xs), n_mi, replace=False)
        self.selector = SelectKBest(partial(mutual_info_classif, random_state=self.seed),
                                    k=k).fit(Xs[idx], y[idx])
        Xs = self.selector.transform(Xs)
        self.selected = list(self.columns[self.selector.get_support()])
        print(f"Selected {len(self.selected)} features by mutual information:")
        print("  " + ", ".join(self.selected))

        self.pca = None
        if self.pca_n:
            self.pca = PCA(n_components=self.pca_n, random_state=self.seed).fit(Xs)
            Xs = self.pca.transform(Xs)
            print(f"PCA: {self.pca_n} components keep "
                  f"{self.pca.explained_variance_ratio_.sum():.1%} of the variance")
        return Xs.astype(np.float32)

    def transform(self, X):
        X = X.drop(columns=[c for c in TARGETS if c in X.columns])
        Xn = self._encode(X)[self.columns]
        Xs = np.clip(self.scaler.transform(Xn), 0, 1)   # unseen extreme values
        Xs = self.selector.transform(Xs)
        if self.pca is not None:
            Xs = self.pca.transform(Xs)
        return Xs.astype(np.float32)

    def _encode(self, X):
        num = X[self.num_cols].apply(pd.to_numeric, errors="coerce")
        num = num.fillna(self.medians).fillna(0)
        if self.cat_cols:
            cat = self.enc.transform(X[self.cat_cols].fillna("NA").astype(str))
            cat = pd.DataFrame(cat, columns=self.cat_cols, index=X.index)
            num = pd.concat([num, cat], axis=1)
        return num
