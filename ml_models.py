"""Classical machine-learning baselines: Random Forest, Gradient Boosting and SVM."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.svm import SVC


def build(name, seed=42):
    if name == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1,
                                      class_weight="balanced_subsample", random_state=seed)
    if name == "gb":
        # Histogram-based gradient boosting: same idea as XGBoost/LightGBM, fast on big data
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                              early_stopping=True, random_state=seed)
    if name == "svm":
        return SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced",
                   random_state=seed)
    raise ValueError(name)


def fit(name, X, y, seed=42, svm_max_samples=20_000):
    model = build(name, seed)
    if name == "svm" and len(X) > svm_max_samples:
        # Kernel SVM training time grows roughly with n^2, so train on a stratified subset
        from sklearn.model_selection import train_test_split
        X, _, y, _ = train_test_split(X, y, train_size=svm_max_samples,
                                      stratify=y, random_state=seed)
        print(f"  SVM trained on a stratified subset of {svm_max_samples:,} rows")
    model.fit(X, y)
    return model


def feature_importance(model, feature_names, top=15):
    if not hasattr(model, "feature_importances_"):
        return None
    imp = model.feature_importances_
    order = np.argsort(imp)[::-1][:top]
    return [(feature_names[i], float(imp[i])) for i in order]
