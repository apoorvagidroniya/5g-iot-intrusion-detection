"""
Train and compare intrusion detection models on one dataset.

Example:
  python train.py --dataset unsw --data data/UNSW-NB15 --task binary
  python train.py --dataset cicids --data data/CICIDS2017 --task multi --sample 500000
  python train.py --dataset iot23 --data data/IoT-23 --models rf gb cnnlstm
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

import evaluate
import ml_models
from data_loader import load_dataset
from preprocess import Preprocessor, clean, make_target, sample, split

ML = ["rf", "gb", "svm"]
DL = ["cnn", "lstm", "cnnlstm"]
NAMES = {"rf": "Random Forest", "gb": "Gradient Boosting", "svm": "SVM",
         "cnn": "CNN", "lstm": "LSTM", "cnnlstm": "CNN-LSTM"}
METRICS = ["accuracy", "precision", "recall", "f1", "detection_rate", "false_alarm_rate"]


def parse_args():
    p = argparse.ArgumentParser(description="5G/IoT intrusion detection: ML vs DL")
    p.add_argument("--dataset", required=True, choices=["unsw", "cicids", "iot23"])
    p.add_argument("--data", required=True, help="CSV/log file or folder with the dataset")
    p.add_argument("--task", default="binary", choices=["binary", "multi"],
                   help="binary = normal vs attack, multi = attack type")
    p.add_argument("--models", nargs="+", default=ML + DL, choices=ML + DL)
    p.add_argument("--k", type=int, default=30, help="features kept by mutual information")
    p.add_argument("--pca", type=int, default=0, help="PCA components (0 = no PCA)")
    p.add_argument("--sample", type=int, default=500_000,
                   help="max rows to use, stratified (0 = all rows)")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="results")
    return p.parse_args()


def main():
    a = parse_args()
    run = f"{a.dataset}_{a.task}"
    out = os.path.join(a.out, run)
    os.makedirs(out, exist_ok=True)

    # 1. data
    df = clean(load_dataset(a.dataset, a.data))
    df = sample(df, a.sample, a.seed)
    df, y, classes, normal_idx = make_target(df, a.task)
    X_tr, X_te, y_tr, y_te = split(df, y, seed=a.seed)

    # 2. preprocessing (fit on training data only)
    prep = Preprocessor(k_features=a.k, pca_components=a.pca, seed=a.seed)
    X_tr = prep.fit_transform(X_tr, y_tr)
    X_te = prep.transform(X_te)
    joblib.dump(prep, os.path.join(out, "preprocessor.joblib"))
    print(f"Train {X_tr.shape}, test {X_te.shape}, classes: {classes}")

    # validation set for early stopping of the DL models
    X_fit, X_val, y_fit, y_val = train_test_split(
        X_tr, y_tr, test_size=0.1, stratify=y_tr, random_state=a.seed)

    # 3. train and evaluate each model
    results, reports = {}, []
    for m in a.models:
        print(f"\n=== {NAMES[m]} ===")
        t0 = time.time()
        if m in ML:
            model = ml_models.fit(m, X_tr, y_tr, seed=a.seed)
            joblib.dump(model, os.path.join(out, f"{m}.joblib"))
            imp = ml_models.feature_importance(model, prep.selected if not a.pca else
                                               [f"PC{i+1}" for i in range(a.pca)])
            if imp:
                pd.DataFrame(imp, columns=["feature", "importance"]).to_csv(
                    os.path.join(out, f"{m}_feature_importance.csv"), index=False)
        else:
            from dl_models import TorchClassifier          # imported only when needed
            model = TorchClassifier(m, epochs=a.epochs, batch_size=a.batch, seed=a.seed)
            model.fit(X_fit, y_fit, X_val, y_val)
            model.save(os.path.join(out, f"{m}.pt"))
        train_time = time.time() - t0

        t0 = time.time()
        pred = model.predict(X_te)
        infer_ms = (time.time() - t0) / len(X_te) * 1000

        r = evaluate.compute(y_te, pred, normal_idx, binary=(a.task == "binary"))
        r.update(train_time_s=train_time, inference_ms_per_flow=infer_ms)
        results[NAMES[m]] = r
        print("  " + "  ".join(f"{k}={v:.4f}" for k, v in r.items()))

        rep = evaluate.report(y_te, pred, classes)
        reports.append(f"=== {NAMES[m]} ===\n{rep}")
        evaluate.plot_confusion(y_te, pred, classes, f"{NAMES[m]} - {run}",
                                os.path.join(out, f"confusion_{m}.png"))

    # 4. save the comparison
    table = pd.DataFrame(results).T
    table.to_csv(os.path.join(out, "results.csv"))
    with open(os.path.join(out, "classification_reports.txt"), "w") as f:
        f.write("\n\n".join(reports))
    with open(os.path.join(out, "config.json"), "w") as f:
        json.dump({**vars(a), "classes": classes,
                   "selected_features": prep.selected}, f, indent=2)
    evaluate.plot_comparison(results, METRICS, os.path.join(out, "comparison.png"),
                             f"Model comparison - {run}")

    print("\n" + table.round(4).to_string())
    print(f"\nEverything saved in {out}/")
    print("\nMarkdown table for the README:\n")
    print(to_markdown(table))


def to_markdown(table):
    cols = ["accuracy", "precision", "recall", "f1", "false_alarm_rate"]
    lines = ["| Model | Accuracy | Precision | Recall | F1 | False-alarm rate |",
             "|---|---|---|---|---|---|"]
    for name, row in table.iterrows():
        lines.append(f"| {name} | " + " | ".join(f"{row[c]:.4f}" for c in cols) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    main()
