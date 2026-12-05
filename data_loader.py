"""
Loaders for the three intrusion detection datasets used in this project.

Each loader returns a pandas DataFrame with:
  * feature columns
  * 'label'      -> 0 = normal / benign, 1 = attack
  * 'attack_cat' -> text name of the class ('Normal' for benign traffic)

Supported datasets
  unsw    : UNSW-NB15 (training-set / testing-set CSV files)
  cicids  : CICIDS2017 (MachineLearningCVE CSV files)
  iot23   : IoT-23 (Zeek conn.log.labeled files, or CSV exports of them)
"""
import glob
import os

import numpy as np
import pandas as pd

NORMAL = "Normal"


def _files(path, patterns):
    """Return a list of files: either the single file given, or matches inside a folder."""
    if os.path.isfile(path):
        return [path]
    found = []
    for p in patterns:
        found += glob.glob(os.path.join(path, "**", p), recursive=True)
    found = sorted(set(found))
    if not found:
        raise FileNotFoundError(f"No data files matching {patterns} found in {path}")
    return found


# --------------------------------------------------------------------- UNSW-NB15
def load_unsw(path):
    """UNSW-NB15. If the folder holds the official 'training-set' and 'testing-set'
    files, a column 'split' is added so train.py can use the official split."""
    files = _files(path, ["*.csv"])
    # The download also has raw files without headers and feature lists: prefer the
    # official training-set / testing-set files when they are there.
    official = [f for f in files if "training-set" in f.lower() or "testing-set" in f.lower()]
    frames = []
    for f in official or files:
        df = pd.read_csv(f, low_memory=False)
        name = os.path.basename(f).lower()
        if "training" in name:
            df["split"] = "train"
        elif "testing" in name:
            df["split"] = "test"
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip().lower() for c in df.columns]

    df = df.drop(columns=[c for c in ["id"] if c in df.columns])
    df["attack_cat"] = df["attack_cat"].fillna(NORMAL).astype(str).str.strip()
    df.loc[df["attack_cat"].isin(["", "-"]), "attack_cat"] = NORMAL
    df["label"] = df["label"].astype(int)
    return df


# -------------------------------------------------------------------- CICIDS2017
def load_cicids(path):
    frames = [pd.read_csv(f, low_memory=False, encoding="latin-1")
              for f in _files(path, ["*.csv"])]
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]

    # Some versions contain identifier columns; they would leak the answer.
    drop = ["Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp"]
    df = df.drop(columns=[c for c in drop if c in df.columns])
    df = df.dropna(subset=["Label"])

    lab = df.pop("Label").astype(str).str.strip()
    # The web-attack names contain an odd character in the original files.
    lab = lab.str.replace("\x96", "-", regex=False).str.replace("\ufffd", "-", regex=False)
    df["attack_cat"] = np.where(lab.str.upper() == "BENIGN", NORMAL, lab)
    df["label"] = (df["attack_cat"] != NORMAL).astype(int)
    return df


# ------------------------------------------------------------------------ IoT-23
IOT23_DROP = ["ts", "uid", "id.orig_h", "id.orig_p", "id.resp_h",
              "local_orig", "local_resp", "tunnel_parents"]


def _read_zeek(f):
    """Read a Zeek conn.log.labeled file. In IoT-23 the last three fields
    (tunnel_parents, label, detailed-label) are separated by spaces, not tabs."""
    fields = None
    with open(f, "r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#fields"):
                fields = line.rstrip("\n").split("\t")[1:]
                break
    if fields is None:
        raise ValueError(f"{f} does not look like a Zeek log (no #fields line)")
    expanded = []
    for name in fields:
        expanded += name.split()           # splits 'tunnel_parents   label   detailed-label'
    rows = []
    with open(f, "r", errors="ignore") as fh:
        for line in fh:
            if line.startswith("#"):
                continue
            parts = line.rstrip("\n").split("\t")
            parts = parts[:-1] + parts[-1].split()
            if len(parts) == len(expanded):
                rows.append(parts)
    return pd.DataFrame(rows, columns=expanded)


def load_iot23(path):
    frames = []
    for f in _files(path, ["*.labeled", "*.csv"]):
        if f.endswith(".csv"):
            frames.append(pd.read_csv(f, low_memory=False))
        else:
            frames.append(_read_zeek(f))
    df = pd.concat(frames, ignore_index=True)
    df.columns = [c.strip() for c in df.columns]
    df = df.replace("-", np.nan)

    detailed = df.pop("detailed-label") if "detailed-label" in df.columns else None
    lab = df.pop("label").astype(str).str.strip().str.lower()
    df["label"] = (lab == "malicious").astype(int)
    if detailed is not None:
        cat = detailed.fillna("Malicious").astype(str).str.strip()
        df["attack_cat"] = np.where(df["label"] == 0, NORMAL, cat)
    else:
        df["attack_cat"] = np.where(df["label"] == 0, NORMAL, "Malicious")

    df = df.drop(columns=[c for c in IOT23_DROP if c in df.columns])
    for c in ["duration", "orig_bytes", "resp_bytes", "missed_bytes", "orig_pkts",
              "orig_ip_bytes", "resp_pkts", "resp_ip_bytes", "id.resp_p"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


LOADERS = {"unsw": load_unsw, "cicids": load_cicids, "iot23": load_iot23}


def load_dataset(name, path):
    if name not in LOADERS:
        raise ValueError(f"Unknown dataset '{name}'. Choose from {list(LOADERS)}")
    df = LOADERS[name](path)
    print(f"Loaded {name}: {len(df):,} rows, {df.shape[1] - 2} columns")
    print(df["attack_cat"].value_counts().to_string())
    return df
