# AI-Based Intrusion Detection System for 5G/IoT Networks

Machine-learning and deep-learning intrusion detection for 5G and IoT traffic. The project compares classical models (**Random Forest, Gradient Boosting, SVM**) with deep-learning models (**1D-CNN, LSTM, hybrid CNN–LSTM**) on three public datasets: **UNSW-NB15, CICIDS2017 and IoT-23**.

> M.Tech dissertation, Communication Systems, Jabalpur Engineering College · **Status: in progress**

## Overview

5G and IoT networks connect huge numbers of low-power devices, which makes them a target for DDoS, botnet, brute-force and scanning attacks. Signature-based intrusion detection misses new attacks, so this project trains models that learn what normal and malicious traffic looks like from flow features.

Goals:
- Detect attacks with high accuracy and a **low false-alarm rate**
- Classify the **type** of attack (multi-class)
- Compare classical ML with deep learning on the same pipeline
- Later: test on simulated 5G traffic from NS-3 (5G NR) and Open5GS, including control-plane signalling attacks

## Pipeline

1. **Cleaning:** remove infinite values and duplicates
2. **Encoding:** protocol, service and state text → numbers
3. **Scaling:** Min-Max to [0, 1]
4. **Feature selection:** top-k features by mutual information, optional PCA
5. **Models:** Random Forest · Gradient Boosting · SVM vs CNN · LSTM · CNN–LSTM
6. **Evaluation:** accuracy · precision · recall · F1 · detection rate · false-alarm rate

All preprocessing is fitted on the training data only, so no information from the test set leaks into training.

## Datasets

| Dataset | Traffic | Download |
|---|---|---|
| UNSW-NB15 | Modern normal traffic + 9 attack types | [UNSW Canberra](https://research.unsw.edu.au/projects/unsw-nb15-dataset) |
| CICIDS2017 | DDoS, DoS, PortScan, botnet, brute force, web attacks | [Canadian Institute for Cybersecurity](https://www.unb.ca/cic/datasets/ids-2017.html) |
| IoT-23 | Real IoT malware captures (Mirai, Okiru, Torii …) | [Stratosphere Lab](https://www.stratosphereips.org/datasets-iot23) |

The datasets are not included in this repo because of their size. Download them and point `--data` at the folder.

## Models

| Model | Idea |
|---|---|
| Random Forest | Ensemble of decision trees, class-balanced |
| Gradient Boosting | Histogram-based boosting (same family as XGBoost/LightGBM) |
| SVM | RBF-kernel SVM (trained on a stratified subset for speed) |
| 1D-CNN | Learns local patterns between neighbouring features |
| LSTM | Reads the feature vector as a sequence with memory |
| CNN–LSTM | Convolutions extract patterns, LSTM models them as a sequence |

Deep-learning models use class-weighted loss for imbalanced attacks and early stopping on a validation set.

## Results

*Experiments in progress. This table will be filled in from `results/<dataset>_<task>/results.csv`.*

| Dataset | Model | Accuracy | Precision | Recall | F1 | False-alarm rate |
|---|---|---|---|---|---|---|
| UNSW-NB15 | – | – | – | – | – | – |
| CICIDS2017 | – | – | – | – | – | – |
| IoT-23 | – | – | – | – | – | – |

## How to run

**Easiest: Google Colab.** Open `IDS_Colab.ipynb` in Colab (works in a phone browser too) and run the cells from top to bottom.

**On a computer:**

```bash
git clone https://github.com/apoorvagidroniya/5g-iot-intrusion-detection.git
cd 5g-iot-intrusion-detection
pip install -r requirements.txt

# normal vs attack
python train.py --dataset unsw --data data/UNSW-NB15 --task binary

# attack type, on a 500k-row stratified sample
python train.py --dataset cicids --data data/CICIDS2017 --task multi --sample 500000

# only some models, with PCA
python train.py --dataset iot23 --data data/IoT-23 --models rf gb cnnlstm --pca 15
```

Each run saves to `results/<dataset>_<task>/`: `results.csv`, `comparison.png`, a confusion matrix per model, classification reports, feature importances and the trained models.

## Project structure

| File | What it does |
|---|---|
| `data_loader.py` | Loads UNSW-NB15, CICIDS2017 and IoT-23 into one common format |
| `preprocess.py` | Cleaning, encoding, scaling, mutual-information selection, PCA |
| `ml_models.py` | Random Forest, Gradient Boosting, SVM |
| `dl_models.py` | CNN, LSTM, CNN–LSTM in PyTorch |
| `evaluate.py` | Metrics (incl. false-alarm rate) and plots |
| `train.py` | Runs the full experiment from the command line |
| `IDS_Colab.ipynb` | Same pipeline as a Google Colab notebook |

## Roadmap

- [x] Data loaders for UNSW-NB15, CICIDS2017, IoT-23
- [x] Preprocessing and feature selection pipeline
- [x] ML baselines and DL models
- [ ] Full experiments on all three datasets
- [ ] Cross-dataset testing (train on one, test on another)
- [ ] 5G traffic simulation with NS-3 5G-LENA and Open5GS
- [ ] Explainability (SHAP) for the best model

## Author

**Apoorva Gidroniya** · M.Tech Communication Systems, Jabalpur Engineering College
[LinkedIn](https://www.linkedin.com/in/apoorva-gidroniya-b011a2347)

Dataset credit: UNSW-NB15 (Moustafa & Slay), CICIDS2017 (Sharafaldin et al., CIC), IoT-23 (Garcia, Parmisano & Erquiaga, Stratosphere Lab). Please cite the original papers when using them.
