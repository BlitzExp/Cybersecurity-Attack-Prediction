> Historical evaluation notes. See the [revised paper](../Article.tex) and [reproduction guide](../README.md) for the corrected experiment.

# Multi-View Stacking Ensemble IDS — Full Code Analysis

---

## What This System Does

This is a **multi-view stacking ensemble Intrusion Detection System (IDS)** for network traffic classification. It reads raw CSV packet-capture files, assigns attack labels based on filenames, trains a two-level ensemble, and wraps every prediction in a **conformal prediction framework** to quantify uncertainty.

**Classes detected:** Benign, DDoS, DoS, MITM, MQTT, Recon

---

## Architecture Overview

```
Raw CSV traffic data
        │
        ▼
Multi-view column split
  ┌──────┬──────┬────────┬─────┬────────┐
  │Tiempo│Volumen│ Flags │ Red │ Otros  │
  └──────┴──────┴────────┴─────┴────────┘
     │       │       │      │      │
    XGB     XGB     XGB    XGB    XGB    ← Level 1 base models
     │       │       │      │      │
     └───────┴───────┴──────┴──────┘
                     │
          OOF cross-fitting (4-fold)
          → unbiased probabilities
                     │
         Stacked meta-features matrix
         (5 views × n_classes columns)
                     │
        Logistic Regression metamodel   ← Level 2
                     │
      Conformal calibrator (crepes)
      non-conformity scores on fold 5
                     │
        Prediction set + uncertainty
    🟢 certain · 🟡 ambiguous · 🔴 OOD
```

---

## Section-by-Section Breakdown

### 1. Data Loading and Label Assignment

```python
for archivo in archivos:
    nombre_archivo = os.path.basename(archivo).lower()
    if "benign" in nombre_archivo:
        etiqueta_texto = "Benign"
    elif "mqtt" in nombre_archivo:
        ...
```

Labels are assigned by inspecting the filename (e.g. `benign_traffic.csv` → `"Benign"`). Files with unrecognized names are silently skipped (`"Desconocido"` guard). All frames are concatenated into a single master DataFrame.

---

### 2. Column Cleaning and Leakage Prevention

```python
columnas_basura = ["Timestamp", "Flow ID", "Src IP", "Dst IP", ...]
columnas_texto = df_master.select_dtypes(include=["object", "string"]).columns
```

- **Identifier columns** (`Src IP`, `Flow ID`, etc.) are dropped — they would cause direct data leakage since they can uniquely identify a flow and its label.
- **All remaining text columns** are also dropped, then forced to numeric with `pd.to_numeric(errors='coerce')`.
- Missing values are filled with `0` rather than the mean/median, which is fast but conservative.

The target `y` is encoded with `LabelEncoder` and a reverse mapping (`diccionario_inverso`) is kept for human-readable output.

---

### 3. Multi-View Feature Split

Features are partitioned into **five non-overlapping views**, each representing a different semantic group of network features:

| View | Keywords matched | Captures |
|---|---|---|
| **Tiempo** | `iat`, `duration`, `active`, `idle`, `time` | Timing / inter-arrival |
| **Volumen** | `length`, `byte`, `size`, `packet` | Packet sizes and counts |
| **Flags** | `flag`, `syn`, `ack`, `fin`, `rst`, `psh`, `urg`, `ece`, `cwr` | TCP control flags |
| **Red** | `port`, `proto`, `ttl`, `window`, `header`, `flow`, `subflow` | Network/protocol layer |
| **Otros** | Everything not matched above | Residual features |

The assignment is strict — each column appears in exactly one view, enforced by the sequential `c not in vista_X` guards. This prevents redundant information from inflating the stacking signal.

**Why multi-view?** Different attack types leave distinct signatures across feature groups. A DoS attack dominates the Volumen and Tiempo views; a MITM attack may be more visible in the Flags and Red views. Training separate models per view lets the metamodel learn *which views are informative for which class*.

---

### 4. Stratified Train/Test Split

```python
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X, y, test_size=0.20, stratify=y, random_state=42
)
```

`stratify=y` ensures every class appears in both train and test at the same proportion as the full dataset. This is critical because the dataset is concatenated from separate files — without shuffling and stratification, all samples of one class could end up entirely in train or test.

Indices are reset after splitting to prevent integer-index mismatches in the OOF cross-fitting loops.

---

### 5. Why Out-of-Fold (OOF) Cross-Fitting?

This is the most critical design decision in the entire pipeline. The system is a **two-level stacking ensemble**:

- **Level 1** — five XGBoost models, one per view
- **Level 2** — a Logistic Regression metamodel that combines Level 1 outputs

#### The problem without OOF

If you train Level 1 on the *same* data you use to generate its predictions for training Level 2, those predictions are **catastrophically overfit**. The XGBoost models saw the training labels, so their probability outputs on training samples are near-perfect — not because the features generalize, but because they memorized the answers. The metamodel then trains on this corrupted signal and learns nothing meaningful.

#### How OOF cross-fitting solves it

For each of the 4 OOF folds:
1. Train the base model on the other 3 folds
2. Predict on the held-out fold
3. Since the model never saw those samples, predictions are **honest**

Across all 4 folds, every training sample gets a legitimate, unbiased prediction. The metamodel trains on this full honest signal — no leakage.

```
X_oof (folds 0–3)
 ┌──────────────────────────────────────────┐
 │  Fold 0  │  Fold 1  │  Fold 2  │  Fold 3 │
 └──────────────────────────────────────────┘
   Train on folds 1,2,3 → predict fold 0
   Train on folds 0,2,3 → predict fold 1
   Train on folds 0,1,3 → predict fold 2
   Train on folds 0,1,2 → predict fold 3
                     ↓
          Full meta-features matrix (no leakage)
```

After OOF, a **final base model** is trained on all of `X_oof` for use at inference time.

#### Data role separation

| Split | Rows | Purpose |
|---|---|---|
| `X_oof` | folds 0–3 (80% of train) | Base model training + meta-feature generation |
| `X_calib` | fold 4 (20% of train) | Conformal calibrator fitting |
| `X_test` | 20% of full dataset | Final evaluation — never touched during training |

---

### 6. XGBoost Base Models

```python
modelo_fold = xgb.XGBClassifier(
    objective="multi:softprob",
    tree_method="hist",
    random_state=42,
    eval_metric="mlogloss",
    **best_params,
)
modelo_fold.fit(..., sample_weight=pesos_fold)
```

- `multi:softprob` outputs a full probability distribution over all classes (not just the predicted class), which is exactly what the metamodel needs as input.
- `tree_method="hist"` uses histogram-based splitting — significantly faster on large tabular datasets.
- `sample_weight` from `compute_sample_weight("balanced")` corrects for class imbalance by upweighting rare attack classes during training.
- `best_params` is intentionally left empty (the `RandomizedSearchCV` block is commented out) to save time. The commented block is production-ready for enabling hyperparameter tuning.

---

### 7. Logistic Regression Metamodel

```python
metamodelo = LogisticRegression(
    max_iter=2000, random_state=42, class_weight="balanced"
)
metamodelo.fit(oof_meta_features, y_oof)
```

The metamodel receives a matrix of shape `(n_train_samples, n_classes × n_views)` — e.g. 6 classes × 5 views = 30 columns. It learns a linear combination over all view-class probabilities.

Logistic Regression is deliberately chosen here over a second XGBoost because:
- It is fast and interpretable
- Its coefficients directly show which view/class probability is most influential
- It is less likely to overfit the meta-features even without further regularization tuning

---

### 8. Conformal Prediction (crepes)

#### What conformal prediction provides

Standard classifiers output a single predicted class and a softmax probability. The probability is often **poorly calibrated** — a model saying "95% DDoS" may be right only 70% of the time. Conformal prediction provides a **set-valued prediction** with a formal coverage guarantee:

> The true class is included in the prediction set at least `1 - α` of the time (e.g. 95%), *regardless of the underlying model or data distribution*, as long as the calibration set is exchangeable with test data.

#### Non-conformity scores

```python
prob_clase_correcta = probs_calib[np.arange(n_calib), y_calib.values]
alphas_calibracion = 1 - prob_clase_correcta
```

The non-conformity score for a sample is `1 - p(true class)`. A low score means the model was confident and correct. A high score means it was uncertain or wrong. The calibrator stores the empirical distribution of these scores on the held-out fold.

At inference, a class `k` is included in the prediction set if its non-conformity score is no more extreme than the `α`-quantile of the calibration scores.

---

### 9. Why the Top-1 Fallback?

An empty prediction set is theoretically valid — it signals an **out-of-distribution (OOD) or anomalous** flow. But operationally, an IDS cannot respond to "we don't know." The adaptive policy handles this in three stages:

#### Stage 1 — Confidence ladder

```python
CONFIDENCE_LADDER = [0.95, 0.92, 0.90]
```

If the set is empty at 95%, try 92%, then 90%. Relaxing confidence shrinks the non-conformity threshold, allowing more classes into the set. Most near-boundary samples resolve at this stage.

#### Stage 2 — Top-1 fallback with probability gate

```python
FALLBACK_MIN_PROBA = 0.55
```

If the set is still empty after all confidence levels, take the metamodel's top-1 predicted class — but **only if its probability is ≥ 55%**. This gate prevents the fallback from firing when the model is genuinely confused (e.g. near-uniform 20%/20%/20%/20%/20% distribution). In that case, the sample is correctly left as a true anomaly.

#### Stage 3 — OOD flag

Samples that remain empty after Stage 2 are flagged `[ROJO]` (red) and treated as unknown/anomalous traffic.

#### Decision output states

| State | Condition | Action |
|---|---|---|
| 🟢 VERDE | Prediction set size = 1 | High confidence, single class |
| 🟡 AMARILLO | Set size > 1 | Uncertain, analyst review |
| 🟡 AMARILLO | Fallback top-1 fired | Forced prediction, lower trust |
| 🔴 ROJO | Set empty after fallback | True anomaly / OOD |

---

### 10. Conformal Efficiency Metrics

Beyond standard accuracy, the code reports conformal-specific metrics from Vovk et al.:

| Metric | Formula | Meaning |
|---|---|---|
| **Empirical coverage** | `mean(true class ∈ set)` | Must be ≥ confidence level (e.g. 95%) |
| **Criterion N** | `mean(set size)` | Average labels per prediction; 1.0 = perfect |
| **Criterion M** | `mean(set size > 1) × 100` | % of ambiguous predictions |
| **Criterion E** | `mean(max(set size - 1, 0))` | Average excess labels beyond the true one |
| **Exact sets** | `mean(set size == 1) × 100` | % of high-confidence, single-class predictions |
| **Empty sets** | `mean(set size == 0) × 100` | % of OOD / anomalous flows |

A well-calibrated conformal classifier achieves empirical coverage ≥ 95% while keeping N close to 1 and E close to 0.

---

### 11. Production Export

```python
cerebro_crepes = {
    "label_encoder": le,
    "vistas_columnas": vistas,
    "modelos_base": modelos_base,
    "metamodelo": metamodelo,
    "calibrador_conforme": cc,
    "best_xgb_params": best_params,
}
joblib.dump(cerebro_crepes, "ids_crepes_multivista_v2.joblib")
```

Everything needed for inference is bundled into a single `joblib` artifact: the label encoder, view column definitions, all five final base models, the metamodel, and the conformal calibrator. Loading this file is sufficient to run `analizar_nuevo_flujo()` on any new network flow.

---

## Design Strengths

- **No leakage** — three strictly separated data roles (OOF / calibration / test)
- **Class imbalance handled** — `sample_weight="balanced"` at both Level 1 and Level 2
- **Uncertainty quantification** — conformal sets provide formal coverage guarantees, not just point estimates
- **Operational fallback** — the adaptive policy gracefully degrades from certain → uncertain → forced → anomaly rather than crashing on edge cases
- **Modular views** — adding a new feature group requires only adding an entry to `vistas`; the rest of the pipeline adapts automatically

## Potential Improvements

- **Enable RandomizedSearchCV** — the hyperparameter search block is commented out; enabling it would likely improve base model performance at the cost of training time
- **Temporal ordering** — `shuffle=False` in `StratifiedKFold` is used to "respect temporal order," but the data was already shuffled by `train_test_split`. True temporal validation would require sorting by timestamp before splitting
- **Calibration with class balance** — the `crepes` API does not accept `sample_weight` in `fit()`, so the conformal calibration is not class-balanced; minority classes may have slightly miscalibrated coverage
- **fillna(0)** — replacing all NaN with zero may distort distributions for features where 0 is a meaningful value; median or model-based imputation would be more principled
