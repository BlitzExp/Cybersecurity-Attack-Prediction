"""Run the revised IoMT experiments on disjoint original-flow partitions."""

import argparse
import hashlib
import json
import os
from importlib.metadata import version
from pathlib import Path
import platform
from time import monotonic

from imblearn.over_sampling import SMOTE
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from revision_data import CLASSES, bundled_archive, feature_views, load_dataset
from revision_metrics import evaluate

ROOT = Path(__file__).resolve().parents[1]
ALL_CLASSES = np.arange(len(CLASSES))


def split_data(y, groups, scenarios, config, seed, holdout):
    ids = np.arange(len(y), dtype=np.int32)
    if holdout:
        selected = set(config["holdouts"][holdout])
        names = [name for name, _ in scenarios]
        if not selected or not selected.issubset(names):
            raise ValueError(f"Unknown or empty scenario holdout: {selected}")
        held = np.isin(groups, [names.index(name) for name in selected])
        test, development = ids[held], ids[~held]
    else:
        development, test = train_test_split(
            ids, test_size=config["test_fraction"], stratify=y, random_state=seed,
        )
    train, calibration = train_test_split(
        development, test_size=config["calibration_fraction_of_development"],
        stratify=y[development], random_state=seed + 1000,
    )
    parts = [np.sort(index) for index in (train, calibration, test)]
    if not np.all(np.bincount(np.concatenate(parts), minlength=len(y)) == 1):
        raise RuntimeError("Original row IDs must occur in exactly one partition")
    if holdout and np.intersect1d(groups[test], groups[development]).size:
        raise RuntimeError("A held-out scenario entered development")
    for index in parts[:2]:
        if not np.array_equal(np.unique(y[index]), ALL_CLASSES):
            raise ValueError("Training and calibration must contain all six classes")
    return parts


def sample_training(x, y, index, strategy, max_neighbors, seed):
    x_fit, y_fit = x[index], y[index]
    counts = np.bincount(y_fit, minlength=len(CLASSES))
    targets = {
        CLASSES.index(name): target
        for name, target in strategy.items() if counts[CLASSES.index(name)] < target
    }
    if targets:
        neighbors = min(max_neighbors, min(counts[label] - 1 for label in targets))
        if neighbors < 1:
            raise ValueError("Each SMOTE target requires at least two original fitting rows")
        # SMOTE searches neighbors within each class. Restrict its input to target
        # classes to avoid copying millions of unchanged non-target rows.
        eligible = np.isin(y_fit, list(targets))
        if np.unique(y_fit[eligible]).size < 2:
            eligible = np.ones(len(y_fit), dtype=bool)
        smote = SMOTE(sampling_strategy=targets, k_neighbors=neighbors, random_state=seed)
        sample_x, sample_y = smote.fit_resample(x_fit[eligible], y_fit[eligible])
        originals = int(eligible.sum())
        x_fit = np.concatenate((x_fit, sample_x[originals:]))
        y_fit = np.concatenate((y_fit, sample_y[originals:]))
    return x_fit, y_fit


def fit_tree(x, y, weights, config, seed, jobs):
    classifier = XGBClassifier(
        objective="multi:softprob", eval_metric="mlogloss", n_jobs=jobs,
        random_state=seed, **config["xgboost"],
    )
    return classifier.fit(x, y, sample_weight=weights)


def weight_rows(labels, multipliers):
    factors = np.array([multipliers.get(name, 1) for name in CLASSES])
    return compute_sample_weight("balanced", labels) * factors[labels]


def fit_predict(x, y, train, evaluate_on, views, config, treatment, seed, jobs):
    n_classes = len(CLASSES)
    oof = np.full((len(train), len(views) * n_classes), np.nan, dtype=np.float32)
    validation_counts = np.zeros(len(train), dtype=np.uint8)
    splitter = StratifiedKFold(n_splits=config["oof_folds"], shuffle=True, random_state=seed)
    audit = []
    for fold, (fit, valid) in enumerate(splitter.split(train, y[train]), start=1):
        if np.intersect1d(train[fit], train[valid]).size:
            raise RuntimeError("An OOF fitting partition contains validation rows")
        x_fit, y_fit = sample_training(
            x, y, train[fit], treatment["smote"], config["smote_neighbors"], seed + fold,
        )
        weights = weight_rows(y_fit, treatment["multipliers"])
        audit.append({
            "original_fit_by_class": np.bincount(y[train[fit]], minlength=n_classes).tolist(),
            "fit_after_smote_by_class": np.bincount(y_fit, minlength=n_classes).tolist(),
            "original_validation_by_class": np.bincount(y[train[valid]], minlength=n_classes).tolist(),
        })
        for i, columns in enumerate(views.values()):
            model = fit_tree(x_fit[:, columns], y_fit, weights, config, seed + fold, jobs)
            oof[valid, i * n_classes:(i + 1) * n_classes] = model.predict_proba(
                x[np.ix_(train[valid], columns)]
            )
        validation_counts[valid] += 1
        print(f"  OOF fold {fold} complete", flush=True)
        del x_fit, y_fit, weights

    if not np.all(validation_counts == 1) or not np.isfinite(oof).all():
        raise RuntimeError("Every original training row needs one finite OOF prediction")
    meta = LogisticRegression(class_weight="balanced", max_iter=config["meta_max_iter"])
    meta.fit(oof, y[train])
    del oof
    if meta.n_iter_[0] >= config["meta_max_iter"]:
        raise RuntimeError("The stacking meta-model did not converge")

    x_fit, y_fit = sample_training(
        x, y, train, treatment["smote"], config["smote_neighbors"], seed,
    )
    weights = weight_rows(y_fit, treatment["multipliers"])
    final_meta_features = []
    for columns in views.values():
        model = fit_tree(x_fit[:, columns], y_fit, weights, config, seed, jobs)
        final_meta_features.append(model.predict_proba(x[np.ix_(evaluate_on, columns)]))
    stacking = meta.predict_proba(np.concatenate(final_meta_features, axis=1))
    baseline = fit_tree(x_fit, y_fit, weights, config, seed, jobs)
    xgboost = baseline.predict_proba(x[evaluate_on])
    return {"Stacking": stacking, "XGBoost": xgboost}, audit, np.bincount(y_fit).tolist()


def run(args):
    config = json.loads(args.config.read_text())
    archive = args.archive if args.archive is not None else bundled_archive(ROOT / "Dataset/datasetcleaned.zip")
    x, y, groups, dataset = load_dataset(archive, args.cache)
    if args.prepare_only:
        return
    scenarios = [(s["name"], s["class_id"]) for s in dataset["scenarios"]]
    views = feature_views(dataset["columns"])
    environment = {
        "platform": platform.platform(), "python": platform.python_version(),
        **{package: version(package) for package in
           ("numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "xgboost")},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    design = {
        "dataset": dataset, "config": config, "environment": environment,
        "views": {name: [dataset["columns"][i] for i in ind] for name, ind in views.items()},
        "xgboost_threads": args.jobs,
    }
    manifest = args.output / "manifest.json"
    if not manifest.exists():
        temporary_manifest = manifest.with_suffix(f".{os.getpid()}.tmp")
        temporary_manifest.write_text(json.dumps(design, indent=2) + "\n")
        try:
            os.link(temporary_manifest, manifest)
        except FileExistsError:
            pass
        finally:
            temporary_manifest.unlink()
    if json.loads(manifest.read_text()) != design:
        raise ValueError("Output directory belongs to a different experiment design or environment")

    protocols = []
    if args.protocol in ("all", "random"):
        protocols.extend(("random", None, seed, args.configuration or config["configurations"])
                         for seed in (args.seed or config["seeds"]))
    if args.protocol in ("all", "grouped"):
        protocols.extend((f"grouped-{group}", group, config["grouped_seed"],
                          [config["grouped_configuration"]]) for group in config["holdouts"])

    for protocol, holdout, seed, treatments in protocols:
        train, calibration, test = split_data(y, groups, scenarios, config, seed, holdout)
        partitions = {
            name: {
                "row_ids_sha256": hashlib.sha256(indices.astype("<i4", copy=False)).hexdigest(),
                "by_class": np.bincount(y[indices], minlength=len(CLASSES)).tolist(),
                "by_scenario": np.bincount(groups[indices], minlength=len(scenarios)).tolist(),
            }
            for name, indices in zip(("train", "calibration", "test"), (train, calibration, test))
        }
        for name in treatments:
            output = args.output / f"{protocol}-{seed}-{name}.json"
            if output.exists():
                print(f"Skipping completed {output.stem}", flush=True)
                continue
            print(f"Starting {output.stem}", flush=True)
            start = monotonic()
            treatment = config["configurations"][name]
            predictions, folds, fitted_counts = fit_predict(
                x, y, train, np.concatenate((calibration, test)), views, config, treatment,
                seed, args.jobs,
            )
            result = {
                "protocol": protocol, "configuration": name, "seed": seed,
                "partitions": partitions, "oof_folds": folds,
                "final_fit_after_smote_by_class": fitted_counts,
                "models": {
                    model: evaluate(
                        probability[:len(calibration)], y[calibration],
                        probability[len(calibration):], y[test], groups[test], scenarios,
                        config, treatment["mondrian"],
                    )
                    for model, probability in predictions.items()
                },
            }
            temp = output.with_suffix(f".{os.getpid()}.tmp")
            temp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            temp.replace(output)
            print(f"Completed {output.stem} in {monotonic() - start:.1f} s", flush=True)


def main(default_configuration=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Use a local ZIP in place of the bundled dataset.")
    parser.add_argument("--config", type=Path, default=ROOT / "Codigo/revision.json")
    parser.add_argument("--cache", type=Path, default=ROOT / ".cache/flows")
    parser.add_argument("--output", type=Path, default=ROOT / "Results/reruns")
    parser.add_argument("--jobs", type=int, default=3)
    parser.add_argument("--protocol", choices=("all", "random", "grouped"),
                        default="random" if default_configuration else "all")
    parser.add_argument("--configuration", nargs="+", choices=("C1", "C2", "C3", "C4"),
                        default=[default_configuration] if default_configuration else None)
    parser.add_argument("--seed", nargs="+", type=int)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    with threadpool_limits(limits=1, user_api="blas"):
        run(args)


if __name__ == "__main__":
    main()
