"""Verify recorded experiments and regenerate CSVs, figures, and paper tables."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from revision_data import CLASSES

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("Stacking", "XGBoost")
PAIRED_MEASURES = ("macro_f1", "point_accuracy", "raw_coverage", "raw_empty_rate",
               "fallback_rate", "final_coverage", "raw_mean_size", "final_mean_size",
               "log_loss", "brier", "top_ece", "macro_ovr_ece")


def write_csv(path, rows):
    if not rows:
        raise ValueError(f"No rows for {path}")
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def write_tex(path, lines):
    path.write_text("\n".join(lines) + "\n")


def tex_row(*values):
    return " & ".join(map(str, values)) + r" \\"


def pct(value):
    return "--" if value is None else f"{100 * value:.2f}"


def avg_sd(rows, key, percent=True):
    values = [row[key] for row in rows]
    scale = 100 if percent else 1
    return rf"${mean(values) * scale:.2f}\pm{stdev(values) * scale:.2f}$"


def audit(record, manifest):
    parts = record["partitions"]
    config = manifest["config"]
    dataset = manifest["dataset"]
    original_train = parts["train"]["by_class"]
    fold_counts = record["oof_folds"]
    assert len(fold_counts) == config["oof_folds"]
    assert len({part["row_ids_sha256"] for part in parts.values()}) == 3
    assert [sum(x) for x in zip(*(f["original_validation_by_class"] for f in fold_counts))] == original_train
    targets = config["configurations"][record["configuration"]]["smote"]

    def expected_fit(original):
        return [max(n, targets.get(name, 0)) for name, n in zip(CLASSES, original)]

    assert record["final_fit_after_smote_by_class"] == expected_fit(original_train)
    for fold in fold_counts:
        fit = fold["original_fit_by_class"]
        valid = fold["original_validation_by_class"]
        assert [x + y for x, y in zip(fit, valid)] == original_train
        assert fold["fit_after_smote_by_class"] == expected_fit(fit)

    for i, scenario in enumerate(dataset["scenarios"]):
        counts = [parts[split]["by_scenario"][i] for split in ("train", "calibration", "test")]
        assert sum(counts) == scenario["n"]
        if record["protocol"].startswith("grouped-"):
            group = record["protocol"].removeprefix("grouped-")
            held = scenario["name"] in config["holdouts"][group]
            expected_test = scenario["n"] if held else 0
            assert counts[2] == expected_test

    reference = parts["calibration"]["by_class"]
    if not config["configurations"][record["configuration"]]["mondrian"]:
        reference = [sum(reference)] * len(CLASSES)
    test_counts = parts["test"]["by_class"]
    for model in record["models"].values():
        overall = model["overall"]
        assert model["conformal"]["reference_sizes"] == reference
        assert overall["n"] == sum(test_counts)
        for groups in (model["per_class"], model["per_scenario"]):
            for key in ("n", "point_correct", "raw_hits", "raw_empty_count",
                        "fallback_count", "fallback_correct", "final_hits"):
                assert sum(row[key] for row in groups) == overall[key]
        assert {r["name"]: r["n"] for r in model["per_class"]} == {
            name: n for name, n in zip(CLASSES, test_counts) if n
        }
        assert {r["name"]: r["n"] for r in model["per_scenario"]} == {
            scenario["name"]: n for scenario, n in
            zip(dataset["scenarios"], parts["test"]["by_scenario"]) if n
        }
        assert sum(sum(row) for row in model["confusion"]) == overall["n"]
        for row in [overall, *model["per_class"], *model["per_scenario"]]:
            assert row["raw_hits"] + row["raw_empty_count"] <= row["n"]
            assert row["fallback_count"] <= row["raw_empty_count"]
            assert row["fallback_correct"] <= row["fallback_count"]
            assert row["final_hits"] == row["raw_hits"] + row["fallback_correct"]
            assert row["raw_coverage"] == row["raw_hits"] / row["n"]
            assert row["final_coverage"] == row["final_hits"] / row["n"]


def draw_figures(output, matched):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42})
    colors = {"Stacking": "#145e85", "XGBoost": "#a54c19"}
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.4), layout="constrained")
    for ax, key, title in zip(axes, ("point_accuracy", "raw_coverage"),
                              ("Point recall", "Raw set coverage")):
        low = 95
        for model, offset in zip(MODELS, (-0.12, 0.12)):
            values = [[100 * result["per_class"][i][key] for result in matched[model]]
                      for i in range(len(CLASSES))]
            averages, spreads = [mean(v) for v in values], [stdev(v) for v in values]
            low = min(low, *(v - sd for v, sd in zip(averages, spreads)))
            ax.errorbar([i + offset for i in range(len(CLASSES))], averages, spreads,
                        fmt="o", capsize=3, color=colors[model], label=model)
        if key == "raw_coverage":
            ax.axhline(95, color="#5f6368", linestyle="--", linewidth=1, label="95% target")
        bottom = max(0, 2 * int(low / 2) - 2) if key == "raw_coverage" else 0
        ax.set(title=title, xticks=range(len(CLASSES)), xticklabels=CLASSES, ylim=(bottom, 103))
        ax.tick_params(axis="x", labelrotation=35)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Percent of flows in class")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(output / "class_performance.pdf")
    plt.close(fig)

    labels = ("Top label", "DDoS", "MITM")
    fig, axes = plt.subplots(1, len(labels), figsize=(8.2, 2.9), layout="constrained")
    for ax, label in zip(axes, labels):
        for model in MODELS:
            buckets = {}
            for run in matched[model]:
                for row in run["reliability"][label]:
                    buckets.setdefault(row["bin"], []).append(row)
            counts, predicted, observed = [], [], []
            for key in sorted(buckets):
                rows = buckets[key]
                n = sum(row["n"] for row in rows)
                counts.append(n)
                predicted.append(sum(row["n"] * row["mean_probability"] for row in rows) / n)
                observed.append(sum(row["n"] * row["event_rate"] for row in rows) / n)
            ax.plot(predicted, observed, color=colors[model], linewidth=0.8, alpha=0.8)
            ax.scatter(predicted, observed, s=[3 + 5 * n.bit_length() / 3 for n in counts],
                       color=colors[model], label=model, zorder=3)
        ax.plot([0, 1], [0, 1], color="#5f6368", linestyle="--", linewidth=1)
        ax.set(title=label, xlabel="Mean predicted probability", xlim=(-0.03, 1.03),
               ylim=(-0.03, 1.03), xticks=(0, .5, 1), yticks=(0, .5, 1))
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Observed frequency")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.savefig(output / "probability_calibration.pdf")
    plt.close(fig)


def render_tables(path, manifest, random, grouped):
    config = manifest["config"]
    seeds = config["seeds"]
    seed = config["grouped_seed"]
    treatment = config["grouped_configuration"]
    first = random[seeds[0], treatment]
    parts = first["partitions"]
    distribution = [sum(part["by_class"][i] for part in parts.values()) for i in range(len(CLASSES))]
    total = sum(distribution)
    descriptions = {
        "Time": "Flow duration, inter-arrival times, active and idle periods",
        "Volume": "Packet and byte counts, lengths, rates, and initial window bytes",
        "Flags": "TCP flag counts and forward PSH and URG indicators",
        "Network": "Source and destination ports and down/up ratio",
        "Other": "Backward bulk rate and forward active data packet count",
    }
    files = {
        "dataset": [
            tex_row(label, f"{distribution[i]:,}", pct(distribution[i] / total),
                    *(f"{parts[p]['by_class'][i]:,}" for p in ("train", "calibration", "test")))
            for i, label in enumerate(CLASSES)
        ] + [r"\midrule", tex_row("Total", f"{total:,}", "100.00",
                                  *(f"{sum(parts[p]['by_class']):,}" for p in ("train", "calibration", "test")))],
        "views": [tex_row(name, descriptions[name], len(columns)) for name, columns in manifest["views"].items()],
    }
    classification, sets, probabilities, minorities = [], [], [], []
    for c in config["configurations"]:
        for model in MODELS:
            values = [random[s, c]["models"][model]["overall"] for s in seeds]
            fallback_n = sum(row["fallback_count"] for row in values)
            fallback_correct = sum(row["fallback_correct"] for row in values)
            classification.append(tex_row(c, model, avg_sd(values, "macro_f1"),
                                          avg_sd(values, "point_accuracy")))
            sets.append(tex_row(c, model,
                                *(avg_sd(values, key) for key in ("raw_coverage", "raw_empty_rate", "fallback_rate")),
                                pct(fallback_correct / fallback_n if fallback_n else None),
                                f"{fallback_n:,}", avg_sd(values, "final_coverage")))
            probabilities.append(tex_row(
                c, model, *(f"{mean(v[key] for v in values):.5f}"
                            for key in ("log_loss", "brier", "top_ece", "macro_ovr_ece")),
            ))

    for i, name in enumerate(CLASSES):
        for model in MODELS:
            values = [random[s, treatment]["models"][model]["per_class"][i] for s in seeds]
            minorities.append(tex_row(
                name, model, f"{values[0]['n']:,}",
                *(avg_sd(values, key) for key in ("f1", "raw_coverage")),
                avg_sd(values, "raw_mean_size", percent=False),
                avg_sd(values, "final_coverage"),
            ))

    scenario_rows = []
    for index, scenario in enumerate(manifest["dataset"]["scenarios"]):
        sample_counts = [random[s, treatment]["partitions"]["test"]["by_scenario"][index]
                         for s in seeds]
        smallest, largest = min(sample_counts), max(sample_counts)
        count_range = f"{smallest:,}" if smallest == largest else f"{smallest:,}--{largest:,}"
        metrics = []
        for model in MODELS:
            values = [row for seed in seeds
                      for row in random[seed, treatment]["models"][model]["per_scenario"]
                      if row["name"] == scenario["name"]]
            metrics.extend((pct(mean(row["raw_coverage"] for row in values)),
                            f"{mean(row['raw_mean_size'] for row in values):.2f}")
                           if values else ("--", "--"))
        scenario_rows.append(tex_row(scenario["name"], count_range, *metrics))

    holdout_rows = []
    for protocol, record in grouped.items():
        for model in MODELS:
            before = {r["name"]: r for r in random[seed, treatment]["models"][model]["per_scenario"]}
            for after in record["models"][model]["per_scenario"]:
                original = before[after["name"]]
                holdout_rows.append(tex_row(
                    after["name"], model, f"{original['n']:,}", f"{after['n']:,}",
                    pct(original["point_accuracy"]), pct(after["point_accuracy"]),
                    pct(original["raw_coverage"]), pct(after["raw_coverage"]),
                ))

    for filename, lines in {
        **files, "classification": classification, "sets": sets, "probabilities": probabilities,
        "classes": minorities, "scenarios": scenario_rows, "holdouts": holdout_rows,
    }.items():
        write_tex(path / f"{filename}.tex", lines)

    headline = []
    for model in MODELS:
        values = [random[s, treatment]["models"][model]["overall"] for s in seeds]
        for macro, key in {
            "MacroF": "macro_f1", "Coverage": "raw_coverage", "FinalCoverage": "final_coverage",
            "Empty": "raw_empty_rate", "Fallback": "fallback_rate", "Accuracy": "point_accuracy",
        }.items():
            headline.append(rf"\newcommand{{\{model}{macro}}}{{{pct(mean(row[key] for row in values))}\%}}")
    write_tex(path / "headline.tex", headline)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "Results/reruns")
    parser.add_argument("--output", type=Path, default=ROOT / "Results")
    args = parser.parse_args()
    manifest = json.loads((args.input / "manifest.json").read_text())
    config = manifest["config"]
    random = {}
    grouped = {}
    overall, classes, scenarios, reliability_rows, confusions = [], [], [], [], []
    for path in sorted(args.input.glob("*.json")):
        if path.name == "manifest.json":
            continue
        run = json.loads(path.read_text())
        audit(run, manifest)
        key = (run["seed"], run["configuration"])
        if run["protocol"] == "random":
            random[key] = run
        else:
            grouped[run["protocol"]] = run
        for model, metrics in run["models"].items():
            ids = {k: run[k] for k in ("protocol", "seed", "configuration")} | {"model": model}
            overall.append(ids | metrics["overall"])
            classes.extend(ids | row for row in metrics["per_class"])
            scenarios.extend(ids | row for row in metrics["per_scenario"])
            for label, bins in metrics["reliability"].items():
                reliability_rows.extend(ids | {"label": label} | row for row in bins)
            for label, row in zip(CLASSES, metrics["confusion"]):
                confusions.extend(ids | {"true": label, "predicted": pred, "n": n}
                                  for pred, n in zip(CLASSES, row))

    assert set(random) == {(s, c) for s in config["seeds"] for c in config["configurations"]}
    assert set(grouped) == {f"grouped-{h}" for h in config["holdouts"]}
    for seed in config["seeds"]:
        split_signatures = {
            tuple(run["partitions"][split]["row_ids_sha256"] for split in ("train", "calibration", "test"))
            for (s, _), run in random.items() if s == seed
        }
        assert len(split_signatures) == 1

    paired = []
    for treatment in config["configurations"]:
        for measure in PAIRED_MEASURES:
            differences = [
                random[seed, treatment]["models"]["Stacking"]["overall"][measure] -
                random[seed, treatment]["models"]["XGBoost"]["overall"][measure]
                for seed in config["seeds"]
            ]
            paired.append({"configuration": treatment, "measure": measure,
                           "mean_delta_stacking_minus_xgboost": mean(differences),
                           "sd_delta": stdev(differences),
                           **{f"seed_{s}": d for s, d in zip(config["seeds"], differences)}})
    group_measurements = ("point_accuracy", "raw_coverage", "raw_mean_size",
                          "raw_empty_rate", "fallback_rate", "final_coverage")
    grouped_deltas = []
    for protocol, held_run in grouped.items():
        random_run = random[held_run["seed"], held_run["configuration"]]
        for model in MODELS:
            from_random = {r["name"]: r for r in random_run["models"][model]["per_scenario"]}
            for held in held_run["models"][model]["per_scenario"]:
                original = from_random[held["name"]]
                for measure in group_measurements:
                    grouped_deltas.append({
                        "protocol": protocol, "model": model, "scenario": held["name"],
                        "measure": measure, "n_random": original["n"], "n_grouped": held["n"],
                        "random": original[measure], "grouped": held[measure],
                        "delta_grouped_minus_random": held[measure] - original[measure],
                    })

    directories = {k: args.output / k for k in ("tables", "figures")}
    for directory in directories.values():
        directory.mkdir(parents=True, exist_ok=True)
    for name, rows in (("overall", overall), ("by_class", classes), ("by_scenario", scenarios),
                       ("reliability", reliability_rows), ("confusion", confusions),
                       ("paired_deltas", paired), ("grouped_deltas", grouped_deltas)):
        write_csv(args.output / f"{name}.csv", rows)
    render_tables(directories["tables"], manifest, random, grouped)
    treatment = config["grouped_configuration"]
    draw_figures(directories["figures"], {
        model: [random[s, treatment]["models"][model] for s in config["seeds"]] for model in MODELS
    })
    print(f"Audited {len(random)} random and {len(grouped)} grouped runs for both models.")


if __name__ == "__main__":
    main()
