# IoMT intrusion detection with conformal prediction

This repository evaluates multi-view stacking and a single all-feature XGBoost classifier using original flows from the CIC-BCCC-NRC IoMT-2024 subset of the TabularIoTAttack-2024 collection.

- [Revised manuscript](Article.tex) and [compiled paper](output/pdf/Article.pdf)
- [Experiment settings](Codigo/revision.json) and [run manifest](Results/reruns/manifest.json)
- [Overall metrics](Results/overall.csv), [by true class](Results/by_class.csv), and [by traffic scenario](Results/by_scenario.csv)
- [Probability reliability bins](Results/reliability.csv), [point confusion matrices](Results/confusion.csv), [paired model differences](Results/paired_deltas.csv), and [scenario holdout changes](Results/grouped_deltas.csv)
- [Class performance figure](Results/figures/class_performance.pdf) and [probability calibration figure](Results/figures/probability_calibration.pdf)

## Reproduce the evaluation

Use Python 3.14. On macOS, XGBoost needs the OpenMP runtime (for example, Homebrew's libomp). The experiment used the project's existing cleaned archive, which is too large for ordinary GitHub files. Put the archive at **Dataset/datasetcleaned.zip** or supply its path using **--archive**. The runner reads the ZIP directly and caches a roughly 1 GB numeric matrix. The required archive SHA-256 is **037d0a76de0542ceed2de99aefffdd76560a1483d010eba22e487b887cdef5f9**. The [dataset publisher](https://www.unb.ca/cic/datasets/tabular-iot-attack-2024.html) describes the original collection. A different archive or cleaning workflow can produce different inputs and results.

    python3.14 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r Codigo/requirements.txt
    python -m unittest discover -s Codigo -p test_revision.py
    python Codigo/revision.py --jobs 3
    python Codigo/revision_report.py
    mkdir -p output/pdf
    tectonic --outdir output/pdf Article.tex

The runner skips completed runs in its output directory if the manifest matches. For a clean reproduction alongside committed results, use **--output Results/reproduction/reruns**, then pass **--input Results/reproduction/reruns --output Results/reproduction** to the reporting command. Use **--protocol random --seed 42 --configuration C4** for one matched C4 run or **--protocol grouped** for the two grouped runs. The report command requires the full set of configured runs. The **modelosv2\*.py** entry points select their respective configurations.

The verified macOS run used the arm64 OpenBLAS wheels for NumPy and SciPy. If the default arm64 wheels fail to import due to an Accelerate symbol, install compatible wheels into the same virtual environment:

    python -m pip download --no-deps --only-binary=:all: --platform macosx_13_0_arm64 --dest /tmp/iomt-wheels numpy==2.5.5 scipy==1.18.1
    python -m pip install --no-deps --force-reinstall /tmp/iomt-wheels/*.whl

## Evaluation design

The random protocol repeats four stacking/XGBoost comparisons on seeds 42, 43, and 44. C1 uses inverse-frequency weights and pooled conformal calibration. C2 and C3 add MITM and DDoS weight multipliers as specified in the configuration. C4 uses SMOTE on original fitting rows only. C2 through C4 calibrate separately by true label. All versions use shared fixed tree settings and original out-of-fold observations for fitting the stacking meta-model.

Raw coverage includes every original test flow and treats an empty set as a miss. Fallback applies only to an empty raw set with a top probability of at least 0.55. **fallback_accuracy** is conditional on issuing a fallback label and is blank when none were issued. All CSV rates and point metrics are fractions, while tables in the paper display percentages where labeled. The per-scenario rows preserve the archive's attack variants, including the two DDoS flood sources and the MITM ARP Spoofing source.

Both grouped runs evaluate C4 with whole traffic-scenario files excluded from training and calibration. The supplied archives provide no verified device-to-flow mapping. The only MITM scenario is a single ARP spoofing file. Unseen-device and independent MITM-capture performance are consequently unverified.

The original console logs are in [Codigo/Results Runs](Codigo/Results%20Runs). Their 99.86% post-policy coverage and 4.90% fallback usage are historical C4 results. The code snapshots in [Codigo/legacy](Codigo/legacy) document the original workflow.
