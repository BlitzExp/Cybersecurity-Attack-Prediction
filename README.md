# IoMT intrusion detection with conformal prediction

This repository evaluates multi-view stacking and a single all-feature XGBoost classifier using original flows from the CIC-BCCC-NRC IoMT-2024 subset of the TabularIoTAttack-2024 collection.

- [Manuscript source](Article.tex)
- [Experiment settings](Codigo/revision.json) and [recorded runs](Results/reruns)

## Regenerate the reports and paper

Use Python 3.14 and Tectonic. The recorded runs include the metrics and manifest needed to regenerate the CSV reports, figures, and LaTeX tables without the dataset archive.

    python3.14 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r Codigo/requirements.txt
    python Codigo/revision_report.py
    mkdir -p output/pdf
    tectonic --outdir output/pdf Article.tex

The reporting command writes the CSVs to `Results/` and creates `Results/figures/` and `Results/tables/`. The manuscript builds to `output/pdf/Article.pdf`.

## Reproduce the evaluation

Clone the repository and install the Python 3.14 dependencies from `Codigo/requirements.txt` in a virtual environment. On macOS, XGBoost also needs the OpenMP runtime (for example, Homebrew's `libomp`).

To run the workflow interactively, open [Reproduce.ipynb](Reproduce.ipynb) in Jupyter or VS Code with the repository root as the working directory and select that environment as the kernel. Run all cells to test the code, rerun the experiments, and generate the reports. Set `rerun_experiments = False` in the first code cell to regenerate reports from the saved runs.

The clone includes the exact cleaned archive used in the experiments, split into three files totaling 214 MiB. On first use, the runner assembles `Dataset/datasetcleaned.zip`, checks its SHA-256, and caches a roughly 1 GB numeric matrix. Allow about 1.5 GiB of working space in addition to Git's history. Use `--archive` to supply an alternate ZIP. The [dataset publisher](https://www.unb.ca/cic/datasets/tabular-iot-attack-2024.html) describes the original collection.

    python -m unittest discover -s Codigo -p test_revision.py
    python Codigo/revision.py --jobs 3 --output Results/reproduction/reruns
    python Codigo/revision_report.py --input Results/reproduction/reruns --output Results/reproduction

The runner skips completed runs in its output directory if the manifest matches. Use **--prepare-only** to check that the cloned dataset assembles and loads without training any models. Use **--protocol random --seed 42 --configuration C4** for one matched C4 run or **--protocol grouped** for the two grouped runs. The report command requires the full set of configured runs. To build the paper from a fresh evaluation, pass **--output Results** to the reporting command so the tables and figures land at the paths used by `Article.tex`.

The verified macOS run used the arm64 OpenBLAS wheels for NumPy and SciPy. If the default arm64 wheels fail to import due to an Accelerate symbol, install compatible wheels into the same virtual environment:

    python -m pip download --no-deps --only-binary=:all: --platform macosx_13_0_arm64 --dest /tmp/iomt-wheels numpy==2.5.5 scipy==1.18.1
    python -m pip install --no-deps --force-reinstall /tmp/iomt-wheels/*.whl

## Evaluation design

The random protocol repeats four stacking/XGBoost comparisons on seeds 42, 43, and 44. C1 uses inverse-frequency weights and pooled conformal calibration. C2 and C3 add MITM and DDoS weight multipliers as specified in the configuration. C4 uses SMOTE on original fitting rows only. C2 through C4 calibrate separately by true label. All versions use shared fixed tree settings and original out-of-fold observations for fitting the stacking meta-model.

Raw coverage includes every original test flow and treats an empty set as a miss. Fallback applies only to an empty raw set with a top probability of at least 0.55. **fallback_accuracy** is conditional on issuing a fallback label and is blank when none were issued. All CSV rates and point metrics are fractions, while tables in the paper display percentages where labeled. The per-scenario rows preserve the archive's attack variants, including the two DDoS flood sources and the MITM ARP Spoofing source.

Both grouped runs evaluate C4 with whole traffic-scenario files excluded from training and calibration. The supplied archives provide no verified device-to-flow mapping. The only MITM scenario is a single ARP spoofing file. Unseen-device and independent MITM-capture performance are consequently unverified.
