# NeuraFOIL · Does self-attention improve airfoil predictions?

[Web app](https://neurafoil.com/) · [iPhone app](https://apps.apple.com/app/neurafoil/id6764410883) · [Data and checkpoints](#data-and-checkpoints)

NeuraFOIL evaluates the effect of self-attention on the accuracy of one-dimensional convolutional neural networks (CNNs) for aerodynamic prediction. The study examines surface pressure and skin friction distributions, as well as lift and drag coefficients, across a range of airfoil geometries and flow conditions.

Both models use the same training, validation and test splits of the [AirfRANS dataset](#dataset-attribution).

- **Inputs** are the airfoil shape, angle of attack and Reynolds number.
- **Surface predictions** give pressure (Cp) and wall shear in the freestream direction (Cf) along the upper and lower surfaces.
- **Whole-airfoil predictions** give one lift coefficient (Cl) and one drag coefficient (Cd).

A *station* is a position along the chord, the line from nose to tail. Pick the marked point about 85% of the way along the chord. The colored ticks show which input stations can influence the surface prediction there.

![On NACA 2412 the CNN can use 33 stations around the target. Self-attention can also use the nose, across all 200 stations.](docs/figures/attention.svg)

| Model | How it predicts at the marked point | Trainable parameters |
|---|---|---:|
| CNN | Convolutions combine the target with up to 16 stations on either side. | 462,454 |
| CNN + self-attention | One additional four-head block lets each station draw information from all 200. | 528,758 |

This comparison holds at inference with the flow and grid fixed. Both models already average features over the whole airfoil for lift and drag. The [experiment](docs/reproducing.md#model-and-experiment) asks whether the extra connections improve **surface accuracy** on unseen cases. The additional block also increases the parameter count.

## What improved on the 200 test cases?

**Pressure and wall shear improved in all three pairs of runs.** These were the two primary outcomes. The extra block also adds LayerNorm and 66,304 parameters, so this experiment cannot tell us how much of the gain comes from access to distant stations alone.

We trained each model with seeds 42, 43 and 44. For each of the six fits we selected the checkpoint with the lowest validation loss over 5,500 epochs. The table shows mean absolute error (MAE) as **mean ± sample standard deviation across three seeds**. Percentages compare the unrounded means. Cf and Cd are shown in units of 10⁻⁵.

| Test MAE | CNN | CNN + self-attention | Change | Seeds with lower error |
|---|---:|---:|---:|---:|
| Pressure (Cp) | 0.0124 ± 0.00015 | 0.00560 ± 0.00026 | −54.9% | 3 of 3 |
| Wall shear (Cf, 10⁻⁵) | 4.00 ± 0.044 | 2.64 ± 0.060 | −34.1% | 3 of 3 |
| Direct lift (Cl) | 0.00798 ± 0.0025 | 0.00668 ± 0.0013 | −16.2% | 1 of 3 |
| Direct drag (Cd, 10⁻⁵) | 6.51 ± 0.95 | 5.95 ± 0.56 | −8.7% | 3 of 3 |

After averaging each case's errors across seeds, self-attention reduced Cp MAE on **200 of 200** test cases and Cf MAE on **199 of 200**. Individual seeds can disagree on a case.

![Test error by seed. Pressure and wall shear fall by similar amounts across runs. Lift improves only for seed 42. Drag gains range from 2.4% to 15.9%.](results/seeds.png)

- **Direct lift depends on one run.** With seed 42 left out, average lift error rises by 10.63% with attention. Three pairs are too few to claim a reliable lift gain.
- **Direct drag shows a smaller, uncertain gain.** The [95% interval for the paired error difference](https://github.com/superyuby/NeuraFOIL-Study/blob/v0.4.0/results/test.md#paired-errors) includes zero. It measures variation across test cases for these six fits. Retraining adds another source of uncertainty.

AirfRANS informed earlier NeuraFOIL development under a different partition. In this study, the 200 test cases were excluded from fitting and checkpoint selection. The extent of overlap with earlier development is unknown.

These results come from a [recorded split](results/splits.json) of cached AirfRANS wall fields. Equivalence with the official benchmark split and raw OpenFOAM reader remains unverified. See the [test scores](results/test.csv), [validation scores](results/val.csv) and [instructions for checking the figures and table](docs/reproducing.md#verify-the-recorded-results).

### What changes near the leading edge?

We ranked the 200 test cases by the CNN's pressure MAE across both surfaces, averaged over seeds. The plots show the upper surface for the cases at the 50th and 95th percentiles. Each model curve averages its three predictions.

![Upper-surface CFD pressure and seed-mean predictions. The lower panels show signed errors near the nose. On the right, the CNN underestimates suction.](results/predictions.png)

The curves nearly coincide at full scale. In the harder case on the right, the CNN predicts a less negative Cp near the nose, so it underestimates suction. The lower panels show predicted Cp minus CFD over the first 5% of the chord. The vertical scales differ between cases.

### Do the surface improvements carry over to aerodynamic forces?

Yes. Adding self-attention improved the lift and drag estimates calculated from the surface. On average, both models did best with **surface integration for lift** and **direct prediction for drag**.

Each model gives us two ways to estimate the forces on the airfoil.

- **Direct prediction.** The model gives one lift coefficient (Cl) and one drag coefficient (Cd) for the whole airfoil.
- **Surface integration.** We add up the forces on small sections of the airfoil. For lift, we use the part of the pressure force perpendicular to the incoming flow. For drag, we add the contributions from pressure (Cp) and wall shear (Cf) along the flow.

**What are the units?** Cp, Cf, Cl and Cd are dimensionless, so their errors have no physical units. Both tables below use plain decimals. For example, the CNN's direct drag error of 6.51 × 10⁻⁵ in the main table appears here as 0.0000651.

**What does MAE mean?** If CFD gives a Cl of 0.80, predictions of 0.79 and 0.81 both have an absolute error of 0.01. We average the absolute errors over 200 test cases to get the mean absolute error (MAE) for each run. The tables show the average MAE across three seeds. **Lower is better.**

#### What changes when we add self-attention?

We chose these exploratory checks after seeing the main results and used the same six checkpoints.

- **First two rows.** We measure the error at each surface station, then weight each interval by its length along the chord. This keeps the closely spaced stations near the nose and tail from counting too much.
- **Last two rows.** We first add up the forces around the airfoil, then compare the resulting lift and drag coefficients with CFD.

| Quantity compared with CFD | CNN MAE | CNN + self-attention MAE | Change in MAE | Seeds favoring attention |
|---|---:|---:|---:|---:|
| Pressure (Cp), chord-weighted | 0.00647 | 0.00362 | −44.0% | 3 of 3 |
| Wall shear (Cf), chord-weighted | 0.0000223 | 0.0000162 | −27.5% | 3 of 3 |
| Lift from pressure alone (Cl) | 0.00721 | 0.00320 | −55.6% | 3 of 3 |
| Drag from pressure and wall shear (Cd) | 0.00250 | 0.000777 | −68.9% | 3 of 3 |

Read across the lift row. Adding self-attention reduced the error from 0.00721 to 0.00320, a **55.6% decrease** relative to the CNN. The attention model had the lower error for all three seeds. For direct predictions of total lift in the main results, it had the lower error for only one seed.

#### Direct prediction vs. surface integration

Now we keep the model fixed and compare the two ways of estimating each force. We score both methods against the **same total CFD coefficient**. The lower error in each row is in **bold**.

| CFD reference | Model | Direct MAE | Integrated MAE |
|---|---|---:|---:|
| Total lift (Cl) | CNN | 0.00798 | **0.00729** |
| Total lift (Cl) | CNN + self-attention | 0.00668 | **0.00328** |
| Total drag (Cd) | CNN | **0.0000651** | 0.00250 |
| Total drag (Cd) | CNN + self-attention | **0.0000595** | 0.000777 |

**Lift.** For the CNN with self-attention, integrating pressure reduced the error from 0.00668 to 0.00328. That is **about 51% lower** than the same model's direct prediction error. Integration gave a lower error for all three seeds.

**Why does the lift error change from 0.00320 to 0.00328?** We use the same pressure prediction twice. What changes is the CFD value we compare it with.

- In the first table, the error is **0.00320** against lift from CFD pressure alone (`cl_pressure`).
- In the second, the error is **0.00328** against total CFD lift (`cl_from_cp`). This includes the contribution from wall shear, also called viscous lift.

The stored Cf gives only the part of wall shear that acts along the flow. We would need the part perpendicular to the flow to include its contribution to lift.

**Drag.** Adding self-attention reduced the integrated drag error (`cd_from_fields`) by 68.9%. Even so, the integrated error was about **38 times** the direct error for the CNN and **13 times** the direct error for the CNN with self-attention.

The [direct scores](results/test.csv) and [integrated scores](results/supplementary.csv) list the errors for each seed. See the [calculation details](docs/reproducing.md#exploratory-field-checks) for validation results and the gap between integrated and direct drag.

## Data and checkpoints

The [v0.5.0 release](https://github.com/superyuby/NeuraFOIL-Study/releases/tag/v0.5.0) lets you run predictions and reproduce the test scores without training. A fresh clone includes the code and recorded results. The two ZIPs are separate downloads.

| Download | Contents | Checksum |
|---|---|---|
| [Trained checkpoints · 12.2 MB](https://github.com/superyuby/NeuraFOIL-Study/releases/download/v0.5.0/NeuraFOIL-Weights-v0.5.0.zip) | CNN and CNN + self-attention for seeds 42, 43 and 44 | [SHA-256](https://github.com/superyuby/NeuraFOIL-Study/releases/download/v0.5.0/NeuraFOIL-Weights-v0.5.0.zip.sha256) |
| [Prepared AirfRANS · 6.4 MB](https://github.com/superyuby/NeuraFOIL-Study/releases/download/v0.5.0/NeuraFOIL-AirfRANS-v0.5.0.zip) | 1,000 surface cases and the recorded train, validation and test split | [SHA-256](https://github.com/superyuby/NeuraFOIL-Study/releases/download/v0.5.0/NeuraFOIL-AirfRANS-v0.5.0.zip.sha256) |

After [setup](#setup), save each ZIP you need and its checksum in `dist/` at the repository root. [Verify the downloads](docs/reproducing.md#verify-the-downloads) before extracting them into new directories.

- **Make a prediction.** Download just the checkpoints and [try a trained pair](#try-a-trained-pair).
- **Reproduce the scores.** Download both ZIPs, [extract the checkpoints](#try-a-trained-pair) and [use the prepared data](#use-the-prepared-data). Then [score all six models](#reproduce-the-test-scores).
- **Train from scratch.** Download just the prepared data and [run one epoch](#4-run-one-epoch) before [starting the full study](#5-run-the-full-study).

You can also [draw the grid](#1-draw-the-grid) and [run a synthetic example](#2-try-both-models) without either download.

## Setup

Start in the repository root. Use **Python 3.12** for the examples and development. The package supports Python 3.10 and later with compatible dependencies.

Choose **one** setup in a fresh environment. Keep any environment used for ongoing training separate because `uv sync` can remove packages outside the selected set.

### Option A · Reproduce the locked environment with uv

[Install uv](https://docs.astral.sh/uv/getting-started/installation/) once. CI uses uv 0.14.0. Run the command below to create `.venv`, install NeuraFOIL and enable plotting and the optional wall cache.

```sh
uv sync --locked --python 3.12 --all-extras
```

| File | What it tells you |
|---|---|
| [pyproject.toml](pyproject.toml) | Which dependencies are allowed. For example, the project accepts NumPy 1.24 or newer. |
| [uv.lock](uv.lock) | Which versions uv selected, including indirect dependencies and file hashes. For Python 3.12, this lock selects NumPy 2.5.5. |

`--locked` stops if the lockfile needs an update. Linux uses CPU PyTorch. macOS and Windows use PyPI. For NVIDIA GPU training, follow the pip option with a CUDA build of PyTorch.

Activate the environment for this terminal, then [draw the grid](#1-draw-the-grid).

| Shell | Activate |
|---|---|
| macOS or Linux | `source .venv/bin/activate` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` |

You can also skip activation after the sync and use `uv run --no-sync` before each command.

### Option B · Use pip

Pip resolves compatible versions directly from `pyproject.toml` and ignores `uv.lock`. You can use this option without installing uv.

| Shell | Create the environment | Activate it |
|---|---|---|
| macOS or Linux | `python3.12 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

If you need a specific CPU or CUDA build, install [PyTorch for your machine](https://pytorch.org/get-started/locally/) now. Then install NeuraFOIL.

```sh
python -m pip install ".[cache,plot]"
```

The core install, `python -m pip install .`, only requires NumPy and PyTorch. The `plot` extra adds Matplotlib for figures and `cache` adds Pydantic for optional cached wall fields.

## 1. Draw the grid

Start with a NACA 2412 airfoil. Its shape comes from a formula, so you can run this step without downloading any data.

```sh
python plot.py sampling --naca 2412 --out runs/demo/sampling.png
```

Open `runs/demo/sampling.png`. Look at the first 5% of the chord in the lower-left panel. Both grids have 200 stations per surface. The Chebyshev–Lobatto grid places **29** near the nose where the uniform grid places **10**. The lower-right panel shows the trade-off. Stations are farther apart near the middle.

![NACA 2412 with sampling stations, a close-up of the nose and the gap between adjacent stations](results/sampling.png)

## 2. Try both models

Run a miniature study on four synthetic cases. The test uses two cases for training, one for validation and one for testing.

```sh
python -m unittest -v tests.integration.test_training.TrainingTest.test_short_study_runs_the_full_pair_and_both_reports
```

Look for **OK**. The test trains both variants for one epoch, checks the reports and verifies that resuming skips completed fits. Its temporary files disappear when the test ends. You can stop here if you only wanted to check the installation.

### Try a trained pair

Extract the [trained checkpoints](https://github.com/superyuby/NeuraFOIL-Study/releases/download/v0.5.0/NeuraFOIL-Weights-v0.5.0.zip) and predict on a NACA 2412 at 5° and Re = 3 million. This example only needs the weights.

```sh
python -m zipfile -e dist/NeuraFOIL-Weights-v0.5.0.zip runs/reference
python predict.py --both --weights runs/reference --seed 42 --naca 2412 --aoa 5 --re 3000000
```

The command prints the lift and drag predictions from both models. See the [checkpoint guide](docs/reproducing.md#reference-checkpoint-bundle) for the archive contents.

## 3. Prepare AirfRANS

> [!IMPORTANT]
> **Already have the prepared dataset?** If `data/chebyshev-v2/` contains the study's `manifest.json` and 1,000 `.npz` files, **skip extraction and conversion** and [run the dataset check](#verify-the-dataset).
>
> For a fresh clone, use the [prepared dataset](https://github.com/superyuby/NeuraFOIL-Study/releases/download/v0.5.0/NeuraFOIL-AirfRANS-v0.5.0.zip) below to reproduce the study. The raw OpenFOAM download is optional.

### Use the prepared data

Extract the ZIP into the default data directory. Each case contains the geometry, flow conditions, Cp and Cf at 200 stations per surface, and the lift and drag coefficients.

```sh
python -m zipfile -e dist/NeuraFOIL-AirfRANS-v0.5.0.zip data/chebyshev-v2
```

<details>
<summary>Optional alternative · Convert raw OpenFOAM files yourself</summary>

Use a fresh destination for this alternative. The released cases came from cached wall fields. Equivalence with a fresh raw conversion remains unverified.

Extract the [AirfRANS OpenFOAM archive](https://airfrans.readthedocs.io/en/latest/notes/dataset.html#downloading-the-dataset) and point `--source` to the directory containing `manifest.json` and the case folders. You can read the files without installing OpenFOAM.

```sh
python preprocess.py --source "../OF_dataset"
```

By default, the converter writes one `.npz` file per simulation and a `manifest.json` file to `data/chebyshev-v2/`.

</details>

### Verify the dataset

Run this command to check the data and print the study plan without starting training.

```sh
python study.py --check
```

Look for `cnn` and `self_attention` and the following counts. The check reads training and validation arrays and checks the test archives for damage and missing fields. Test values stay out of training and model selection.

| Split | Cases | Purpose |
|---|---:|---|
| Training | 720 | Learn the model weights. |
| Validation | 80 | Select the best checkpoint for each fit. |
| Test | 200 | Compare the finished models on held-out simulations. |

Each point below is one simulation in the recorded study split. Read the Reynolds number horizontally and angle of attack vertically. The symbols show which cases belong to each split.

![Reynolds number and angle of attack for 1,000 AirfRANS cases, grouped by split](results/dataset.png)

This example uses [cached wall fields](docs/reproducing.md#prepare-airfrans). To inspect your own split, run `python plot.py dataset --out runs/demo/dataset.png`. The [force reconstruction check](docs/reproducing.md#check-the-sampled-forces) measures how accurately the sampled fields recover the original CFD forces.

### Reproduce the test scores

With the prepared dataset and [trained checkpoints](#try-a-trained-pair) in place, evaluate all six models on the 200 test cases without retraining.

```sh
python compare.py --weights runs/reference --split test
```

Compare the output with the [recorded scores](results/test.csv). The [reproduction guide](docs/reproducing.md#exploratory-field-checks) also covers validation and the pressure figure.

## 4. Run one epoch

An epoch is one pass through the training cases. For a short CPU trial, train both models with the same random seed (42). Then compare them on the validation cases.

```sh
python train.py --both --epochs 1 --out runs/smoke
python compare.py --weights runs/smoke --split val
```

Use the same two checkpoints to predict the NACA 2412 case at 5° and a Reynolds number of three million.

```sh
python predict.py --both --weights runs/smoke --naca 2412 --aoa 5 --re 3000000 --plot runs/smoke/prediction.png
```

Open `runs/smoke/prediction.png` to compare the two sets of surface curves and inspect the attention map. One epoch checks the workflow. Use the full study to judge accuracy. When repeating the trial, choose a fresh `--out` folder and use that same path for `--weights`.

## 5. Run the full study

This is the long step. It trains **six models** for **5,500 epochs each**, pairing the two variants for seeds 42, 43 and 44.

```sh
python study.py
```

CPU is the default. For GPU training, add `--device mps` on a compatible Mac or `--device cuda` with CUDA-enabled PyTorch. After an interruption, repeat the same command with `--resume`. Use a new `--out` folder for a different plan. See [recovery and checkpoints](docs/reproducing.md#resume-an-interrupted-study).

Both models use the same [scaled mean absolute error](docs/reproducing.md#training-objective). Cp and Cf each receive 40% of the training weight. Cl and Cd each receive 10%. Reports give errors in the original coefficient units.

### Read the result

1. Open `runs/self-attention/val.md`. Check whether a small bump near the nose changes the prediction near the tail. This measures sensitivity. Only comparison with the simulation can tell you whether the predictions improved.
2. Open `runs/self-attention/test.md`. Read the Cp and Cf errors separately. The report subtracts **CNN error** from **CNN + self-attention error**, so a negative difference favors self-attention.
3. Check the per-seed differences and [uncertainty intervals](docs/reproducing.md#read-the-reports). The intervals describe variation across cases. Three seeds give limited information about variation across training runs.

For a new prediction with the full study's seed 42 pair, replace `--weights runs/smoke` with `--weights runs/self-attention` and choose a new plot filename. The [prediction guide](docs/reproducing.md#predict-on-another-machine) covers saved inputs, shape warnings and per-head attention maps.

## Find the code

| Task | Start here |
|---|---|
| Read OpenFOAM and sample each surface | [openfoam.py](neurafoil/data/openfoam.py), [preprocessing.py](neurafoil/data/preprocessing.py), [grid.py](neurafoil/data/grid.py) |
| Check force reconstruction | [forces.py](neurafoil/data/forces.py) |
| Build inputs and normalize the training split | [dataset.py](neurafoil/data/dataset.py), [normalization.py](neurafoil/data/normalization.py) |
| Inspect the network and objective | [model.py](neurafoil/model.py), [training.py](neurafoil/training.py) |
| Predict, compare and check long-range sensitivity | [inference.py](neurafoil/inference.py), [evaluation.py](neurafoil/evaluation.py), [metrics.py](neurafoil/metrics.py) |
| Plot the grid, dataset and predictions | [plotting.py](neurafoil/plotting.py) |
| Review numerical examples and end-to-end checks | [Unit tests](tests/unit), [Integration tests](tests/integration) |

The six installed commands work outside the checkout. Run `neurafoil-preprocess`, `neurafoil-train`, `neurafoil-study`, `neurafoil-compare`, `neurafoil-predict` or `neurafoil-plot` with `--help` to see the options. Use `--no-self-attention` for the CNN, `--self-attention` for the augmented model or `--both` for a pair. The study defaults to both. Training and prediction default to the CNN.

## Contributing

Use Python 3.12 and include the development tools. Choose the command for your setup.

| Installer | Editable install with both extras and development tools |
|---|---|
| uv | `uv sync --locked --python 3.12 --all-extras --group dev` |
| pip 25.1 or later | `python -m pip install -e ".[cache,plot]" --group dev` |

With the environment active, run the tests and set up the [Git hooks](.pre-commit-config.yaml).

```sh
python -m unittest discover -s tests -v
pre-commit install
pre-commit run --all-files
```

[GitHub Actions](.github/workflows/tests.yml) checks that the lockfile is current, tests locked installs on Linux, macOS and Windows, and tests a separate pip install on Linux. See [development checks](docs/reproducing.md#development-checks) for package builds, type checking and how to update the lockfile.

## License

The [MIT License](LICENSE) covers the source code. The [prepared database](https://github.com/superyuby/NeuraFOIL-Study/releases/download/v0.5.0/NeuraFOIL-AirfRANS-v0.5.0.zip) is a derivative of [AirfRANS](https://airfrans.readthedocs.io/en/latest/notes/dataset.html) and is available under the [Open Database License v1.0](https://opendatacommons.org/licenses/odbl/1-0/). The trained checkpoints and results use information from this database. Both ZIPs include the [data attribution and license notice](docs/AirfRANS-NOTICE.txt).

## Dataset attribution

Florent Bonnet, Ahmed Jocelyn Mazari, Paola Cinnella and Patrick Gallinari, [AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions](https://arxiv.org/abs/2212.07564), NeurIPS Datasets and Benchmarks, 2022. See [Appendix A](https://arxiv.org/abs/2212.07564) for the original licensing statement and the [AirfRANS project](https://github.com/Extrality/AirfRANS) for the authors’ resources.
