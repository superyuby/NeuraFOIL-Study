# NeuraFOIL · Does self-attention improve airfoil surface predictions?

On 200 held-out AirfRANS cases, adding a global self-attention block to a 1D convolutional network reduced **pressure mean absolute error (MAE) by 54.91%** and **drag-direction wall shear MAE by 34.06%**. Both surface errors decreased in all three paired runs.

The two models use identical flow conditioning, 200 Chebyshev–Lobatto stations per surface, training loss and prediction heads. The question is whether a surface prediction benefits from information beyond its local neighborhood.

| Encoder | Geometry available to one surface prediction at inference | Parameters |
|---|---|---:|
| CNN | Up to 33 neighboring stations | 462,454 |
| CNN + self-attention | All 200 stations through one four-head residual block | 528,758 |

Both models use FiLM to condition the residual CNN on flow properties. Both use mean pooling for lift and drag. The additional block sits after the convolutional encoder, before all three prediction heads.

## Results

The study used 720 training, 80 validation and 200 test cases. For each seed (42, 43 and 44), the checkpoint with the lowest validation loss over 5,500 epochs entered the comparison. The table shows test errors averaged over seeds. Negative changes favor self-attention.

| Mean absolute error | CNN | CNN + self-attention | Change |
|---|---:|---:|---:|
| Pressure coefficient (Cp) | 0.01242019 | 0.00560006 | −54.91% |
| Drag-direction wall shear coefficient (Cf) | 0.00003999 | 0.00002637 | −34.06% |
| Leading-edge suction peak | 0.11219568 | 0.04432582 | −60.49% |
| Lift coefficient (Cl) | 0.00797699 | 0.00668081 | −16.25% |
| Drag coefficient (Cd) | 0.00006514 | 0.00005951 | −8.65% |

**How consistent were the gains?** Averaging paired error differences over seeds, we found lower Cp error on 200 of 200 cases and lower Cf error on 199 of 200. Both primary metrics have paired 95% case-bootstrap intervals below zero. Those intervals condition on the six trained models. They exclude variability from retraining.

**What changed downstream?** In a [validation diagnostic](results/val.md#sensitivity-to-a-leading-edge-perturbation), a small bump near the nose changed aft predictions for all three attention models. The CNN response there was zero. This demonstrates sensitivity to distant geometry. The experiment also adds LayerNorm and 66,304 parameters, so it cannot isolate communication range as the cause of the accuracy gains.

**Where is the evidence weaker?** Lift MAE decreased for only one of the three seeds. The drag MAE interval includes zero, and the 95th percentile of absolute drag error rose by 1.58%. These results apply to the [recorded split](results/splits.json) prepared from cached AirfRANS wall fields. Equivalence with the official benchmark split and full raw-reader parity remain unverified.

[Full test report](results/test.md) · [Validation report](results/val.md) · [Run configuration](results/run.json) · [Reproduction guide](docs/reproducing.md)

![Training and validation loss by seed. The validation curves separate consistently in favor of self-attention.](results/training.png)

## Verify the numbers without training

From the checkout, run this command with Python 3.10+ and NumPy installed. It checks all 33,000 history rows, the split IDs, the selected checkpoints recorded in the CSVs and the paired differences. It rebuilds both Markdown reports in a temporary directory. This checks internal consistency without loading CFD cases or model weights.

```sh
python -m scripts.verify_results
```

The archived fits and scores come from `v0.4.0`. Version `0.4.1` changes the trailing-edge inputs for generated NACA predictions. The verifier therefore reports a different package fingerprint. The [reproduction guide](docs/reproducing.md#standalone-naca-inputs) explains how to check the difference.

## Setup

Use **Python 3.12** for development and reproduction. The package supports Python 3.10 or later with compatible dependency versions. The [CI workflow](.github/workflows/tests.yml) targets Python 3.12 on Linux, macOS and Windows, plus Python 3.10 on Linux. From the repository root, choose the setup for your shell in a fresh checkout.

| Shell | Create an environment | Activate |
|---|---|---|
| Linux or macOS | `python3 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

Install the package in the active environment. The optional `plot` extra adds Matplotlib.

```sh
python -m pip install ".[plot]"
```

## Try it without downloading AirfRANS

Rebuild the convergence plot from the archived histories and generate the chord sampling figure. Choose unused output paths.

```sh
python -m scripts.plot_training --out runs/figures/training.png
python plot.py sampling --out runs/demo/sampling.png
```

For a quick CPU exercise, the integration tests fit both variants on synthetic profiles, generate reports and check predictions. They discard the temporary weights.

```sh
python -m unittest -v tests.integration.test_training.TrainingTest.test_short_study_runs_the_full_pair_and_both_reports tests.integration.test_prediction
```

### Predict with the reference models

The six best checkpoints are packaged separately as `NeuraFOIL-Weights.zip` to keep Git small. If you have the companion archive, place it in the repository root, compare its SHA-256 with [weights.sha256](results/weights.sha256), and extract it once into a fresh `runs/reference` directory. The archive already contains the `reference/` prefix.

```sh
python -m zipfile -e NeuraFOIL-Weights.zip runs
python predict.py --both --weights runs/reference --seed 42 --naca 2412 --aoa 5 --re 3000000 --plot runs/reference/prediction.png
```

This runs on CPU using a generated NACA 2412 profile. The [reference instructions](docs/reproducing.md#replay-the-recorded-study) explain how to check the archive and re-evaluate the models against matching CFD data.

## Prepare data for a new study

For a fresh dataset, extract the [AirfRANS OpenFOAM files](https://airfrans.readthedocs.io/en/latest/notes/dataset.html#downloading-the-dataset). Point `--source` to the folder containing `manifest.json` and the case directories. The reader works without an OpenFOAM installation. **Skip this step if you already have `data/chebyshev-v2`.**

```sh
python preprocess.py --source "../OF_dataset"
```

## Run the comparison

Run the following commands from the repository root. CPU is the default. Add `--device mps` on a compatible Mac or `--device cuda` on a CUDA machine.

```sh
python study.py --check
python study.py
```

The check prints the run plan, validates training and validation arrays, and checks that all test files exist. It leaves test targets unopened and runs without importing PyTorch. The full command checks the device before creating the run folder. It fits both models for each seed (42, 43 and 44). Each fit trains for 5,500 epochs on 720 cases. Validation loss on 80 cases selects each checkpoint. Once all six fits finish, the study compares them on validation and then on the 200 held-out cases in the prepared manifest.

Both variants use the same [weighted mean absolute error](docs/reproducing.md#training-objective). Cp and Cf each receive 40% of the weight, and Cl and Cd each receive 10%. Each quantity has one fixed scale computed from training cases and their reflections. The reports show errors in the original coefficient units.

- Read `runs/self-attention/val.md` for the validation scores and the effect of a small leading-edge shape change on aft predictions.
- Read `runs/self-attention/test.md` for the paired comparison. A negative error difference favors self-attention.
- If interrupted, repeat the same command with `--resume`. Recovery snapshots are saved after epoch 1, every 50 epochs and at the end.

### Select one encoder

`AirfoilCpNet(attention=False)` is the CNN. Set `attention=True` to enable global station-to-station attention. The same choice is available from the command line.

| Selection | Flag | Python argument |
|---|---|---|
| CNN | `--no-self-attention` | `attention=False` |
| CNN + self-attention | `--self-attention` | `attention=True` |

`train.py` and `predict.py` default to the CNN. The `--both` shortcut runs both variants sequentially and is the default for `study.py`. A single-variant study saves checkpoints without producing paired reports. A [short CPU trial](docs/reproducing.md#train-and-evaluate) is available before committing to the full schedule.

## See how the chord is sampled

The first 5% of the chord contains **29 Chebyshev–Lobatto stations** per surface, compared with **10 uniform stations**. Both grids have 200 stations. The smaller gaps near the edges come at the cost of larger gaps around mid-chord.

On cambered airfoils, the nose can extend upstream of the nominal origin. The grid starts at each profile’s most upstream wall face. On 720 training cases prepared from cached native wall fields, reconstructing drag from the sampled fields gave a median relative error of **0.063%** and a maximum of **0.563%**. This checks preprocessing accuracy. Neural network accuracy requires separate evaluation.

![NACA 2412 with Chebyshev stations, a leading-edge close-up and adjacent station spacing](results/sampling.png)

The sampling plot works without CFD data. The dataset plot requires the prepared cases. Choose unused output paths when repeating a plot, saving predictions or exporting a comparison.

```sh
python plot.py sampling --naca 2412 --out runs/figures/sampling.png
python plot.py dataset --out runs/figures/dataset.png
```

## Predict with your own checkpoints

After both seed 42 fits finish, use the pair to inspect a NACA airfoil. Prediction and comparison look in `runs/self-attention` by default. For the shorter `train.py --both` run, add `--weights runs/quick`. For a custom training directory, pass it with `--weights`.

```sh
python predict.py --both --naca 2412 --aoa 5 --re 3000000 --plot runs/prediction.png --benchmark
```

For `--naca`, both models use the same trailing-edge sampling as the web and iPhone apps. The predictor estimates the final wall-face height on each side and extends it to the tip. The sampling plot keeps the closed outline. `--save` records the model inputs so that `--input` can reuse them unchanged. See [standalone NACA inputs](docs/reproducing.md#standalone-naca-inputs) for the approximation and its limits.

The optional `--benchmark` reports parameter counts and median CPU time per case with maps disabled. The heatmap shows the mean attention weight from each target station to each source station. Add `--save runs/example.npz` to keep all four heads separately. The map describes how the network mixes features. It cannot establish physical causation.

To exercise prediction without the full CFD dataset, run `python -m unittest tests.integration.test_prediction -v`. The tests train temporary models on synthetic profiles. Their outputs are suitable only for checking the software.

## Find the code

| Task | Start here |
|---|---|
| Read OpenFOAM and sample each surface | [openfoam.py](neurafoil/data/openfoam.py), [preprocessing.py](neurafoil/data/preprocessing.py), [grid.py](neurafoil/data/grid.py) |
| Check force reconstruction | [forces.py](neurafoil/data/forces.py) |
| Build inputs and normalize the training split | [dataset.py](neurafoil/data/dataset.py), [normalization.py](neurafoil/data/normalization.py) |
| Inspect the network and objective | [model.py](neurafoil/model.py), [training.py](neurafoil/training.py) |
| Check long-range sensitivity | [diagnostics.py](neurafoil/diagnostics.py) |
| Predict and compare | [inference.py](neurafoil/inference.py), [evaluation.py](neurafoil/evaluation.py), [metrics.py](neurafoil/metrics.py) |
| Plot the grid, dataset and predictions | [plotting.py](neurafoil/plotting.py) |
| Review numerical examples and end-to-end checks | [Unit tests](tests/unit), [Integration tests](tests/integration) |

## Check the installation

```sh
python -m unittest discover -s tests -v
```

The tests build small OpenFOAM cases and train on synthetic profiles. A force reconstruction test also runs when the prepared AirfRANS dataset is present. The optional wall cache uses Pydantic 2.

Installed commands also work outside the checkout. Use `neurafoil-preprocess`, `neurafoil-train`, `neurafoil-study`, `neurafoil-predict`, `neurafoil-compare` or `neurafoil-plot` with the same arguments. Each accepts `--help`.

## Contributing

In a Git checkout, install the development tools and enable the local checks once.

```sh
python -m pip install -r requirements-dev.txt
pre-commit install
pre-commit run --all-files
```

The [hooks](.pre-commit-config.yaml) check staged files without rewriting them. The CI workflow verifies the archived results, builds the package and runs the [full validation suite](docs/reproducing.md#development-checks).

## Dataset attribution

Florent Bonnet, Ahmed Jocelyn Mazari, Paola Cinnella and Patrick Gallinari, [AirfRANS: High Fidelity Computational Fluid Dynamics Dataset for Approximating Reynolds-Averaged Navier–Stokes Solutions](https://arxiv.org/abs/2212.07564), NeurIPS Datasets and Benchmarks, 2022. The [AirfRANS project](https://github.com/Extrality/AirfRANS) lists the [Open Database License v1.0](https://opendatacommons.org/licenses/odbl/1-0/). Download the dataset separately.
