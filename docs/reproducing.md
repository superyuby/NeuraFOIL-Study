# Reproducing the NeuraFOIL self-attention study

The main comparison measures the change in mean absolute error (MAE) for Cp and Cf on identical test cases. The direction is **CNN with self-attention minus CNN**. Negative differences favor the augmented model. No accuracy claim follows from a change in architecture alone.

## Reproduce the environment

Use the [setup instructions](../README.md#setup) from a fresh checkout. For a study run, use Python 3.12 and the lockfile from the revision you want to reproduce.

```sh
uv sync --locked --python 3.12 --all-extras
uv pip check
```

Activate `.venv` as shown in the README before running the remaining commands. The sync installs the project in editable mode, along with Matplotlib and Pydantic. Development tools are opt-in. The Linux lock selects CPU PyTorch from the [official CPU index](https://download.pytorch.org/whl/cpu) and limits that index to PyTorch. The locked Mac wheels target Apple Silicon on macOS 14 or later. On a compatible Mac, the same environment supports CPU and MPS.

For an independent pip environment, activate a fresh virtual environment, install the desired [PyTorch build](https://pytorch.org/get-started/locally/) if needed, then run `python -m pip install ".[cache,plot]"` and `python -m pip check`. Use this path for CUDA training. Pip uses the project's dependency ranges, so its versions can differ from the lockfile.

Keep the source revision, `uv.lock`, prepared manifest and `run.json` with your results. If you used pip, also save `python -m pip freeze` from that environment. Record the Python version, device and driver where applicable. Even with the same package versions, devices and numerical kernels can produce different floating-point results.

## Verify the downloads

The [v0.5.0 release](https://github.com/superyuby/NeuraFOIL-Study/releases/tag/v0.5.0) provides the exact prepared cases and six trained models for this study. Save the [ZIPs and their checksums](../README.md#data-and-checkpoints) in `dist/`. If you use the GitHub CLI, this command downloads all four files.

```sh
gh release download v0.5.0 --repo superyuby/NeuraFOIL-Study --pattern "NeuraFOIL-*.zip*" --dir dist
```

On macOS or Linux, run the check for each ZIP you downloaded. Each command should print `OK`. Stop if verification fails.

```sh
(cd dist && shasum -a 256 -c NeuraFOIL-Weights-v0.5.0.zip.sha256)
(cd dist && shasum -a 256 -c NeuraFOIL-AirfRANS-v0.5.0.zip.sha256)
```

In Windows PowerShell, compare the SHA-256 values with the corresponding checksum files.

```powershell
Get-FileHash dist/NeuraFOIL-*.zip -Algorithm SHA256
Get-Content dist/NeuraFOIL-*.zip.sha256
```

From the checkout, extract each verified archive into a new directory. Skip the corresponding command if you already have the matching files.

```sh
python -m zipfile -e dist/NeuraFOIL-Weights-v0.5.0.zip runs/reference
python -m zipfile -e dist/NeuraFOIL-AirfRANS-v0.5.0.zip data/chebyshev-v2
```

The [prepared database](https://github.com/superyuby/NeuraFOIL-Study/releases/download/v0.5.0/NeuraFOIL-AirfRANS-v0.5.0.zip) is derived from [AirfRANS](https://airfrans.readthedocs.io/en/latest/notes/dataset.html) and distributed under the [Open Database License v1.0](https://opendatacommons.org/licenses/odbl/1-0/). The [notice](AirfRANS-NOTICE.txt) in both archives describes the transformations and credits the source of the information used for the models and results. The dataset ZIP preserves the archived manifest and 1,000 NPZ files. It contains surface samples only. The original manifest predates per-case checksums, so verify the complete archive.

## Verify the recorded results

The README uses the six fits from [v0.4.0](https://github.com/superyuby/NeuraFOIL-Study/tree/v0.4.0). The [run configuration](../results/run.json), [split lists](../results/splits.json), [validation scores](../results/val.csv) and [test scores](../results/test.csv) are unchanged from that tag. In the archived configuration, `cp_x` is the old name for `station_grid`. Seed 42 divides the 800 development cases into training and validation. The 200 test cases come from the source manifest.

1. In `test.csv`, pair the two rows for each seed. The columns `cp`, `cf`, `cl` and `cd` hold MAEs in physical units. For each column, average the three CNN scores and the three attention scores separately. Compute the sample standard deviation of each triple with a denominator of two. Multiply both statistics for Cf and Cd by 10⁵ for display. The ± values describe the spread of the three runs.
2. Compute `100 × (attention mean / CNN mean − 1)` before rounding. For the plot, apply the same formula within each seed. With the plotting extra installed, run `python results/plot_seeds.py` to rebuild [seeds.png](../results/seeds.png) in place.
3. For the original [training curves](https://github.com/superyuby/NeuraFOIL-Study/blob/v0.4.0/results/training.png), histories and per-case differences, use the tagged archive. The commands below check the saved reports and 33,000 history rows using NumPy alone. Run them from a Git checkout with the tag available and a fresh destination path.

```sh
git worktree add --detach ../neurafoil-reference v0.4.0
cd ../neurafoil-reference
python -m scripts.verify_results
```

The archive contains per-case differences for Cp, Cf and Cd. It records lift per model, so the seed comparison for lift uses the six CSV rows. [New reports](#read-the-reports) also include per-case lift differences. Checking the saved numbers requires no training. Re-evaluating the six fits requires the two [release archives](#verify-the-downloads). Training new models requires only the prepared data.

## Exploratory field checks

We computed the [supplementary scores](../results/supplementary.csv) from the same six checkpoints on the cached validation and test splits using PyTorch 2.6.0 on CPU. The model weights, training objective, checkpoint choices and original CSVs are unchanged. These additional comparisons were chosen after inspecting the original results.

| Mean absolute difference | Validation change | Test CNN | Test CNN + self-attention | Test change |
|---|---:|---:|---:|---:|
| Cp weighted by chord | −45.4% | 0.00647 | 0.00362 | −44.0% |
| Cf weighted by chord | −33.8% | 2.23e-05 | 1.62e-05 | −27.5% |
| Pressure lift vs CFD pressure lift | −60.7% | 0.00721 | 0.00320 | −55.6% |
| Pressure lift vs total CFD lift | −60.0% | 0.00729 | 0.00328 | −55.0% |
| Integrated drag vs total CFD drag | −72.0% | 0.00250 | 0.000777 | −68.9% |
| Integrated vs direct drag | −72.8% | 0.00249 | 0.000765 | −69.3% |

- **Chord weighting.** The primary Cp and Cf scores give every station equal weight, which emphasizes the densely sampled ends. Here we integrate absolute error with the trapezoidal rule in normalized chord position ξ from 0 to 1, then average the two surfaces and the cases equally.
- **Lift from pressure (`cl_pressure`).** We integrate predicted Cp and CFD Cp with the same geometry, stations and integration rule. The error measures how well we recover the pressure contribution to lift.
- **Pressure alone as an estimate of total lift (`cl_from_cp`).** We compare the same predicted pressure integral with total CFD lift. The stored Cf gives only the component of wall shear parallel to the freestream, so this estimate omits viscous lift. Even with perfect Cp, this error can be nonzero. Integrating sampled CFD pressure can also introduce numerical error.
- **Drag (`cd_from_fields`).** We integrate pressure and freestream shear along the contour and compare with total CFD drag. The last row (`cd_gap`) measures agreement with the model's direct drag prediction. Both predictions can agree and still be wrong.

To reproduce the README's direct vs. integrated comparison, match the six rows in [test.csv](../results/test.csv) with the test rows in [supplementary.csv](../results/supplementary.csv) by seed and variant. Check that the split and weight fingerprints match. For each model, average each MAE over the three seeds before computing ratios. Use the unrounded means.

- **Total lift.** The percentage reduction in MAE relative to direct prediction is `100 × (1 − cl_from_cp / cl)`.
- **Total drag.** The ratio of integrated MAE to direct MAE is `cd_from_fields / cd`.

After [verifying and extracting both archives](#verify-the-downloads), run the commands below. The figure also requires the plotting extra. Run from the checkout with unused output paths. The two CSVs contain the six extra metrics alongside the usual scores. The supplementary table compares seed means using the same percentage formula as the primary results. Both exploratory tables in the README show unscaled coefficient errors. Only the main results table scales Cf and Cd by 10⁵ for display. Match by split, seed and variant, then compare the split and weight fingerprints before comparing numbers. Small floating-point differences across systems are expected.

```sh
python compare.py --weights runs/reference --split val --csv runs/recheck-val.csv
python compare.py --weights runs/reference --split test --csv runs/recheck-test.csv
python -m results.plot_predictions --weights runs/reference --out runs/recheck.png
```

The [figure script](../results/plot_predictions.py) verifies the test and model fingerprints and prints the number of cases with lower seed-mean MAE for Cp and Cf. It ranks the CNN's per-case Cp MAEs averaged over seeds, taking ranks 100 and 190 of 200 with manifest order breaking ties. The upper-surface curves show the mean prediction over seeds. The table averages errors computed separately for each seed.

## Prepare AirfRANS

For the published scores, use the [prepared release](#verify-the-downloads) and run `python study.py --check`. The conversion below is optional and needs an unused destination.

For a new conversion, the input is the original [OF_dataset.zip](https://data.isir.upmc.fr/extrality/NeurIPS_2022/OF_dataset.zip) from [AirfRANS](https://airfrans.readthedocs.io/en/latest/notes/dataset.html#downloading-the-dataset). The cropped VTK release lacks the OpenFOAM files used here.

```sh
python preprocess.py --source "../OF_dataset" --out data/chebyshev-v2 --seed 42
```

Quote paths containing spaces. In Windows PowerShell, a source path such as `"D:/CFD data/OF_dataset"` also works. The source stays read-only. The output must be a new directory. A failed conversion discards its temporary files.

1. Read `full_train` and `full_test` from the supplied AirfRANS `manifest.json`. Sort the training names and shuffle with NumPy’s `default_rng(42)`. Reserve the first 80 of 800 for validation. Keep all 200 test cases in their original order.
2. For each SST case, read the `aerofoil` patch from `constant/polyMesh`. The [reader](../neurafoil/data/openfoam.py) supports the dataset’s ASCII fields and gzip-compressed mesh and field files. It expects extruded quadrilateral wall faces.
3. At the final integer solution time, use the owner-cell pressure for the zero-gradient wall and read the patch `wallShearStress`. Pressure comes from the uniform or counted scalar `internalField`. The reader selects `Cl` and `Cd` by name from the `# Time` header in `postProcessing/forceCoeffs1/0/coefficient.dat`. The final row must match the solution time.
4. Sort upper and lower faces separately, average coincident stations and interpolate each field linearly. Write one compressed NPZ per case and a manifest recording the split, grid, seed, viscosity, source manifest hash and a checksum for each case.

An existing NeuraFOIL wall cache can speed up step 2. With the optional `cache` extra installed, add `--surface-cache "../openfoam_surface_fields"` to the command. Keep `--source` for the official manifest. [Pydantic checks](../neurafoil/data/cache.py) the cache metadata, including the patch and kinematic units. Each file must hold face centres, oriented area vectors, pressure, raw shear and the matching force record. Already interpolated cases cannot recover the native wall resolution.

The reference force checks below used cached wall faces. The [integration test](../tests/integration/test_preprocessing.py) compares both readers on synthetic OpenFOAM cases. Agreement across the complete raw and cached AirfRANS datasets has yet to be verified. The prepared manifest and study metadata identify the source.

### Physical conventions

The case name supplies speed $U$ in m/s and incidence $\alpha$ in degrees. Use a one-metre chord, $\nu=1.56\times10^{-5}$ m²/s and zero reference kinematic pressure. With $q=U^2/2$ and $\hat d=(\cos\alpha,\sin\alpha,0)$,

$$
C_p=p/q,\qquad C_f=-\boldsymbol{\tau}_{\mathrm{wall}}\cdot\hat d/q,\qquad Re=Uc/\nu.
$$

OpenFOAM reports the wall traction on the fluid. The negative sign gives the body force projected along the freestream. A negative vertical component of the outward fluid area vector identifies the upper branch. A positive component identifies the lower branch.

### Chord grid and file format

The [grid](../neurafoil/data/grid.py) has 200 ascending Chebyshev–Lobatto nodes per surface, including both edges.

$$
\xi_i=\frac{1-\cos(\pi i/199)}{2},\qquad x_i/c=x_{\rm LE}+(1-x_{\rm LE})\xi_i,\qquad i=0,\ldots,199.
$$

The minimum wall-face centre coordinate $x_{\rm LE}$ approximates the nose in chord units. It can be negative. Both branches share this origin. Each must reach within 0.001 chord of both the mapped nose and the unit trailing edge. The reader rejects zero-area faces and vertical faces whose normal cannot identify the branch.

Outside a branch’s face range, the nearest field value extends to the endpoint. When the two first ordinates differ by at most 0.0001 chord lengths, their average closes the nose. Pressure and shear retain their own values on each side.

Each file contains the following `float32` arrays.

| Field | Shape | Contents |
|---|---|---|
| `station_grid` | 200 | Shared parameter $\xi$ from 0 to 1 |
| `x_le` | scalar | Most upstream face-centre x/c for this case |
| `airfoil_y` | 2 × 200 | Vertical coordinates divided by chord, upper surface first |
| `flow_params` | 3 | Sine and cosine of incidence, then (Re − 2,000,000) / 4,000,000 |
| `cp`, `cf` | 2 × 200 each | Pressure and drag-direction wall shear coefficients, upper surface first |
| `coeffs` | 2 | Cl, Cd |

The three disjoint lists `full_train`, `full_val` and `full_test` use case names without extensions. To move the dataset between machines, copy the complete prepared directory. Supply `--data "path/to/chebyshev-v2"` to training and comparison. No absolute source paths are stored. Both scripts and installed commands resolve default data and output paths from the current working directory.

The [case reader](../neurafoil/data/io.py) rejects damaged files, complex or nonfinite values, surface crossings larger than $10^{-7}$ chord, sine and cosine pairs whose squared length differs from one by more than $10^{-5}$, and nonpositive Reynolds numbers. For newly prepared data, full reads also verify each case against its manifest checksum. Older datasets remain usable without those checksums. For either format, the study rejects repeated geometry and flow inputs across the cases loaded so far.

The fifth input channel and the force calculation use physical x/c. Use `physical_stations(station_grid, x_le)` to reconstruct the coordinates for a case or batch.

### Check the sampled forces

[Force reconstruction](../neurafoil/data/forces.py) integrates pressure and drag-direction wall shear around the closed contour. The pressure force is rotated into the freestream axes. The stored shear projection supplies friction drag only, so the lift check compares pressure lift with total CFD lift. Use the original OpenFOAM coefficients as training targets.

With the optional wall cache, the 720 training cases gave a median absolute relative Cd error of 0.0631%, a 90th percentile of 0.2144% and a maximum of 0.5626%. The RMS difference in lift was 0.000211. Run the regression below with the prepared dataset in the default directory. The test skips if those files are absent.

```sh
python -m unittest tests.integration.test_preprocessing.RawPipelineTest.test_force_reconstruction_on_airfrans_training_cases -v
```

## Inspect sampling and flow coverage

Use the optional `plot` extra to save figures without a display or a trained model. Choose unused paths for the figures. The commands below reproduce the examples in the repository.

```sh
python plot.py sampling --naca 2412 --out runs/figures/sampling.png
python plot.py dataset --data data/chebyshev-v2 --out runs/figures/dataset.png
```

The [sampling figure](../results/sampling.png) marks the preprocessing stations on both surfaces. For the leading-edge close-up, the uniform markers follow the same closed profile by linear interpolation. The spacing curve plots each horizontal gap as a percentage of the chord at the interval midpoint.

The dataset figure reads only `flow_params`, `station_grid` and `x_le` after checking the manifest. Each point corresponds to a simulation. The plot recovers incidence from the stored sine and cosine with `atan2` and reverses the Reynolds-number scaling. It checks that all three splits share one grid.

![Reynolds number and angle of attack of all 1,000 AirfRANS cases by split](../results/dataset.png)

## Model and experiment

Both variants of [AirfoilCpNet](../neurafoil/model.py) process geometry at fixed resolution using convolutional stages of width 48, 96 and 128 channels. Feature-wise linear modulation (FiLM) conditions each stage on incidence and Reynolds number. Two local heads predict the upper and lower surface traces. A third head takes the mean over stations, appends the three flow features and predicts lift and drag.

Each stride-one convolution expands the longest local receptive field by its kernel width minus one. The encoder reaches 29 stations. The width-five field head extends that to 33. At inference, with frozen BatchNorm, fixed flow, fixed x/c and unchanged preprocessing statistics, a CNN field output can depend on at most 16 stations on either side. Its physical reach varies with Chebyshev spacing. Both coefficient predictions can already use the full chord through mean pooling.

With `attention=True`, a single residual block follows the last encoder stage. For batch size B and N stations, the code transposes the features from `[B, 128, N]` to `[B, N, 128]` and applies LayerNorm across channels at each station. Each of four heads uses 32-dimensional keys, queries and values. All sources are available to each target within the same airfoil.

$$
A_h = \operatorname{softmax}_{\mathrm{source}}(Q_h K_h^\top / \sqrt{32}),
\qquad
Z = X + \operatorname{Concat}_{h=1}^4(A_h V_h) W_O + b_O.
$$

Here X holds the original station vectors. Q, K and V are projections of the normalized vectors. The block transposes the result back to channels-first before the three heads. Position enters through the physical x/c feature. Both variants keep the same mean pooling for coefficients.

The CNN has 462,454 trainable parameters. LayerNorm adds 256 and attention adds 66,048, bringing the augmented model to 528,758. Within each seed, common layers start identically. Constructing the extra block preserves the CPU random stream, and attention dropout is zero. Initial predictions can differ because the residual attention output is active from the start. The experiment tests the benefit of adding this block. A parameter-matched local-attention control would help isolate the effect of communication range.

## Train and evaluate

For a quick CPU check on prepared cases, run one epoch per variant.

```sh
python train.py --both --epochs 1 --out runs/smoke
python compare.py --weights runs/smoke --split val
python predict.py --both --weights runs/smoke --naca 2412
```

The quick training command defaults to 100 epochs, a learning rate of 0.0008 and the directory `runs/quick`. Use the same path for `--out` during training and `--weights` during prediction and comparison. Choose a new output directory when repeating the trial.

For the full [study](../neurafoil/cli/study.py), keep the same device, training recipe and split for every seed. CPU is the default. Add `--device cuda` or `--device mps` to both commands to select a GPU.

```sh
python study.py --check
python study.py
```

The check validates split sizes, archive checksums and required field names. It parses array values only for training and validation. Custom training seeds must be distinct integers from 0 to 4,294,967,295. It prints a plan without creating a run folder or importing PyTorch. If PyTorch is absent, its version appears as `unavailable`. Training checks the requested device before creating the run folder.

**Split identity.** The plan records `split_ids_sha256` for the three ordered case lists. The [recorded split](../results/splits.json) used for the scores, dataset plot and force checks has digest `7c8f3358de443ad79bc2792c8dc0ec6dda39ec9ff7bc9a654391bda0a1e6c22b`. Treat it as a study-specific split until verified against the original AirfRANS manifest. The earlier app used a different partition. To check exact membership and order for seed 42, run this Python snippet from the checkout with the original dataset available.

```python
from pathlib import Path

from neurafoil.data.io import read_manifest
from neurafoil.data.preprocessing import split_cases

expected = split_cases(Path("../OF_dataset/manifest.json"), seed=42)
actual = read_manifest(Path("data/chebyshev-v2/manifest.json"), prepared=True)
print({split: actual[split] == names for split, names in expected.items()})
```

By default, `compare.py` scores every seed in the study’s `run.json`. Standalone weights without a plan default to seed 42. A malformed plan or a broken link stops automatic seed selection. While a study is still running, use `--seeds` to pick finished seeds for a validation comparison. With `--split test`, this plan also determines which pairs must finish before any test array is scored, even when requesting a subset of seeds. For standalone weights without a study plan, only the requested pairs are checked. Validation comparisons and `predict.py --both` also require a completed, matched pair for every requested seed.

To fit only one encoder, pass `--no-self-attention` for the CNN or `--self-attention` for the augmented CNN. The shorter spellings `--no-attention` and `--attention` are aliases for the same boolean. All three commands (`train.py`, `study.py`, `predict.py`) accept the `--both` shortcut. A single-encoder study skips comparison. Checkpoints from the former attention-pooling experiment are incompatible.

| Setting | Full study |
|---|---|
| Pairing | CNN and CNN with self-attention for each seed (42, 43 and 44) |
| Schedule | 5,500 epochs, batch size 64, 12 updates per epoch |
| Optimizer | AdamW, weight decay 0.0005, gradient norm clipped to 1 |
| Learning rate | Cosine decay from 0.0002 to 0.000001 |
| Checkpoint selection | Lowest weighted normalized MAE on the unreflected validation split |
| Output | `runs/self-attention` |

### Training objective

The [training loss](../neurafoil/training.py) and the score used for checkpoint selection are the same weighted mean absolute error. Let $E_q$ denote the MAE for quantity $q$ in the original coefficient units, and $s_q$ its fixed training scale.

$$
\mathcal L =
0.4\,\frac{E_{C_p}}{s_{C_p}} +
0.4\,\frac{E_{C_f}}{s_{C_f}} +
0.1\,\frac{E_{C_l}}{s_{C_l}} +
0.1\,\frac{E_{C_d}}{s_{C_d}}.
$$

For each surface field, average over the two surfaces and 200 stations per case, then average the cases. For lift and drag, average the absolute errors across cases. Each station has equal weight, so the denser edge regions receive more weight per unit chord. The coefficient head averages two normalized errors. Its weight of 0.2 gives 0.1 to each coefficient. These weights prioritize the two field outcomes. They do not determine the fraction of the gradient produced by each head.

**How we set the scales.** Fit a reference predictor on the training cases and their reflections, with both orientations equally represented. At each station the reference predicts the median Cp and Cf across cases and surfaces. Reflection swaps the branches, so each surface has the same median profile. For each of Cl and Cd the reference predicts one median. For each quantity, its reference MAE over all cases and positions gives **one scalar** $s_q$. A zero scale makes this normalization undefined and stops training.

The [dataset](../neurafoil/data/dataset.py) transforms each target to $(q-m_q)/s_q$, where $m_q$ is the corresponding reference value. [Prediction](../neurafoil/inference.py) applies the inverse transform. Subtracting the reference cancels in the residual, so a fixed physical error has the same cost anywhere on either surface. The reference itself scores 1 on the training split up to rounding. A loss of 0.1 describes a weighted error relative to these training scales. It does not imply a 10% physical error on every case.

**Reflection and inputs.** Only training cases determine the [normalization statistics](../neurafoil/data/normalization.py). Training reflects each case with probability 0.5. Reflection swaps and negates the ordinates, swaps the two Cp and Cf traces and changes the signs of lift and the sine of incidence. Drag, the cosine of incidence and Reynolds number stay fixed. Standardize geometry and flow using both orientations. The geometry channels are the normalized upper and lower ordinates, their difference, their mean and physical x/c. Validation and test cases keep their original orientation.

The plan identifies the loss as `median_scaled_mae_v1` and lists the three head weights and four scales. Earlier checkpoints use incompatible target transformations. Start a fresh fit using the same prepared cases.

### Resume an interrupted study

After the previous process exits, repeat the study command with the same device and options, adding `--resume`. For example, on a Mac using MPS, run the following command.

```sh
python study.py --device mps --resume
```

Run metadata in `run.json` includes the variants, package source fingerprint, preprocessing metadata, optimization settings, NumPy and PyTorch versions, and a fingerprint of the split lists and training and validation arrays. This includes local edits to the package. Archive the matching source revision alongside the report. If the package source has changed since launch, automatic scoring stops. Restore the matching version and use `--resume --check` to verify the plan before resuming.

Freshly prepared cases with identical training and validation arrays retain the same data fingerprint when manifest checksums are added. Scoring also recognizes older fingerprints that included checksums if the original checksum list still matches. When `test.csv` already records a `split_sha256`, both scoring commands check the test cases against it before predicting. Without a recorded fingerprint, the first test evaluation has no previous result to check against.

After epoch 1, every 50 epochs and at the final epoch, the command publishes a CSV history and a `.resume.pt` snapshot with current weights, the corresponding best checkpoint, optimizer, scheduler and random states. On resume, the saved history and its best checkpoint are restored together. Epochs after that snapshot are replayed. Completed fits skip further optimization. Before the first snapshot, an interrupted fit starts from its seed. Resume stops if a history or best checkpoint lacks its recovery snapshot, or if a snapshot conflicts with completed weights.

If a file is damaged, first back up the entire run folder. With a matching, intact `.resume.pt`, move only the damaged best checkpoint or history CSV out of the folder and resume. The snapshot contains both. If the snapshot itself is damaged, restore a matching backup or start a fresh run in another folder. Keep any usable weights. Use a fresh `--out` directory for different settings.

### Read the reports

After all fits finish, the [report writer](../neurafoil/report.py) produces the following files in the study folder.

| Validation | Test | Contents |
|---|---|---|
| `val.md` | `test.md` | Mean errors, per-seed differences and paired 95% intervals |
| `val.csv` | `test.csv` | One row per fitted model |
| `val_cp.csv` | `test_cp.csv` | Change in mean absolute pressure error by case and seed |
| `val_cf.csv` | `test_cf.csv` | Change in mean absolute shear error by case and seed |
| `val_cl.csv` | `test_cl.csv` | Change in absolute Cl error by case and seed |
| `val_cd.csv` | `test_cd.csv` | Change in absolute Cd error by case and seed |

The per-model CSVs distinguish the best validation epoch from the total completed epochs. They include the loss identifier, four target scales, best validation loss and fingerprints of the weights, training data, scored split and source code used for training and evaluation. To check a validation row, substitute its four MAEs and scales into the training objective above. The result should match `best_val_loss` up to floating-point rounding.

Before scoring, `compare.py` and `study.py` recompute validation loss for every required model. A nonfinite loss or a difference greater than 5% of the saved loss stops scoring. This tolerance allows for numerical differences across devices. A smaller difference can still hide a large change in one coefficient. Check the per-metric errors and source fingerprints as well.

`predict.py` has no validation cases for this check. After editing the code, run `compare.py` once with the same `--weights`. It needs both models of a seed and the prepared cases. On resume, identical reports are preserved and missing files can be regenerated. A conflicting report stops publication for that split and leaves the existing files intact.

The percentage change compares the mean error of the attention models with the mean error of the CNNs. Divide the first mean by the second, subtract 1 and multiply by 100. A seed with a large CNN error can strongly affect that percentage. Read the number of seeds favoring attention alongside it.

For each case, the [estimator](../neurafoil/metrics.py) averages absolute errors over both surfaces and all stations for each field. It computes the paired error difference for Cp, Cf, Cl and Cd, averages across seeds within each case and resamples cases 5,000 times. Each interval describes variation across cases for the fitted models. It excludes retraining uncertainty and does not provide a simultaneous guarantee for multiple metrics. Report both field outcomes, even if they disagree. Three seeds offer limited precision on variation due to training randomness.

The leading-edge error compares predicted and true minimum Cp for each surface separately over the first 10% of the nose-to-tail interval, then averages the absolute errors. It measures peak magnitude, not location. Additional outcomes include Cl and Cd MAE, the 95th percentile of absolute Cd error and mean absolute Cd error above 12.5° absolute incidence when available.

### Check distant sensitivity

The [validation check](../neurafoil/evaluation.py) adds a smooth bump to the upper surface within the first 10% of the interval. Its peak height is 0.001 chord at 5%. The lower surface, flow conditions and physical station coordinates stay fixed. The check reuses the ordinary validation predictions and measures the mean absolute changes in predicted Cp and Cf on both surfaces over the last 30% of the interval.

These regions lie beyond the CNN receptive field, so its distant response should be zero up to numerical precision. A response demonstrates a path for information to travel. Even a randomly initialized global mixer can produce one. The diagnostic has no new CFD labels and gives no evidence that the changed prediction is physically correct. Inspect held-out field errors separately.

## Reference checkpoint bundle

The v0.5.0 bundle pairs the six best models from the v0.4.0 study with the current checkpoint format. The numerical weights are unchanged. Use checkpoints with `station_grid` in their normalization statistics. The original ZIP used `cp_x`, a name that still appears in the historical training record. The archive contains both variants for seeds 42, 43 and 44, plus the recorded `run.json` and `test.csv`. The fitted normalization is included. Training snapshots and the CFD data stay outside the archive.

**Using the released models.** [Verify and extract the weights](#verify-the-downloads) into `runs/reference`. The archive includes an AirfRANS notice alongside the models. To make a prediction without downloading the dataset, run

```sh
python predict.py --both --weights runs/reference --seed 42 --naca 2412 --aoa 5 --re 3000000
```

For the [exploratory checks](#exploratory-field-checks), extract the prepared dataset as well.

**Building the bundle.** From a checkout with the six reference checkpoints in the current format, run the following command using fresh output paths. The [packaging script](../scripts/package_weights.py) checks the fitted pairs, training recipe, epochs, validation losses and model fingerprints against the study records before writing the ZIP and its checksum. It does not publish either file.

```sh
python -m scripts.package_weights --weights runs/self-attention --out dist/NeuraFOIL-Weights-v0.5.0.zip
```

## Predict on another machine

Copy the best checkpoints for a seed (for example `cnn_42.pt` and `self_attention_42.pt`) into the same folder and pass that folder with `--weights`. Keep the matching source version and run settings. Predictions load on CPU. This example uses the default run directory.

```sh
python predict.py --both --weights runs/self-attention --seed 42 --naca 2412 --aoa 5 --re 3000000 --save runs/example.npz
```

For a prepared case, use `--input "case.npz"` in place of the NACA and flow options. Its `station_grid` must match the checkpoint. Chebyshev models also need the scalar `x_le`. The [NACA generator](../neurafoil/data/naca.py) offsets thickness normal to the camber line, closes the trailing edge and splits the contour at the actual nose.

The training simulations cover angles from -5° to 15° and Reynolds numbers from 2 to 6 million. Outside that range, the command prints a warning because the results can be far off. For a symmetric airfoil between -15° and -5°, the warning is only a precaution, because training also uses reflected cases. A single model whose training is not marked as finished also gives a warning.

The shape check expects roughly 5–20% thickness. For NACA codes it accepts symmetric profiles, four-digit profiles with up to 7% camber at 20–70% chord, and non-reflex five-digit codes with first digit 1–4 and second digit 3–5. A reflex camber line bends up near the tail. These are conservative screening thresholds. The training parameters vary continuously.

For a file, the command checks the thickness, the nose, the tail and whether any height is far from the training data, but not the camber line. Give heights as fractions of the chord, with the tail at height zero. The final three samples can repeat the last wall height. The command estimates the tip height by extending the midline from the preceding two stations. A vertical offset above 0.00005 chord in either direction triggers a warning. This is a screening rule for the study grid. It cannot certify accuracy for a new shape.

For NACA inputs, prediction uses the same trailing-edge sampling convention as the web and iPhone apps. CFD preprocessing extends the last wall-face height to the edge. For the analytic profile, the predictor estimates this height on each side at a distance of 0.000354 chords from the tip, the median across 1,440 training surfaces. For `--input`, this conversion runs only when both tip heights are within $10^{-7}$ chord of zero and the preceding station still separates the two surfaces. It leaves prepared and open tails unchanged, even if the last two samples differ slightly. The sampling plot shows the closed outline. Use `--save` to record the exact model inputs for reuse with `--input`.

The output includes the geometry and flow plus `cp`, `cf` and `coeffs` prefixed with `cnn_` or `self_attention_`. Only the augmented model emits `self_attention_weights` with shape `[4, 200, 200]` for one case. Each row represents a target station and sums to one over source stations. With the optional `plot` extra, add `--plot runs/example.png` to see the traces and a heatmap averaged over heads. The axes use physical chord positions. The color scale normally ends at the 98th percentile so a few peaks do not darken the rest. If that percentile is zero, the scale uses the maximum weight. Use the saved per-head maps to inspect differences hidden by averaging. These weights describe feature mixing. They cannot establish physical causation.

## Development checks

Use Python 3.12. [pyproject.toml](../pyproject.toml) keeps runtime dependencies, optional features and development tools in one place. The `dev` group includes build, mypy, pre-commit and Ruff. With uv, the development group requires Python 3.12 or later while the package itself still supports Python 3.10.

**With uv**, run the following from the repository root, then activate `.venv`.

```sh
uv lock --check
uv sync --locked --python 3.12 --all-extras --group dev
uv pip check
```

**With pip**, activate a separate Python 3.12 virtual environment. The `--group` option requires pip 25.1 or later.

```sh
python -m pip install "pip>=25.1"
python -m pip install -e ".[cache,plot]" --group dev
python -m pip check
```

Both setups install the Python source in editable mode. Run `pre-commit install` once per clone. Then use the same commands in either activated environment.

```sh
pre-commit run --all-files
python -m mypy
python -m unittest discover -s tests -v
python -m build
```

The [hooks](../.pre-commit-config.yaml) use Ruff from the active environment. They check staged Python files for lint and formatting errors, scan text for conflict markers and trailing whitespace, and reject local data, experiment outputs and checkpoints. Fix reported issues, review the changes and stage them again.

To check preprocessing and numerical routines in an environment with NumPy, run the following subset.

```sh
python -m unittest tests.unit.test_preprocessing tests.integration.test_preprocessing tests.unit.test_metrics tests.unit.test_normalization
```

### Update dependencies

Edit the dependency declarations in [pyproject.toml](../pyproject.toml). Let uv generate [uv.lock](../uv.lock), including indirect dependencies, platform choices and artifact hashes. There is no separate requirements file to maintain.

| Goal | Command |
|---|---|
| Refresh the lock after editing dependencies, keeping compatible versions where possible | `uv lock` |
| Deliberately upgrade one dependency within its allowed range | `uv lock --upgrade-package numpy` |
| Check whether the project and lockfile agree without rewriting the lock | `uv lock --check` |
| Apply the reviewed versions to the development environment | `uv sync --locked --python 3.12 --all-extras --group dev` |

Review the lockfile diff, run the checks above and include the updated lock with any dependency changes. For an existing study, keep the original environment until the run finishes. Switching versions can invalidate a resume plan.

### What CI checks

The [workflow](../.github/workflows/tests.yml) runs on pushes, pull requests and manual dispatch.

| Job | What it checks |
|---|---|
| Packaging on Linux, Python 3.12 | Verify the lock, install only the locked `dev` group, run pre-commit, build a source distribution and then a wheel from it. |
| Locked tests with uv | Install the package with both extras on Linux, macOS and Windows using Python 3.12, plus Linux on Python 3.10. Run strict mypy on Linux with Python 3.12. |
| Independent pip install on Linux, Python 3.12 | Install CPU PyTorch and resolve the package, extras and development group directly from `pyproject.toml`. |

Each test job checks installed dependencies, runs the test suite on CPU and exercises all six installed commands outside the checkout. Synthetic cases and temporary checkpoints let CI run without private CFD files or a GPU.
