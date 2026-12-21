# Reproducing the NeuraFOIL self-attention study

The main comparison measures the change in mean absolute error (MAE) for Cp and Cf on identical test cases. The direction is **CNN with self-attention minus CNN**. Negative differences favor the augmented model. No accuracy claim follows from a change in architecture alone.

## Replay the recorded study

The [archived configuration](../results/run.json) records MPS, PyTorch 2.16.0 and NumPy 2.5.5. Training used Python 3.12. The two variants share the same ordered [case IDs](../results/splits.json), including a fixed 80-case validation split. The test cases were excluded from fitting and checkpoint selection for this comparison. AirfRANS was also used in earlier development, so this is a within-dataset comparison. Treat the partition as study-specific until checked against the original release.

### Inspect the archived evidence

The [results directory](../results) includes six epoch histories, the study plan, case IDs, model scores and per-case differences. The following commands need no checkpoints or CFD data. The first uses only NumPy and the standard library. The second requires the plot extra.

```sh
python -m scripts.verify_results
python -m scripts.plot_training --out runs/figures/training.png
```

The verifier reconstructs each selected score from validation MAEs and fixed training scales, checks that the same checkpoint identities appear in both splits and rebuilds the two reports. It trusts the input scores. A fresh forward pass requires the weights and, for scoring, the matching arrays. The [convergence figure](../results/training.png) shows 50-epoch block medians with 10th to 90th percentiles within each block. The numbers below the panels are minima of the unsmoothed validation series.

### Use the companion checkpoints

Place `NeuraFOIL-Weights.zip` beside the README. Compare the output below with [the recorded archive digest](../results/weights.sha256) before extracting. Use a fresh destination. The archive holds the six validation-selected checkpoints and their `run.json`. It omits recovery state and CFD data.

```sh
python -c "import hashlib, pathlib; print(hashlib.sha256(pathlib.Path('NeuraFOIL-Weights.zip').read_bytes()).hexdigest())"
python -m zipfile -e NeuraFOIL-Weights.zip runs
python predict.py --weights runs/reference --both --seed 42 --naca 2412 --aoa 5 --re 3000000
```

The archive digest identifies the ZIP bytes. The `weights_sha256` columns in the score tables identify the model tensors and buffers independently of serialization. The package source fingerprint covers Python files under `neurafoil/`. The Git revision also identifies the scripts, tests, documentation and archived measurements.

### Recreate the evaluation inputs

The reference run used native wall fields from a local cache. Reprocessing all 1,000 cached cases with the current package reproduced the saved float32 arrays exactly. The public raw OpenFOAM path is described [below](#prepare-airfrans). The two readers agree on synthetic fixtures. A comparison on all raw AirfRANS cases is still needed. The cache and prepared arrays are excluded from Git.

First prepare the data using the standard command below. For **replaying the completed comparison only**, the following helper reads all three splits, including test values, to verify array identity. It checks the input case checksums when present, copies the cases into a new directory in the recorded partition and verifies the training and validation fingerprint plus the test fingerprint before publishing. The original run used a manifest without per-case hashes. The helper reproduces that format in the copy and preserves the source description. It leaves the original data untouched.

```sh
python -m scripts.prepare_reference --data data/chebyshev-v2 --out data/reference
python compare.py --weights runs/reference --data data/reference --seeds 42 43 44 --split val
python compare.py --weights runs/reference --data data/reference --seeds 42 43 44 --split test
```

If any fingerprint differs, keep the dataset separate and report a new study. To train again on verified reference inputs use `python study.py --both --data data/reference --out runs/repeat --device mps` on a compatible Mac. For a fresh experiment with the source dataset’s own partition, follow the standard procedure below and reserve test scoring until all fits are complete.

## Prepare AirfRANS

Follow the [setup instructions](../README.md#setup). The input is the original [OF_dataset.zip](https://data.isir.upmc.fr/extrality/NeurIPS_2022/OF_dataset.zip) from [AirfRANS](https://airfrans.readthedocs.io/en/latest/notes/dataset.html#downloading-the-dataset). The cropped VTK release lacks the OpenFOAM files used here.

```sh
python preprocess.py --source "../OF_dataset" --out data/chebyshev-v2 --seed 42
```

Quote paths containing spaces. In Windows PowerShell, a source path such as `"D:/CFD data/OF_dataset"` also works. The source stays read-only. The output must be a new directory. A failed conversion discards its temporary files.

1. Read `full_train` and `full_test` from the supplied AirfRANS `manifest.json`. Sort the training names and shuffle with NumPy’s `default_rng(42)`. Reserve the first 80 of 800 for validation. Keep all 200 test cases in their original order.
2. For each SST case, read the `aerofoil` patch from `constant/polyMesh`. The [reader](../neurafoil/data/openfoam.py) supports the dataset’s ASCII fields and gzip-compressed mesh and field files. It expects extruded quadrilateral wall faces.
3. At the final integer solution time, use the owner-cell pressure for the zero-gradient wall and read the patch `wallShearStress`. Pressure comes from the uniform or counted scalar `internalField`. The reader selects `Cl` and `Cd` by name from the `# Time` header in `postProcessing/forceCoeffs1/0/coefficient.dat`. The final row must match the solution time.
4. Sort upper and lower faces separately, average coincident stations and interpolate each field linearly. Write one compressed NPZ per case and a manifest recording the split, grid, seed, viscosity, source manifest hash and a checksum for each case.

An existing NeuraFOIL wall cache can replace the raw reads in steps 2 and 3. With the optional `cache` extra installed, add `--surface-cache "../openfoam_surface_fields"` to the command. Keep `--source` for the official manifest. [Pydantic checks](../neurafoil/data/cache.py) the cache metadata, including the patch and kinematic units. Each file must hold face centres, oriented area vectors, pressure, raw shear and the matching force record. Already interpolated cases cannot recover the native wall resolution.

The [integration test](../tests/integration/test_preprocessing.py) compares both readers on synthetic OpenFOAM cases. The prepared manifest and study metadata identify the source.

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
| `cp_x` | 200 | Shared parameter $\xi$ from 0 to 1 |
| `x_le` | scalar | Most upstream face-centre x/c for this case |
| `airfoil_y` | 2 × 200 | Vertical coordinates divided by chord, upper surface first |
| `flow_params` | 3 | Sine and cosine of incidence, then (Re − 2,000,000) / 4,000,000 |
| `cp`, `cf` | 2 × 200 each | Pressure and drag-direction wall shear coefficients, upper surface first |
| `coeffs` | 2 | Cl, Cd |

The three disjoint lists `full_train`, `full_val` and `full_test` use case names without extensions. To move the dataset between machines, copy the complete prepared directory. Supply `--data "path/to/chebyshev-v2"` to training and comparison. No absolute source paths are stored. Both scripts and installed commands resolve default data and output paths from the current working directory.

The [case reader](../neurafoil/data/io.py) rejects complex or nonfinite values, surface crossings larger than $10^{-7}$ chord, sine and cosine pairs whose squared length differs from one by more than $10^{-5}$, and nonpositive Reynolds numbers. For newly prepared data, full reads also verify each case against its manifest checksum. Older datasets remain usable without those checksums. For either format, the study rejects repeated geometry and flow inputs across the cases loaded so far.

The fifth input channel and the force calculation use physical x/c. Use `physical_stations(cp_x, x_le)` to reconstruct the coordinates for a case or batch.

### Check the sampled forces

[Force reconstruction](../neurafoil/data/forces.py) integrates pressure and drag-direction wall shear around the closed contour. The pressure force is rotated into the freestream axes. The stored shear projection supplies friction drag only, so the lift check compares pressure lift with total CFD lift. Use the original OpenFOAM coefficients as training targets.

With the optional wall cache, the 720 training cases gave a median absolute relative Cd error of 0.0631%, a 90th percentile of 0.2144% and a maximum of 0.5626%. The RMS difference in lift was 0.000211. Run the regression below with a prepared dataset in the default directory. The precise values depend on the split. The test skips if those files are absent.

```sh
python -m unittest tests.integration.test_preprocessing.RawPipelineTest.test_force_reconstruction_on_airfrans_training_cases -v
```

## Inspect sampling and flow coverage

Use the optional `plot` extra to save figures without a display or a trained model. Choose unused paths for the figures. The dataset plot uses the partition in the supplied directory. To reproduce the archived figure, use the verified reference copy with `--data data/reference`.

```sh
python plot.py sampling --naca 2412 --out runs/figures/sampling.png
python plot.py dataset --data data/chebyshev-v2 --out runs/figures/dataset.png
```

The [sampling figure](../results/sampling.png) marks the preprocessing stations on both surfaces. For the leading-edge close-up, the uniform markers follow the same closed profile by linear interpolation. The spacing curve plots each horizontal gap as a percentage of the chord at the interval midpoint.

The dataset figure reads only `flow_params`, `cp_x` and `x_le` after checking the manifest. Each point corresponds to a simulation. The plot recovers incidence from the stored sine and cosine with `atan2` and reverses the Reynolds-number scaling. It checks that all three splits share one grid.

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

The check validates the split sizes, verifies the presence of the held-out files and loads only training and validation arrays. Custom training seeds must be distinct integers from 0 to 4,294,967,295. It prints a plan without creating a run folder or importing PyTorch. If PyTorch is absent, its version appears as `unavailable`. Training checks the requested device before creating the run folder.

**Split identity.** The plan records `split_ids_sha256` for the three ordered case lists. The recorded split used for the study and force checks has digest `7c8f3358de443ad79bc2792c8dc0ec6dda39ec9ff7bc9a654391bda0a1e6c22b`. Treat it as a study-specific split until verified against the original AirfRANS manifest. To check exact membership and order for seed 42, run this Python snippet from the checkout with the original dataset available.

```python
from pathlib import Path

from neurafoil.data.io import read_manifest
from neurafoil.data.preprocessing import split_cases

expected = split_cases(Path("../OF_dataset/manifest.json"), seed=42)
actual = read_manifest(Path("results/splits.json"), prepared=True)
print({split: actual[split] == names for split, names in expected.items()})
```

For `compare.py --split test`, a study’s `run.json` determines which pairs must finish before the first test file is opened, even when requesting a subset of seeds. For standalone weights without a study plan, only the requested pairs are checked. Validation comparisons and `predict.py --both` also require a completed, matched pair for every requested seed.

To fit only one encoder, pass `--no-self-attention` for the CNN or `--self-attention` for the augmented CNN. The shorter spellings `--no-attention` and `--attention` are aliases for the same boolean. All three commands (`train.py`, `study.py`, `predict.py`) accept the `--both` shortcut. A single-encoder study skips comparison.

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

The plan identifies the loss as `median_scaled_mae_v1` and lists the three head weights and four scales.

### Resume an interrupted study

After the previous process exits, repeat the study command with the same device and options, adding `--resume`. For example, on a Mac using MPS, run the following command.

```sh
python study.py --device mps --resume
```

Run metadata in `run.json` includes the variants, package source fingerprint, preprocessing metadata, optimization settings, NumPy and PyTorch versions, and a fingerprint of the split lists and training and validation arrays. This includes local edits to the package. Archive the matching source revision alongside the report. The fingerprints can detect changes but cannot recreate the files. If the package source has changed since launch, automatic scoring stops. Restore the matching version and use `--resume --check` to verify the plan before resuming.

After epoch 1, every 50 epochs and at the final epoch, the command publishes a CSV history and a `.resume.pt` snapshot with current weights, the corresponding best checkpoint, optimizer, scheduler and random states. On resume, the saved history and its best checkpoint are restored together. Epochs after that snapshot are replayed. Completed fits skip further optimization. Before the first snapshot, an interrupted fit starts from its seed. Resume stops if a history or best checkpoint lacks its recovery snapshot, or if a snapshot conflicts with completed weights. Keep the whole run folder together. Use a fresh `--out` directory for different settings. Floating-point results may vary across devices and PyTorch versions.

### Read the reports

After all fits finish, the [report writer](../neurafoil/report.py) produces the following files in the study folder.

| Validation | Test | Contents |
|---|---|---|
| `val.md` | `test.md` | Mean errors, per-seed differences and paired 95% intervals |
| `val.csv` | `test.csv` | One row per fitted model |
| `val_cp.csv` | `test_cp.csv` | Change in mean absolute pressure error by case and seed |
| `val_cf.csv` | `test_cf.csv` | Change in mean absolute shear error by case and seed |
| `val_cd.csv` | `test_cd.csv` | Change in absolute Cd error by case and seed |

The per-model CSVs distinguish the best validation epoch from the total completed epochs. They include the loss identifier, four target scales, best validation loss and fingerprints of the weights, training data, scored split and source code used for training and evaluation. To check a validation row, substitute its four MAEs and scales into the training objective above. The result should match `best_val_loss` up to floating-point rounding. On resume, identical reports are preserved and missing files can be regenerated. A conflicting report stops publication for that split and leaves the existing files intact.

For each case, the [estimator](../neurafoil/metrics.py) averages absolute errors over both surfaces and all stations for each field. It computes the paired error difference for Cp, Cf and Cd, averages across seeds within each case and resamples cases 5,000 times. Each interval describes variation across cases for the fitted models. It excludes retraining uncertainty and does not provide a simultaneous guarantee for multiple metrics. Report both field outcomes, even if they disagree. Three seeds offer limited precision on variation due to training randomness.

The leading-edge error compares predicted and true minimum Cp for each surface separately over the first 10% of the nose-to-tail interval, then averages the absolute errors. It measures peak magnitude independently of its location. Additional outcomes include Cl and Cd MAE, the 95th percentile of absolute Cd error and mean absolute Cd error above 12.5° absolute incidence when available.

### Check distant sensitivity

The [validation diagnostic](../neurafoil/diagnostics.py) adds a smooth bump to the upper surface within the first 10% of the interval. Its peak height is 0.001 chord at 5%. The lower surface, flow conditions and physical station coordinates stay fixed. In evaluation mode, the diagnostic measures the mean absolute changes in predicted Cp and Cf on both surfaces over the last 30% of the interval.

These regions lie beyond the CNN receptive field, so its distant response should be zero up to numerical precision. A response demonstrates a path for information to travel. Even a randomly initialized global mixer can produce one. The diagnostic has no new CFD labels and gives no evidence that the changed prediction is physically correct. Inspect held-out field errors separately.

## Predict on another machine

Copy the best checkpoints for a seed (for example `cnn_42.pt` and `self_attention_42.pt`) into the same folder and pass that folder with `--weights`. Keep the matching source version and run settings. Predictions load on CPU. This example uses the default run directory.

```sh
python predict.py --both --weights runs/self-attention --seed 42 --naca 2412 --aoa 5 --re 3000000 --save runs/example.npz
```

For a prepared case, use `--input "case.npz"` in place of the NACA and flow options. Its `cp_x` must match the checkpoint. Chebyshev models also need the scalar `x_le`. The predictor uses the stored heights directly, including when replaying an earlier prediction.

The output includes the geometry and flow plus `cp`, `cf` and `coeffs` prefixed with `cnn_` or `self_attention_`. Only the augmented model emits `self_attention_weights` with shape `[4, 200, 200]` for one case. Each row represents a target station and sums to one over source stations. With the optional `plot` extra, add `--plot runs/example.png` to see the traces and a heatmap averaged over heads. The axes use physical chord positions. Use the saved per-head maps to inspect differences hidden by averaging.

Use `python predict.py --both --benchmark` to print the PyTorch version, CPU intra-op thread count, parameter counts and median CPU latency for each model on the same case. The command alternates model order, performs five warm-ups, then times 30 single-case predictions per variant. It includes normalization and conversion back to physical units and excludes file loading, geometry generation, maps and plotting. Record the CPU model alongside the timing output. This benchmark does not measure MPS or Core ML deployment speed.

### Standalone NACA inputs

The [NACA generator](../neurafoil/data/naca.py) offsets thickness normal to the camber line, closes the trailing edge and splits the contour at the actual nose. The sampling plot shows this closed geometry. The CFD training inputs extend the last available wall-face height to the trailing edge because the mesh samples face centres.

Starting with `v0.4.1`, `--naca` approximates that final face on each surface independently. Its distance from the tip at (1, 0) is 0.000354 chord, the rounded median Euclidean distance across the 1,440 training surfaces. The predictor interpolates the height at this radius between adjacent sampled points and repeats it at every station closer to the tip. The physical x coordinates stay fixed. For NACA 2412 this changes the last three heights per side. The number can differ between surfaces.

This approximation aligns inputs with the deployment apps. The network predicts all fields and forces directly. Accuracy on a specific analytic profile still requires an independent reference solution. Use caution outside the nominal AirfRANS range of −5° to 15° incidence and Reynolds numbers of 2 to 6 million.

The original fits and evaluation used `v0.4.0` (commit `56f5d09`). To check the package fingerprint difference in a Git clone, run `git diff v0.4.0 v0.4.1 -- neurafoil/`. The sole package change is the standalone sampler in `data/naca.py`. CFD preprocessing, archived results, training and the six checkpoints are unchanged. Use the original revision for an exact source match or to resume an original fit.

## Development checks

For a fresh development checkout, activate a Python 3.12 environment and run the following commands. The [development tools](../requirements-dev.txt) are separate from the runtime dependencies.

```sh
python -m pip install -e ".[cache,plot]" -r requirements-dev.txt
pre-commit install
pre-commit run --all-files
python -m mypy
python -m unittest discover -s tests -v
python -m build
```

Run `pre-commit install` once per clone. The [hooks](../.pre-commit-config.yaml) use Ruff from your active environment. They check staged Python files for lint and formatting errors, scan text for conflict markers and trailing whitespace, and reject local data, experiment outputs and checkpoints. Fix reported issues, review the changes and stage them again.

The [CI workflow](../.github/workflows/tests.yml) runs on pushes, pull requests and manual dispatch. One job checks every tracked file and builds a source distribution and wheel. The test jobs run on CPU with synthetic cases and temporary checkpoints, then exercise the installed commands outside the checkout. The Linux Python 3.12 job also runs strict mypy. No private CFD files or GPU are required.

To check just preprocessing and the numerical routines in an environment with NumPy, run the following command.

```sh
python -m unittest tests.unit.test_preprocessing tests.integration.test_preprocessing tests.unit.test_metrics tests.unit.test_normalization
```
