# Reproduction archive — interaction without an interaction module

Code, logs and result tables for the paper

> **Interaction without an interaction module: a fixed first-order aggregate for many-body property prediction**

This repository contains the **code, logs and result tables**; the datasets themselves are
read from the CheMixHub collection by path.

Every file kept here either produces a number reported in the paper, or documents how such a
number was produced. Working notes are not part of the archive.

## What the experiments are about

A many-body system is a group of components combined at some composition, whose property
belongs to the group rather than to any component alone. Chemical mixtures are its canonical
instance. Two ways of modelling them are compared:

- **v(ex)** — *explicit interaction*: the per-component representations are consumed by a
  transformer over the components and a CLS token is read out, so a module sees several
  components at once. A cheaper variant, **v(ex)-simple** (`09_vex_simple/`), instead puts
  all atoms of a mixture into one graph and pools them by a masked mean.
- **v(im)** — *implicit interaction*: each component is encoded on its own, the vectors are
  combined by a weighted sum fixed in advance, and a small readout consumes the sum; no
  operation ever sees two components at once.

The claim is that the combination rule, rather than the interaction, is what fails when the
component count rises: a fixed first-order aggregate matches the explicit route under random
splits and leads it under component-count extrapolation, while the excess is carried by the
encoder that training shapes.

## Layout

| Directory | Contents | Where it appears |
|---|---|---|
| `common/` | engine, task registry, encoder, molecule-carving generator | — |
| `scripts/` | modelling scripts, split generation, table collection | — |
| `splits/` | the index is written on demand by `make_splits.py` from your own data root; every arm then reads that one `*.npz` | — |
| `01_composition/` | component-count extrapolation (nine tasks, four arms) | Table 1; Sections S2, S6 |
| `02_unseen_molecules/` | component-identity extrapolation (six tasks) | Section S4 |
| `03_target_value/` | target-value (extreme) extrapolation (ten tasks) | Section S5 |
| `04_synthetic/` | synthetic exactly-additive target, equal-weight aggregation ablation, label-noise and aggregation-order sweeps, and fixed-weight plus learnable residual weights | Fig. 4; Tables S8--S10 |
| `05_seed_stability/` | twenty seeds of both arms on MON, two on SPE, and a finite-pool synthetic scan; `scripts/stability_table.py` and `scripts/pool_scan.py` rebuild the tables | Table S8, Table S11 |
| `06_transfer/` | eight per-task encoder checkpoints and their vector cache | feeds `08` |
| `07_indistribution/` | official five-fold random CV, eight tasks | Section S3 |
| `08_small_labels/` | hundred-label comparison of encoders and descriptors | Table S7; Section S7 |
| `09_vex_simple/` | parameter-matched whole-graph variant | Section S1 |
| `10_ofet_transfer/` | external check on OFET device records: the pooled encoder replaces the molecular block inside the released OFETNow-ML pipeline | Table 3; Methods (SM) |
| `11_dta_transfer/` | external check on protein--ligand binding: the pooled encoder replaces the ligand GIN encoder in the GraphDTA pipeline (Davis, KIBA) | Table 4; Methods (SM) |
| `figures/` | current paper figure assets and scripts (`make_additive_figure.py`, `make_deviation_figure.py`) | Figs. 2--4 |

Each extrapolation directory has the same layers: `summary.csv` (the normalised table),
`runs/` (raw rows as the scripts write them) and `logs/` (one log per run). `09_vex_simple/`
writes one CSV per task and seed into `runs/` and the aggregated table into `results/`.

## Notes that are not obvious from the file names

**`01_composition/`** — the nine tasks are `drug`, `spe`, `iltk`, `ilteta`, `nist`, `miscible`,
`miscible_hvap`, `miscible_density`, `mon`; `logv` is absent because its mixtures are at most
binary, so training on $K\le2$ leaves no test rows. This axis uses no validation set and no
early stopping. The additive arm is ridge ($\alpha=10^{-2}$) rather than plain least squares:
mole fractions sum to one, so the component columns are collinear with the intercept, and the
unregularised solution diverges where one solvent carries almost all the weight — it changes
only the two IlT tasks (IlT $\kappa$ $-0.133\to+0.737$, IlT $\eta$ $0.007\to+0.818$) and moves
the rest by $\le 0.013$; `scripts/additive.py --plain` reproduces the unregularised numbers.
`scripts/run_k3.sh` produces the relaxed-ceiling row of Table S6 (`runs_k3/`), and
`scripts/split_statistics.py` writes `runs/split_statistics.csv`, the source of the solvent and
molar-mass fractions quoted in the text, and `scripts/regime_slopes.py` writes
`runs/regime_slopes.csv`, the exponents and levels of Table S12: it regresses the property on
$\log_{10}w_{\text{salt}}$ inside each of the two regimes the failing tasks are split into, and
compares the SPE groups at a matched salt fraction.

**`02_unseen_molecules/`** — six tasks; the three `miscible*` tasks are absent because they hold
only 81 unique molecules, too few for a partition that keeps the component-count distribution
aligned on both sides.

**`03_target_value/`** — both arms are produced by the engine's own threshold split
(`--split-by y --y-train 0.25 0.75 --y-test 0.10 0.90`), not from a stored `*.npz`; the two
arms therefore share one partition by construction.

**`06_transfer/`** — the encoders here are trained on **31** atom features (`pad_from=32`), not
the 44-feature vocabulary of the main pipeline (`common/engine.py` uses `pad_from=45`); the
shipped `ckpt/*.pt` and `scripts/out/encoder_cache.npz` belong to that 31-feature variant and
are what `08_small_labels/` reads. Training uses each task's full data, 100 epochs, seed 42.

**`07_indistribution/`** — three result files, one per arm: `runs/vim_5fold.csv` (v(im)),
`runs/vex_5fold_current.csv` (v(ex), the column reported in Table S3) and `runs/vex_5fold.csv`
(the AtomFormer whole-graph model, which is the v(ex)-simple column of Table S3).
`runs/baselines*.csv` hold the published benchmark values these are compared against.

**`08_small_labels/`** — `summary.csv` is the full grid, 192 rows = 2 protocols × 4 feature sets
× 3 aggregations × 8 tasks; table S7 reports the best cell per task and Section S7 breaks the
encoder side down by aggregation.

**`09_vex_simple/`** — the variant holds the parameter count equal to v(im) (1.23 million each);
`results/vsimple_composition_44d.csv` is the nine-task, three-seed table of Section S1.

**`10_ofet_transfer/`** — external validation on OFET device records inside the released
OFETNow-ML pipeline (clone it next to this directory or set `OFETNOW_ML`); rows are aligned
to `data/ofetnow_export.csv` by fingerprint bit patterns and the pooled encoder replaces the
molecular block. After RFECV over the pooled encoder's 2,048 dimensions together with the 45
processing/device features (313 / 233 kept, including 15 / 12 processing/device features) it
matches the released pipeline on mobility (F1 0.843) and exceeds it on carrier type
(macro-F1 0.923 against 0.913); table 3 of the main text.

**`11_dta_transfer/`** — external validation on protein--ligand binding inside the released
GraphDTA pipeline (clone it to `11_dta_transfer/GraphDTA` or set `GRAPHDTA_ROOT`). The frozen
pooled encoder replaces the GIN ligand encoder after a training-set reduction (Ridge,
ElasticNet or XGBoost RFECV; 384 / 512, 52 / 357, 48 / 328 dimensions on Davis / KIBA); both
arms are re-trained with validation-selected checkpoints. On KIBA the concordance index rises
from 0.8608 to 0.8844 (best, Ridge); on Davis it stays within seed spread (0.8743--0.8792
against 0.8798); table 4 of the main text. Scripts, `data/reduced/`, `runs/`, `logs/` and
`result_table.csv` are shipped; the large intermediates (`data/*.pt`, GraphDTA clone, model
weights) are rebuilt or supplied locally.

**`figures/`** — current-paper figure assets and the scripts that regenerate them:
`make_additive_figure.py` reads `04_synthetic/runs/equal_weight_ablation_summary.csv` and
writes `Fig4_additive_target.{pdf,png,svg,eps}` (paper Fig. 3, `v(im)` and `v(ex)` only, the
canonical Table S8 values); `make_deviation_figure.py` retrains the synthetic `v(ex)` model
for seeds 42--44, extracts normalized CLS attention, and writes
`Fig_attention_deviation.{pdf,png}` plus `04_synthetic/runs/attention_deviation_stats.csv`
(paper Fig. 4). `Fig3_coverage.*` is the paper Fig. 2 asset.

**`05_seed_stability/`** — the engine writes the CLS attention over component tokens
(`--save-attn`, `--save-attn-all` also dumps the training mixtures) and one encoding per
unique component (`--save-emb`); `scripts/compare_seeds.py` turns those files into the
per-seed-pair table. `runs/summary_seeds.csv` holds the twenty test $R$ values per arm
(`v(im)` 0.913 $\pm$ 0.022, `v(ex)` 0.833 $\pm$ 0.027) and `runs/pair_summary.csv` the 190
seed pairs of Table S8. Nothing in this directory is needed to reproduce the main tables.

   `attn/` holds the CLS attention of the four runs that table S8 uses (MON seeds 42 and 61, SPE seeds 42 and 44), so the table can be rebuilt without retraining: `python 05_seed_stability/scripts/stability_table.py --out 05_seed_stability/runs/stability_table.csv`.

   `scripts/pool_scan.py` is the finite-pool synthetic scan of table S11: a fixed pool of components, mixtures of one and two components in training, and the number of training mixtures set by the mean number of appearances per component. `runs/pool_scan_100.csv` holds the 100-component block; `scripts/pool100.sh` runs the sweep.

**`04_synthetic/scripts/synth_noise.py`** — the label-noise sweep of Table S9; it reuses the
same additive generator and writes `runs/synth_noise.csv`. The aggregation used for the
`linear` rows is available as `--agg linear` (weight $\alpha\propto\epsilon+w\,s$, both learnt).

**`04_synthetic/scripts/synth_equal_weight.py`** — equal-weight aggregation ablation on the
exactly additive target (`add_pair`, $\lambda=0$): it compares `v(im)` (mole-fraction weighted
sum), `v(im)-unweighted` (masked equal-weight sum over $E_\theta([x_i,w_i])$, with the mole
fraction as an extra component input) and `v(ex)` under the same protocol as `synth_routes.py`
(300 epochs, seeds 42/43/44). It writes `runs/equal_weight_ablation.csv` (per seed) and
`runs/equal_weight_ablation_summary.csv` (mean/s.d.; paper Table S8), with the stdout log in
`logs/equal_weight_ablation.log`. This 300-epoch run is the canonical source for the
paper's additive-target numbers: `synth_add_pair*.csv`, `synth_add_pair_3seeds_summary.csv`
and the `add_pair` rows of `04_synthetic/summary.csv` have been regenerated from it, and
`synth_routes.py` now defaults to 300 epochs (it previously defaulted to 150).

**`04_synthetic/scripts/synth_fixed_extra.py`** — fixed first-order aggregation plus a
learnable extra weight on the same additive target (seeds 42--46, 300 epochs, noise levels
0.0/0.1/0.2 added to training labels only). Starting from the fixed-weight synthetic v(im),
a two-layer MLP (hidden width 64) on $[v_i,w_i]$ produces a scalar score, multiplied by a
learnable scale initialised at zero, to give an extra weight $\Delta_i$. It compares the
fixed weights against the unnormalised residual $\alpha_i=w_i+\Delta_i$ and the normalised
residual $\alpha_i\propto w_i\exp(\Delta_i)$. On clean labels the extra branch stays almost
inactive (K=20: $R^2$ 0.9997 and 0.9996 vs 0.9998 fixed); with noise it falls (noise 0.1,
K=20: 0.779 and 0.965 vs 0.983; noise 0.2: $-0.435$ and 0.846 vs 0.921). Runs are in
`runs/fixed_extra_weights.csv` / `runs/fixed_extra_weights_summary.csv` (paper Table S10,
bottom rows), with logs `logs/fixed_extra_weights_noise{0,01,02}.log`.

## Reproducing a table

```bash
DATA=/path/to/CheMixHub/datasets

# 1) split (once per task and axis)
python scripts/make_splits.py --task iltk --split composition --data-base "$DATA"

# 2) the four arms, sharing the same split file
python scripts/vim.py      --tag iltk --split-file splits/iltk_composition.npz \
                           --data-base "$DATA" --no-early-stop --out 01_composition/runs
python scripts/vex.py      --tag iltk --split-file splits/iltk_composition.npz \
                           --data-base "$DATA" --no-early-stop --out 01_composition/runs
python scripts/additive.py --task iltk --split-file splits/iltk_composition.npz \
                           --data-base "$DATA" --out 01_composition/runs
python scripts/frozen.py   --task iltk --split-file splits/iltk_composition.npz \
                           --data-base "$DATA" --out 01_composition/runs

# 3) normalise into the table
python scripts/collect_summary.py --dir 01_composition
```

The other axes differ only in the split: `--split unseen` for component identity, and
`--split-by y` on the engine for the target-value axis (no split file). Early stopping is off
for component-count extrapolation, because holding out a validation fold would cost one whole
component-count step, and on (knee rule) for the other two, where the validation set is carved
from the training side and the test values stay out of it.

Protocol: 200 epochs, batch 128, Adam (lr 1e-4, weight decay 1e-6), three-epoch linear warmup,
cosine annealing, targets standardised with training statistics, seeds 42/43/44.

## Requirements

`torch`, `torch-geometric`, `rdkit`, `numpy`, `pandas`, `scikit-learn`, `networkx`, `xgboost`.
The task registry (`common/spec.py`) is the single source of task definitions.

## License

MIT — see `LICENSE`.
