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
| `04_synthetic/` | synthetic exactly-additive target, plus the label-noise and aggregation-order sweeps | Table 2; Tables S9--S10 |
| `05_seed_stability/` | twenty seeds of both arms on MON, two on SPE, and a finite-pool synthetic scan; `scripts/stability_table.py` and `scripts/pool_scan.py` rebuild the tables | Table S8, Table S11 |
| `06_transfer/` | eight per-task encoder checkpoints and their vector cache | feeds `08` |
| `07_indistribution/` | official five-fold random CV, eight tasks | Section S3 |
| `08_small_labels/` | hundred-label comparison of encoders and descriptors | Table S7; Section S7 |
| `09_vex_simple/` | parameter-matched whole-graph variant | Section S1 |
| `10_ofet_transfer/` | external check on OFET device records: the pooled encoder replaces the molecular block inside the released OFETNow-ML pipeline | Table 3; Methods (SM) |
| `11_dta_transfer/` | external check on protein--ligand binding: the pooled encoder replaces the ligand GIN encoder in the GraphDTA pipeline (Davis, KIBA) | Table 4; Methods (SM) |
| `figures/` | the four data figures as PDF and PNG, plus `make_figures.py` | Figs. 2--5 |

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
molecular block. After RFECV pruning of the encoder's 2,048 dimensions (313 / 233 kept) it
matches the released pipeline on mobility (F1 0.843) and exceeds it on carrier type
(macro-F1 0.923 against 0.913); table 3 of the main text.

**`11_dta_transfer/`** — external validation on protein--ligand binding affinity inside the
released GraphDTA pipeline (clone its repository to `11_dta_transfer/GraphDTA` or set
`GRAPHDTA_ROOT`; its Davis and KIBA data and official folds are read from there). Graphs,
protein tokens and the frozen pooled encoder vectors are built by `scripts/build_data.py`
(uses `06_transfer/ckpt`); three supervised reductions fitted on the training set alone
(Ridge, ElasticNet, XGBoost RFECV; 384 / 512, 52 / 357, 48 / 328 dimensions on Davis / KIBA)
reduce the 2,048-dimensional pooled vector before the original linear projection. Protein
encoder, readout and training protocol are unchanged; both arms are re-trained under the same
protocol (checkpoints selected on a held-out 20% of the training split, test evaluated once,
seeds 42/43/44). On KIBA the pooled encoder raises the concordance index from 0.8608 to 0.8844
(best, Ridge; 0.8812 and 0.8786 for ElasticNet and XGBoost RFECV); on Davis it matches the GIN
baseline within seed spread (0.8743--0.8792 against 0.8798); table 4 of the main text. Large
intermediates (`data/*.pt`, GraphDTA clone) and model weights (`runs/*/best.pt`) are not
shipped; scripts, `data/reduced/` (selected features and summaries), `runs/` (results and
test predictions), `logs/` and `result_table.csv` are. Rebuild with
`python 11_dta_transfer/scripts/build_data.py`,
`python 11_dta_transfer/scripts/reduce_features.py`,
`bash 11_dta_transfer/scripts/run_all.sh 42 43 44` and
`python 11_dta_transfer/scripts/summarize.py` (requires the GraphDTA clone, the 06_transfer
checkpoints, and `torch_geometric`, `rdkit`, `networkx`, `scikit-learn`, `xgboost`).

**`figures/`** — `make_figures.py` writes `Figure2`--`Figure5` as PDF and PNG, one per data
figure, under the same numbers as the captions.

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
