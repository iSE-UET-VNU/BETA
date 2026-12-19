# BETA-OSM: self-computed meta-features + P_default in Eq. 14

What this adds to the twise branch (OHE = `tw36oh` library, 36 reference pipelines):

1. **Meta-features** of the 832 library datasets are computed with our own `beta/metafeatures.py` (same function that computes a held-out dataset's), on the rows the matrix was scored on (labels present, at most 5000 rows). Before, the library used OpenML's table.
2. **Similarity encoder** is retrained once (seed 42) on that table (`assets/assets_osm`).
3. **Eq. 14** picks the best of P_search, P_trans and **P_default** (AutoGluon's own preprocessing, `experiments/run_rq1.run_default`) on validation. A tie keeps P_default.
4. **Text-column fix**: if the search scores no pipeline and the training rows have a non-numeric column, search once more with one-hot only.

Arms: `run_osm.py` = OSM (all four above), `run_odf.py` = ODF (OHE + P_default only, OpenML meta-features), `run_osf.py` = OSF (OSM with a 41-feature set: 24 complete + 17 numeric-attribute statistics, minimum fill when there is no numeric column). OSF has not produced results yet.

## Saved so nobody has to recompute
- `assets/library_input/libmf_rows.jsonl`: step 1 output (meta-features of 832 library datasets; 16 are missing: 12 take over 10 hours with this code on Kaggle, 3 never ran, 1 is not classification; see `missing.json`).
- `assets/assets_osm/`: library table, encoder, manifest (SHA-256), report. `assets/assets_osf/`: same for the 41-feature set.
- `results/osm_runs.jsonl`, `results/odf_runs.jsonl`: 150 runs each (30 datasets x seeds 0-4), accuracy only (no F1).
- `baselines/oh_runs.csv`: OHE, AutoGluon default and one-hot per (dataset, seed), same splits.

## Result (accuracy, mean of 5 per-seed means, 95% CI t(0.975, 4))
| arm | mean | | 
|---|---|---|
| OSM | 0.8134 +- 0.0086 | |
| ODF | 0.8084 +- 0.0126 | |
| AutoGluon default | 0.8156 +- 0.0054 | |
| OHE (old BETA) | 0.8060 +- 0.0166 | |

Per-seed mean and W/T/L against AutoGluon / OHE / one-hot:
```
cd osm && python code/per_seed_wtl.py osm     # or odf
```

## Rerun
The runner scripts are the Kaggle notebooks' payloads (`code/osm_notebook.py` builds them, `code/chain_osm.py` runs steps 1-3: library meta-features -> encoder -> 30 BETA slices; `code/install_chain.sh` starts it). They need the Kaggle driver of the original project (`push.py`, `scheduler.py`, `kb/oh/run_oh.py`, `kb/run_dev.py`, bundle with the fixed `beta/transfer.py` and `beta/metafeatures.py`), which is not in this repo. With the saved assets, only step 3 has to be rerun: `plans/plan_osm_step3.json` (30 slices, losers first).
`README_kit_original.md` is the kit's own description.

## Caveats
- ODF and OSF are post-hoc arms (designed after seeing OHE's losses).
- The 3 failed step-1 slices and 12 over-time datasets are dropped, so the library has 832 of 848 datasets.
