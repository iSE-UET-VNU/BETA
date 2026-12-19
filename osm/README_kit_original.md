# BETA-OSM: the new BETA, run overnight with nobody watching

## What changes compared with the current BETA (OHE, 80.6)
1. Library meta-features are computed with our own beta/metafeatures.py, the same code that computes the held-out datasets',
   on the rows the library matrix was scored on (labels present, at most 5000 rows, score_tw's seed-0 sample).
2. The similarity encoder is retrained once (seed 42) on Kaggle, in the same locked environment as every run, and shipped
   to every slice as one file (SHA-256 checked).
3. Eq. 14 picks the best of P_search, P_trans and P_default on the validation rows (60 s AutoGluon each).
   P_default = AutoGluon's own feature generator on the raw rows (run_rq1.run_default, the Default column's call).
4. Text-column fix: if the search scores no pipeline at all and the training rows have a non-numeric column, the search runs
   once more (same seed, same 300 s budget) with encoding "onehot" only. Otherwise the search is unchanged.
5. --no-candidate-tests: pipelines Eq. 14 did not choose get no extra test fit (saves time; used in no result).

## Start (once, before bed)
    cd <folder that holds kaggle_runs>
    rsync -a --exclude state.json --exclude out --exclude push --exclude launches.jsonl --exclude scheduler.log \
      --exclude STOP --exclude ALL_DONE --exclude HEARTBEAT kaggle_runs/ kaggle_runs_osm/
    cd kaggle_runs_osm
    unzip -o <path>/beta-osm-kit.zip
    echo '[]' > plan.json
    bash kb/osm/install_chain.sh <account> <account> ...

The chain (kb/osm/chain_osm.py) runs steps 1 -> 2 -> 3 by itself: library meta-features (16 slices), the encoder build
(1 slice on Kaggle), then the 30 BETA-OSM slices. It keeps scheduler.py alive, relaunches crashed slices (resuming), halts
loudly if any check on the encoder fails, and writes beta_osm_results.zip when everything is finished.

## Watch
    cat CHAIN_STATUS.txt      # phase, counts per step, failures, last update time (Hanoi)
    tail chain.log            # every action
Stop: touch STOP_CHAIN. Restart after a fix or a reboot: run install_chain.sh again (it resumes from chain_state.json).
Remove the launchd job: bash kb/osm/install_chain.sh --remove
