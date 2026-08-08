"""Run the MAFL-PdM experiment across several seeds, sequentially.

    python tools/run_all_seeds.py 42 43 44 45 46

Each seed writes results/run_seed<N>.log and results/metrics_seed<N>.json.
The reference seed (the first argument) is run LAST so the plots left in
figures/ are the ones the manuscript refers to.
"""
import os
import pathlib
import subprocess
import sys
import time

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
RESULT_DIR = REPO_ROOT / "results"
RESULT_DIR.mkdir(exist_ok=True)

seeds = [int(s) for s in sys.argv[1:]] or [42]
reference = seeds[0]
order = [s for s in seeds if s != reference] + [reference]

for seed in order:
    log_path = RESULT_DIR / ("run_seed%d.log" % seed)
    env = dict(os.environ, MAFL_SEED=str(seed), PYTHONUNBUFFERED="1",
               PYTHONIOENCODING="utf-8")
    started = time.time()
    print("=== seed %d -> %s" % (seed, log_path.name), flush=True)
    with open(log_path, "w", encoding="utf8") as fh:
        rc = subprocess.call([sys.executable, str(REPO_ROOT / "src" / "mafl_pdm.py")],
                             stdout=fh, stderr=subprocess.STDOUT, env=env,
                             cwd=str(REPO_ROOT))
    mins = (time.time() - started) / 60.0
    print("    exit=%d  %.1f min" % (rc, mins), flush=True)
    if rc != 0:
        sys.exit("seed %d failed; see %s" % (seed, log_path))

print("all seeds complete:", order, flush=True)
