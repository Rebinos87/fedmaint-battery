"""Run the three single-mechanism ablations at five seeds each.

Each configuration disables exactly one component of MAFL-PdM; everything
else, including the data splits and the seed sequence, is identical to the
full configuration reported in results/aggregate.md.

    python tools/run_ablations.py

Writes results/metrics_no<Component>_seed<N>.json and appends progress to
results/batch_ablations.log. Runs already on disk are skipped, so the batch
is resumable after an interruption.
"""
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEEDS = [42, 43, 44, 45, 46]
CONFIGS = [
    ("noPers", {"MAFL_ABLATE_PERS": "1"}),
    ("noClust", {"MAFL_ABLATE_CLUSTER": "1"}),
    ("noLossW", {"MAFL_ABLATE_LOSSW": "1"}),
]

log = open(ROOT / "results" / "batch_ablations.log", "a", encoding="utf8")


def say(msg):
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


for tag, extra_env in CONFIGS:
    for seed in SEEDS:
        out = ROOT / "results" / ("metrics_%s_seed%d.json" % (tag, seed))
        if out.exists():
            say("=== %s seed %d -- already done, skipping" % (tag, seed))
            continue
        env = dict(os.environ)
        env.update(extra_env)
        env["MAFL_SEED"] = str(seed)
        env["MAFL_CLAMP_IN_LOSS"] = "0"  # corrected gradient path
        env["PYTHONIOENCODING"] = "utf-8"
        env["PYTHONUNBUFFERED"] = "1"
        logfile = ROOT / "results" / ("run_%s_seed%d.log" % (tag, seed))
        say("=== %s seed %d -> %s" % (tag, seed, logfile.name))
        t0 = time.time()
        with open(logfile, "w", encoding="utf8") as fh:
            rc = subprocess.call(
                [sys.executable, str(ROOT / "src" / "mafl_pdm.py")],
                stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=str(ROOT))
        say("    exit=%d  %.1f min" % (rc, (time.time() - t0) / 60))
        if rc != 0:
            say("    FAILED -- stopping batch")
            sys.exit(1)
        # the script names its output by seed only; move it under the tag
        produced = ROOT / "results" / ("metrics_%s_seed%d.json" % (tag, seed))
        if not produced.exists():
            say("    WARNING: expected %s, not found" % produced.name)

say("all ablation runs complete")
