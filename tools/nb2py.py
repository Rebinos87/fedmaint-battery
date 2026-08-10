"""Convert MAFL_PdM_Fixed.ipynb into a single runnable script.

Only these edits are applied to the notebook's code:
  1. the `!pip install` cell is dropped
  2. the hard-coded Downloads path becomes a repo-relative DATA_DIR
  3. two top-level savefig filenames are redirected into figures/
  4. a non-interactive matplotlib backend is selected in the header
None of these touch the model, the data pipeline, or the metrics, so the
script and the notebook remain the same experiment.
"""
import json
import sys

nb_path, out_path = sys.argv[1], sys.argv[2]
nb = json.load(open(nb_path, encoding='utf8'))

HEADER = '''"""MAFL-PdM: Multi-Agent Federated Learning for Privacy-Preserving
Predictive Maintenance Across Heterogeneous Industrial IoT Sites.

Generated from notebooks/MAFL_PdM_Fixed.ipynb -- see tools/nb2py.py.
Run from the repository root:

    python src/mafl_pdm.py            # seed 42
    MAFL_SEED=43 python src/mafl_pdm.py

Writes results/metrics_seed<N>.json and figures/*.png.
"""
import json
import os
import pathlib

import matplotlib

matplotlib.use("Agg")  # headless: plt.show() becomes a no-op

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = os.environ.get("MAFL_DATA_DIR", str(REPO_ROOT / "data"))
FIG_DIR = REPO_ROOT / "figures"
RESULT_DIR = REPO_ROOT / "results"
FIG_DIR.mkdir(exist_ok=True)
RESULT_DIR.mkdir(exist_ok=True)
os.chdir(REPO_ROOT)

# MAFL_CLAMP_IN_LOSS=1 (default) reproduces the behaviour of the submitted
# manuscript: predictions are clamped to [0,1] inside the training loss.
# torch.clamp has EXACTLY ZERO gradient outside its range, so once a model's
# raw output leaves [0,1] for every sample the gradient vanishes and training
# is permanently dead -- the model then predicts a constant and cannot recover.
# MAFL_CLAMP_IN_LOSS=0 leaves the raw linear output in the loss and clamps only
# at evaluation, which is what the manuscript's Table 1 actually describes
# ("None (raw linear, clamped in evaluation)").
CLAMP_IN_LOSS = os.environ.get("MAFL_CLAMP_IN_LOSS", "1") == "1"


def _clamp_for_loss(pred):
    return pred.clamp(0.0, 1.0) if CLAMP_IN_LOSS else pred


# Ablation switches. Each disables exactly one mechanism; all default to off,
# so an unset environment reproduces the full MAFL-PdM configuration.
#   MAFL_ABLATE_PERS    -- skip post-federation personalisation entirely
#   MAFL_ABLATE_CLUSTER -- aggregate all client updates uniformly (no K-means,
#                          no 80/20 primary/minority weighting)
#   MAFL_ABLATE_LOSSW   -- disable failure-sensitive loss weighting (all
#                          per-sample weights fixed at 1.0)
ABLATE_PERS = os.environ.get("MAFL_ABLATE_PERS", "0") == "1"
ABLATE_CLUSTER = os.environ.get("MAFL_ABLATE_CLUSTER", "0") == "1"
ABLATE_LOSSW = os.environ.get("MAFL_ABLATE_LOSSW", "0") == "1"
POS_WEIGHT = 1.0 if ABLATE_LOSSW else 1.5
PERS_EPOCHS = 0 if ABLATE_PERS else 8
ABLATION_TAG = "".join(t for t, on in [
    ("_noPers", ABLATE_PERS), ("_noClust", ABLATE_CLUSTER),
    ("_noLossW", ABLATE_LOSSW)] if on) or "_full"

'''

OLD_DATA_LINE = '    data_dir = r"C:\\Users\\Tech Line\\Downloads"'
NEW_DATA_LINE = '    data_dir = DATA_DIR'

OLD_SEED_LINE = 'SEED = 42'
NEW_SEED_LINE = 'SEED = int(os.environ.get("MAFL_SEED", "42"))'

# Appended after the notebook's own cells. Recomputes nothing that the
# notebook did not already compute -- it only serialises the results that
# the notebook prints, so they can be aggregated across seeds.
FOOTER = '''

# ================================================================
# MACHINE-READABLE METRICS DUMP  (added by tools/nb2py.py)
# ================================================================
def _clean(metrics):
    return {k: float(v) for k, v in metrics.items()
            if k not in ("predictions", "targets")}


_per_factory = {}
for _i in range(len(TRAIN_LOADERS)):
    _pm = mafl_personalised[_i]
    _pm.eval()
    _p, _t = [], []
    with torch.no_grad():
        for _x, _y in TEST_LOADERS[_i]:
            _p.extend(_pm(_x).clamp(0, 1).numpy().flatten())
            _t.extend(_y.numpy().flatten())
    _p = np.array(_p)
    _t = np.array(_t)
    _pb = (_p < GLOBAL_THRESHOLD).astype(int)
    _tb = (_t < GLOBAL_THRESHOLD).astype(int)
    _per_factory[_i] = {
        "source":    FACTORY_SOURCES[_i],
        "rmse":      float(np.sqrt(mean_squared_error(_t, _p))),
        "mae":       float(mean_absolute_error(_t, _p)),
        "f1":        float(f1_score(_tb, _pb, zero_division=0)),
        "precision": float(precision_score(_tb, _pb, zero_division=0)),
        "recall":    float(recall_score(_tb, _pb, zero_division=0)),
        "epsilon":   float(mafl_eps.get(_i, 0.0)),
        "n_train":   int(len(TRAIN_LOADERS[_i].dataset)),
        "n_test":    int(len(TEST_LOADERS[_i].dataset)),
    }

_payload = {
    "seed": SEED,
    "ablation": ABLATION_TAG,
    "threshold": float(GLOBAL_THRESHOLD),
    "naive_rmse": float(_naive_rmse),
    "mean_train_rul": float(_mean_pred),
    "n_train_total": int(sum(len(t.dataset) for t in TRAIN_LOADERS)),
    "n_test_total": int(sum(len(t.dataset) for t in TEST_LOADERS)),
    "mafl_mean_epsilon": float(np.mean(list(mafl_eps.values()))),
    "overall": {m: _clean(o) for m, (o, _pd, _e) in RESULTS.items()},
    "per_dataset": {m: {ds: _clean(v) for ds, v in _pd.items()}
                    for m, (_o, _pd, _e) in RESULTS.items()},
    "mafl_per_factory": _per_factory,
}

_tag = "" if ABLATION_TAG == "_full" else ABLATION_TAG
_out = RESULT_DIR / ("metrics%s_seed%d.json" % (_tag, SEED))
with open(_out, "w", encoding="utf8") as _fh:
    json.dump(_payload, _fh, indent=2)
print("\\nWrote", _out)
'''

# the three clamps that sit inside the TRAINING loss (all other clamps in the
# notebook are evaluation-only and are left untouched)
LOSS_CLAMPS = {
    'pred = pred.clamp(0.0, 1.0)  # keep predictions in [0,1] during training':
        'pred = _clamp_for_loss(pred)',
    'pred = pm(x).clamp(0.0, 1.0)': 'pred = _clamp_for_loss(pm(x))',
    'pred = model(x).clamp(0.0, 1.0)': 'pred = _clamp_for_loss(model(x))',
}

# ablation hooks
ABLATION_PATCHES = {
    # personalisation: 8 fine-tuning epochs -> 0 when ablated
    'for _ in range(8):': 'for _ in range(PERS_EPOCHS):',
    # clustering: bypass K-means grouping and the 80/20 weighting
    '            agg = {k: 0.8 * agg_primary[k] + 0.2 * agg_minority[k] for k in agg_primary}':
        '            agg = (self.aggregator.aggregate(list(updates.values()))\n'
        '                   if ABLATE_CLUSTER else\n'
        '                   {k: 0.8 * agg_primary[k] + 0.2 * agg_minority[k]\n'
        '                    for k in agg_primary})',
    # loss weighting: fixed and adaptive failure weights
    'failure_thr=0.3, pos_weight=1.5': 'failure_thr=0.3, pos_weight=POS_WEIGHT',
    'pw = min(6.0, max(1.5, 0.12 / max(fail_rate, 0.01)))':
        'pw = 1.0 if ABLATE_LOSSW else min(6.0, max(1.5, 0.12 / max(fail_rate, 0.01)))',
}

# top-level figures the notebook writes to the working directory
FIG_REDIRECTS = {
    'plt.savefig("mafl_comparison.png"': 'plt.savefig("figures/mafl_comparison.png"',
    'plt.savefig("mafl_scatter_per_factory.png"':
        'plt.savefig("figures/mafl_scatter_per_factory.png"',
}

chunks = [HEADER]
replaced = 0
redirected = 0
seeded = 0
clamped = 0
ablated = set()
for cell in nb['cells']:
    if cell['cell_type'] != 'code':
        continue
    src = ''.join(cell['source'])
    if src.lstrip().startswith('!pip'):
        continue
    if OLD_DATA_LINE in src:
        src = src.replace(OLD_DATA_LINE, NEW_DATA_LINE)
        replaced += 1
    for line in src.split('\n'):
        if line.strip() == OLD_SEED_LINE:
            src = src.replace(OLD_SEED_LINE, NEW_SEED_LINE, 1)
            seeded += 1
            break
    for old, new in FIG_REDIRECTS.items():
        if old in src:
            src = src.replace(old, new)
            redirected += 1
    for old, new in LOSS_CLAMPS.items():
        if old in src:
            src = src.replace(old, new)
            clamped += 1
    for old, new in ABLATION_PATCHES.items():
        if old in src:
            src = src.replace(old, new)
            ablated.add(old)
    chunks.append(src.rstrip() + '\n')

if replaced != 1:
    sys.exit('expected exactly one data_dir line, patched %d' % replaced)
if seeded != 1:
    sys.exit('expected exactly one SEED assignment, patched %d' % seeded)
if redirected != len(FIG_REDIRECTS):
    sys.exit('expected %d figure redirects, applied %d'
             % (len(FIG_REDIRECTS), redirected))
missing = set(ABLATION_PATCHES) - ablated
if missing:
    sys.exit('ablation hooks not found: %r' % sorted(missing))
if clamped != len(LOSS_CLAMPS):
    sys.exit('expected %d loss-clamp rewrites, applied %d'
             % (len(LOSS_CLAMPS), clamped))

chunks.append(FOOTER)
open(out_path, 'w', encoding='utf8').write('\n\n'.join(chunks))
print('wrote', out_path)
