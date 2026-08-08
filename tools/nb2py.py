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

_out = RESULT_DIR / ("metrics_seed%d.json" % SEED)
with open(_out, "w", encoding="utf8") as _fh:
    json.dump(_payload, _fh, indent=2)
print("\\nWrote", _out)
'''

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
    chunks.append(src.rstrip() + '\n')

if replaced != 1:
    sys.exit('expected exactly one data_dir line, patched %d' % replaced)
if seeded != 1:
    sys.exit('expected exactly one SEED assignment, patched %d' % seeded)
if redirected != len(FIG_REDIRECTS):
    sys.exit('expected %d figure redirects, applied %d'
             % (len(FIG_REDIRECTS), redirected))

chunks.append(FOOTER)
open(out_path, 'w', encoding='utf8').write('\n\n'.join(chunks))
print('wrote', out_path)
