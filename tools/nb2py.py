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

    python src/mafl_pdm.py

Outputs go to results/ (metrics + log) and figures/ (plots).
"""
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

# top-level figures the notebook writes to the working directory
FIG_REDIRECTS = {
    'plt.savefig("mafl_comparison.png"': 'plt.savefig("figures/mafl_comparison.png"',
    'plt.savefig("mafl_scatter_per_factory.png"':
        'plt.savefig("figures/mafl_scatter_per_factory.png"',
}

chunks = [HEADER]
replaced = 0
redirected = 0
for cell in nb['cells']:
    if cell['cell_type'] != 'code':
        continue
    src = ''.join(cell['source'])
    if src.lstrip().startswith('!pip'):
        continue
    if OLD_DATA_LINE in src:
        src = src.replace(OLD_DATA_LINE, NEW_DATA_LINE)
        replaced += 1
    for old, new in FIG_REDIRECTS.items():
        if old in src:
            src = src.replace(old, new)
            redirected += 1
    chunks.append(src.rstrip() + '\n')

if replaced != 1:
    sys.exit('expected exactly one data_dir line, patched %d' % replaced)
if redirected != len(FIG_REDIRECTS):
    sys.exit('expected %d figure redirects, applied %d'
             % (len(FIG_REDIRECTS), redirected))

open(out_path, 'w', encoding='utf8').write('\n\n'.join(chunks))
print('wrote', out_path)
