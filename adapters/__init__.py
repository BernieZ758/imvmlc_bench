"""Isolated baseline adapter registry and module namespace guard."""
from contextlib import contextmanager
import importlib
from pathlib import Path
import sys

BENCH_ROOT = Path(__file__).resolve().parent.parent
BASELINES_DIR = BENCH_ROOT / 'baselines'

METHODS = (
    'scsd',
    'pcve',
    'v2l',
    'rank',
    'sip',
    'updgd_net',
    'tsien',
    'mtd',
    'lgrl',
    'drls',
)

BASELINE_MODULES = (
    'MLdataset',
    'model',
    'model_new',
    'model_wf',
    'model_acti',
    'model_VAE_new',
    'VAE',
    'myloss',
    'myloss_new',
    'loss',
    'utils',
    'evaluation',
    'layers',
    'layers_new',
    'VectorQuantizer',
    'measure',
    'MLdateset',
    'evaluate',
    'train',
    'train_twostage',
)


@contextmanager
def baseline_context(name):
    """Temporarily prepend baselines/<name> to sys.path and isolate local module imports."""
    repo_dir = str(BASELINES_DIR / name)
    for mod in BASELINE_MODULES:
        sys.modules.pop(mod, None)
    sys.path.insert(0, repo_dir)
    importlib.invalidate_caches()
    try:
        yield BASELINES_DIR / name
    finally:
        while repo_dir in sys.path:
            sys.path.remove(repo_dir)
        for mod in BASELINE_MODULES:
            sys.modules.pop(mod, None)


def get_adapter(name):
    if name not in METHODS:
        raise ValueError(f'Unknown baseline method: {name}. Available: {METHODS}')
    return importlib.import_module(f'adapters.{name}')
