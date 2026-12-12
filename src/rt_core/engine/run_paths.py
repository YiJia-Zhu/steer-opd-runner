""
from pathlib import Path

from rt_core.core_io import ROOT

DEFAULT_TRAIN_ROOT = 'outputs'


def training_path(value):
    path = Path(value).expanduser()
    path = (path if path.is_absolute() else ROOT/path).resolve()
    approved = (Path.home()/'rt_outputs').resolve()
    if not (path.is_relative_to(ROOT.resolve()) or path.is_relative_to(approved)):
        raise ValueError('Training files must stay in the project or ~/rt_outputs')
    return path


def stored_path(value):
    ""
    path = training_path(value)
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def training_output_dir(experiment, run_name, pair):
    from rt_core.stage_fs import safe_name
    root = training_path(experiment.get('out_root', DEFAULT_TRAIN_ROOT))
    return root/'runs'/safe_name(run_name)


def is_retirable_training_checkpoint(path):
    path = training_path(path)
    roots = (ROOT/'outputs/runs', Path.home()/'rt_outputs/runs')
    return any(path.is_relative_to(root.resolve()) for root in roots)
