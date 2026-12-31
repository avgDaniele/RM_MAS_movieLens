"""Checkpoint locali. Un ID identifica una sessione, pause incluse."""

import os
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile

from .contracts import Run


def path_for(root, run_id):
    import re

    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,100}", run_id):
        raise ValueError("ID non valido")
    return Path(root) / (run_id + ".json")


def load_run(root, run_id):
    run = Run.model_validate_json(path_for(root, run_id).read_bytes())
    if run.run_id != run_id:
        raise ValueError("ID dello snapshot incoerente")
    return run


def runs(root):
    for p in sorted(Path(root).glob("*.json")):
        yield load_run(root, p.stem)


@contextmanager
def exclusive(root, run_id):
    lock = path_for(root, run_id).with_suffix(".lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with lock.open("x") as f:
        f.write(str(os.getpid()))
    try:
        yield
    finally:
        lock.unlink(missing_ok=True)


def save_run(root, run):
    path = path_for(root, run.run_id)
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as temp:
        temp.write(run.model_dump_json(indent=2))
        temp.flush()
        os.fsync(temp.fileno())
    os.replace(temp.name, path)
