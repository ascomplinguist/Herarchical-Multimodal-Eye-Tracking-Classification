"""Shared staging, submission and cleanup for every dataset."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import tempfile


def commit_directories(pairs):
    """Publish staged directories without replacing existing outputs; roll back this submission if a later move fails."""
    pairs = [(Path(staging), Path(output)) for staging, output in pairs]
    for staging, output in pairs:
        if not staging.is_dir():
            raise FileNotFoundError(f'Staging directory is missing: {staging}')
        if output.exists() or output.is_symlink():
            raise FileExistsError(f'Output already exists: {output}; choose a new directory')
    committed = []
    try:
        for staging, output in pairs:
            if output.exists() or output.is_symlink():
                raise FileExistsError(f'Output already exists: {output}')
            staging.rename(output)
            committed.append(output)
    except BaseException:
        for output in reversed(committed):
            shutil.rmtree(output)
        raise


@contextmanager
def staged_outputs(*outputs):
    """Yield temporary directories, publish them only after successful processing, and clean up on failure."""
    paths = [Path(path).resolve() for path in outputs]
    for i, path in enumerate(paths):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'Output already exists: {path}; choose a new directory')
        if any(path == other or path in other.parents or other in path.parents for other in paths[i+1:]):
            raise ValueError('Output directories must be distinct and disjoint')
    staging = []
    try:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            staging.append(Path(tempfile.mkdtemp(prefix=f'.{path.name}.building-', dir=path.parent)))
        yield tuple(staging)
        commit_directories(zip(staging, paths))
    finally:
        for path in staging:
            if path.exists():
                shutil.rmtree(path)
