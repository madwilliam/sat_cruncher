"""Keep batch progress below ordinary print output."""
from contextlib import contextmanager, redirect_stdout
import sys

from tqdm import tqdm
from tqdm.contrib import DummyTqdmFile


@contextmanager
def tile_progress(jobs):
    stream = sys.stdout
    with (
        tqdm(total=len(jobs), desc="Tiles", position=0,
             dynamic_ncols=True, file=stream) as tiles,
        tqdm(total=0, desc="Scans", position=1, leave=False,
             dynamic_ncols=True, file=stream) as scans,
        redirect_stdout(DummyTqdmFile(stream)),
    ):
        def tracked_jobs():
            for sensor, tile in jobs:
                scans.reset(total=0)
                tiles.set_postfix_str(f"{sensor} {tile}")
                yield sensor, tile, scans
                tiles.update()

        yield tracked_jobs()


def track_scans(items, progress=None):
    if progress is None:
        yield from tqdm(items)
        return

    progress.reset(total=len(items))
    for item in items:
        yield item
        progress.update()
    progress.refresh()
