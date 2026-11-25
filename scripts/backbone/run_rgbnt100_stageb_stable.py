"""Run the clean RGBNT100 launcher with a deterministic, non-vanishing LR."""
from __future__ import annotations

from pathlib import Path
import runpy
import sys

repo = Path(sys.argv[sys.argv.index("--repo") + 1]).resolve()
sys.path.insert(0, str(repo))

import solver.scheduler_factory as scheduler_module
from solver.jesd_groupwise_scheduler import GroupwiseScheduler


def stable_scheduler(cfg, optimizer):
    return GroupwiseScheduler(
        optimizer,
        epochs=int(cfg.SOLVER.MAX_EPOCHS),
        warmup=int(cfg.SOLVER.WARMUP_ITERS),
        start_factor=0.5,
        min_factor=0.2,
    )


scheduler_module.create_scheduler = stable_scheduler
runpy.run_path(
    str((repo / "scripts/backbone/run_rgbnt100_clip_clean_multilevel.py" if (repo / "scripts/backbone/run_rgbnt100_clip_clean_multilevel.py").is_file() else repo / "run_rgbnt100_clip_clean_multilevel.py")),
    run_name="__main__",
)
