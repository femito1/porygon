"""fpcal/fp_fixed_iters.py (the pinned launcher of every fixed-iteration match), unchanged in what Foul Play computes; when Foul Play crashes, the
process ends at once, search workers included; the match launcher marks every exit in the log and starts it again."""
import multiprocessing
import os
import runpy
import sys
import traceback
from pathlib import Path

if __name__ == "__main__":
    try:
        runpy.run_path(str(Path(__file__).with_name("fpcal") / "fp_fixed_iters.py"), run_name="__main__")
    except BaseException:  # noqa: BLE001 - whatever ended Foul Play, the launcher's loop starts it again
        traceback.print_exc()
        sys.stderr.flush()
        for p in multiprocessing.active_children():
            p.terminate()
        os._exit(1)
