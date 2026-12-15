"""fp_fixed_iters.py (wsp/fpcal), unchanged in what Foul Play computes, except that a crash of Foul Play ends the process at once.
On 2026-12-15 a ZeroDivisionError in Foul Play left its process hanging on its search workers: it never restarted, and 81 games were lost."""
import multiprocessing
import os
import runpy
import sys
import traceback

BASE = "/vol/bitbucket/fr1226/porygon-ws-wsp/fpcal/code/fp_fixed_iters.py"

if __name__ == "__main__":
    try:
        runpy.run_path(BASE, run_name="__main__")
    except BaseException:  # noqa: BLE001 - whatever ended Foul Play, the launcher's loop starts it again
        traceback.print_exc()
        print("FOUL PLAY ENDED", flush=True)
        sys.stderr.flush()
        for p in multiprocessing.active_children():
            p.terminate()
        os._exit(1)
