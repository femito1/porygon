"""Patch the deployed G9q case to resume by counter and reduce evaluation overhead."""
import argparse
import hashlib
from pathlib import Path

ANCHOR = '            if [ -n "$G9QA_FIRST" ]; then NV2_LIN_RESUME=$G9Q_A30/final_model.pt; fi  # first start: the handover state\n'
NEW = '''            if [ -n "$G9QA_FIRST" ]; then
              NV2_LIN_RESUME=$G9Q_A30/final_model.pt
            else
              G9QA_NEWEST=$(nv2_dtt_newest G9q)
              NV2_LIN_RESUME=${G9QA_NEWEST:-$NV2_LIN_RESUME}
            fi
'''
CALL = '            nv2_cfg_g9 28 g9q '
NEW_CALL = ('            COLLECTOR=fastenv  # Start one websocket server for evaluation.\n'
            '            NV2_EVAL_ASYNC="" nv2_cfg_g9 28 g9q ')


def patch(source):
    if source.count(ANCHOR) != 1 or source.count(CALL) != 1 or "\nnv2_dtt_newest() {" not in source:
        raise ValueError("expected one G9q branch and the existing checkpoint selector")
    # Async evaluation coincided with the memory-limit kill while collection continued.
    return source.replace(ANCHOR, NEW).replace(CALL, NEW_CALL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    raw = args.base.read_bytes()
    if hashlib.sha256(raw).hexdigest() != args.sha256:
        parser.error("unexpected base config hash")
    with args.out.open("x") as f:
        f.write(patch(raw.decode()))


if __name__ == "__main__":
    main()
