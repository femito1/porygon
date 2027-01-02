"""The match of PREREG.md, scored by scripts/netv2_teramatch/score.py's own functions; halfrate stands where tera stood. D = halfrate's mean score of a pair of games in percentage points above 50.
score.py shard FILE HALFRATE.pt CONTROL.pt SEED PAIRS_A_SHARD                     : exit 0 if this shard is whole and is what its number says (halfrate is side A in even shards, control in odd ones)
score.py score DIR HALFRATE.pt CONTROL.pt SEED PAIRS_A_SHARD SHARDS TIME_FILE     : the verdict; with unequal training time only the comparison at the same number of decisions, without a verdict"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.netv2_teramatch.score import shard, verdict  # noqa: E402


def text(shards, time):
    v = verdict(shards, time).replace("tera as side", "halfrate as side")
    if v.startswith("VOID") or time.startswith("EQUAL TIME"):
        return v
    assert time.startswith("NOT EQUAL TIME"), time
    return "MATCHED DECISIONS ONLY, no verdict: " + v.split(": ", 1)[1]


if __name__ == "__main__":
    what, path, halfrate, control, seed, size = *sys.argv[1:5], int(sys.argv[5]), int(sys.argv[6])
    if what == "shard":
        shard(path, halfrate, control, seed, size)
    elif what == "score":
        files = [Path(path) / f"shard-{k:04d}.jsonl" for k in range(int(sys.argv[7]))]
        print(text([shard(f, halfrate, control, seed, size) for f in files], Path(sys.argv[8]).read_text().strip()))
    else:
        sys.exit(f"unknown: {what}")
