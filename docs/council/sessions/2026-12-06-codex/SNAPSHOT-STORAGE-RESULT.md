# Historical opponent snapshots can occupy about half the memory

Weight-only FP16 packs were **48.2% smaller** on each of three historical
G9q checkpoints. Reloading restored the float32 architecture and
preserved every registered model buffer. Across 512 observations
per checkpoint at temperature 0.5, the three mean KL values ranged
from 0.00000104 to 0.00000280. Mean total variation stayed below
0.043%, and all 1,536 greedy actions agreed. The method passes the
storage and inference gate for a paired battle check.

| Storage experiment | Reading |
|---|---|
| Direct NFS reads | First reads of eight snapshots took a median 27.38 s. The longest took 73.01 s. Repeating the read gave a 0.039 s median with the system cache in place. |
| Lossless Zstandard XOR, four snapshots per group | 19.0% to 19.2% smaller. The median decode was 0.062 s with the anchor in memory and 0.117 s when decoding it too. |
| Byte-shuffled lossless Zstandard XOR | 24.9% to 25.3% smaller. The corresponding decode medians were 0.151 s and 0.225 s. All reconstructed files matched exactly. |
| FP16 for trained weights | 48.2% smaller. Numeric behavior was checked after reloading and running inference in float32. |

Keeping the latest 128 snapshots full-size and applying FP16
storage to the rest of the measured 38.19 GiB pool would reduce
tmpfs usage by approximately **17.0 GiB**. The data files would
still represent the same set of historical opponents. Conversion
changes their stored weight values, so the remaining tests measure
whole-game behavior and sampling-time loads. This experiment used
scratch copies outside the running trainer.

[Protocol](SNAPSHOT-STORAGE-PREREG.md)
· [NFS, codec and policy evidence](evidence/snapshot-storage/)
