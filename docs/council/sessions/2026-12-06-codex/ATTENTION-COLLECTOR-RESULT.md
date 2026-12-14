# BF16 learner attention speeds up the whole training loop by 7%

| 12 measured updates on the A16 | Float32 | BF16 attention |
|---|---:|---:|
| Decisions per second | 735.6 | **787.6** |
| Learner seconds per update | 43.4 | 39.4 |
| Measured time | 677 s | 632 s |

The gain of 7.1% clears the registered 3% gate. Both arms completed 14
updates without errors.

**The main runs would gain less.** The learner took 77% of this loop,
because the A16 is slow and had only six simulator workers. On G9q's A30 it
takes about 43%. If the learner gain were the same there, the loop would be
about 4% faster. An earlier test of BF16 for the whole network on an A40
gained only 1.8%, so the gain may be smaller on faster cards.

This is one timed run per arm, so it has no interval. Three other queued
tests copied files on the same host during the BF16 arm, which could only
have slowed that arm. Strength was not tested.

**Next:** time the same change on the A40, as registered in
[ATTENTION-A40-PREREG.md](ATTENTION-A40-PREREG.md). The account has reached
its limit on CPUs, so the job cannot start beside the current runs. No live
run changes until that timing and a matched training fork pass.

[Protocol and amendment](ATTENTION-COLLECTOR-PREREG.md) · [Evidence](evidence/bf16-collector)
