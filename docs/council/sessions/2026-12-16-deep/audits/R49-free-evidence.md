**CEILING — NO GO. FREE — GO. EVIDENCE test scoring — NO GO.**

### A. CEILING and FREE

- **CEILING blocker.** The move/Tera guard catches incompatible reveals. I reproduced Zoroark using Nasty Plot while disguised as a previously seen Gengar. Both arms applied Gengar’s set without an `untold` count for Gengar because both can learn Nasty Plot. Check the real Illusion target explicitly, and use a strict ITEMS pool because `consistentRevealed` can still relax move and Tera constraints. [worlds.js](scripts/netv2_ledger/worlds.js:77) · [encoder_v2.js](fastenv/js/encoder_v2.js:125)
- **FREE fixes verified.** WIDE and FREE admit every masked legal action. P3 keeps the legacy MIX checkpoint, four turns, 32 worlds, 1% cutoff and 0.01 prior in all arms. Only our CEILING search receives oracle information. FREE’s precedence, Foul Play gate and paired FREE − WIDE interval are in place. Synthetic legacy MIX headers passed validation. [deep.py](scripts/netv2_ledger/deep.py:237) · [deep_tasks.py](scripts/netv2_ledger/deep_tasks.py:7) · [FREE-PREREG.md](scripts/netv2_ledger/FREE-PREREG.md:16) · [deep_score.py](scripts/netv2_ledger/deep_score.py:96)

### B. EVIDENCE

**BLOCKING**

1. **Request alignment.** `ANSWER` IDs only deduplicate. The forward scan can cross a new request and assign its move to the earlier position. I reproduced that parser behavior. Bind labels to the matching request and resolved turn, and choose scoring positions before checking whether the opponent’s order became visible. [evidence.py](scripts/netv2_evidence/evidence.py:29) · [replies.py](scripts/netv2_ledger/replies.py:27)
2. **Failed worlds change the weights.** I reproduced a rejected historical set being silently redrawn and returned as a success. For explicit failures, mean-log imputation can give a failed world more weight than a valid low-likelihood world. Reject substituted teams and score historical requests on a common valid sample. [worlds.js](/tmp/claude-1000/s/776788380309/scratchpad/ev/worlds.js:77) · [score.py](scripts/netv2_evidence/score.py:18)
3. **The sets gate can reward worse inference.** If only set A gets revealed, raising its probability from 50% to 75% improves the reported loss even when half the true sets are B. Trick items and copied abilities can also become false labels. Gate on clean full-set truth or limit the claim to forecasting reveals. Freeze λ, the manifests, coverage requirements and the control criterion before the one-shot test. [evidence.py](scripts/netv2_evidence/evidence.py:93) · [score.py](scripts/netv2_evidence/score.py:31) · [PREREG.md](scripts/netv2_evidence/PREREG.md:19)

**Non-blocking.** With correctly aligned requests, the current prediction uses a stream prefix, the weights use earlier requests, and later reveals stay on the scoring side. The game-level bootstrap and GO/KILL thresholds are reasonable for valid inputs. [evidence.py](scripts/netv2_evidence/evidence.py:74) · [score.py](scripts/netv2_evidence/score.py:47)

Read-only. P3 parity is source-verified. The finished MIX shards and remote Rust/GPU runs were unavailable.