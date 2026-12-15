# VALUEFIT2 and FPDEPLOY: launch record (2026-12-15)

Preregistrations: `scripts/netv2_ledger/{VALUEFIT2,FPDEPLOY}-PREREG.md`. Codex audits R15-R26: VALUEFIT2 approved in R21, FPDEPLOY in R20 and, after block sharing was added, in R26.

| | VALUEFIT2 | FPDEPLOY |
|---|---|---|
| Directory under `porygon-ws-netv2/council/` | `vf2-20261215` | `fpdeploy-20261215` |
| Launched (UTC) | 2026-12-15 16:18 | 2026-12-15 16:39 |
| REGISTRATION.sha256 | b39640095d53… | 421453aa343c… |
| RUNTIME.sha256 | 2a9b3a72884a… | e74bc0b7183d… |
| Where | coordinator on gpuvm36; workers: hopper 10, gpuvm33 5, dove04 22 (job 1583938), dove02 28 (job 1583939) | lane `host` on gpuvm36 (K=6); the two dove jobs take blocks once VALUEFIT2 is over |

Smokes passed before launch: a dead worker's claim, a coordinator killed and restarted in the match (same critic hash), an injected Foul Play crash (its pair excluded, the instance
restarted), tries that hit their time limit (rejected, nothing left running), two lanes sharing blocks. The probe found 0% / 7.8% / 14.1% changed decisions for the same, a close and a distant network.
A dead lane's Foul Play block is released by moving `claims/B` to `released/`, and a lane is then started again by hand.
