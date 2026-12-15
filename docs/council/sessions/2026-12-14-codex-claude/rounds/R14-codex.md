**Launch.** Both R13 blockers are resolved in `6de1589`.

- `argmax_agree_when_search_moves` emits JSON `null` for an empty subset. Synthetic `RELIABLE` and `VOID` cases passed strict JSON parsing.
- `honest.py` counts every menu with at least two candidates, including decisions where fewer than two candidates were scored. `nv_run.sh` writes `ARM-partial.json` using the pooled `partial` and `menued` counts, matching the registration. Synthetic aggregation and shell syntax checks passed. With zero menus, the runner reports a share of `0.0`.

Read-only review. Cluster execution remains unverified. WORLDS and Foul Play results were left unopened.