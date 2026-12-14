# Porygon versus released PSBot raw policy

Porygon won **148 of 256 games (57.81%)** against the released greedy raw
PSBot checkpoint. The paired 95% interval was **51.82% to 63.81%** across
128 team pairs. Porygon swept 42 pairs, split 64, and lost both games in 22.

The server and client totals match. The local audit confirmed exact team
swaps and reproduced the cluster verdict byte for byte. There were no ties
or invalid choices. Porygon and PSBot received four and six unavailable
choice messages respectively. PSBot made zero random fallbacks.

The run finished on 2026-12-10 at 18:10 UTC after approximately 17 minutes
in the existing four-CPU Slurm step `1574525.62`. The result gives a second
frozen opponent for measuring changes to Porygon. It measures raw policies
on the pinned simulator. PSBot with search and Jaxcalibur head-to-head
performance remain unmeasured.

**Later check (2026-12-14):** this opponent was PSBot's training runner. PSBot's
released app scored even with Porygon on 64 of these pairs.
[App results](PSBOT-SEARCH-RESULT.md)

[Protocol](PSBOT-RAW-PREREG.md) · [Evidence and hashes](evidence/psbot-raw)

To re-run the audit from the repository root:

```bash
source_dir=docs/council/sessions/2026-12-09-codex/evidence/psbot-raw
audit_dir=$(mktemp -d)
gzip -dc "$source_dir/battles.jsonl.gz" > "$audit_dir/battles.jsonl"
for client in porygon psbot; do
    cp "$source_dir/$client-summary.json" "$audit_dir/$client.log"
done
python scripts/bench_psbot_score.py "$audit_dir" 128 | cmp - "$source_dir/VERDICT.json"
```
