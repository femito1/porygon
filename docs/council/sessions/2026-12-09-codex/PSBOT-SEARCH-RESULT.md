# PSBot's released app plays Porygon's raw policy about even

Both arms use the raw cooled G9q 2.035B policy at temperature 0.5 and the
same 64 mirrored team pairs (128 games per arm).

| Opponent | Porygon wins | Score | Paired 95% interval |
|---|---:|---:|---:|
| PSBot app with `mix-veto` search, 88,000 iterations per world | 65 of 128 | 50.78% | 43.38% to 58.18% |
| PSBot app, network only | 62 of 128 | 48.44% | 41.21% to 55.67% |
| PSBot training runner, network only (archived games, same teams) | 73 of 128 | 57.03% | 49.20% to 64.86% |

| Registered paired contrast in Porygon's score | Points | 95% interval |
|---|---:|---:|
| PSBot search minus PSBot app network only | +2.34 | −7.52 to +12.21 |
| PSBot search minus training runner | −6.25 | −15.89 to +3.39 |
| PSBot app network only minus training runner | −8.59 | −19.19 to +2.00 |

Neither app arm excludes parity, and no contrast excludes zero. The test
is too small to say whether PSBot's search helps it.

**Read the earlier 57.8% with this in mind.** That result
([256 games](PSBOT-RAW-RESULT.md)) used PSBot's training runner. The
released app chose a different order from that runner in 44 of 359 replayed
requests with the same checkpoint. Averaging the two app arms over the same
pairs gives Porygon 49.61% (44.21% to 55.01%), which is 7.42 points below
the training runner on those pairs (−16.27 to +1.42). This average was
computed after seeing the results. Until a larger match against the app is
played, do not describe Porygon as stronger than released PSBot.

Audit: exact teams and seats in all three arms, zero invalid choices and
zero random fallbacks. PSBot completed 4,391 of 4,392 searches with no wrong
budget, and search changed 860 of its decisions. The scorer reproduced all
four verdict files byte for byte on the laptop. Finished 2026-12-14 16:46 UTC.

[Search protocol](PSBOT-SEARCH-PREREG.md) · [Runtime control protocol](PSBOT-APP-CONTROL-PREREG.md)
· [Search evidence](evidence/psbot-search) · [Control evidence](evidence/psbot-app-control)
