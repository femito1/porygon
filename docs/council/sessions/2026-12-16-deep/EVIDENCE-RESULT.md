# EVIDENCE: the opponent's past choices tell us what it hides (2026-12-16): GO

Rules: `scripts/netv2_evidence/PREREG.md` (lambda 0.5 frozen on other games; both files scored once). No training; 64 drawn teams weighted by how well they explain the orders so far. Relative gain in log loss:

| | held-out arena games (1,087 games, 3,836 positions) | control: own games with known sets (108 games) |
|---|---|---|
| the opponent's next order | **+1.85% [1.45, 2.26]** | +3.25% [2.09, 4.49] |
| moves of seen Pokemon revealed later | **+6.53% [3.88, 8.85]** | +6.85% [1.12, 12.50] |
| all real moves not shown yet | sets not known | **+10.37% [7.37, 13.67]** |
| every candidate move, held or not | sets not known | **+10.75% [7.60, 14.14]** |
| species not seen yet | -0.50% [-0.67, -0.33] | -0.99% [-1.65, -0.44] |

All registered conditions are met (97.9% of the earlier requests usable, all lists complete). By opponent the next order is predicted better for five of six; not for MissingNoZero P3 (-0.74% [-1.87, 0.35]).
The guess about unseen Pokemon gets slightly worse: the weights carry noise there.

Not shown: that it wins games. A hostile reviewer gave that 15% (audits/R50-hostile-round.md). It also matters for the network, which sees no past choices at all: here is information about real opponents that
it is never given. K5 and K6 rejected history at narrower gates, against our own and scripted opponents.

Added 2026-12-17: 59 of the 3,836 positions had their own order counted among the past ones too (one order given to two requests). Without them: next order +1.83% [1.42, 2.25], later moves +6.56% [3.90, 8.98]. The result stands.

## Other results of the same evening
- **Narrow leads are not noise** (`scripts/netv2_ledger/lead_test.py`, 2,473 stored decisions): keeping the network's favourite unless a challenger leads by one standard error costs -2.77 [-5.04, -0.60] points per 100 games;
  more caution costs more. Closed.
- **Impossible teams** (`scripts/netv2_bench/check.js`, 1,500 generated teams): 22 to 37% of the teams that our search draws break Showdown's team rules. Drawn by Showdown's generator around the seen Pokemon: 0.0 to 0.3%,
  as real teams. The unseen types are predicted 0.1 to 6.5% better, most when much has been seen.

Both go into one match: `scripts/netv2_ledger/INFORMED-PREREG.md`.
