# Opponent replies and Tera exposure in the first-person forecast

The frozen 2.035B model's opponent-order head and a four-type Tera
mixture raised knockout-before-action AUC to **0.974** on the archived
Foul Play games. The maximum plausible attack scored **0.921** and
the reply-weighted estimate without the Tera mixture scored **0.932**.
The full mixture's AUC difference from the maximum was **+0.053**,
with a paired bootstrap 95% interval of **+0.016 to +0.103**.

On the 554 accepted ordinary moves, the reply-only and reply-plus-Tera
Brier scores were 0.02239 and 0.02175. The paired interval for the
improvement was −0.00031 to +0.00210. The low-HP subset had 12
observed events, with AUC 0.996 under both weighted estimates. The
ranking finding motivates the independent check, while the sample
leaves the added Tera term's calibration benefit unresolved.

The model sees only the focal request and observation. It assigns a
distribution to opposing switches, moves, and Tera moves. The
forecast weights each move's estimated KO risk by that predicted
order mass. It evaluates the public-belief Tera type branches with
the same damage features. Two runs reproduced every forecast row
exactly. The frozen model was checked by hash.

This analysis reused the discovery sample and measured event ranking.
The comparison is now locked for the fresh Foul Play benchmark.
[Discovery rows](evidence/early-fp-reply-threat-discovery)
· [Registered independent comparison](../../../../scripts/netv2_early_turn/REPLY-THREAT-PREREG.md)
