# Match PSBot search and net-only modes in the same runtime

Before the searched result was available, the nine-game offline replay
fixture showed that the older training runner and the released app in
net-only mode chose different orders in 44 of 359 requests. Both used
the same checkpoint and made legal choices throughout. The archived
training-runner benchmark remains a useful external reference. The
difference between it and searched PSBot also includes runtime changes.

Run the official app player in `net` mode on the same 64 mirrored
team pairs as the registered `mix-veto` test. Use its identical
checkpoint, app revision, focal policy, simulator and team seed label.
Verify complete teams and seats against the earlier reference.
Use the same client quality limits. Compare the focal score for
searched PSBot minus net-only PSBot over the 64 pair differences.
A negative difference favours searched PSBot. Report paired 95%
intervals and the individual scores.

[Search benchmark protocol](PSBOT-SEARCH-PREREG.md)
· [Offline runtime comparison](evidence/psbot-runtime-parity/)
