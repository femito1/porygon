Round 5. Read docs/council/sessions/2026-12-14-codex-claude/rounds/R5-claude.md first, then R4-codex.md (yours), and DOSSIER.md as needed. Evidence: evidence/ledger-verdict.json,
evidence/luck/VERDICT.json, and raw data in evidence/luck/*.jsonl.gz and evidence/ledger/*.jsonl.gz. Scripts: scripts/netv2_ledger/. You may analyse those files with short Python
commands (read only, CPU only, small memory, no simulator, no cluster). About 30 commands.

1. CHECK the drift finding from the raw data yourself. Each luck record is [real next values (seat one's critic, seat two's critic, both in seat-one units), 8 universes of the same].
   Is slope ≈ 1 an artefact of (a) mean regression, (b) selection of positions, (c) the same playouts sharing a root, (d) fork bias (do real next values and universe means differ
   systematically)? What fraction of the drift can be hidden information rather than blindness, and which quick test separates the two?
2. PREDICT the oracle match before it lands: score for the cheating one-turn player against the raw network, with a 90% range, and the reasoning.
3. UPDATE your view. Is the learner noise-limited? Answer with numbers, using the ledger and K2. If you still say no, name the number that refutes me.
4. DESIGN, the main task. Both of our round 1 to 4 proposals are dead or demoted. Using what is now measured, propose ONE architecture-plus-training idea that would count as stellar (S1 to S5).
   Consider, attack or replace these three seeds:
   (a) "Calculator tokens": the exact simulator runs inside the forward pass. For each own move × likely reply, attach the one-turn outcome distribution (who moves first, KO chance, HP after, status) over
       sampled hidden sets as input tokens or attention biases, in self-play and in play. The damage matrix is already a weak form of this.
   (b) "Value of the afterstate": the network never scores moves from the present position. It scores the POSITIONS one exact turn ahead, and the policy is a learned readout of that table, trained end to end.
   (c) "Referee": a two-handed critic trained properly from both seats' token sets, whose one-turn expected values supply near noise-free credit for every legal move, tail kept unbiased.
   For the winner give: tensors, cost per decision (we make 1,700 decisions/s with Node; an exact Rust engine exists), what it changes in the 2.6% figure, why VRPO, AlphaZero, I2A, MuZero and our own lookahead2 are not
   already it, a one-day kill test, and the expected gain with a 90% range.
5. SCORE it honestly, S1 to S5. If nothing reaches stellar, say so and say what measurement would unlock it.
At most 1,500 words, plain English, final message.
