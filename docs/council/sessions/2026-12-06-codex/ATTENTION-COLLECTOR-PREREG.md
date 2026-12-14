# Time learner-only BF16 attention in a live training loop

The full-size isolated A16 benchmark sped up PPO by **12.04%**.
The mean policy KL after a matched update, measured with float32
inference for both models, was 0.0000964. This clears the timing
and numerical gates. The live-loop experiment tests how much of
the learner gain survives while fastenv collects battles.

Start both runs from the frozen cooled G9q 2.035B checkpoint
using the same seed, 8264925. Each uses an existing A16,
two fastenv workers with 48 battles each, a 25% pool share,
the frozen 605M checkpoint as the pool opponent, rollouts of
40,960 or more, three PPO epochs, minibatches of 4,096,
microbatches of 2,048 and learning rate 0.00007. Collection
pauses during learning in both runs. Use compiled damage, disable
whole-network BF16 autocast and use the original float32 inference
path for actors, opponents and checkpoint evaluation. The
treatment enables BF16 only inside the learner attention operation.
Use the same in-process simulator revision and the same
number of CPUs. Run the control first.

Time from the log entry for the second complete update through
the fourteenth update. Report decisions per second, learner
seconds across the measured interval, and any complete update
errors. Record warm-up, both optimizer checkpoints and the
full logs. Advance to a longer matched training test if
end-to-end throughput improves by at least 3% and both arms
complete normally. This short experiment measures systems cost
under the reduced actor configuration.

[Isolated comparison](AUGMENTED-ATTENTION-RESULT.md)

## Amendment before either measured arm, 2026-12-14 19:40 UTC

Use **six** fastenv workers instead of two, on all eight host CPUs. Nothing
else changes. One excluded smoke update with two workers collected 209
decisions per second, so collection takes about 200 seconds per update next
to a 39-second learner. A 12% learner gain would then save about 2% of the
loop, and the 3% gate could not be reached. Six workers bring the learner's
share to roughly a third, closer to the 43% measured on the main run. At
that share the isolated gain would be worth about 4%.

The arms also start from the checkpoint with its saved optimizer state when
present and without a learning-rate warm-up, so the rate is 7e-5 throughout.

A pass here supports a timing test on the A30 and A40. It does not
establish their speed, because the main runs do not use an A16.
