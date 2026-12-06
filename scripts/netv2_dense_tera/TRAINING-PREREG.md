# Request-authoritative Tera supervision: matched training and primary strength test

Registered2026-12-06 before either trial arm starts. This supersedes the draft training plan's proposed execution details, not the previous FAILED fill-only parity gate. Label parity and four real update/save/resume engineering checks have passed. No trial outcome has been observed. No smoke-trained model is a trial parent.

## Question and fixed inputs

Does changing only the source/coverage of opponent Tera auxiliary targets improve a continuing gen9 policy? E enables`--dense-tera-targets`; C leaves it OFF. Private opponent information supplies training targets only. Model inputs, action masks, architecture, loss weights, optimizer, population schedule and simulator build are common. Do not add K8 batch changes, optimizer resets, reward shaping or new search.

Parent: uncooled G9q checkpoint03935015913, full model/Adam/EMA/counters, SHA256`ed848b4f3d7d643763c8804894c5d72ea035733e420caa5c8931bb949261a4b3`. Nov Showdown build`a78551b070769eb22e5261bb220d21153bf5788c`. Code, parent, this protocol and the actual common-pool manifest are frozen and checksum-bound before launch through experiment`CONFIG.env`, the generated env's config hash and`CODE.sha256`. No placeholders may reach an active trainer.

The initial population is the fixed1303eligible files in the already captured parent-pool catalog: numeric snapshots/frozen best snapshots at counters≤3935015913, plus P3. The catalog is from the current archive, not proof of the exact live population at historical parent creation. Copy and read-back-checksum all29.30GiB once; reject missing/changed sources or partial completion. E/C receive separate persistent pools initialized from that same immutable archive. Only newly emitted snapshots/best policies differ thereafter. Cooldown starts from its own arm's population at the branch. A missing/damaged previously started pool is infrastructure FAILED; never silently rebuild from the base.

## Training

Order E then C, each100M additional decisions followed by5M cosine cooldown to0.1LR. Parent recipe: FP32, on-policy fastenv/no-overlap, rollout40960, inner minibatch4096, microbatch2048,3epochs, AdamW LR7e-5 and restored moments. Preserve gamma/GAE, clipping, weight decay, entropy/aux/value coefficients, warm-up, frozen P3/baseline mixture and existing eval/collapse/pool guards. Use the existing A40-size recipe:8workers×48battles,16self-play/16pool weighting, snapshot cache512 with stacked opponents and CPU cache200 when GPU memory≥40000MiB; otherwise the template's72device cache. Actual collected steps can overshoot a threshold; publish exact counters, including each arm's actual cooldown branch.

Training process seed =82636061+(resume counter−parent counter). Cooldown seed =82636062+(resume counter−that arm's branch counter). These rules are common to both arms and independent of configuration-read count. The first train/cooldown seeds are82636061/82636062. A new process deliberately resets simulators and RNGs; a checkpoint does not preserve a bit-identical live trajectory. Record actual seeds and interruptions. A fresh job's two configuration reads count as one launch attempt. Four actual launch attempts within30minutes stop further experiment launches. Any guard trip is FAILED with evidence preserved, no fallback/retry; return to G9-P4.

Park G9-P4 by pointer without cancelling its allocation; leave main G9q/gen4 training untouched. Persistent NFS pools and highest parsed checkpoint counter support node changes. Keep the existing afterany successor/deadline watchdog. Completion or failure returns to G9-P4 in the same allocation. Verify final files/flags/counters/hashes, not just a sidecar's existence. No production policy is promoted by training completion.

## Fixed-n primary test

After both cooled finals, release the pre-submitted held evaluation job. Raw E versus C at T0.5, gen9/November simulator, fixed8000duplicate team pairs=16000games, seed82637061,20shards×400pairs,5workers. Separate2pair engineering smoke seed82637060; its scores are excluded. Freeze`spd_h2h.py`, sibling`spd_host.js`, actor source/JS and the strict audit. Resume only already valid complete shards from the identical fingerprint and exact planned ID range; preserve interrupted records. Never choose stopping time, omit pairs or change the denominator based on outcomes.

Require exactly unique pair IDs0..7999, two valid games per pair, consistent experiment fingerprint, no void/truncated/missing outcomes, and stored scores agreeing with winners. Any failed check is infrastructure FAILED with no strength verdict. Pair score is E's mean over both swapped-team games, ties0.5. Report mean and ordinary pair-cluster95% interval using sample SD/√8000 and1.96, consistent with the existing harness. Use unrounded bounds.

Decision: lower95% bound>50.5% =>GO-VALIDATE; bound>50.0% and≤50.5% =>REPLICATE; otherwise PARK at this horizon. GO-VALIDATE authorizes independent validation, not deployment or a world-best claim. A second independent training seed is required for a repeatable training-improvement claim. Follow-up Foul Play/P4 panels and any search adoption need their own frozen run details before matches; no training against Foul Play's decision rule or Jaxcalibur games.

## Cost, limits and reporting

Estimate36.2–40.7A30/A40GPU-hours for210M decisions from historical1613–1434decisions/s, excluding evaluation/startup/mirroring. Measure actual phase times/hardware; the reduced-worker engineering smoke is not this forecast. A successor may use different hardware under standing cluster rules; disclose that and do not infer an equal-GPU-hour effect from the equal-decisions contrast. There is no direct Jaxcalibur inference from a75%Foul Play milestone.

Retain all failures, hashes, counters, logs, source, runtime and final fixed-n audit in the thesis record. Keep aux coefficient0.1/global clipping0.5 unchanged: dense/sparse accuracy measures different valid-label populations, and logged global gradient norms do not establish an Adam update ratio. The parity truth feed excluded368unsupported/unknown labels; do not claim universal label correctness. A small/null effect can reflect unpredictable targets, optimization interference or insufficient horizon; this experiment alone cannot distinguish those causes. Do not tune a second intervention from its outcomes and relabel it as this trial.
