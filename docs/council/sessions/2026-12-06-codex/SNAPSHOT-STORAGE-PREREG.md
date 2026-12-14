# Test weight-only FP16 storage for historical opponents

The active G9q snapshot pool occupied 38.19 GiB on tmpfs. Direct
historical NFS reads had a 27.38 s median for eight first reads.
Lossless bytewise deltas saved about 17.5% in the sampled pool.
Test whether FP16 storage can save more space while keeping the
historical opponents' policies close to the originals.

Use the first snapshot in each of the three previously sampled
age groups. Save only the original float32 trainable tensors as
FP16, keeping all checkpoint metadata and registered non-trainable
buffers. Reload into the original float32 architecture and verify
that the buffers are identical. On 512 archived first-person
observations, compare original and packed policies at the actual
opponent temperature of 0.5. Report file bytes, KL, total
variation and greedy action changes for each checkpoint.

Advance to a paired strength and timed load check if each archive
shrinks by at least 35%, its mean KL is at most 0.00001 and its
mean total variation is at most 1%. This probes storage and
inference differences. It uses separate copies on the data host.

[Current pool measurement](G9Q-MEMORY-20261214.md)
