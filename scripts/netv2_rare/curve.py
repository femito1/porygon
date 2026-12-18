"""Would more labels of this kind be enough? The learnability test (learn.py) again with a fraction of the training games: held-out share of the signal against the number of labels.
Same validation and test games throughout. usage: curve.py LABELS_GLOB UNIFORM_GLOB S.pt OUT.json"""
import sys
src = open(sys.argv[0].replace("curve.py", "learn.py")).read().split('variant("head only"')[0]
assert "best[1][1]}, out.replace" in src
src = src.replace('torch.save({"net": best[1][0], "head": best[1][1]}, out.replace(".json", f"-{part}.pt")); ', "")  # the saved networks of learn.py stay as they are
exec(src)
full = tr; res.clear()
for part, lt, lh in (("last", 1e-4, 5e-4), ("all", 3e-5, 3e-4)):
    for f, draws in ((1/16, 3), (1/8, 3), (1/4, 2), (1/2, 2)):
        for d in range(draws):
            u = np.array([int(hashlib.sha256((f"curve{d}" + g).encode()).hexdigest()[:8], 16) / 2**32 for g in G[full]]); tr = full[u < f]
            variant(f"{part} {f:.4f} draw {d} n {len(tr)}", part, lt, lh, int(round(6 / f**.5)))
for c, cols in (("numbers without search", [0, 1, 2, 3, 4, 5]), ("numbers with search", list(range(10)))):
    for f in (1/16, 1/4, 1):
        tr = full[h[full] < .25 + .75 * f]; p, _ = ridge(cols); report(f"{c} n {len(tr)}", p[te], Y[te], H[te], F[te, 5])
say("DONE")
