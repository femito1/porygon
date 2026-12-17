# STYLE: does an opponent have a style, and does it show within a game?

Written 2026-12-17, before any result. Our playouts play the opponent as one fixed player (our network, or the human clone). Training meets mostly ourselves. Both assume that opponents do not differ from each other.
A style is a vector that tilts the chances of 15 plain kinds of orders (switching, setting up, healing, Tera, strong moves, repeating, sharper or looser play, closer to the human clone ...). It is learnt anew in each game, from the
orders given so far in that game; no opponent is recognised, and each is scored with numbers fitted on the *other* opponents only, versions of one bot counting as one. No network is trained on any of these games.

**Data.** Recorded arena games. Fit: those used by EVIDENCE (400 + 1,089). Test: all later ones up to the start of the collection, looked at once. Each request: 8 teams drawn as in the search, all counted the same.

**Measure.** Relative gain in log loss of the opponent's next order (5% uniform mixed in), bootstrap over games, against the present opponent model (mean of both networks):
1. *learnt*: many styles, weighed by the orders so far; 2. *fixed*: one common tilt; 3. the part of 1 that is learning within the game.

**Rule.**
- SEARCH: learnt at least +2% with its lower bound above +1%, and both its learning within the game and its lead over *fixed* with lower bounds above 0: the playouts' opponent gets the weighed styles, to be decided by a match against an opponent of another family, not against ourselves.
- If only *fixed* passes the same bar: the fixed tilt goes into the playouts instead.
- KILL for the search: upper bound of *learnt* below +2%.
- otherwise OPEN.
For training, this only says how wide real styles are; whether tilted opponents help is decided by TRANSFER and a training fork, not here.

**Limits.** Six or so bots, not people. Better prediction need not win games (EVIDENCE predicted better too; its match is still running). The drawn teams are not weighed by EVIDENCE here.

**Changed 2026-12-17 after Codex's review, before any test game was collected** (what it claimed and what I found: `docs/council/sessions/2026-12-16-deep/audits/R56-styles.md`): unseen Pokemon keep one row each, so
that a tilt acts before they are counted together; an order is given to one request only; the 5% is spread per drawn team, with 2% for orders that no drawn team could give; whole families are left out; the rule
asks for a lead over *fixed* too. What a hidden team makes persistent may pass as style: for prediction that is as good, but it overlaps with EVIDENCE.
