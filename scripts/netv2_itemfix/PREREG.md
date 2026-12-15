# ITEMFIX: does the trained network play better when it is told that an opponent's item is gone?

**Fault.** After Knock Off, an eaten berry or a used item, our encoder still shows the opponent's item as "unknown", with the items of the set library as candidates (`fastenv/js/encoder_v2.js`, a known
copy of the old Python encoder). The damage layer uses those candidates, for example for Knock Off and Poltergeist. The network was trained this way.
**Change.** `itemFix`: the item is shown as "none, known", the same input the network has always seen for its own itemless Pokemon, and the item that was lost narrows the set library.
**Test.** Deployed network (sha 363404a1...) without search on both sides; only one side gets the change. 10,000 seat-swapped pairs, 40 shards of 250, seeds 8269000 to 8269039. Teams and seats are balanced within a pair.
**Rule.** ADOPT without training if the 95% interval of the pair score is above 50%. HARMFUL if it is below 50%. Otherwise the change is only a candidate for the next training run. A verdict needs at least 98% of the pairs.
**Not tested here.** Search (its forks would need the change too), and the weather age, which the network has never seen move and which therefore needs training.
