# MAIN7600: is the main training's network at 7.6B decisions worth a match with search?

Registered 2027-01-02, before its checkpoint exists and before any game. The question, the size and the rule are Codex astra's (`docs/council/astra-20261227/DECISION-11.md`, section 1). The last 647M decisions of the main training showed no gain in raw strength (`../netv2_trend/RESULT.md`), and continued training now has to earn its compute.

## The network

The first saved state of the main training (G9q) at or above 7,600M decisions, copied as soon as it appears, with its optimizer and its average weights. A copy is cooled for 5M decisions exactly as MAIN7085's network was (`../netv2_main7085/challenger.sh`: the same command line, `tests/test_main7600.py` compares the two), on a T4. The main training is only read and goes on. If a guard of the training has tripped or the file is damaged, the next regular state takes its place, chosen before any game.

One difference, for lack of room on the home disk: of the main training's own older versions since 7,435M, only every second to fourth one is kept there. The cooldown draws from those. They are about 1.5% of the 2,700 older versions; but half of the games against older versions (13% of all games) use the four newest, which therefore reach back a little further at first. After 10M decisions these would be its own, and the cooldown has 5M.

## The matches

Raw, temperature 0.5, 20,000 pairs of games with the same teams both ways round against each of two opponents, 50 shards of 400 pairs each, seeds never used before:

- SIGHT, the network of the live bot, `7969697382c42b9d`, seed 9160401;
- MAIN7085, the main training's network at 7,095M, cooled, `755cfc7b6568d298`, seed 9160402.

The match program is the one of TREND and NOAUX. Scored once, after all 100 shards are there.

## The rule

Astra: "No automatic searched match unless it beats both, with at least +1 point against SIGHT and a positive lower confidence bound." Read here as the stricter of the possible meanings, fixed before any game:

- **EARNS A MATCH WITH SEARCH**: against both opponents the lower end of the 95% interval (over pairs) is above 0, and against SIGHT the estimate is at least +1.
- **NO MATCH WITH SEARCH**: otherwise.

The first changes nothing online. It earns a match with search against SIGHT with a registration of its own. The second is sent to Astra with the other facts, for the decision what the A30 does after its present job.

## When and where

The main training reaches 7,600M on 2027-01-02 at about 21:45Z, at its present speed. The job (`job.sbatch`) starts then on a T4: about 3.5 hours for the cooldown and about 1.5 hours for the matches.
