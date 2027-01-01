# pace.py : is the live bot fast enough at the number of battles the arena gives it? One line that changes only when a limit breaks; "pace.py full" prints the numbers. Battles since the account went to five (12-28 17:19Z), the last 200.
# search_totals and why in results.jsonl count from the bot's start (they are not the battle's own): the difference between two records of the same start is what lies between them.
import json, sys, urllib.request
B = '/homes/fr1226/porygon-runs/bot/'
r = [x for x in map(json.loads, open(B + 'live/results.jsonl')) if x['time'] >= 1798478390][-200:]
s = sorted(x['slowest_s'] for x in r); tot = {}; before = None; odd = 0
for x in r:
    t = x['search_totals']
    if before is not None:
        new = t['decisions'] < before['decisions']  # the bot has started again
        odd += min(5, t['fallbacks'] - (0 if new else before.get('fallbacks', 0)))  # one long battle against a transformed Pokemon had 42 of 64 (battle 1840044, 2027-01-01): a battle counts five at most
        for k in t: tot[k] = tot.get(k, 0) + t[k] - (0 if new else before.get(k, 0))
    before = t
g = lambda k: tot.get(k, 0); d = max(1, g('searched')); late = 0
try:  # the arena's own word on how the last 100 battles ended
    page = json.load(urllib.request.urlopen(urllib.request.Request('https://pkmn.bot/api/battles?bot=femito-porygon&limit=100', headers={'User-Agent': 'battle-stats/1.0'}), timeout=8))
    for b in page['battles']:
        me = 'p1' if b['p1']['bot']['name'] == 'femito-porygon' else 'p2'
        late += b['id'] > 1685896 and b['status'] == 'finished' and b['winner'] != me and b.get('endReason') != 'normal'
except Exception: late = 0  # asked again in half an hour
bad = []
if r and s[-1] >= 30: bad.append('an answer of 30 s or more')
if len(r) >= 20 and s[int(.95 * len(s))] > 15: bad.append('slowest answers over 15 s in 1 battle of 20')
if g('cut_short') / d > .01: bad.append('more than 1% of searches cut short')
if late: bad.append(f'{late} lost on time or given up')
if g('crashes') / d > .005 or odd / d > .02: bad.append('searches fail')  # a few cannot be simulated (our own disguised Zoroark, a transformed Ditto) or find all three workers busy (1 of 3,141 on 12-28): the raw network plays those moves
print('TOO SLOW? ' + '; '.join(bad) if bad else 'pace fine')
if len(sys.argv) > 1 and r:
    print(len(r), 'battles, %.0f an hour,' % (len(r) / max(1e-9, (r[-1]['time'] - r[0]['time']) / 3600)), sum(x['outcome'] == 'win' for x in r), 'won; slowest answer a battle: median', s[len(s) // 2], 'p95', s[int(.95 * len(s))], 'max', s[-1], '| searches', d, 'cut short', g('cut_short'), 'not possible', g('fallbacks'), 'crashes', g('crashes'), '| lost on time', late)
    o = {}
    for x in r: o.setdefault(x['opponent'], []).append(x['outcome'] == 'win')
    print({k: f'{sum(v)}/{len(v)}' for k, v in sorted(o.items(), key=lambda kv: -len(kv[1]))})
