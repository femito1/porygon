"""The positions of recorded arena games (pkmnbot/arena.py's streams). Same reading as measure.py, which runs when it is imported."""
import gzip
import json

from scripts.netv2_ledger.extplayer import SERVER_ONLY

NAME = "femito-porygon"


def decisions(path):
    """(messages so far, our seat, what we played) at the first answer to each request."""
    stream, focal, out, known = [], None, [], set()
    for _, m in json.load(gzip.open(path)):
        if m.startswith("ANSWER"):
            answer, _, request = m[7:].partition("|")
            if focal is not None and not (request and request in known):  # a refused choice is answered again
                out.append((len(stream), focal, answer))
            known.add(request)
            continue
        lines = [x for x in m.split("\n")[1:] if x.count("|") and x.split("|")[1] not in SERVER_ONLY]
        for x in lines:
            p = x.split("|")
            if len(p) > 3 and p[1] == "player" and p[3] == NAME:
                focal = int(p[2][1]) - 1
        if lines:
            stream.append("\n".join(lines))
    return stream, out
