"""The pinned match runner (council/p1-tera/h2h/spd_h2h_tera.py) plus one policy option, `sight=off`: a network trained with its own Tera
types gets the v2.1 view of them instead (empty until it Terastallizes). Only for the diagnostic in PREREG.md, which decides nothing.

    python h2h_hidden.py run --a v2:E.pt,temperature=0.5 --b v2:E.pt,temperature=0.5,sight=off ...
"""
import os
import sys

sys.path.insert(0, os.environ["H2H_DIR"])
import spd_h2h_tera as h  # noqa: E402

parse, make = h.parse_spec, h.make_actor
h.parse_spec = lambda spec: parse(spec.replace(",sight=off", ""))


def make_actor(spec, device, n_actions):
    act = make(spec, device, n_actions)
    if not spec.endswith(",sight=off"):
        return act
    assert h.ENV_V22A[0], "sight=off needs rows that hold both views"
    return lambda obs, mask: act({**obs, "tera": obs["tera_v21"], "tera_p": obs["tera_p_v21"]}, mask)


h.make_actor = make_actor
if __name__ == "__main__":
    h.main()
