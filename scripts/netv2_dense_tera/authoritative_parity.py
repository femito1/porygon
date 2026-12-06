"""Request-authoritative target parity; original fill-only gate remains separately reproducible."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from porygon.fastenv import FastEnv
from porygon.v2.spec import MON_NUM


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--steps', type=int, default=1000)
    p.add_argument('--seed', type=int, default=82634061)
    p.add_argument('--official', action='store_true')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    result = dict(decision='FAILED', seed=a.seed, steps=a.steps, rows=0, hidden_slots=0,
                  hidden_labels=0, changed_labels=0, truth_mismatches=0,
                  preexisting_mismatches=0, new_mismatches=0, corrected_existing=0, unknown_truth_labels=0, mismatch_examples=[])
    envs = []
    started = time.monotonic()
    try:
        if a.official and (a.steps != 1000 or a.seed not in (82634061, 82634062)):
            raise ValueError('official configuration mismatch')
        for dense in (False, True):
            envs.append(FastEnv('gen9randombattle', 1, 8, seed=a.seed, encoder='v2',
                               shaping=(0, 0, 0), dense_tera_targets=dense))
        rng = np.random.default_rng(a.seed)
        present, tera = MON_NUM.index('present'), MON_NUM.index('terastallized')
        for _ in range(a.steps):
            off, on = [dict(e.poll_all())[0] for e in envs]
            if off.cols.keys() != on.cols.keys():
                raise RuntimeError('column schemas differ')
            for key in off.cols:
                if key != 'aux/aux_tera' and not np.array_equal(off.cols[key], on.cols[key]):
                    raise RuntimeError(f'non-target field differs: {key}')
            old, new = off.aux['aux_tera'], on.aux['aux_tera']
            result['changed_labels'] += int((old != new).sum())
            rows = on.needs_action
            mon = on.obs['mon_num'][:, 6:]
            truth = on.cols['opp_team'][:, :, 7]
            valid_truth = (truth > 0) & (mon[:, :, present] > 0) & rows[:, None]
            hidden = valid_truth & (mon[:, :, tera] == 0)
            result['unknown_truth_labels'] += int(((new >= 0) & (truth <= 0) & (mon[:, :, present] > 0) & rows[:, None]).sum())
            wrong = valid_truth & (new >= 0) & (new != truth)
            changed_old = (old >= 0) & (new != old)
            justified = valid_truth & (old != truth) & (new == truth)
            if (changed_old & ~justified).any():
                raise RuntimeError('old label changed without a verified correction')
            result['corrected_existing'] += int((changed_old & justified).sum())
            result['rows'] += int(rows.sum())
            result['hidden_slots'] += int(hidden.sum())
            result['hidden_labels'] += int((hidden & (new >= 0)).sum())
            result['truth_mismatches'] += int(wrong.sum())
            result['preexisting_mismatches'] += int((wrong & (old == new)).sum())
            result['new_mismatches'] += int((wrong & (old != new)).sum())
            for row, slot in np.argwhere(wrong):
                if len(result['mismatch_examples']) < 20:
                    result['mismatch_examples'].append(dict(turn=int(on.turn[row]), old=int(old[row, slot]), new=int(new[row, slot]), truth=int(truth[row, slot]), terastallized=float(mon[row, slot, tera]), observed_species=int(on.obs['species'][row,6+slot]), truth_species=int(on.cols['opp_team'][row,slot,0])))
            mask = off.mask[rows].astype(bool)
            actions = (rng.random(mask.shape) * mask).argmax(1)
            for env, batch in zip(envs, (off, on)):
                env.send_to(0, batch, actions)
        coverage = result['hidden_labels'] / max(result['hidden_slots'], 1)
        result['hidden_coverage'] = coverage
        if result['truth_mismatches']:
            raise RuntimeError('label differs from independently transmitted simulator team truth')
        if a.official and (result['rows'] < 5000 or result['hidden_slots'] < 1000 or coverage < .8):
            raise RuntimeError('insufficient sample or hidden-target coverage below registered .8')
        result['decision'] = 'PARITY-PASS' if a.official else 'SMOKE-PASS'
    except Exception as error:
        result['error'] = f'{type(error).__name__}: {error}'
        (a.out / 'FAILED').write_text(result['error'] + '\n')
    finally:
        for env in envs:
            env.close()
    result['wall_s'] = time.monotonic() - started
    (a.out / 'metrics.json').write_text(json.dumps(result, indent=2) + '\n')
    (a.out / 'VERDICT.txt').write_text('DECISION: ' + result['decision'] + '\nNo training or strength claim.\n')
    print(json.dumps(result))
    return 1 if result['decision'] == 'FAILED' else 0


if __name__ == '__main__':
    raise SystemExit(main())
