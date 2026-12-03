"""Bind audited role codes to original TRAIN bytes; never copy positions or labels."""
from copy import deepcopy
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from .role_overlay import records, native_player_indices, valid_xy

GROUPS = ('', 'GK', 'DEF', 'MID', 'FWD', 'BALL')


def digest(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def enrich_frame(row, codes):
    codes = np.asarray(codes)
    if codes.shape != (23,) or not np.isin(codes[:1], [0, 5]).all() or not np.isin(codes[1:], range(5)).all():
        raise ValueError('Invalid audited role codes')
    result = deepcopy(row)
    balls = records(row.get('balls'))
    if int(codes[0]) != (5 if balls and valid_xy(balls[0]) else 0):
        raise ValueError('Ball availability differs from audited source')
    for field, start in [('homePlayers', 1), ('awayPlayers', 12)]:
        players = deepcopy(records(row.get(field)))
        indices = native_player_indices(players)
        keys = [int(players[i]['jerseyNum']) for i in indices]
        if len(keys) != len(set(keys)):
            raise ValueError('Ambiguous original player identity')
        for slot in range(11):
            code = int(codes[start + slot])
            if slot >= len(indices) or not valid_xy(players[indices[slot]]):
                if code:
                    raise ValueError('Audited role for missing original player')
                continue
            obj = players[indices[slot]]; old = obj.get('positionGroup') or ''
            if old not in GROUPS[:5] or (old and old != GROUPS[code]):
                raise ValueError('Known role conflicts with audited table')
            if not old and code:
                obj['positionGroup'] = GROUPS[code]
        if players != records(row.get(field)):
            result[field] = json.dumps(players, separators=(',', ':')) if isinstance(row.get(field), str) else players
    return result


class RoleTables:
    def __init__(self, report, expected_sha):
        if digest(report) != expected_sha:
            raise ValueError('Changed audited role report')
        audit = json.loads(Path(report).read_text())
        if not audit['complete'] or not audit['ready_for_controlled_training'] or audit['errors'] or audit['blocking_issues']:
            raise ValueError('Role data not cleared for controlled training')
        self.codes = {}; self.original_sha = {}
        for spec in audit['outputs']:
            if digest(spec['overlay']) != spec['overlay_sha256'] or digest(spec['audit']) != spec['audit_sha256']:
                raise ValueError('Changed role table or alignment evidence')
            with np.load(spec['overlay'], allow_pickle=False) as a:
                ids = [v.decode('ascii') for v in a['ids']]; codes = a['roles']
                id_set = set(ids)
                if codes.shape != (len(ids), 16, 23) or codes.dtype != np.int8 or not a['complete'].all():
                    raise ValueError('Incomplete or invalid role table')
                if len(ids) != len(id_set) or self.codes.keys() & id_set:
                    raise ValueError('Duplicate role-table IDs')
                codes.setflags(write=False)
                self.codes.update(zip(ids, codes))
            seen = set()
            with gzip.open(spec['audit'], 'rt') as f:
                for r in map(json.loads, f):
                    if (r['id'] in seen or r['id'] not in id_set or not r['complete'] or r['issues'] or
                            r['original_numeric_sha256'] != r['candidate_numeric_sha256']):
                        raise ValueError('Different or conflicting role evidence')
                    seen.add(r['id']); self.original_sha[r['id']] = r['original_sha256']
            if seen != id_set:
                raise ValueError('Incomplete alignment evidence')
        if set(self.codes) != set(self.original_sha) or len(self.codes) != 62159:
            raise ValueError('Need all original TRAIN identities')
