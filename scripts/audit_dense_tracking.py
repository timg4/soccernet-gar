"""Offline technical audit of one preselected TRAIN clip. No model or event labels."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

import pyarrow.parquet as pq

CORE = ['videoTimeMs', 'frameNum', 'period', 'balls', 'homePlayers', 'awayPlayers']


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def objects(value):
    if value is None or (isinstance(value, str) and value in ('', 'null')):
        return []
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, list):
        raise ValueError('Expected native object list')
    return parsed


def normalize(v):
    if isinstance(v, float) and not math.isfinite(v):
        return {'nonfinite': str(v)}
    if isinstance(v, dict):
        return {k: normalize(x) for k, x in v.items()}
    if isinstance(v, list):
        return [normalize(x) for x in v]
    return v


def identity_map(row):
    result = {}
    for field in ('balls', 'homePlayers', 'awayPlayers'):
        for i, obj in enumerate(objects(row.get(field))):
            key = f'{field}:{i}' if field == 'balls' else f'{field}:{obj.get("jerseyNum")}'
            if key in result:
                raise ValueError(f'Duplicate native identity: {key}')
            result[key] = normalize(obj)
    return result


def without_roles(mapped):
    return {key:{k:v for k,v in obj.items() if k not in ('position','positionGroup')}
            for key,obj in mapped.items()}


def role_coverage(rows):
    counts = {k:Counter() for k in ('position', 'positionGroup')}
    for row in rows:
        for field in ('homePlayers', 'awayPlayers'):
            for obj in objects(row[field]):
                for key in counts:
                    counts[key][str(obj.get(key))] += 1
    return {k:dict(v) for k,v in counts.items()}


def state(obj):
    if obj is None or any(obj.get(k) is None or not math.isfinite(float(obj[k])) for k in ('x', 'y')):
        return 'MISSING'
    return str(obj.get('visibility') or 'UNKNOWN').upper()


def stats(rows):
    ball, players, lengths = Counter(), Counter(), Counter()
    ball_states = []
    ids = set()
    ball_coordinates = set()
    object_coordinates = {}
    unchanged, compared = 0, 0
    previous = {}
    for r in rows:
        bs = objects(r.get('balls'))
        s = state(bs[0] if bs else None)
        ball[s] += 1
        ball_states.append(s)
        current = {}
        for key,obj in identity_map(r).items():
            coordinate = tuple(json.dumps(obj.get(k),sort_keys=True) for k in ('x','y','z'))
            object_coordinates.setdefault(key,set()).add(coordinate)
            current[key] = coordinate
            if key in previous:
                compared += 1
                unchanged += int(coordinate == previous[key])
            if key.startswith('balls:') and state(obj) != 'MISSING':
                ball_coordinates.add(coordinate)
        previous = current
        for field in ('homePlayers', 'awayPlayers'):
            os = objects(r.get(field))
            lengths[f'{field}:{len(os)}'] += 1
            players['MISSING_ABSENT_SLOT'] += max(0, 11-len(os))
            for obj in os:
                players[state(obj)] += 1
                ids.add(f'{field}:{obj.get("jerseyNum")}')
    time = [r['videoTimeMs'] for r in rows if r['videoTimeMs'] is not None]
    frames = [r['frameNum'] for r in rows if r['frameNum'] is not None]
    return dict(rows=len(rows), ball=dict(ball), players=dict(players), team_lengths=dict(lengths),
                player_identities=sorted(ids), ball_state_sequence=ball_states,
                nonnull_timestamps=len(time), nonnull_frame_numbers=len(frames),
                first_timestamp_ms=time[0] if time else None, last_timestamp_ms=time[-1] if time else None,
                distinct_ball_xyz=len(ball_coordinates),
                distinct_xyz_per_identity={k:len(v) for k,v in sorted(object_coordinates.items())},
                consecutive_coordinate_pairs_compared=compared, consecutive_exact_xyz_repeats=unchanged,
                timestamp_gaps_ms=dict(Counter(str(round(float(b-a),6)) for a,b in zip(time,time[1:]))),
                frame_number_gaps=dict(Counter(str(b-a) for a,b in zip(frames,frames[1:]))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory', type=Path, required=True)
    p.add_argument('--plan', type=Path, required=True)
    p.add_argument('--inspection', type=Path, required=True)
    a = p.parse_args()
    plan = json.loads(a.plan.read_text())
    retrieval = json.loads((a.directory/'retrieval.json').read_text())
    if digest(a.plan) != retrieval['plan_sha256'] or retrieval['sample_id'] != plan['sample_id']:
        raise ValueError('Plan or sample identity changed')
    inspected = next(r for r in json.loads(a.inspection.read_text())['clips'] if r['id'] == plan['sample_id'])
    raw = {}
    schemas = {}
    for name in ('sampled', 'dense'):
        path = a.directory/f'{name}.parquet'
        if digest(path) != retrieval[f'{name}_sha256']:
            raise ValueError('Raw media hash mismatch')
        schema = pq.ParquetFile(path).schema_arrow.names
        schemas[name] = schema
        if not set(CORE).issubset(schema):
            raise ValueError('Missing original tracking columns')
        columns = CORE + (['tracking_valid'] if 'tracking_valid' in schema else [])
        raw[name] = pq.read_table(path, columns=columns).to_pylist()
    if digest(a.directory/'sampled.parquet') != inspected['media_sha256']:
        raise ValueError('Sampled bytes differ from the previously viewed clip')
    old, dense = raw['sampled'], raw['dense']
    if len(old) != 16:
        raise ValueError('Original is not sixteen frames')
    anchors = []
    changed_fields = Counter()
    difference_examples = []
    for i, row in enumerate(old):
        matches = [j for j,r in enumerate(dense) if r['frameNum'] == row['frameNum'] and r['videoTimeMs'] == row['videoTimeMs']]
        item = dict(sampled_index=i, dense_indices=matches)
        if len(matches) == 1:
            r = dense[matches[0]]
            om, dm = identity_map(row), identity_map(r)
            item.update(period_equal=row['period']==r['period'],
                        identity_and_all_object_fields_equal=om==dm,
                        all_object_fields_except_roles_equal=without_roles(om)==without_roles(dm),
                        raw_object_order_equal=all(objects(row[k]) == objects(r[k]) for k in ('balls','homePlayers','awayPlayers')))
            for key in sorted(om.keys() | dm.keys()):
                if key not in om or key not in dm:
                    changed_fields['IDENTITY_SET'] += 1
                    continue
                for field in sorted(om[key].keys() | dm[key].keys()):
                    if om[key].get(field) != dm[key].get(field):
                        changed_fields[field] += 1
                        if len(difference_examples) < 8:
                            difference_examples.append(dict(sampled_index=i,identity=key,field=field,
                                                            sampled=om[key].get(field),dense=dm[key].get(field)))
        anchors.append(item)
    matched = all(len(r['dense_indices']) == 1 for r in anchors)
    aligned_equal = matched and all(r['period_equal'] and r['identity_and_all_object_fields_equal'] for r in anchors)
    common = dense[anchors[0]['dense_indices'][0]:anchors[-1]['dense_indices'][0]+1] if matched else []
    valid_counts = dict(Counter(str(r.get('tracking_valid', 'ABSENT')) for r in dense))
    if 'tracking_valid' in schemas['dense'] and any(type(r['tracking_valid']) is not bool for r in dense):
        raise ValueError('Native tracking_valid is not a nonnull boolean; semantics need review')
    # Preserve every selected source field, including nulls and original object order.
    export = dict(sample_id=plan['sample_id'], sampled=raw['sampled'], dense=raw['dense'],
                  notes='Exact selected native columns; no interpolation, recentering, or synthesized coordinates')
    export_path = a.directory/'native-tracking.json'
    export_path.write_text(json.dumps(export, indent=2, allow_nan=False), encoding='utf-8', newline='\n')
    result = dict(sample_id=plan['sample_id'], source_split='train',
                  plan_sha256=digest(a.plan), retrieval_sha256=digest(a.directory/'retrieval.json'),
                  script_sha256=digest(__file__), inspection_sha256=digest(a.inspection),
                  sampled_bytes_match_previous_inspection=True, read_columns=plan['read_columns'],
                  tracking_valid_present='tracking_valid' in schemas['dense'], tracking_valid_counts=valid_counts,
                  anchors=anchors, all_original_anchors_exactly_match=aligned_equal,
                  all_original_anchors_match_except_roles=matched and all(r['period_equal'] and r['all_object_fields_except_roles_equal'] for r in anchors),
                  changed_object_fields_at_original_anchors=dict(changed_fields), difference_examples=difference_examples,
                  role_coverage_original=role_coverage(old),
                  role_coverage_dense_anchors=role_coverage([dense[r['dense_indices'][0]] for r in anchors]) if matched else {},
                  consecutive_even_odd_pairs=len(dense)//2,
                  consecutive_even_odd_pairs_with_identical_full_object_maps=sum(identity_map(dense[i])==identity_map(dense[i+1]) for i in range(0,len(dense)-1,2)),
                  original=stats(old), full_dense=stats(dense), same_span_dense=stats(common),
                  valid_only_dense=stats([r for r in dense if r.get('tracking_valid') is True]),
                  invalid_dense_rows_with_any_objects=sum(r.get('tracking_valid') is False and bool(identity_map(r)) for r in dense),
                  native_export_sha256=digest(export_path),
                  official_validation_used=False, official_test_used=False,
                  training=False, performance_evidence=False,
                  limitations=['One previously seen diagnostic TRAIN clip, not a quality or performance sample',
                               'Source visibility does not certify coordinate accuracy',
                               'Numeric agreement does not verify independently measured physical trajectories',
                               'No inference about unavailable-frame mask behavior unless present in this clip'])
    (a.directory/'technical-check.json').write_text(json.dumps(result, indent=2, allow_nan=False), encoding='utf-8', newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('anchors','original','full_dense','same_span_dense','valid_only_dense')}, indent=2))
    for name in ('original','full_dense','same_span_dense'):
        print(name, json.dumps({k:v for k,v in result[name].items() if k not in ('player_identities','ball_state_sequence')}))


if __name__ == '__main__':
    main()
