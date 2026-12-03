"""Fill only missing tactical role fields, without changing any observations."""
from collections import Counter
from copy import deepcopy
import json
import math

GROUPS={'GK','DEF','MID','FWD'}


def records(value):
    if value is None or value in ('','null'):return []
    result=json.loads(value) if isinstance(value,str) else value
    if not isinstance(result,list):raise ValueError('Expected native object list')
    return result


def jersey(obj):
    value=obj.get('jerseyNum')
    if value is None or isinstance(value,bool):raise ValueError('Missing/invalid jersey number')
    result=int(value)
    if isinstance(value,float) and result!=value:raise ValueError('Noninteger jersey number')
    return str(result)


def valid_xy(obj):
    return all(obj.get(k) is not None and math.isfinite(float(obj[k])) for k in ('x','y'))


def native_player_indices(players):
    return sorted(range(len(players)),key=lambda i:int(jersey(players[i])))[:11]


def nonrole(obj):return {k:v for k,v in obj.items() if k not in ('position','positionGroup')}


def fill_frame(original,dense,expected_frame):
    """Return a copy, diagnostic counters, and explicit blocking issue names.

    Missing dense entries leave the original unchanged. Ambiguous or conflicting
    entries never overwrite a known role. Source numeric data are never copied.
    """
    result=deepcopy(original);counts=Counter();issues=[]
    native={field:deepcopy(records(original.get(field))) for field in ('homePlayers','awayPlayers')}
    active=sum(valid_xy(players[i]) for players in native.values() for i in native_player_indices(players))
    counts['original_valid_player_observations']=active
    if not active:
        counts['original_empty_player_frames_preserved']=1
        return result,counts,issues
    if original.get('frameNum')!=expected_frame:
        counts['alignment_errors']=1;issues.append('original_frame_number_mismatch')
        return result,counts,issues
    if dense is None or dense.get('tracking_valid') is not True:
        counts['unavailable_source_frames']=1
        return result,counts,issues
    if any(original.get(k)!=dense.get(k) for k in ('frameNum','videoTimeMs','period')):
        counts['alignment_errors']=1;issues.append('native_clock_or_period_mismatch')
        return result,counts,issues
    counts['aligned_source_frames']=1
    if records(original.get('balls'))!=records(dense.get('balls')):
        counts['source_ball_nonrole_differences']=1
    for field,old_players in native.items():
        new_players=records(dense.get(field));by_number={};ambiguous=set()
        for obj in new_players:
            key=jersey(obj)
            if key in by_number:ambiguous.add(key)
            by_number[key]=obj
        chosen=native_player_indices(old_players);old_keys=[jersey(old_players[i]) for i in chosen]
        if len(old_keys)!=len(set(old_keys)):
            counts['duplicate_original_player_keys']+=1;issues.append('duplicate_original_player_identity')
            continue
        changed=False
        for i in chosen:
            obj=old_players[i]
            if not valid_xy(obj):continue
            key=jersey(obj);before=obj.get('positionGroup')
            if before and before not in GROUPS:
                counts['unknown_original_roles']+=1;issues.append('unknown_original_role');continue
            if key in ambiguous:
                counts['ambiguous_source_player_keys']+=1;issues.append('ambiguous_source_player_identity');continue
            other=by_number.get(key)
            if other is None or not valid_xy(other):
                counts['unavailable_source_player_observations']+=1;continue
            if nonrole(obj)!=nonrole(other):counts['source_player_nonrole_differences']+=1
            incoming=other.get('positionGroup')
            if incoming and incoming not in GROUPS:
                counts['unknown_source_roles']+=1;issues.append('unknown_source_role');continue
            if before:
                if incoming and before!=incoming:
                    counts['known_role_conflicts']+=1;issues.append('known_role_conflict')
                else:counts['known_original_roles_preserved']+=1
                continue
            if incoming:
                old_players[i]['positionGroup']=incoming
                counts['filled_player_roles']+=1;changed=True
            else:counts['source_role_still_missing']+=1
        if changed:
            result[field]=(json.dumps(old_players,ensure_ascii=False,separators=(',',':'))
                           if isinstance(original.get(field),str) else deepcopy(old_players))
        # Exact object content preservation apart from the intended single field.
        checked=records(result.get(field));before_objects=records(original.get(field))
        if len(checked)!=len(before_objects):raise AssertionError('Player array shape changed')
        for before_obj,after_obj in zip(before_objects,checked):
            if {k:v for k,v in before_obj.items() if k!='positionGroup'}!={k:v for k,v in after_obj.items() if k!='positionGroup'}:
                raise AssertionError('Nonrole original player field changed')
    for key in original:
        if key not in ('homePlayers','awayPlayers') and result[key]!=original[key]:
            raise AssertionError('Nonplayer original field changed')
    return result,counts,issues
