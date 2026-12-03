"""D11 read-only geometry proxies; neither possession labels nor a classifier."""
from collections import Counter
import json
import math
import numpy as np

RADIUS_M=2.0
SIGNALS=('nearest_team_switch','near_pressure_switch','stable_near_pressure_switch')

def all3(values):
    if any(v is False for v in values):return False
    return None if any(v is None for v in values) else True

def any3(values):
    if any(v is True for v in values):return True
    return None if any(v is None for v in values) else False

def number(value):
    return isinstance(value,(int,float)) and not isinstance(value,bool) and math.isfinite(value) and value!=-200

def objects(value):
    value=json.loads(value) if isinstance(value,str) else value
    if value is None:return []
    if not isinstance(value,list) or any(not isinstance(x,dict) for x in value):raise ValueError('Unexpected source object schema')
    return value

def frame_summary(raw):
    groups={name:objects(raw[name]) for name in ['balls','homePlayers','awayPlayers']}
    xy={name:np.asarray([[o['x'],o['y']] for o in obs if number(o.get('x')) and number(o.get('y'))],dtype=np.float64).reshape(-1,2) for name,obs in groups.items()}
    ball=groups['balls'][0] if len(groups['balls'])==1 else {}
    complete=all(len(groups[k])==len(xy[k])==11 for k in ['homePlayers','awayPlayers'])
    result=dict(time_ms=raw['videoTimeMs'],frame_num=raw['frameNum'],period=raw['period'],
                valid_counts={k:len(v) for k,v in xy.items()},source_counts={k:len(v) for k,v in groups.items()},
                source_flags={k:dict(Counter(str(o.get('visibility','ABSENT')) for o in obs)) for k,obs in groups.items()},
                ball_flag=str(ball.get('visibility','ABSENT')),ball_z=ball.get('z') if number(ball.get('z')) else None,
                complete_players=complete,ball_xy=None,min_home_m=None,min_away_m=None,nearest_team=None,
                distance_margin_m=None,nearest_ball_m=None,opponent_distance_m=None,nearest_player_ties=0)
    if len(groups['balls'])!=1 or len(xy['balls'])!=1:return result
    ball_xy=xy['balls'][0];result['ball_xy']=ball_xy.tolist()
    distances={k:np.linalg.norm(v-ball_xy,axis=1) for k,v in xy.items() if k!='balls'}
    for key,name in [('homePlayers','min_home_m'),('awayPlayers','min_away_m')]:
        if len(distances[key]):result[name]=float(distances[key].min())
    if result['min_home_m'] is not None and result['min_away_m'] is not None:
        result['distance_margin_m']=abs(result['min_home_m']-result['min_away_m'])
        result['nearest_ball_m']=min(result['min_home_m'],result['min_away_m'])
    if not complete or result['min_home_m']==result['min_away_m']:return result
    team='home' if result['min_home_m']<result['min_away_m'] else 'away';result['nearest_team']=team
    key='homePlayers' if team=='home' else 'awayPlayers';other='awayPlayers' if team=='home' else 'homePlayers'
    candidates=np.flatnonzero(distances[key]==distances[key].min());result['nearest_player_ties']=int(len(candidates))
    if len(candidates)==1:result['opponent_distance_m']=float(np.linalg.norm(xy[other]-xy[key][candidates[0]],axis=1).min())
    return result

def clip_summary(raw):
    if len(raw)!=16:raise ValueError('Retain exactly sixteen original frames')
    frames=[frame_summary(r) for r in raw]
    times=[r['time_ms'] for r in frames];nums=[r['frame_num'] for r in frames]
    if not all(number(v) for v in times+nums) or not (np.diff(times)>0).all() or not (np.diff(nums)>0).all():raise ValueError('Invalid source clock; never drop/re-time a clip')
    transitions=[]
    for i,(a,b) in enumerate(zip(frames[:-1],frames[1:])):
        same_period=a['period'] is not None and a['period']==b['period']
        switch=None if not same_period or a['nearest_team'] is None or b['nearest_team'] is None else a['nearest_team']!=b['nearest_team']
        close=[None if a[k] is None else a[k]<=RADIUS_M for k in ['nearest_ball_m','opponent_distance_m']]
        close.append(None if b['nearest_ball_m'] is None else b['nearest_ball_m']<=RADIUS_M)
        near=all3([switch,*close])
        stability=None
        if 0<i<14:
            before,after=frames[i-1],frames[i+2]
            teams=[before['nearest_team'],a['nearest_team'],b['nearest_team'],after['nearest_team']]
            valid_period=all(f['period'] is not None and f['period']==a['period'] for f in [before,a,b,after])
            stability=None if not valid_period or any(t is None for t in teams) else teams[0]==teams[1] and teams[2]==teams[3]
        transitions.append(dict(first_frame_1based=i+1,second_frame_1based=i+2,time_interval_ms=b['time_ms']-a['time_ms'],
                                nearest_team_switch=switch,near_pressure_switch=near,stable_near_pressure_switch=all3([near,stability])))
    anchored={k:any3([transitions[7][k],transitions[8][k]]) for k in SIGNALS}
    return dict(frames=frames,transitions=transitions,anchor_signals=anchored,
                context_any_nearest_team_switch=any3([r['nearest_team_switch'] for r in transitions]))

def grouped_counts(records):
    groups=[]
    primary=[r for r in records if r['scope']=='primary']
    for label in sorted({r['label'] for r in primary}):
        for fold in [None,0,1,2]:
            rows=[r for r in primary if r['label']==label and (fold is None or r['fold']==fold)]
            signals={k:dict(positive=sum(r['anchor_signals'][k] is True for r in rows),negative=sum(r['anchor_signals'][k] is False for r in rows),unknown=sum(r['anchor_signals'][k] is None for r in rows)) for k in SIGNALS}
            groups.append(dict(label=label,fold=fold,clips=len(rows),games=len({r['game_id'] for r in rows}),signals=signals))
    return groups
