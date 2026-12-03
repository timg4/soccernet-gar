"""Independent D11 scalar geometry reconstruction from all original Parquets."""
from pathlib import Path
from collections import Counter
import hashlib,json,math,sys,zipfile
ROOT=Path(__file__).resolve().parents[1]
BACK=ROOT/'runs/d11-control-audit-20261112'
REPORT=ROOT/'reports/GNN/KONTROLLWECHSEL_2026-11-12'
KEYS=['nearest_team_switch','near_pressure_switch','stable_near_pressure_switch']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def valid(v):return type(v) in [int,float] and math.isfinite(v) and v!=-200
def combine(values,conjunction):
    decisive=False if conjunction else True
    if any(v is decisive for v in values):return decisive
    if None in values:return None
    return not decisive

def scalar_frame(r):
    entities={k:json.loads(r[k]) if isinstance(r[k],str) else r[k] or [] for k in ['balls','homePlayers','awayPlayers']}
    coords={k:[(o['x'],o['y']) for o in v if valid(o.get('x')) and valid(o.get('y'))] for k,v in entities.items()}
    ball=entities['balls'][0] if len(entities['balls'])==1 else {}
    complete=len(entities['homePlayers'])==len(coords['homePlayers'])==len(entities['awayPlayers'])==len(coords['awayPlayers'])==11
    out=dict(time_ms=r['videoTimeMs'],frame_num=r['frameNum'],period=r['period'],valid_counts={k:len(v) for k,v in coords.items()},source_counts={k:len(v) for k,v in entities.items()},
       source_flags={k:dict(Counter(str(o.get('visibility','ABSENT')) for o in v)) for k,v in entities.items()},ball_flag=str(ball.get('visibility','ABSENT')),
       ball_z=ball.get('z') if valid(ball.get('z')) else None,complete_players=complete,ball_xy=None,min_home_m=None,min_away_m=None,nearest_team=None,distance_margin_m=None,nearest_ball_m=None,opponent_distance_m=None,nearest_player_ties=0)
    if len(entities['balls'])!=1 or len(coords['balls'])!=1:return out
    x,y=coords['balls'][0];out['ball_xy']=[x,y]
    dist=lambda a,b:math.sqrt((a[0]-b[0])**2+(a[1]-b[1])**2)
    home=[dist(c,(x,y)) for c in coords['homePlayers']];away=[dist(c,(x,y)) for c in coords['awayPlayers']]
    if home:out['min_home_m']=min(home)
    if away:out['min_away_m']=min(away)
    if home and away:out['distance_margin_m']=abs(min(home)-min(away));out['nearest_ball_m']=min(min(home),min(away))
    if not complete or min(home)==min(away):return out
    team='home' if min(home)<min(away) else 'away';out['nearest_team']=team
    own,other,ds=(coords['homePlayers'],coords['awayPlayers'],home) if team=='home' else (coords['awayPlayers'],coords['homePlayers'],away)
    candidates=[i for i,v in enumerate(ds) if v==min(ds)];out['nearest_player_ties']=len(candidates)
    if len(candidates)==1:out['opponent_distance_m']=min(dist(own[candidates[0]],p) for p in other)
    return out

def scalar_clip(rows):
    frames=[scalar_frame(r) for r in rows];assert len(frames)==16
    transitions=[]
    for j in range(15):
        a,b=frames[j:j+2]
        ready=a['period'] is not None and a['period']==b['period'] and a['nearest_team'] is not None and b['nearest_team'] is not None
        switch=(a['nearest_team']!=b['nearest_team']) if ready else None
        flags=[switch]+[None if v is None else v<=2. for v in [a['nearest_ball_m'],a['opponent_distance_m'],b['nearest_ball_m']]]
        near=combine(flags,True);stable=None
        if j>0 and j+2<16:
            block=frames[j-1:j+3];teams=[f['nearest_team'] for f in block]
            periods=[f['period'] for f in block]
            if None not in teams and None not in periods and len(set(periods))==1:stable=teams[0]==teams[1] and teams[2]==teams[3]
        transitions.append(dict(first_frame_1based=j+1,second_frame_1based=j+2,time_interval_ms=b['time_ms']-a['time_ms'],nearest_team_switch=switch,near_pressure_switch=near,stable_near_pressure_switch=combine([near,stable],True)))
    return dict(frames=frames,transitions=transitions,anchor_signals={k:combine([transitions[7][k],transitions[8][k]],False) for k in KEYS},context_any_nearest_team_switch=combine([v['nearest_team_switch'] for v in transitions],False))

MAX_ERROR=0.
def equal(a,b):
    global MAX_ERROR
    if isinstance(a,dict):
        assert isinstance(b,dict) and a.keys()==b.keys()
        for k in a:equal(a[k],b[k])
    elif isinstance(a,list):
        assert isinstance(b,list) and len(a)==len(b)
        for x,y in zip(a,b,strict=True):equal(x,y)
    elif type(a) in [int,float] and type(b) in [int,float]:
        delta=abs(a-b);MAX_ERROR=max(MAX_ERROR,delta);assert math.isfinite(a) and math.isfinite(b) and delta<=1e-9,(a,b)
    else:assert type(a) is type(b) and a==b,(a,b)

def main():
    import pyarrow.parquet as pq
    p=read(BACK/'plan.json');manifest=read(BACK/'export-manifest.json');audit=read(BACK/'audit.json')
    assert sha(BACK/'plan.json')==sha(REPORT/'plan-20261112.json')==manifest['plan_sha256']==audit['plan_sha256']
    for n,spec in manifest['files'].items():assert sha(BACK/n)==spec['sha256'] and (BACK/n).stat().st_size==spec['bytes'],n
    assert sha(BACK/'source.zip')==p['source_archive_sha256']
    with zipfile.ZipFile(BACK/'source.zip') as z:
        assert set(z.namelist())==set(p['source_hashes'])
        for n,h in p['source_hashes'].items():assert sha(ROOT/n)==h==hashlib.sha256(z.read(n)).hexdigest(),n
    assert sha(BACK/'selection.json')==p['selection_sha256']=='c560d3c10bcec4c662df579764d7710e494742ae9cad5aa522f43c4de1e2ddbd'
    assert sha(ROOT/'runs/g04-results-20261031/source-train.json')==p['source_manifest_sha256']
    assert sha(ROOT/'runs/d10-anchor-evidence-20261109/run/clocks.json')==p['prior_clocks_sha256']
    assert sha(ROOT/'runs/g09-results-20261110/pooled-decisions.json')==p['prior_predictions_sha256']
    source={r['id']:r for r in read(ROOT/'runs/g04-results-20261031/source-train.json')['data']}
    clocks={r['id']:r for r in read(ROOT/'runs/d10-anchor-evidence-20261109/run/clocks.json')['records']}
    chosen=read(BACK/'selection.json');expected=[(scope,r) for scope in ['primary','technical'] for r in chosen[scope]]
    exported=read(BACK/'selected-source-rows.json')['data'];assert exported==[source[r['id']] for _,r in expected]
    assert len(audit['records'])==len(expected)==850 and len({r['id'] for r in audit['records']})==850
    records=[]
    for (scope,sel),stored in zip(expected,audit['records'],strict=True):
        sid=sel['id'];path=BACK/f'parquets/{sid}.parquet';assert sha(path)==stored['parquet_sha256']==clocks[sid]['source_parquet_sha256']
        rows=pq.ParquetFile(path).read(columns=p['columns'],use_threads=False).to_pylist();rebuilt=scalar_clip(rows)
        assert [f['time_ms'] for f in rebuilt['frames']]==clocks[sid]['times_ms'] and [f['frame_num'] for f in rebuilt['frames']]==clocks[sid]['frame_numbers']
        offset=rebuilt['frames'][8]['time_ms']-source[sid]['metadata']['position_ms'];assert abs(offset)<=10
        expected_record=dict(id=sid,scope=scope,game_id=sel['game_id'],label=sel['label'],fold=sel['fold'],anchor_offset_ms=offset,parquet_sha256=sha(path),**rebuilt)
        equal(expected_record,stored);records.append(expected_record)
    primary=[r for r in records if r['scope']=='primary'];assert len(primary)==847 and len({r['game_id'] for r in primary})==45 and len({r['label'] for r in primary})==10
    groups=[]
    for label in sorted({r['label'] for r in primary}):
        for fold in [None,0,1,2]:
            selected=[r for r in primary if r['label']==label and (fold is None or r['fold']==fold)]
            signals={k:dict(positive=len([r for r in selected if r['anchor_signals'][k] is True]),negative=len([r for r in selected if r['anchor_signals'][k] is False]),unknown=len([r for r in selected if r['anchor_signals'][k] is None])) for k in KEYS}
            groups.append(dict(label=label,fold=fold,clips=len(selected),games=len({r['game_id'] for r in selected}),signals=signals))
    equal(groups,audit['grouped_counts'])
    prior=read(ROOT/'runs/g09-results-20261110/pooled-decisions.json');preds={v:{r['id']:r['labels']['action']['label'] for r in d['data']} for v,d in prior.items()}
    selected_predictions=read(BACK/'selected-predictions.json');assert selected_predictions['source_sha256']==p['prior_predictions_sha256']
    assert selected_predictions['data']==[dict(id=r['id'],predictions={v:preds[v][r['id']] for v in ['original','duel','G04','mixture']}) for _,r in expected]
    proof=dict(passed=True,plan_sha256=sha(BACK/'plan.json'),files_verified=len(manifest['files']),sources=len(p['source_hashes']),primary=847,technical=3,games=45,classes=10,frames_checked=13600,transitions_checked=12750,max_numeric_difference=MAX_ERROR,signal_states_exact=True,group_rows_checked=len(groups),raw_parquets_preserved=True,new_inference=False,new_training=False,official_validation_used=False,official_test_used=False,limits='Independent numerical/source/aggregation verification, not independent possession/contact ground truth or new performance evidence.')
    path=REPORT/'independent-check-20261112.json';assert not path.exists();path.write_text(json.dumps(proof,indent=2),encoding='utf-8');print(json.dumps(proof,indent=2))

if __name__=='__main__':main()
