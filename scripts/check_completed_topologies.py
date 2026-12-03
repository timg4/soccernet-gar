"""Exploratory endpoint-constancy check from all audited completed role tables."""
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def main():
    target=ROOT/'runs/graph-diagnosis-20261030/completed-topologies.json'
    if target.exists():raise ValueError('Never overwrite topology evidence')
    audit_path=ROOT/'reports/GNN/role-audit-2026-10-28.json';audit=json.loads(audit_path.read_text())
    assert sha(audit_path)=='b9c67515135cb3ff4d227852b63c6cb82971689415ed971d903583cf46ce87a3'
    same_team=np.equal.outer(np.arange(22)//11,np.arange(22)//11)
    total_edges=0;total_pp=0;constant=0;valid_frames=0;empty_frames=0;seen=set();byclass={};records=[]
    for spec in audit['outputs']:
        table=ROOT/'runs/gnn-role-audit-20261028'/Path(spec['overlay']).name
        log=ROOT/'runs/gnn-role-audit-20261028'/Path(spec['audit']).name
        assert sha(table)==spec['overlay_sha256'] and sha(log)==spec['audit_sha256']
        with np.load(table,allow_pickle=False) as a:
            codes=a['roles'];ids=[v.decode() for v in a['ids']];index={sid:i for i,sid in enumerate(ids)}
            assert len(ids)==len(index) and a['complete'].all()
        with gzip.open(log,'rt') as f:
            for r in map(json.loads,f):
                sid=r['id'];assert sid not in seen;seen.add(sid);x=codes[index[sid]];roles=x[:,1:]
                nonempty=(roles>0).any(axis=1);ball=x[:,0]==5
                c=r['after'];assert int(nonempty.sum())==c.get('valid_player_count_22',0)
                assert int((~nonempty).sum())==c.get('valid_player_count_0',0) and int(nonempty.sum())*22==c['valid_players']
                assert not np.any(ball&~nonempty) and c['frames_without_player_player_edges']==0
                left,right=roles[:,:,None],roles[:,None,:]
                allowed=(left>0)&(right>0)&same_team&(((left==right)&(left>=2))|(np.abs(left-right)==1))
                diagonal=np.arange(22);allowed[:,diagonal,diagonal]=False
                adj=np.zeros((16,23,23),dtype=bool);adj[:,1:,1:]=allowed
                adj[:,0,1:]=ball[:,None]&nonempty[:,None];adj[:,1:,0]=adj[:,0,1:]
                counts=adj.sum(axis=(1,2));hist=Counter(counts.tolist())
                expected={int(k.removeprefix('directed_edge_count_')):v for k,v in c.items() if k.startswith('directed_edge_count_')}
                assert dict(hist)==expected and int(allowed.sum())==c['directed_player_player_edges'] and int(adj.sum())==c['directed_edges']
                signatures=np.packbits(adj.reshape(16,-1),axis=1);distinct=len(np.unique(signatures,axis=0))
                is_constant=distinct==1;constant+=int(is_constant);valid_frames+=int(nonempty.sum());empty_frames+=int((~nonempty).sum())
                total_edges+=int(adj.sum());total_pp+=int(allowed.sum())
                group=byclass.setdefault(r['label'],dict(samples=0,constant_endpoint_topology_clips=0))
                group['samples']+=1;group['constant_endpoint_topology_clips']+=int(is_constant)
                records.append(dict(id=sid,distinct_endpoint_topologies=distinct,distinct_edge_counts=len(hist)))
    assert len(seen)==62159 and total_edges==audit['after']['directed_edges'] and total_pp==audit['after']['directed_player_player_edges']
    assert valid_frames==993718 and empty_frames==826
    report=dict(passed=True,samples=62159,constant_completed_endpoint_topology_clips=constant,
                constant_completed_endpoint_topology_fraction=constant/62159,
                verified_edges=total_edges,verified_player_edges=total_pp,by_class=byclass,
                method='Boolean adjacency from audited role codes and native fixed team slots, no coordinates generated; same role-line rules independently implemented.',
                frame_availability='Full audit guarantees0or22players per frame and no nonempty completed frame without player-player edges; validated per clip.',
                scope='Exploratory follow-up to edge-count variation; fixed saved TRAIN metadata only, no model changes or fitting.',
                note='Original count-varying clips provide a lower bound on original topology variation; constant counts do not prove constant original endpoints.',
                source_audit_sha256=sha(audit_path),script_sha256=sha(Path(__file__)),training=False,official_validation_used=False,official_test_used=False)
    target.write_text(json.dumps(report,indent=2),encoding='utf-8')
    with gzip.open(target.with_name('completed-topologies-by-clip.jsonl.gz'),'wt',encoding='utf-8') as f:
        for row in records:f.write(json.dumps(row,separators=(',',':'))+'\n')
    print(json.dumps({k:report[k] for k in ['passed','samples','constant_completed_endpoint_topology_clips','constant_completed_endpoint_topology_fraction','verified_edges']},indent=2))


if __name__=='__main__':main()
