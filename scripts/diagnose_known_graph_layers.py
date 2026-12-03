"""Frozen two-weight/two-topology case study with exact pinned class definitions."""
import ast
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'runs/graph-diagnosis-20261030'
sys.path.insert(0,str(WORK/'dependencies'));sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric
from gar_models.graph_diagnostics import representation_stats
from gar_models.role_tables import enrich_frame

CASE='train_025108'
SOURCE_SHA={'builder.py':'b4d00a0fda0475cb8c8f04025259dcab01d4b3510072d9f2b227649a65b30c16',
            'tracking.py':'3340561e7753b7e37572df59c4c341ff3e02180ca518255ee8a4965a925bd9e3',
            'neck.py':'ad935784824498da6838e491c4f950e7875cfdc6e40745511d9b1463e8860310',
            'head.py':'ac23c27cdc7e1b5010628106f1a49a41343398c566c531118fb7f041b8b6914f',
            'model.py':'c3343404fdd56adea49004e2dcae8d13cef6514faf4f40f98f3678594c8c8830'}


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def read(p):return json.loads(p.read_text(encoding='utf-8'))


def exact_classes():
    scope=dict(torch=torch,nn=nn,F=F,np=np)
    ast_hashes={}
    for filename,names in [('builder.py',['_import_pyg_nn','GraphEncoder']),('neck.py',['TemporalAggregation']),
                            ('head.py',['TrackingClassifierHead']),('model.py',['TrackingModel'])]:
        path=WORK/'source'/filename;assert sha(path)==SOURCE_SHA[filename]
        tree=ast.parse(path.read_text(encoding='utf-8'))
        selected=[n for n in tree.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
        assert {n.name for n in selected}==set(names)
        module=ast.Module(body=selected,type_ignores=[])
        ast_hashes[filename]=hashlib.sha256(ast.dump(module,include_attributes=False).encode()).hexdigest()
        exec(compile(module,str(path),'exec'),scope)
    path=WORK/'source/tracking.py';assert sha(path)==SOURCE_SHA['tracking.py']
    spec=importlib.util.spec_from_file_location('pinned_tracking_diagnosis',path);tracking=importlib.util.module_from_spec(spec);spec.loader.exec_module(tracking)
    return scope,tracking,ast_hashes


def assemble(scope,state):
    # Preserve the original class and forward methods; instantiate only its three
    # configured tracking components, without importing unused video frameworks.
    model=scope['TrackingModel'].__new__(scope['TrackingModel']);nn.Module.__init__(model)
    model.device=torch.device('cpu');model.num_frames=16
    model.backbone=scope['GraphEncoder'](8,64,20,'gin',.1)
    model.neck=scope['TemporalAggregation']('maxpool',64,16,.1,use_position_encoding=True)
    model.head=scope['TrackingClassifierHead'](64,64,10,.1)
    model.load_state_dict(state['state_dict'],strict=True)
    assert sum(p.numel() for p in model.parameters())==180510
    model.eval()
    for p in model.parameters():p.requires_grad_(False)
    return model


def dense_layer_check(layer,h,edges):
    adjacency=h.new_zeros((len(h),len(h)))
    adjacency.index_put_((edges[1],edges[0]),h.new_ones(edges.shape[1]),accumulate=True)
    hnorm=F.layer_norm(h,(64,),layer.norm.weight,layer.norm.bias,layer.norm.eps)
    activated=torch.relu(hnorm)
    aggregate=adjacency@activated+(1+layer.conv.eps)*activated
    mlp=layer.conv.nn
    value=F.linear(aggregate,mlp[0].weight,mlp[0].bias)
    value=F.batch_norm(value,mlp[1].running_mean,mlp[1].running_var,mlp[1].weight,mlp[1].bias,training=False,eps=mlp[1].eps)
    value=torch.relu(value);value=F.linear(value,mlp[3].weight,mlp[3].bias)
    value=F.batch_norm(value,mlp[4].running_mean,mlp[4].running_var,mlp[4].weight,mlp[4].bias,training=False,eps=mlp[4].eps)
    return h+torch.relu(value),aggregate


def main():
    target=WORK/'case-study';target.mkdir(exist_ok=False)
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    scope,tracking,ast_hashes=exact_classes();assert torch_geometric.__version__=='2.8.1'
    g02=ROOT/'runs/g02-results-20261029';plan=read(g02/'plan.json')
    assert sha(g02/'plan.json')=='a0cc81f4d663f7528ca1795cffce7536b2aa75d0dc033dd3c5d15fb5cd47145f'
    source={r['id']:r for r in read(g02/'source-train.json')['data']}
    fold=next(i for i in range(3) if CASE in {r['id'] for r in read(g02/f'fold-{i}/manifests/assessment.json')['data']})
    games={role:{str(r['metadata']['game_id']) for r in read(g02/f'fold-{fold}/manifests/{role}.json')['data']} for role in ['train','valid','assessment']}
    game=str(source[CASE]['metadata']['game_id']);assert game not in games['train']|games['valid'] and game in games['assessment']
    raw_path=ROOT/'runs/dense-technical-20261027/sampled.parquet';retrieval=read(raw_path.parent/'retrieval.json');assert sha(raw_path)==retrieval['sampled_sha256']
    audit=read(g02/'role-audit.json');codes=None;evidence=None
    for spec in audit['outputs']:
        npz=ROOT/'runs/gnn-role-audit-20261028'/Path(spec['overlay']).name;assert sha(npz)==spec['overlay_sha256']
        with np.load(npz,allow_pickle=False) as a:
            hits=np.flatnonzero(a['ids']==CASE.encode())
            if not len(hits):continue
            assert len(hits)==1;codes=a['roles'][int(hits[0])].copy()
        log=ROOT/'runs/gnn-role-audit-20261028'/Path(spec['audit']).name;assert sha(log)==spec['audit_sha256']
        with gzip.open(log,'rt') as f:evidence=next(r for r in map(json.loads,f) if r['id']==CASE)
    assert codes is not None and evidence['original_sha256']==sha(raw_path)
    raw=pd.read_parquet(raw_path,columns=['videoTimeMs','frameNum','period','balls','homePlayers','awayPlayers'])
    originals=[tracking.parse_frame(row) for _,row in raw.iterrows()]
    xs=np.stack([v[0] for v in originals]);assert hashlib.sha256(xs.tobytes()).hexdigest()==evidence['original_numeric_sha256']
    after=[tracking.parse_frame(enrich_frame(row.to_dict(),codes[t])) for t,(_,row) in enumerate(raw.iterrows())]
    assert np.array_equal(xs,np.stack([v[0] for v in after]))
    x=tracking.compute_deltas(xs.copy());edge_sets={};native_probe=read(raw_path.parent/'role-graph-check.json')
    for name,parsed in [('original',originals),('completed',after)]:
        per_frame=[tracking.build_edge_index(x[t],parsed[t][1],'positional') for t in range(16)]
        for t,e in enumerate(per_frame):
            key='original' if name=='original' else 'enriched'
            assert e.shape[1]==native_probe['anchors'][t][key]['directed_edges']
        edge_sets[name]=torch.tensor(np.concatenate([e+23*t for t,e in enumerate(per_frame)],axis=1),dtype=torch.long)
    features=tracking.normalize_features(x)
    batch=dict(x=torch.tensor(features.reshape(-1,8)),batch=torch.arange(16).repeat_interleave(23),batch_size=1,seq_len=16)
    masks={name:features[:,:,index]==1 for name,index in [('home',3),('away',4)]};masks['all_players']=masks['home']|masks['away']
    snapshots={};layer_rows=[];outputs=[];checks=[];preaggregate={};models={}
    for variant in ['original','completed']:
        checkpoint=g02/f'fold-{fold}-{variant}/selected-checkpoint.pt';result=read(checkpoint.parent/'result.json');assert sha(checkpoint)==result['checkpoint_sha256']
        state=torch.load(checkpoint,map_location='cpu',weights_only=True);classes=state['gar_model']['classes'];model=assemble(scope,state)
        history={r['id']:r['labels']['action'] for r in read(checkpoint.parent/'assessment/predictions.json')['data']}[CASE]
        with torch.inference_mode():
            replay=model(dict(batch,edge_index=edge_sets[variant])).softmax(-1)[0]
        guess=int(replay.argmax());delta=abs(float(replay[guess])-history['confidence'])
        assert classes[guess]==history['label'] and delta<=1e-5
        checks.append(dict(variant=variant,strict_load=True,parameters=180510,checkpoint_sha256=sha(checkpoint),replay_label_exact=True,max_confidence_difference=delta))
        model.double();models[variant]=model
        for topology in ['original','completed']:
            edges=edge_sets[topology];moved=dict(batch,x=batch['x'].double(),edge_index=edges);trace=[];graph_outputs=[]
            handles=[model.backbone.node_encoder.register_forward_hook(lambda module,args,out:trace.append(out.detach().clone()))]
            handles += [layer.register_forward_hook(lambda module,args,out:trace.append(out.detach().clone())) for layer in model.backbone.gcn_layers]
            handles += [model.backbone.register_forward_hook(lambda module,args,out:graph_outputs.append(out.detach().clone()))]
            with torch.inference_mode():pred=model(moved).softmax(-1)[0]
            for handle in handles:handle.remove()
            assert len(trace)==21
            assert torch.allclose(trace[-1].reshape(16,23,64).mean(1),graph_outputs[0],atol=1e-8,rtol=1e-10)
            key=variant+'__'+topology;snapshots[key]=torch.stack(trace).reshape(21,16,23,64).numpy();max_error=0.;aggregate_norms=[]
            with torch.inference_mode():
                for layer_no,layer in enumerate(model.backbone.gcn_layers):
                    dense,aggregate=dense_layer_check(layer,trace[layer_no],edges)
                    error=float((dense-trace[layer_no+1]).abs().max());max_error=max(max_error,error)
                    assert torch.allclose(dense,trace[layer_no+1],atol=1e-8,rtol=1e-10)
                    aggregate_norms.append(torch.linalg.vector_norm(aggregate,dim=-1).reshape(16,23).numpy())
            preaggregate[key]=np.stack(aggregate_norms)
            for depth,h in enumerate(snapshots[key]):
                for frame in range(16):
                    for group,mask in masks.items():
                        stats=representation_stats(h[frame][mask[frame]])
                        layer_rows.append(dict(weights=variant,topology=topology,layer=depth,frame=frame,group=group,stats=stats))
            outputs.append(dict(weights=variant,topology=topology,label=classes[int(pred.argmax())],max_softmax=float(pred.max()),
                                native_input=variant==topology,dense_formula_max_error=max_error))
        assert sha(checkpoint)==result['checkpoint_sha256']
    assert np.array_equal(snapshots['original__original'][0],snapshots['original__completed'][0])
    assert np.array_equal(snapshots['completed__original'][0],snapshots['completed__completed'][0])
    np.savez_compressed(target/'representations.npz',**snapshots)
    np.savez_compressed(target/'aggregation-norms.npz',**preaggregate)
    with gzip.open(target/'layer-metrics.jsonl.gz','wt',encoding='utf-8') as f:
        for r in layer_rows:f.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
    compact=[]
    for key in snapshots:
        w,t=key.split('__')
        for depth in [0,1,5,10,20]:
            rows=[r['stats'] for r in layer_rows if r['weights']==w and r['topology']==t and r['layer']==depth and r['group'] in ['home','away'] and r['stats'] is not None]
            compact.append(dict(weights=w,topology=t,layer=depth,within_team_means={k:float(np.mean([r[k] for r in rows])) for k in rows[0] if k!='nodes'}))
    report=dict(complete=True,case_id=CASE,game=game,fold=fold,scope='One already inspected original TRAIN clip; all16 frames; matched OOF weight pair; deliberate diagnosis, not performance sample',
                rows=len(layer_rows),torch=str(torch.__version__),pyg=torch_geometric.__version__,native_training_torch='2.12.1+cu130',
                source_sha256=SOURCE_SHA,ast_definition_sha256=ast_hashes,raw_source_sha256=sha(raw_path),role_audit_sha256=plan['role_audit_sha256'],
                original_raw_feature_hash_matches_native_audit=True,features_equal_between_topologies=True,all_native_probe_edge_counts_equal=True,
                native_weight_replays=checks,outputs=outputs,selected_layer_summary=compact,
                graph_directed_edges={k:len(e.T) for k,e in edge_sets.items()},
                first_layer_aggregate_player_norms={k:float(v[0][masks['all_players']].mean()) for k,v in preaggregate.items()},
                representation_snapshot_sha256=sha(target/'representations.npz'),metrics_sha256=sha(target/'layer-metrics.jsonl.gz'),
                aggregation_norms_sha256=sha(target/'aggregation-norms.npz'),script_sha256=sha(Path(__file__)),no_training=True,
                official_validation_used=False,official_test_used=False,
                limitations=['Float32 diagonal historical top1 replay then float64 diagnostic execution; different Torch version from native GPU.',
                            'Original class definitions are extracted unchanged from verified pinned files; tracking components assembled explicitly before strict full state load.',
                            'Crossed topology/weight conditions are synthetic input interventions, not valid model improvement estimates.',
                            'A single inspected clip cannot explain the full BA loss or establish oversmoothing causality.'])
    (target/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ['case_id','fold','native_weight_replays','outputs','first_layer_aggregate_player_norms']},indent=2))


if __name__=='__main__':main()
