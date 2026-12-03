"""D10 bounded clock audit and read-only trace of existing G04 models; no fitting."""
from pathlib import Path
from collections import Counter,defaultdict
from copy import deepcopy
import argparse,hashlib,json,os,subprocess,sys,time,zipfile
import numpy as np

ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'))
REPORT=ROOT/'reports/GNN/ZEITANKER_2026-11-09'
PLAN=REPORT/'plan-20261109.json'
RUN=Path('/data/fs201484/tg12829/sngar-runs/d10-anchor-audit-20261109-r1')
G04SHA='47571fd86f68618b6314c816827a31be572f4b34ee05810d54b4bf3971138743'
TRAINSHA='21f4696bf1d0ccc94457c2559de83befe2261b12fb8113fd690217f7f7c661ea'
TECHNICAL=['train_012921','train_016749','train_001125']
OSL=Path('/data/fs201484/tg12829/software/opensportslib-gar')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,indent=2),encoding='utf-8')
def state_hash(model):
    h=hashlib.sha256()
    for name,value in model.state_dict().items():h.update(name.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def freeze():
    assert not PLAN.exists();REPORT.mkdir(parents=True,exist_ok=True)
    g04path=ROOT/'reports/GNN/G04/plan-20261031.json';assert sha(g04path)==G04SHA
    old=read(g04path);source=ROOT/'runs/g04-results-20261031/source-train.json';assert sha(source)==TRAINSHA
    document=read(source);assert document['hf_split']=='train';index={r['id']:r for r in document['data']};assert len(index)==62159
    classes=old['canonical_classes'];games=sorted({str(r['metadata']['game_id']) for r in index.values()});assert len(games)==45 and len(classes)==10
    strata=defaultdict(list)
    for sid,row in index.items():
        if sid not in TECHNICAL:strata[str(row['metadata']['game_id']),row['labels']['action']['label']].append(sid)
    chosen=[];cells=[]
    for game in games:
        for label in classes:
            available=strata[game,label];selection=sorted(available,key=lambda s:hashlib.sha256(('20261109-timeanchor:'+s).encode()).hexdigest())[:2]
            chosen.extend(selection);cells.append(dict(game_id=game,label=label,eligible=len(available),selected=len(selection)))
    assert len(chosen)==len(set(chosen))==847
    assessment={}
    artifacts={old['source_manifest']:TRAINSHA,old['role_audit']:old['role_audit_sha256']}
    for spec in old['folds']:
        f=spec['fold'];games_assessment=set(spec['splits']['assessment']['game_ids'])
        for sid,row in index.items():
            if str(row['metadata']['game_id']) in games_assessment:assert sid not in assessment;assessment[sid]=f
        for model in spec['models'].values():
            for k in ['checkpoint','config','checkpoint_config','previous_predictions','manifest_audit','result']:artifacts[model[k]]=model[k+'_sha256']
        nativebase=Path(old['run_root'])/f'fold-{f}';backup=ROOT/f'runs/g04-results-20261031/fold-{f}';result=read(backup/'result.json')
        artifacts[str(nativebase/'probabilities.npz')]=result['probabilities_sha256'];artifacts[str(nativebase/'result.json')]=sha(backup/'result.json')
    selected=[dict(id=s,game_id=str(index[s]['metadata']['game_id']),label=index[s]['labels']['action']['label'],fold=assessment[s],position_ms=index[s]['metadata']['position_ms'],inputs=index[s]['inputs']) for s in sorted(chosen)]
    technical=[dict(id=s,game_id=str(index[s]['metadata']['game_id']),label=index[s]['labels']['action']['label'],fold=assessment[s],position_ms=index[s]['metadata']['position_ms'],inputs=index[s]['inputs']) for s in TECHNICAL]
    selection_path=REPORT/'selection.json';write(selection_path,dict(primary=selected,technical=technical,strata=cells))
    inherited=read(ROOT/'reports/DELIVERY/G04/plan-20261103.json')['sources']
    sources={n:h for n,h in inherited.items() if n.endswith('.py')}
    for n in ['gar_models/temporal_diagnostics.py','scripts/temporal_anchor_audit.py','tests/test_temporal_diagnostics.py','cluster/temporal_anchor_audit.sbatch','reports/GNN/ZEITANKER_2026-11-09/PROTOKOLL.md']:sources[n]=sha(ROOT/n)
    for n,h in sources.items():assert sha(ROOT/n)==h,n
    archive=REPORT/'source-20261109.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for n in sorted(sources):z.write(ROOT/n,n)
    p=dict(experiment='D10-read-only-temporal-anchor-audit',authorization='User20261109 okay dann lass uns das machen: clock/target-event audit and read-only existing-model diagnosis',g04_plan_path=str(g04path).replace(str(ROOT),'/home/tg12829/sngar').replace('\\','/'),g04_plan_sha256=G04SHA,source_manifest=old['source_manifest'],source_manifest_sha256=TRAINSHA,classes=classes,primary_clips=847,games=45,strata=450,selection_sha256=sha(selection_path),source_archive_sha256=sha(archive),sources=sources,artifacts=artifacts,run_root=str(RUN),device='cpu',max_cpu_jobs=1,max_seconds=600,cpus=8,memory_gb=16,torch_threads=4,batch_size=32,workers=4,training=False,new_gpu_jobs=False,official_validation_used=False,official_test_used=False,new_videos=False,source_columns=['videoTimeMs','frameNum','period','balls','homePlayers','awayPlayers'],clock_columns=['videoTimeMs','frameNum','period'],replay_max_delta=1e-5,trace_fields=['frame_embeddings','position_encoding','logits','probabilities','first_winner','tie_counts','fractional_pool_share','truth_absolute_logit_gradient_by_frame','predicted_absolute_logit_gradient_by_frame'],limitation='Known TRAIN development games. Game/class-stratified diagnostic selection; no new performance estimate, model/threshold selection or causal saliency claim.')
    write(PLAN,p);print(json.dumps(dict(plan=str(PLAN),sha256=sha(PLAN),sample=847,sources=len(sources),source_archive_sha256=sha(archive)),indent=2))

def validate(expected):
    assert sha(PLAN)==expected;p=read(PLAN)
    assert not p['training'] and p['device']=='cpu' and p['primary_clips']==847
    for n,h in p['sources'].items():assert sha(ROOT/n)==h,n
    assert sha(REPORT/'source-20261109.zip')==p['source_archive_sha256'] and sha(REPORT/'selection.json')==p['selection_sha256']
    assert sha(Path(p['g04_plan_path']))==G04SHA
    for path,h in p['artifacts'].items():assert sha(Path(path))==h,path
    return p

def environment():
    import torch,torch_geometric,opensportslib
    assert str(torch.__version__)=='2.12.1+cu130' and torch_geometric.__version__=='2.8.1'
    assert subprocess.check_output(['git','-C',str(OSL),'rev-parse','HEAD'],text=True).strip()=='b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68'
    assert not subprocess.check_output(['git','-C',str(OSL),'status','--porcelain','--untracked-files=no'],text=True).strip()
    assert Path(opensportslib.__file__).resolve().is_relative_to(OSL)

def launch(expected):
    p=validate(expected);environment();RUN.mkdir(parents=True,exist_ok=True)
    with (RUN/'launch-claim.json').open('x') as f:json.dump(dict(plan_sha256=expected,training=False),f)
    job=subprocess.check_output(['sbatch','--parsable','--account=p201484','--output='+str(RUN/'audit-%j.out'),'cluster/temporal_anchor_audit.sbatch',expected],cwd=ROOT,text=True).strip().split(';')[0]
    assert job.isdigit();record=dict(status='CPU_AUDIT_SUBMITTED',job_id=job,plan_sha256=expected,run_root=str(RUN),training=False,gpu_jobs=0);write(REPORT/'ACTIVE_EXECUTION.json',record);print(json.dumps(record,indent=2),flush=True)

def clock_audit(p,selection):
    import pyarrow.parquet as pq
    from gar_models.role_tables import RoleTables
    g04=read(Path(p['g04_plan_path']));tables=RoleTables(g04['role_audit'],g04['role_audit_sha256'])
    base=Path(p['source_manifest']).parent.resolve();source=read(Path(p['source_manifest']));lookup={r['id']:r for r in source['data']};records=[];issues=[]
    for scope in ['technical','primary']:
        for chosen in selection[scope]:
            row=lookup[chosen['id']];assert row['inputs']==chosen['inputs'] and row['labels']['action']['label']==chosen['label'] and row['metadata']['position_ms']==chosen['position_ms']
            assert len(row['inputs'])==1 and row['inputs'][0]['type']=='tracking_parquet'
            path=(base/row['inputs'][0]['path']).resolve();assert path.is_relative_to(base)
            media_sha=sha(path);assert media_sha==tables.original_sha[chosen['id']],'TRAIN source bytes differ from original G04 input audit'
            raw=pq.ParquetFile(path).read(columns=p['clock_columns'],use_threads=False).to_pylist()
            times=[r['videoTimeMs'] for r in raw];frames=[r['frameNum'] for r in raw];anchor=chosen['position_ms']
            valid=len(raw)==16 and all(isinstance(t,(int,float)) and np.isfinite(t) for t in times) and all(isinstance(f,(int,float)) and np.isfinite(f) for f in frames) and isinstance(anchor,(int,float)) and np.isfinite(anchor)
            valid=bool(valid and np.all(np.diff(times)>0) and np.all(np.diff(frames)>0))
            if not valid:issues.append(chosen['id']);records.append(dict(**chosen,scope=scope,valid_clock=False));continue
            nearest=int(np.abs(np.array(times)-anchor).argmin())
            records.append(dict(**chosen,scope=scope,valid_clock=True,source_parquet_sha256=media_sha,source_matches_original_G04_byte_audit=True,times_ms=times,frame_numbers=frames,periods=[r['period'] for r in raw],nearest_frame_1based=nearest+1,nearest_offset_ms=times[nearest]-anchor,relative_times_ms=[t-anchor for t in times],time_intervals_ms=np.diff(times).tolist(),frame_intervals=np.diff(frames).tolist(),within_documented_10ms=abs(times[nearest]-anchor)<=10))
    audit=dict(complete=True,plan_sha256=sha(PLAN),primary=847,technical=3,records=records,invalid_clock_ids=issues,official_train_only=True,clock_columns=p['clock_columns'],no_clips_removed_for_time_offset=True)
    write(RUN/'clocks.json',audit);assert not issues,'Invalid clocks; no model trace started'
    return audit

def make_dataset(p,g04,fold,rows,scope):
    import yaml
    from opensportslib.apis import ClassificationModel
    from gar_models.submission_tracking import LabelBlindTrackingDataset
    folder=RUN/scope/f'fold-{fold}';folder.mkdir(parents=True,exist_ok=False)
    native=g04['folds'][fold]['models'];cfgdoc=yaml.safe_load(Path(native['E01']['checkpoint_config']).read_text());mean=yaml.safe_load(Path(native['MEAN']['checkpoint_config']).read_text());assert cfgdoc['MODEL']==mean['MODEL'] and cfgdoc['DATA']['inputs']==mean['DATA']['inputs'] and native['E01']['classes']==native['MEAN']['classes']
    blind=dict(version='2.0',task='action_classification',data=[dict(id=r['id'],inputs=r['inputs']) for r in rows]);manifest=folder/'inputs.json';write(manifest,blind)
    cfgdoc['SYSTEM']['device']='cpu';cfgdoc['SYSTEM']['gpu']['count']=0
    for k in ['save_dir','log_dir','work_dir']:cfgdoc['SYSTEM']['paths'][k]=str(folder/k)
    cfgdoc['DATA']['common']['classes']=native['E01']['classes'];base=str(Path(p['source_manifest']).parent)
    for split in ['train','valid','test']:cfgdoc['DATA']['common']['splits'][split]['annotation_path']=str(manifest);cfgdoc['DATA']['common']['splits'][split]['source_path']=base
    path=folder/'inference.yaml';path.write_text(yaml.safe_dump(cfgdoc,sort_keys=False))
    cfg=ClassificationModel(config=str(path)).config;ds=LabelBlindTrackingDataset(cfg,str(manifest),split='test');assert len(ds)==len(rows) and not ds.transforms and all(r.get('label') is None for r in ds.samples)
    assert [ds.label_map[i] for i in range(10)]==native['E01']['classes']
    return folder,cfg,ds

def trace_scope(p,g04,rows,scope):
    import torch
    from torch.utils.data import DataLoader
    from gar_models.aggregation import build_model
    from gar_models.temporal_diagnostics import pooling_trace
    from infer_submission_e01 import blind_collate
    from opensportslib.core.utils.seed import seed_worker
    from opensportslib.core.utils.data import tracking_collate_fn
    outcomes=[];source=read(Path(p['source_manifest']));index={r['id']:r for r in source['data']}
    for fold in range(3):
        selected=[r for r in rows if r['fold']==fold]
        if not selected:continue
        folder,cfg,ds=make_dataset(p,g04,fold,selected,scope);spec=g04['folds'][fold]
        allowed=set(spec['splits']['assessment']['game_ids']);assert all(r['game_id'] in allowed for r in selected)
        if scope=='technical':
            from gar_models.role_tables import RoleTables
            from gar_models.role_dataset import RoleTrackingDataset
            tables=RoleTables(g04['role_audit'],g04['role_audit_sha256']);truth=deepcopy(source);truth['data']=[index[r['id']] for r in selected];labelled=folder/'technical-reference.json';write(labelled,truth)
            ref=RoleTrackingDataset(cfg,str(labelled),tables,'original','valid');a=blind_collate([ds[i] for i in range(len(ds))]);b=tracking_collate_fn([ref[i] for i in range(len(ref))]);assert a['id']==b['id']
            for k in ['x','edge_index','batch']:assert torch.equal(a[k],b[k]),k
            del ref,tables,a,b
        prior_path=Path(g04['run_root'])/f'fold-{fold}/probabilities.npz'
        with np.load(prior_path,allow_pickle=False) as z:previous={k:z[k].copy() for k in z.files}
        old_ids={s:i for i,s in enumerate(previous['ids'].tolist())};canonical=previous['classes'].tolist();assert canonical==p['classes']
        for name,mode in [('E01','sum'),('MEAN','mean')]:
            desc=spec['models'][name];state=torch.load(desc['checkpoint'],map_location='cpu',weights_only=True);assert state['gar_model']['classes']==desc['classes'] and state['gar_model']['variant']=='original'
            model=build_model(cfg,torch.device('cpu'),mode);model.load_state_dict(state['state_dict'],strict=True);model.eval()
            assert sum(v.numel() for v in model.parameters())==180510 and len(list(model.parameters()))==227
            for parameter in model.parameters():parameter.requires_grad_(False)
            before=state_hash(model);assert model.neck.temporal_type=='maxpool' and model.neck.use_position_encoding
            native=desc['classes'];blocks=defaultdict(list);ids=[];maximum=0.;mismatches=0
            loader=DataLoader(ds,batch_size=32,shuffle=False,num_workers=4,drop_last=False,collate_fn=blind_collate,worker_init_fn=seed_worker,generator=torch.Generator().manual_seed(42),persistent_workers=True,prefetch_factor=2)
            for batch in loader:
                assert 'labels' not in batch and 'label' not in batch
                captured=[]
                hook=model.neck.register_forward_pre_hook(lambda module,args:captured.append(args[0].detach()))
                with torch.no_grad():logits=model(batch)
                hook.remove();assert len(captured)==1;emb=captured[0];assert emb.shape==(len(batch['id']),16,64)
                with torch.no_grad():
                    positioned=emb+model.neck.temporal_position_encoding[:,:16,:];reconstructed=model.head(positioned.max(dim=1).values)
                    torch.testing.assert_close(reconstructed,logits,rtol=0,atol=0);probabilities=logits.softmax(-1)
                current_ids=batch['id'];ids.extend(current_ids);old=previous[name][[old_ids[s] for s in current_ids]];old_native=old[:,[canonical.index(c) for c in native]]
                actual=probabilities.numpy();delta=float(np.max(np.abs(actual-old_native)));maximum=max(maximum,delta);mismatches+=int((actual.argmax(1)!=old_native.argmax(1)).sum())
                assert delta<=p['replay_max_delta'] and np.array_equal(actual.argmax(1),old_native.argmax(1)),'Original G04 vector replay failed'
                targets=torch.tensor([native.index(index[s]['labels']['action']['label']) for s in current_ids]);prediction=probabilities.argmax(1)
                trace=pooling_trace(positioned,model.head,targets,prediction)
                blocks['frame_embeddings'].append(emb.numpy());blocks['logits'].append(logits.numpy());blocks['probabilities'].append(actual)
                for k,v in trace.items():blocks[k].append(v.cpu().numpy())
            assert len(ids)==len(set(ids))==len(selected) and set(ids)=={r['id'] for r in selected}
            assert state_hash(model)==before and all(v.grad is None for v in model.parameters()) and sha(Path(desc['checkpoint']))==desc['checkpoint_sha256']
            target=folder/f'{mode}-trace.npz';np.savez_compressed(target,ids=np.array(ids),classes=np.array(native),position_encoding=model.neck.temporal_position_encoding.detach().numpy(),**{k:np.concatenate(v) for k,v in blocks.items()})
            outcome=dict(scope=scope,fold=fold,mode=mode,ids=len(ids),checkpoint_sha256=desc['checkpoint_sha256'],state_hash_before=before,state_hash_after=state_hash(model),strict_load=True,parameters=180510,parameter_tensors=227,original_vector_max_delta=maximum,original_class_mismatches=mismatches,reconstruction_logits_exact=True,parameter_gradients_absent=True,trace_file=str(target.relative_to(RUN)),trace_sha256=sha(target));outcomes.append(outcome);del model,loader
    return outcomes

def run(expected):
    import torch
    environment();p=validate(expected);assert not (RUN/'started.json').exists();selection=read(REPORT/'selection.json')
    with (RUN/'started.json').open('x') as f:json.dump(dict(plan_sha256=expected,job_id=os.environ.get('SLURM_JOB_ID'),training=False),f)
    torch.set_num_threads(4);torch.set_num_interop_threads(1);torch.manual_seed(42);began=time.monotonic()
    clocks=clock_audit(p,selection);g04=read(Path(p['g04_plan_path']))
    technical=trace_scope(p,g04,selection['technical'],'technical');assert sum(r['ids'] for r in technical)==6
    write(RUN/'technical-check.json',dict(passed=True,results=technical,clock_records=850))
    main=trace_scope(p,g04,selection['primary'],'primary');assert sum(r['ids'] for r in main)==1694 and len(main)==6
    for row in clocks['records']:
        media=Path(p['source_manifest']).parent/row['inputs'][0]['path'];assert sha(media)==row['source_parquet_sha256']
    result=dict(complete=True,plan_sha256=expected,selection_sha256=p['selection_sha256'],clock_sha256=sha(RUN/'clocks.json'),technical_check_sha256=sha(RUN/'technical-check.json'),primary_clips=847,games=45,models=main,elapsed_seconds=time.monotonic()-began,training=False,new_gpu_jobs=False,official_validation_used=False,official_test_used=False,original_weights_and_input_windows_unchanged=True)
    write(RUN/'result.json',result);print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('command',choices=['freeze','launch','run']);a.add_argument('plan_sha256',nargs='?');args=a.parse_args()
    if args.command=='freeze':freeze()
    elif args.command=='launch':launch(args.plan_sha256)
    else:run(args.plan_sha256)
