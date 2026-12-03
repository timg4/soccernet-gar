"""Read-only export of exactly three preselected native TRAIN tracking clips."""
from pathlib import Path
import hashlib,json,zipfile

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/GNN/DIAGNOSE_2026-11-09'
OUT=ROOT/'runs/d09-inspection-20261109'
EXPECTED_IDS=['train_012921','train_016749','train_001125']
COLUMNS=['videoTimeMs','frameNum','period','balls','homePlayers','awayPlayers']
TRAIN_SHA='21f4696bf1d0ccc94457c2559de83befe2261b12fb8113fd690217f7f7c661ea'
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())

def export():
    import pyarrow.parquet as pq
    plan=read(REPORT/'inspection-selection-plan.json');key=read(REPORT/'inspection-answer-key.json')
    assert sha(REPORT/'inspection-selection-plan.json')==key['selection_plan_sha256']=='9379d8c7d2c05d7556dff01b275913d4f538a4f3556230e9187170d05c1d9464'
    assert [c['clip_id'] for c in key['cases']]==EXPECTED_IDS and all(c['available'] for c in key['cases'])
    p=read(ROOT/'reports/GNN/G04/plan-20261031.json');source=Path(p['source_manifest'])
    assert source.name=='train.json' and sha(source)==p['source_manifest_sha256']==TRAIN_SHA
    doc=read(source);assert doc['hf_split']=='train';rows={r['id']:r for r in doc['data']};assert len(rows)==len(doc['data'])==62159
    clips=[];files={};base=source.parent.resolve()
    # Build all projections in memory before creating the exclusive output.
    for case in key['cases']:
        sid=case['clip_id'];row=rows[sid];assert sid.startswith('train_') and str(row['metadata']['game_id'])==case['source_game_id']
        inputs=row['inputs'];assert len(inputs)==1 and inputs[0]['type']=='tracking_parquet'
        path=(source.parent/inputs[0]['path']).resolve();assert path.is_relative_to(base) and path.suffix=='.parquet'
        raw=pq.ParquetFile(path).read(columns=COLUMNS,use_threads=False).to_pylist();assert len(raw)==16
        assert all(set(f)==set(COLUMNS) for f in raw)
        # JSON strings inside object columns remain byte-for-byte strings.
        # Coordinates/times are neither rounded, normalized nor interpolated.
        clip=dict(id=sid,title=f'Szene {len(clips)+1}',game_id=str(row['metadata']['game_id']),input_path=inputs[0]['path'],parquet_sha256=sha(path),source_rows=raw)
        json.dumps(clip,allow_nan=False);clips.append(clip);files[f'{sid}.parquet']=path
    payload=dict(source_split='official TRAIN only',source_manifest_sha256=TRAIN_SHA,selection_plan_sha256=sha(REPORT/'inspection-selection-plan.json'),answer_key_sha256=sha(REPORT/'inspection-answer-key.json'),feature_columns=COLUMNS,coordinates='Native source metres, unchanged; no missing-coordinate substitution or interpolation',pitch_reference='Schematic105x68m only; actual pitch dimensions not supplied',clips=clips,official_validation_used=False,official_test_used=False,new_videos=False,training=False,inference=False,exporter_sha256=sha(Path(__file__)))
    OUT.mkdir(parents=True,exist_ok=False);native=OUT/'native-rows.json';native.write_text(json.dumps(payload,separators=(',',':'),allow_nan=False),encoding='utf-8')
    manifest=dict(source_manifest_sha256=TRAIN_SHA,selection_plan_sha256=payload['selection_plan_sha256'],answer_key_sha256=payload['answer_key_sha256'],files={'native-rows.json':sha(native)},clips=[dict(id=c['id'],source_sha256=c['parquet_sha256'],frames=16) for c in clips],columns_projected=COLUMNS,labels_and_predictions_exported=False,coordinates_clocks_flags_missingness_untouched=True,source_split='train')
    archive=OUT/'d09-native-tracking.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        z.write(native,'native-rows.json')
        for name,path in files.items():manifest['files'][name]=sha(path);z.write(path,name)
        z.writestr('manifest.json',json.dumps(manifest,indent=2))
    print(json.dumps(dict(complete=True,archive=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,clips=EXPECTED_IDS,source_split='train',columns=COLUMNS,new_jobs=False),indent=2),flush=True)

if __name__=='__main__':export()
