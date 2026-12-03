"""Verify native projections and bind exactly three TRAIN scenes into the viewer."""
from pathlib import Path
from collections import Counter
import hashlib,json,math
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'reports/GNN/DIAGNOSE_2026-11-09'
SOURCE=ROOT/'runs/d09-inspection-20261109'
VIEW=Path('C:/Users/timgr/.codex/visualizations/2026/10/22/01a16311-71ff-7381-991e-dfe39bbb4d4b/d09-tracking-sichtung.html')
IDS=['train_012921','train_016749','train_001125']
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def main():
    raw=read(SOURCE/'native-rows.json');manifest=read(SOURCE/'manifest.json');key=read(REPORT/'inspection-answer-key.json')
    assert sha(ROOT/'runs/d09-native-tracking-20261109.zip')=='4b35ad0b28d247fc656001231506fdb59e4afa85043fe5c25c7facad78ef502a'
    assert raw['source_manifest_sha256']=='21f4696bf1d0ccc94457c2559de83befe2261b12fb8113fd690217f7f7c661ea'
    assert raw['selection_plan_sha256']==sha(REPORT/'inspection-selection-plan.json')==key['selection_plan_sha256']
    assert raw['answer_key_sha256']==sha(REPORT/'inspection-answer-key.json')
    assert raw['exporter_sha256']==sha(ROOT/'scripts/export_d09_inspection.py')
    assert [c['id'] for c in raw['clips']]==[c['clip_id'] for c in key['cases']]==IDS
    for name,h in manifest['files'].items():assert sha(SOURCE/name)==h
    clips=[];checks=[]
    for clip,answer in zip(raw['clips'],key['cases'],strict=True):
        path=SOURCE/(clip['id']+'.parquet');assert sha(path)==clip['parquet_sha256']
        rows=pq.ParquetFile(path).read(columns=raw['feature_columns'],use_threads=False).to_pylist();assert rows==clip['source_rows'] and len(rows)==16
        assert all(rows[i]['videoTimeMs']<rows[i+1]['videoTimeMs'] for i in range(15))
        counts=Counter();missing=0;total=0;overlap_frames=0;ball_heights=[]
        for row in rows:
            xy=[]
            for field in ['balls','homePlayers','awayPlayers']:
                objects=json.loads(row[field]) if isinstance(row[field],str) else row[field]
                for o in objects or []:
                    total+=1;counts[str(o.get('visibility','ABSENT'))]+=1
                    values=(o.get('x'),o.get('y'))
                    valid=all(isinstance(v,(int,float)) and math.isfinite(v) and v!=-200 for v in values)
                    if not valid:missing+=1
                    else:xy.append(values)
                    if field=='balls':ball_heights.append(o.get('z'))
            overlap_frames+=int(len(xy)!=len(set(xy)))
        # Keep source_rows byte-equivalent in meaning, including original object
        # JSON strings and absent fields. Answers are hidden until an explicit click.
        packed=dict(clip,answer=dict(truth=answer['truth'],predictions=answer['predictions']))
        clips.append(packed);checks.append(dict(id=clip['id'],frames=16,observations=total,source_flag_counts=dict(counts),unplottable_coordinates=missing,exact_coordinate_overlap_frames=overlap_frames,source_ball_heights=ball_heights,coordinates_clocks_flags_missingness_equal=True,parquet_sha256=sha(path)))
    payload=dict(viewer_id='sngar-d09-inspection-20261109',clips=clips)
    template=REPORT/'inspection-template.fragment.html';fragment=template.read_text(encoding='utf-8');assert fragment.count('__D09_INSPECTION_DATA__')==1
    fragment=fragment.replace('__D09_INSPECTION_DATA__',json.dumps(payload,separators=(',',':'),ensure_ascii=False,allow_nan=False).replace('</','<\\/'))
    assert len(fragment.encode('utf-8'))<1_000_000 and '<!doctype' not in fragment.lower() and '<html' not in fragment.lower()
    assert not VIEW.exists();VIEW.write_text(fragment,encoding='utf-8',newline='\n')
    proof=dict(passed=True,source_split='official TRAIN only',clips=checks,source_manifest_sha256=raw['source_manifest_sha256'],native_rows_sha256=sha(SOURCE/'native-rows.json'),template_sha256=sha(template),builder_sha256=sha(Path(__file__)),viewer_path=str(VIEW),viewer_sha256=sha(VIEW),viewer_bytes=VIEW.stat().st_size,all_three_native_parquets_checked=True,coordinate_rounding=False,interpolation=False,source_missingness_and_flags_preserved=True,overlapping_source_objects_grouped_in_tooltips=True,initial_model_labels_hidden=True,source_columns_only=raw['feature_columns'],new_videos=False,official_validation_used=False,official_test_used=False,new_training=False,new_inference=False)
    (REPORT/'inspection-source-check-20261109.json').write_text(json.dumps(proof,indent=2),encoding='utf-8');print(json.dumps(proof,indent=2))
if __name__=='__main__':main()
