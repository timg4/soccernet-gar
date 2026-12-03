"""Project a previously audited native TRAIN clip into a label-free inspection."""
import argparse
import hashlib
import json
from pathlib import Path


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def project(row):
    result=[]
    for field,team in [('homePlayers','home'),('awayPlayers','away'),('balls','ball')]:
        values=json.loads(row[field]) if isinstance(row[field],str) else row[field]
        for o in values or []:
            result.append(dict(team=team,number=o.get('jerseyNum'),x=o.get('x'),y=o.get('y'),
                               z=o.get('z'),flag=o.get('visibility') or 'UNKNOWN',
                               confidence=o.get('confidence'),role=o.get('positionGroup')))
    return dict(time=row['videoTimeMs'],frame=row['frameNum'],valid=row.get('tracking_valid'),objects=result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--directory',type=Path,required=True)
    p.add_argument('--template',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    check=json.loads((a.directory/'technical-check.json').read_text())
    if check['sample_id']!='train_025108' or check['source_split']!='train' or not check['all_original_anchors_match_except_roles']:
        raise ValueError('Only the audited, fixed TRAIN clip is allowed')
    native=a.directory/'native-tracking.json'
    if digest(native)!=check['native_export_sha256']:
        raise ValueError('Native export changed')
    raw=json.loads(native.read_text())
    if len(raw['sampled'])!=16 or len(raw['dense'])!=144:
        raise ValueError('Unexpected native frame counts')
    payload=dict(id=raw['sample_id'],start=raw['dense'][0]['videoTimeMs'],
                 sampled=[project(r) for r in raw['sampled']],
                 dense=[project(r) for r in raw['dense'][:136]])
    for i,r in enumerate(payload['sampled']):
        assert (r['time'],r['frame'])==(payload['dense'][9*i]['time'],payload['dense'][9*i]['frame'])
    template=a.template.read_text(encoding='utf-8')
    if template.count('__GAR_DENSITY_PAYLOAD__')!=1:
        raise ValueError('Expected one literal template payload location')
    rendered=template.replace('__GAR_DENSITY_PAYLOAD__',json.dumps(payload,separators=(',',':'),allow_nan=False).replace('</','<\\/'))
    if len(rendered.encode('utf-8'))>=1_000_000:
        raise ValueError('Inspection exceeds size budget')
    a.output.write_text(rendered,encoding='utf-8',newline='\n')
    proof=dict(sample_id=raw['sample_id'],official_train_only=True,original_frames=16,dense_frames=136,
               common_window_end_dense_index=135,labels_included=False,predictions_included=False,
               interpolated_or_synthetic_coordinates=False,raw_coordinate_units='source metres',
               native_export_sha256=digest(native),technical_check_sha256=digest(a.directory/'technical-check.json'),
               template_sha256=digest(a.template),script_sha256=digest(__file__),
               viewer_sha256=digest(a.output),viewer_bytes=a.output.stat().st_size)
    (a.directory/'viewer-export-check.json').write_text(json.dumps(proof,indent=2),encoding='utf-8',newline='\n')
    print(json.dumps(proof,indent=2))


if __name__=='__main__':
    main()
