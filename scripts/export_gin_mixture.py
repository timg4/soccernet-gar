"""Export the completed G04 vectors, component evidence and frozen sources."""
import argparse
import json
from pathlib import Path
import tarfile
from gin_mixture_plan import checked_plan
from prepare_tracking_run import sha256


def main(plan_path,expected):
    p=checked_plan(plan_path,expected);root=Path(p['run_root'])
    assert (root/'summary.json').is_file() and json.loads((root/'summary.json').read_text())['complete']
    archive=root/'g04-results-20261031.tar.gz';manifest=root/'export-manifest.json'
    assert not archive.exists() and not manifest.exists()
    files={'plan.json':plan_path,'source.zip':Path(p['source_archive']),'specification.json':Path(p['specification']),
           'summary.json':root/'summary.json','source-train.json':Path(p['source_manifest']),'protocol.json':Path(p['protocol_path']),
           'g03-independent-check.json':Path(p['g03_independent_check']),'g03-summary.json':Path(p['g03_summary']),'g03-plan.json':Path(p['g03_plan'])}
    for fold in p['folds']:
        i=fold['fold'];folder=root/f'fold-{i}';result=json.loads((folder/'result.json').read_text());assert result['complete']
        for name in ['result.json','started.json','inputs.json','inference.yaml','probabilities.npz']:files[f'fold-{i}/'+name]=folder/name
        for role,entry in fold['splits'].items():files[f'fold-{i}/manifests/{role}.json']=Path(entry['path'])
        for name,descriptor in fold['models'].items():
            for key in ['checkpoint','config','checkpoint_config','previous_predictions','manifest_audit','result']:
                suffix={'checkpoint':'checkpoint.pt','config':'config.yaml','checkpoint_config':'checkpoint-config.yaml',
                        'previous_predictions':'previous-predictions.json','manifest_audit':'manifest-audit.json','result':'result.json'}[key]
                files[f'components/fold-{i}-{name}/'+suffix]=Path(descriptor[key])
    hashes={name:sha256(path) for name,path in files.items()}
    with tarfile.open(archive,'x:gz') as t:
        for name,path in files.items():t.add(path,arcname=name,recursive=False)
    record=dict(complete=True,plan_sha256=expected,files=hashes,archive_sha256=sha256(archive),archive_bytes=archive.stat().st_size)
    manifest.write_text(json.dumps(record,indent=2));print(json.dumps({k:v for k,v in record.items() if k!='files'},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--plan',type=Path,required=True);p.add_argument('--plan-sha256',required=True)
    a=p.parse_args();main(a.plan.resolve(),a.plan_sha256)
