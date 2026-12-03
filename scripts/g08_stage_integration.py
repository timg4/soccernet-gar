from pathlib import Path
import hashlib,json,zipfile,subprocess,sys
ROOT=Path('/home/tg12829/sngar')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    archive=ROOT/'g08-integration-stage-20261103.zip';assert sha(archive)=='64f908b6d70ef1ec7753e395d131f20b02d22bcf9b0457b37b50e689fa810a4b'
    frozen=json.loads((ROOT/'reports/GNN/G07/plan-20261102.json').read_text())['source_hashes']
    frozen.update(json.loads((ROOT/'reports/GNN/G07/RECOVERY/plan-20261102.json').read_text())['sources'])
    for n,h in frozen.items():assert sha(ROOT/n)==h
    names={'gar_models/node_readout.py','gar_models/native_epoch_capture.py','scripts/check_readout_integration.py','tests/test_node_readout.py','tests/test_native_epoch_capture.py'}
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist())==names and len(z.namelist())==len(names) and not names.intersection(frozen)
        for n in names:assert not (ROOT/n).exists(),n
        for n in names:(ROOT/n).write_bytes(z.read(n))
    out=ROOT/'reports/GNN/G08';out.mkdir(exist_ok=False)
    with (out/'native-capture-tests-20261103.txt').open('w') as f:
        subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p','test_native_epoch_capture.py','-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/check_readout_integration.py')],cwd=ROOT,check=True)
    for n,h in frozen.items():assert sha(ROOT/n)==h
    print('G08 native integration and capture regression passed;51historical sources unchanged.')
if __name__=='__main__':main()
