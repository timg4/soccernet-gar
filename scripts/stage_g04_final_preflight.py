from pathlib import Path
import json,hashlib,zipfile,subprocess,sys
ROOT=Path('/home/tg12829/sngar')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    a=ROOT/'g04-final-preflight-stage-20261103.zip';assert sha(a)=='4975d3ed7b685f531964848c2880d7fe5ce9cd229ed298bde540b4eb9dc155cf'
    report=ROOT/'reports/DELIVERY/G04';report.mkdir(parents=True,exist_ok=True)
    names={'gar_models/fixed_pair.py','tests/test_fixed_pair.py','scripts/check_g04_final_integration.py'}
    with zipfile.ZipFile(a) as z:
        assert set(z.namelist())==names and len(z.namelist())==len(names)
        for n in names:assert not (ROOT/n).exists(),n
        for n in names:(ROOT/n).write_bytes(z.read(n))
    for pattern in ['test_fixed_pair.py','test_native_epoch_capture.py']:
        with (report/(pattern+'.native.txt')).open('x') as f:
            subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-p',pattern,'-v'],cwd=ROOT,stdout=f,stderr=subprocess.STDOUT,check=True)
    subprocess.run([sys.executable,str(ROOT/'scripts/check_g04_final_integration.py'),'cpu'],cwd=ROOT,check=True)
if __name__=='__main__':main()
