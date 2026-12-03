"""Regression checks for the hardware probe's validator; no real CUDA work."""
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SPEC=importlib.util.spec_from_file_location('gpu_binding_probe',Path(__file__).resolve().parents[1]/'scripts/check_gpu_binding.py')
probe=importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


class GPUProbeValidatorTest(unittest.TestCase):
    def invoke(self,cpus=22,devices=1):
        fake=SimpleNamespace(__version__='validator-test',cuda=SimpleNamespace(
            is_available=lambda:True,device_count=lambda:devices,
            get_device_name=lambda _: 'synthetic validator fixture',synchronize=lambda:None),
            ones=lambda *args,**kwargs:SimpleNamespace(sum=lambda:SimpleNamespace(item=lambda:1024)))
        env={'SLURM_JOB_ID':'validator-test','SLURM_CPU_BIND_TYPE':'mask_cpu:',
             'SLURM_CPU_BIND_LIST':'0x3fffff','SLURM_CPUS_PER_TASK':'22'}
        with tempfile.TemporaryDirectory() as temp:
            output=Path(temp)/'proof.json'
            with patch.dict(sys.modules,{'torch':fake}),patch.object(sys,'argv',['probe','--output',str(output)]),\
                 patch.dict(probe.os.environ,env),patch.object(probe.os,'sched_getaffinity',return_value=set(range(cpus)),create=True),\
                 redirect_stdout(io.StringIO()):
                probe.main()
            return json.loads(output.read_text())

    def test_resolved_mask_is_not_rejected_for_different_mode_name(self):
        r=self.invoke()
        self.assertTrue(r['passed'])
        self.assertEqual(r['cpu_binding_type'],'mask_cpu:')
        self.assertEqual(r['requested_srun_binding'],'cores')
        self.assertFalse(r['training'])
        self.assertFalse(r['data_read'])

    def test_excessive_affinity_stops_before_hardware_work(self):
        with self.assertRaisesRegex(ValueError,'affinity footprint'):
            self.invoke(cpus=100)

    def test_more_than_one_gpu_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Exactly one'):
            self.invoke(devices=2)


if __name__=='__main__':
    unittest.main()
