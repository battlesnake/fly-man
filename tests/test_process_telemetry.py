import subprocess
import unittest
from types import SimpleNamespace
from pathlib import Path
from unittest.mock import patch
from human_fly.process_telemetry import inventory,process_memory,read_selective_process_vram
from human_fly.runtime import GPU_UUID

BUS='00000000:01:00.0'
HEADER=f'==============NVSMI LOG==============\nTimestamp : test\nDriver Version : test\nCUDA Version : test\nAttached GPUs : 1\nGPU {BUS}\n'

def row(pid,kind='C',memory='40 MiB'):
    return f'GPU Instance ID : N/A\nCompute Instance ID : N/A\nProcess ID : {pid}\nType : {kind}\nName : /example\nUsed GPU Memory : {memory}\n'


class ProcessTelemetryTests(unittest.TestCase):
    def test_empty_is_explicit_and_inventory_bound(self):
        self.assertEqual(inventory(f'{GPU_UUID}, {BUS}',GPU_UUID),BUS)
        self.assertEqual(process_memory(HEADER+'Processes : None\n',{5},BUS),0)
        for bad in ('',f'other, {BUS}',f'{GPU_UUID}, {BUS}\n{GPU_UUID}, {BUS}',f'{GPU_UUID}, bad'):
            with self.assertRaises(RuntimeError):inventory(bad,GPU_UUID)

    def test_all_resource_types_and_deduplication(self):
        text=HEADER+'Processes :\n'+row(1,'C')+row(1,'G')+row(2,'C+G','60 MiB')+row(3,'O','20 MiB')+row(99,'M','999 MiB')
        self.assertEqual(process_memory(text,{1,2,3},BUS),120*1024**2)

    def test_unknown_owned_accounting_is_not_zero(self):
        for value in ('N/A','-1 MiB','40 MB','40.5 MiB'):
            with self.assertRaises(RuntimeError):process_memory(HEADER+'Processes :\n'+row(1,memory=value),{1},BUS)
        self.assertEqual(process_memory(HEADER+'Processes :\n'+row(99,memory='N/A'),{1},BUS),0)

    def test_actual_wddm_schema_is_recognized_but_owned_memory_refused(self):
        text=Path('artifacts/verification/selective-cuda-20261104-format-failed-1/process-format.txt').read_text()
        self.assertEqual(process_memory(text,set(),BUS),0)
        with self.assertRaisesRegex(RuntimeError,'Unknown owned GPU memory'):
            process_memory(text,{1924313},BUS)

    def test_missing_or_extra_sections_fail_closed(self):
        examples=[HEADER,HEADER+'Processes :\n',HEADER+'Processes : N/A\n',HEADER+'Processes : None\n'+row(1),
            HEADER+'Processes : None\nGPU 00000000:02:00.0\n',HEADER.replace('GPUs : 1','GPUs : 2')+'Processes : None\n',
            HEADER+'Processes :\n'+row(1).replace('Used GPU Memory : 40 MiB\n',''),
            HEADER+'Processes :\n'+row(1)+'Unknown field : value\n']
        for text in examples:
            with self.subTest(text=text),self.assertRaises(RuntimeError):process_memory(text,{1},BUS)
        with self.assertRaises(RuntimeError):process_memory(HEADER+'Processes : None\n',{1},'00000000:02:00.0')

    def test_selective_queries_bounded_and_graphics_counted(self):
        outputs=[SimpleNamespace(stdout=f'{GPU_UUID}, {BUS}'),SimpleNamespace(stdout=HEADER+'Processes :\n'+row(1,'G'))]
        with patch('human_fly.process_telemetry.subprocess.run',side_effect=outputs) as run,patch('human_fly.runtime.cgroup_pids',return_value={1}):
            self.assertEqual(read_selective_process_vram(Path('/unused'),GPU_UUID),40*1024**2)
            self.assertEqual(run.call_count,2)
            self.assertIn('PIDS',run.call_args_list[1].args[0])
            self.assertTrue(all(c.kwargs['timeout']==3 and c.kwargs['check'] for c in run.call_args_list))

    def test_timeout_and_bad_inventory_do_not_retry_or_return_zero(self):
        for error in (subprocess.TimeoutExpired('nvidia-smi',3),subprocess.CalledProcessError(1,'nvidia-smi')):
            with patch('human_fly.process_telemetry.subprocess.run',side_effect=error) as run:
                with self.assertRaises(type(error)):read_selective_process_vram(Path('/unused'),GPU_UUID)
                self.assertEqual(run.call_count,1)
        with patch('human_fly.process_telemetry.subprocess.run',return_value=SimpleNamespace(stdout='other, '+BUS)) as run:
            with self.assertRaises(RuntimeError):read_selective_process_vram(Path('/unused'),GPU_UUID)
            self.assertEqual(run.call_count,1)
