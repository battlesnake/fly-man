import unittest
from datetime import datetime

from human_fly.runtime import GPU_UUID, project_vram, single_device_vram, read_vram, seconds_available, gpu_budget, require_paced_entrypoint, pacing_settings
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import subprocess
from scripts.nightly_alarm import permitted


def gpu_xml(uuid=GPU_UUID, rows=""):
    return f"<nvidia_smi_log><gpu><uuid>{uuid}</uuid><processes>{rows}</processes></gpu></nvidia_smi_log>"


def process(pid, memory, kind="C"):
    return f"<process_info><pid>{pid}</pid><type>{kind}</type><used_memory>{memory}</used_memory></process_info>"


class RuntimeTests(unittest.TestCase):
    def test_user_requested_20ms_work_5ms_pause_and_work_bounds(self):
        self.assertEqual(pacing_settings(SimpleNamespace(gpu_daytime=True,gpu_work_ms=20.,gpu_pause_ms=5.)),
                         {'work_seconds':.02,'sleep_seconds':.005,'synchronize_before_sleep':True})
        for value in (0.,-1.,20.001,float('nan'),float('inf')):
            with self.subTest(work_ms=value),self.assertRaises(ValueError):
                pacing_settings(SimpleNamespace(gpu_daytime=True,gpu_work_ms=value))
        with self.assertRaises(ValueError):
            pacing_settings(SimpleNamespace(gpu_daytime=False,gpu_work_ms=20.))

    def test_custom_pause_keeps_sync_and_work_target_and_rejects_unpaced_use(self):
        self.assertIsNone(pacing_settings(SimpleNamespace()))
        settings=pacing_settings(SimpleNamespace(gpu_daytime=True,gpu_pause_ms=5.))
        self.assertEqual(settings,{'work_seconds':.005,'sleep_seconds':.005,'synchronize_before_sleep':True})
        self.assertEqual(pacing_settings(SimpleNamespace(gpu_daytime=True)),
                         {'work_seconds':.005,'sleep_seconds':.01,'synchronize_before_sleep':True})
        self.assertIsNone(pacing_settings(SimpleNamespace(gpu=True,gpu_daytime=False)))
        for value in (0.,.1,1001.,float('nan'),float('inf')):
            with self.assertRaises(ValueError):pacing_settings(SimpleNamespace(gpu_daytime=True,gpu_pause_ms=value))
        with self.assertRaises(ValueError):pacing_settings(SimpleNamespace(gpu_daytime=False,gpu_pause_ms=5.))

    def test_selective_bound_includes_reserved_memory_without_process_filtering(self):
        self.assertEqual(single_device_vram(f'{GPU_UUID}, 16000, 14800\n'),1200*1024**2)

    def test_selective_bound_rejects_missing_extra_or_wrong_gpu(self):
        for text in ('', 'other, 16000, 14800',
                     f'{GPU_UUID}, 16000, 14800\nother, 16000, 16000',
                     f'{GPU_UUID}, 16000, 14800\n{GPU_UUID}, 16000, 14800'):
            with self.subTest(text=text), self.assertRaises(RuntimeError):
                single_device_vram(text)

    def test_selective_bound_rejects_unavailable_or_invalid_counters(self):
        for counters in ('N/A, 14800','16000, N/A','16000, 17000',
                         '0, 0','16000, -1','16000.5, 14800','16000'):
            with self.subTest(counters=counters), self.assertRaises(RuntimeError):
                single_device_vram(f'{GPU_UUID}, {counters}')

    def test_gpu_query_is_selective_and_cpu_query_keeps_owned_graphics_accounting(self):
        with patch('human_fly.runtime.subprocess.run',return_value=SimpleNamespace(stdout=f'{GPU_UUID}, 16000, 14800')) as run:
            self.assertEqual(read_vram(Path('/unused'),True),1200*1024**2)
            self.assertIn('--query-gpu=uuid,memory.total,memory.free',run.call_args.args[0])
            self.assertEqual(run.call_args.kwargs['timeout'],3)
        with patch('human_fly.runtime.subprocess.run',return_value=SimpleNamespace(stdout=gpu_xml(rows=process(1,'200 MiB','G')+process(2,'1000 MiB')))), patch('human_fly.runtime.cgroup_pids',return_value={1}):
            self.assertEqual(read_vram(Path('/unused'),False),200*1024**2)

    def test_query_timeout_still_fails_closed_without_retrying_blind(self):
        with patch('human_fly.runtime.subprocess.run',side_effect=subprocess.TimeoutExpired('nvidia-smi',3)) as run:
            with self.assertRaises(subprocess.TimeoutExpired):
                read_vram(Path('/unused'),True)
            self.assertEqual(run.call_count,1)

    def test_cpu_timeout_must_be_finite_and_positive(self):
        now = datetime.fromisoformat("2026-10-29T12:00:00+02:00")
        for value in (0, -1, float('nan'), float('inf')):
            with self.assertRaises(ValueError):
                seconds_available(now, value, restrict_window=False)

    def test_cpu_work_allowed_in_daytime_but_gpu_compute_still_restricted(self):
        now = datetime.fromisoformat("2026-10-29T12:00:00+02:00")
        self.assertEqual(seconds_available(now, 300, restrict_window=False), 300)
        with self.assertRaises(ValueError):
            seconds_available(now, 300, restrict_window=True)

    def test_no_work_before_start_or_during_wind_down(self):
        for hour in ("00:29", "08:15", "08:30", "23:00"):
            with self.assertRaises(ValueError):
                seconds_available(datetime.fromisoformat(f"2026-10-29T{hour}:00+02:00"), 10)

    def test_budget_leaves_cleanup_margin(self):
        now = datetime.fromisoformat("2026-10-29T08:14:00+02:00")
        self.assertEqual(seconds_available(now, 3600), 650)
        self.assertEqual(seconds_available(now, 60), 60)

    def test_summer_uses_tallinn_not_fixed_offset(self):
        now = datetime.fromisoformat("2026-07-28T23:00:00+00:00")
        self.assertEqual(seconds_available(now, 60), 60)

    def test_new_start_and_late_cleanup_alarm(self):
        for clock in ('00:30','02:00','08:14'):
            now=datetime.fromisoformat(f'2026-10-31T{clock}:00+02:00')
            self.assertTrue(permitted('start',now))
            self.assertEqual(seconds_available(now,10),10)
        for clock in ('08:15','08:30','16:00'):
            now=datetime.fromisoformat(f'2026-10-31T{clock}:00+02:00')
            self.assertFalse(permitted('start',now))
            self.assertTrue(permitted('wrap-up',now))

    def test_daytime_budget_never_expands_overnight_limit(self):
        day=datetime.fromisoformat('2026-10-31T16:00:00+02:00')
        night=datetime.fromisoformat('2026-10-31T01:00:00+02:00')
        self.assertEqual(gpu_budget(day,True),(9_000_000_000,10_000_000_000))
        self.assertEqual(gpu_budget(night,True),(7_000_000_000,8_000_000_000))
        require_paced_entrypoint(['python','-B','-m','human_fly.ppo'])
        for module in ('scripts.check_vector_terminals','scripts.smoke_vector_terminals','scripts.run_vector_terminal_pilot'):
            require_paced_entrypoint(['python','-u','-B','-m',module])
        with self.assertRaises(ValueError):
            require_paced_entrypoint(['python','unpaced_training.py'])

    def test_count_graphics_and_compute_ignore_unrelated_and_deduplicate(self):
        rows = process(1, "200 MiB") + process(1, "200 MiB", "G")
        rows += process(2, "300 MiB", "G") + process(99, "9000 MiB")
        self.assertEqual(project_vram(gpu_xml(rows=rows), {1, 2}), 500 * 1024**2)

    def test_unknown_usage_fails_closed(self):
        with self.assertRaises(RuntimeError):
            project_vram(gpu_xml(rows=process(1, "N/A")), {1})

    def test_gpu_upper_bound_counts_entire_device_when_process_memory_unknown(self):
        xml = gpu_xml(rows=process(1,'N/A')).replace('<processes>',
            '<fb_memory_usage><total>16000 MiB</total><free>14800 MiB</free></fb_memory_usage><processes>')
        self.assertEqual(project_vram(xml,{1},conservative_device=True),1200*1024**2)

    def test_gpu_upper_bound_fails_closed_without_device_memory(self):
        with self.assertRaises(RuntimeError):
            project_vram(gpu_xml(rows=process(1,'N/A')),{1},conservative_device=True)

    def test_missing_gpu_fails_closed(self):
        with self.assertRaises(RuntimeError):
            project_vram(gpu_xml(uuid="different"), {1})

    def test_project_allocation_on_other_gpu_fails(self):
        other = f"<gpu><uuid>other</uuid><processes>{process(1, '1 MiB')}</processes></gpu>"
        xml = gpu_xml().replace("</nvidia_smi_log>", other + "</nvidia_smi_log>")
        with self.assertRaises(RuntimeError):
            project_vram(xml, {1})


if __name__ == "__main__":
    unittest.main()
