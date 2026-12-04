"""Representative video delivery never changes raw evidence or gates learning."""
import copy
import fcntl
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tools'))
from cadre.framework import video_archive as video
from cadre.framework.train import render_success_archive


class VideoArchiveTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.cfg = {'output': str(self.root), 'eval_every': 100, 'device': 'cuda:0',
            'agent_runtime': {'source_root': str(ROOT/'runtime/source')},
            'success_archive': {'enabled': True, 'selection': 'all', 'video': video.POLICY,
                'representatives_per_task': 3}}

    def record(self, i, update=150, original=False, mode='training', task='salad'):
        folder = self.root/f'successes/{mode}/rank_00/session'
        folder.mkdir(parents=True, exist_ok=True)
        stem = f'update_{update:06d}_{i:04d}'
        row = {'schema_version': 'cadre.success.v1', 'task_id': task, 'mode': mode,
            'steps': i+1, 'success_update': update, 'init_index': 'original_seed_42' if original else 'near/demo_1',
            'trajectory': stem+'.pt', 'video': stem+'.mp4', 'video_status': 'pending'}
        filename = folder/(stem+'.json'); video.write(filename, row)
        (folder/row['trajectory']).write_bytes(f'complete physical episode {i}'.encode())
        return filename, row

    def job(self):
        records = [self.record(1)]
        return video.make_job(self.cfg, 'update_000200', records, window={'after': 100, 'through': 200})

    def test_selection_caps_each_task_and_covers_start_cohorts(self):
        records = [self.record(i, original=i%2 == 0, mode='evaluation' if i<4 else 'training')
            for i in range(20)]
        records += [self.record(100+i, task='other') for i in range(10)]
        selected = video.representatives(records, 3)
        self.assertEqual(len(selected), 6)
        salad = [row for _, row in selected if row['task_id'] == 'salad']
        self.assertEqual({row['init_index'].startswith('original') for row in salad}, {True, False})
        self.assertEqual(video.representatives(list(reversed(records)), 3), selected)

    def test_each_window_is_idempotent_and_preserves_every_raw_episode(self):
        records = [self.record(i, update=u) for i, u in enumerate([90, 101, 120, 150, 170, 199, 201])]
        before = {p: p.read_bytes() for item in records for p in (item[0], item[0].parent/item[1]['trajectory'])}
        with patch.object(video, 'start_worker'):
            first = video.enqueue_representatives(self.cfg, self.root, 200)
            second = video.enqueue_representatives(self.cfg, self.root, 200)
        self.assertEqual(first, second)
        chosen = video.read(first)['records']; self.assertEqual(len(chosen), 3)
        self.assertTrue(all(100 < video.read(item['record'])['success_update'] <= 200 for item in chosen))
        self.assertEqual(before, {p: p.read_bytes() for p in before})
        self.assertEqual(len(list((self.root/'successes').rglob('*.pt'))), 7)

    def test_training_dispatches_without_waiting_for_a_renderer(self):
        self.record(1)
        with (patch.object(video.subprocess, 'run', side_effect=AssertionError('No synchronous rendering')),
                patch.object(video.subprocess, 'Popen', return_value=SimpleNamespace(pid=42)) as launch):
            render_success_archive(self.cfg, self.root, 200)
        self.assertEqual(launch.call_count, 1)
        self.assertIn('cadre.framework.video_archive', launch.call_args.args[0])
        self.assertFalse(video.read(self.root/'successes/video_dispatch.json')['blocking'])

    def test_optional_worker_launch_failure_preserves_queue_and_training(self):
        self.record(1)
        with patch.object(video.subprocess, 'Popen', side_effect=OSError('temporarily unavailable')):
            render_success_archive(self.cfg, self.root, 200)
        self.assertEqual(video.read(self.root/'successes/video_jobs/update_000200.json')['status'], 'queued')
        self.assertFalse(video.read(self.root/'successes/video_dispatch_error.json')['training_interrupted'])

    def test_fresh_config_without_source_root_uses_the_executing_package(self):
        self.cfg['agent_runtime'].pop('source_root')
        self.record(1)
        with patch.object(video.subprocess, 'Popen', return_value=SimpleNamespace(pid=42)) as launch:
            render_success_archive(self.cfg, self.root, 200)
        self.assertEqual(launch.call_args.kwargs['cwd'], ROOT/'runtime/source')
        self.assertEqual(video.read(self.root/'successes/video_jobs/update_000200.json')['status'], 'queued')

    def test_empty_window_does_not_launch_but_previous_queue_is_retried(self):
        self.cfg['agent_runtime'].pop('source_root')
        with patch.object(video, 'start_worker') as launch:
            render_success_archive(self.cfg, self.root, 100)
            launch.assert_not_called()
            self.job()
            render_success_archive(self.cfg, self.root, 300)
            launch.assert_called_once()
        self.assertEqual(video.read(self.root/'successes/video_jobs/update_000300.json')['status'], 'completed')

    def test_optional_programming_and_receipt_failures_do_not_escape(self):
        for error in (KeyError('source_root'), TypeError('unexpected optional metadata'), OSError('queue unavailable')):
            with self.subTest(error=type(error).__name__), patch.object(video, 'enqueue_representatives', side_effect=error):
                render_success_archive(self.cfg, self.root, 100)
            self.assertEqual(video.read(self.root/'successes/video_dispatch_error.json')['error_type'], type(error).__name__)
        with (patch.object(video, 'enqueue_representatives', side_effect=KeyError('source_root')),
              patch.object(video, 'write', side_effect=OSError('receipt disk unavailable'))):
            render_success_archive(self.cfg, self.root, 100)
        with patch.object(video, 'enqueue_representatives', side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt): render_success_archive(self.cfg, self.root, 100)

    def test_completed_evaluation_survives_video_failure_and_is_reused(self):
        import torch
        from cadre.framework import train
        self.cfg['temporal_evidence'] = {'enabled': True}
        folder=self.root/'evaluations/update_000100'
        report={'update':100,'descriptor_hash':'R0','native_success_namespace':'fixed',
                'curriculum':{'target':'open_alignment','rate':1.0}}
        video.write(folder/'report.json',report)
        video.write(folder/'evidence_manifest.json',{'complete':True})
        before=(folder/'report.json').read_bytes()
        with (patch.object(torch,'load',return_value={'update':100,'descriptor_hash':'R0'}),
              patch.object(train,'native_namespace',return_value='fixed'),
              patch.object(video,'enqueue_representatives',side_effect=KeyError('source_root')),
              patch.object(train.subprocess,'run') as rerun):
            self.assertEqual(train.evaluate_training_checkpoint(self.cfg,self.root,100),report)
            rerun.assert_not_called()
        self.assertEqual((folder/'report.json').read_bytes(),before)
        with (patch.object(torch,'load',return_value={'update':100,'descriptor_hash':'another_reward'}),
              patch.object(video,'enqueue_representatives') as render):
            with self.assertRaisesRegex(ValueError,'different constraints'):
                train.evaluate_training_checkpoint(self.cfg,self.root,100)
            render.assert_not_called()

    def test_selected_inputs_reject_changed_raw_data_but_allow_render_metadata(self):
        filename = self.job(); job = video.read(filename)
        p = Path(job['records'][0]['record']); row = video.read(p)
        row.update(video_status='rendered', video_frames=10, render_method='recorded_physical_states_no_resimulation')
        video.write(p, row); (p.parent/row['video']).write_bytes(b'video')
        self.assertEqual(video.selected_records(self.cfg, job), [])
        Path(job['records'][0]['trajectory']).write_bytes(b'corrupted')
        with self.assertRaisesRegex(ValueError, 'evidence changed'): video.selected_records(self.cfg, job)

    def test_gpu_backpressure_defers_without_attempting_or_losing_evidence(self):
        filename = self.job()
        with patch.object(video, 'resources_available', return_value=False), patch.object(video.subprocess, 'Popen') as render:
            self.assertFalse(video.run_job(filename, self.cfg))
        self.assertEqual(video.read(filename)['status'], 'waiting_resources')
        self.assertEqual(video.read(filename)['attempts'], 0); render.assert_not_called()
        self.assertEqual(len(video.selected_records(self.cfg, video.read(filename))), 1)

    def test_worker_failure_is_recorded_without_raising_into_training(self):
        filename = self.job()
        process = SimpleNamespace(poll=lambda: 7, returncode=7)
        with patch.object(video, 'resources_available', return_value=True), patch.object(video.subprocess, 'Popen', return_value=process):
            self.assertFalse(video.run_job(filename, self.cfg))
        self.assertEqual(video.read(filename)['status'], 'failed')
        self.assertFalse(video.read(filename)['training_interrupted'])
        with patch.object(video, 'resources_available', return_value=True), patch.object(video.subprocess, 'Popen', return_value=process):
            video.work(self.root); video.work(self.root)
        self.assertEqual(video.read(filename)['attempts'], 2)

    def test_worker_finishes_only_after_selected_outputs_exist(self):
        filename = self.job()
        def render(*args, **kwargs):
            ref = video.read(filename)['records'][0]; p = Path(ref['record']); row = video.read(p)
            row['video_status'] = 'rendered'; video.write(p, row); (p.parent/row['video']).write_bytes(b'mp4')
            return SimpleNamespace(poll=lambda: 0, returncode=0)
        with patch.object(video, 'resources_available', return_value=True), patch.object(video.subprocess, 'Popen', side_effect=render):
            self.assertTrue(video.run_job(filename, self.cfg))
        self.assertEqual(video.read(filename)['status'], 'completed')

    def test_user_stop_and_worker_lock_prevent_gpu_work(self):
        filename = self.job(); (self.root/'STOP').touch()
        with patch.object(video.subprocess, 'Popen') as render:
            video.work(self.root)
        render.assert_not_called(); self.assertEqual(video.read(filename)['attempts'], 0)
        (self.root/'STOP').unlink()
        with (self.root/'successes/video_worker.lock').open('a') as lease:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with patch.object(video, 'run_job') as work: video.work(self.root)
            work.assert_not_called()

    def test_options_accept_all_selection_and_reject_raw_sampling(self):
        video.validate_options({'enabled': True, 'selection': 'all', 'video': 'recorded_states_at_evaluation'})
        video.validate_options(self.cfg['success_archive'])
        for field, value in [('selection', 'representative'), ('representatives_per_task', 0), ('representatives_per_task', True)]:
            options = copy.deepcopy(self.cfg['success_archive']); options[field] = value
            with self.subTest(field=field, value=value), self.assertRaises(ValueError): video.validate_options(options)


if __name__ == '__main__': unittest.main()
