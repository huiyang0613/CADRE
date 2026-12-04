"""CPU subprocess checks for concurrent starts, isolated devices and shutdown."""
import copy
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'runtime/source'))
sys.path.insert(0, str(ROOT/'tools'))
from cadre.framework import gpu_guard
from cadre.framework import parallel_trials as parallel
import launch_training as launch


INVENTORY = [{'index': str(i), 'uuid': f'GPU-test-{i}'} for i in range(4)]


class ParallelTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root/'comparisons/update_000900'
        self.folder.mkdir(parents=True)
        self.cfg = {'output': str(self.root), 'expected_world_size': 1,
            'agent_runtime': {'multilevel': {'execution': parallel.EXECUTION,
                'max_trial_updates': 1000, 'parallel': {'device_groups': [['0'], ['1'], ['2'], ['3']],
                    'poll_seconds': .01, 'shutdown_grace_seconds': .15}}}}
        self.jobs = []
        for level in range(1, 5):
            folder = self.folder/f'L{level}'
            folder.mkdir()
            cfg = {'device': f'cuda:{level-1}', 'expected_world_size': 1,
                   'agent_runtime': {'source_root': str(self.root)}}
            (folder/'config.json').write_text(json.dumps(cfg))
            self.jobs.append({'level': level, 'folder': folder, 'config': cfg})
        self.inventory = patch.object(parallel, 'gpu_inventory', return_value=INVENTORY)
        self.inventory.start(); self.addCleanup(self.inventory.stop)
        self.env = patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': '0,1,2,3'})
        self.env.start(); self.addCleanup(self.env.stop)
        self.guards = [patch.object(gpu_guard, 'LOCK_DIRECTORY', self.root/'gpu_locks'),
                       patch.object(gpu_guard, 'free_mib', return_value=24000),
                       patch.object(gpu_guard, 'RETRY_WAIT_SECONDS', 0)]
        for guard in self.guards:
            guard.start(); self.addCleanup(guard.stop)

    def command(self, source):
        return lambda job: [sys.executable, '-c', source, str(job['folder']), str(job['level'])]

    def success_command(self):
        return self.command('''
import json, os, sys, time
from pathlib import Path
folder = Path(sys.argv[1])
assert os.environ['CUDA_VISIBLE_DEVICES'] == 'GPU-test-0,GPU-test-1,GPU-test-2,GPU-test-3'
assert os.environ['CUDA_DEVICE_ORDER'] == 'PCI_BUS_ID'
assert 'LOCAL_RANK' not in os.environ and 'MASTER_PORT' not in os.environ
if 'CADRE_LOCK_FD' in os.environ:
    os.fstat(int(os.environ['CADRE_LOCK_FD']))
(folder/'ready').write_text('ready')
deadline = time.monotonic()+4
while len(list(folder.parent.glob('L*/ready'))) != 4:
    if time.monotonic() > deadline: raise RuntimeError('Workers did not overlap')
    time.sleep(.01)
(folder/'branch_complete.json').write_text('{}')
''')

    def test_all_workers_overlap_keep_devices_and_restore_handlers(self):
        old = signal.getsignal(signal.SIGTERM)
        with patch.dict(os.environ, {'LOCAL_RANK': '9', 'MASTER_PORT': '9999'}):
            result = parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())
        self.assertEqual(result['status'], 'completed')
        self.assertEqual([w['device'] for w in result['workers']], ['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'])
        self.assertEqual(len({w['pid'] for w in result['workers']}), 4)
        self.assertTrue(all(w['exit_code'] == 0 for w in result['workers']))
        self.assertIs(signal.getsignal(signal.SIGTERM), old)
        with patch.object(parallel.subprocess, 'Popen') as start:
            repeated = parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())
        start.assert_not_called()
        self.assertEqual(repeated, result)

    def flaky_command(self, message, failures):
        # The count lives outside the branch folder, which a retry moves aside.
        return self.command('''
import sys
from pathlib import Path
folder = Path(sys.argv[1])
count = Path(str(folder.parent) + '/count_' + sys.argv[2])
seen = int(count.read_text()) if count.exists() else 0
count.write_text(str(seen + 1))
if sys.argv[2] == '2' and seen < %d:
    print(%r); sys.exit(1)
(folder/'branch_complete.json').write_text('{}')
''' % (failures, message))

    def test_allocation_failure_restarts_only_that_branch_from_its_prepared_state(self):
        result = parallel.run_parallel(self.cfg, self.jobs, self.folder,
                                       self.flaky_command('torch.OutOfMemoryError: CUDA out of memory', 2))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual((self.folder/'count_2').read_text(), '3')
        self.assertEqual((self.folder/'count_1').read_text(), '1')
        self.assertEqual([w['status'] for w in result['workers'] if w['level'] == 2],
                         ['retried', 'retried', 'completed'])
        self.assertTrue((self.folder/'L2/failed_attempt_1/worker.log').is_file())
        self.assertTrue((self.folder/'L2/config.json').is_file())

    def test_retries_are_bounded_and_other_failures_are_not_retried(self):
        with self.assertRaises(subprocess.CalledProcessError):
            parallel.run_parallel(self.cfg, self.jobs, self.folder,
                                  self.flaky_command('CUDA out of memory', 99))
        self.assertEqual((self.folder/'count_2').read_text(), str(gpu_guard.MAX_RETRIES + 1))
        shutil.rmtree(self.folder); self.setUp()
        with self.assertRaises(subprocess.CalledProcessError):
            parallel.run_parallel(self.cfg, self.jobs, self.folder,
                                  self.flaky_command('Operation cannot reduce the environment axis', 99))
        self.assertEqual((self.folder/'count_2').read_text(), '1')

    def nonfinite_command(self, evaluate):
        # Level 2 always reaches a non-finite simulator state, after its evaluation at 1000 if `evaluate`.
        return self.command('''
import json, sys
from pathlib import Path
folder = Path(sys.argv[1])
if sys.argv[2] != '2':
    (folder/'branch_complete.json').write_text('{}'); sys.exit(0)
count = Path(str(folder.parent) + '/count_2')
count.write_text(str(int(count.read_text()) + 1 if count.exists() else 1))
if %r:
    (folder/'evaluations/update_001000').mkdir(parents=True)
    (folder/'evaluations/update_001000/report.json').write_text(json.dumps(
        {'update': 1000, 'checkpoint': '/elsewhere/checkpoints/update_001000.pt'}))
    (folder/'checkpoints').mkdir()
    (folder/'checkpoints/update_001000.pt').write_text('policy')
(folder/'failed_train_rank_0.json').write_text(json.dumps({'traceback': 'FloatingPointError: Non-finite simulator state; refuse'}))
sys.exit(1)
''' % evaluate)

    def test_nonfinite_candidate_is_rejected_at_its_last_evaluation_while_peers_finish(self):
        cfg = json.loads((self.folder/'L2/config.json').read_text())
        cfg['_agent_branch'] = {'start_update': 900}
        (self.folder/'L2/config.json').write_text(json.dumps(cfg))
        result = parallel.run_parallel(self.cfg, self.jobs, self.folder, self.nonfinite_command(True))
        self.assertEqual(result['status'], 'completed')
        self.assertEqual((self.folder/'count_2').read_text(), str(gpu_guard.MAX_RETRIES + 1))
        self.assertEqual([w['status'] for w in result['workers'] if w['level'] == 2][-1], 'rejected')
        rejected = json.loads((self.folder/'L2/branch_rejected.json').read_text())
        self.assertEqual((rejected['update'], rejected['ppo_updates'], rejected['recovery_required']), (1000, 100, True))
        self.assertEqual(rejected['checkpoint']['path'], str(self.folder/'L2/checkpoints/update_001000.pt'))
        self.assertEqual(rejected['attempts'], gpu_guard.MAX_RETRIES + 1)
        self.assertTrue(all((self.folder/f'L{level}/branch_complete.json').is_file() for level in (1, 3, 4)))

    def test_nonfinite_candidate_without_an_evaluation_still_fails_the_comparison(self):
        cfg = json.loads((self.folder/'L2/config.json').read_text())
        cfg['_agent_branch'] = {'start_update': 900}
        (self.folder/'L2/config.json').write_text(json.dumps(cfg))
        with self.assertRaises(subprocess.CalledProcessError):
            parallel.run_parallel(self.cfg, self.jobs, self.folder, self.nonfinite_command(False))
        self.assertFalse((self.folder/'L2/branch_rejected.json').exists())

    def test_continued_branch_resumes_its_continuation_and_is_not_restarted(self):
        job = dict(self.jobs[1], resume=str(self.folder/'L2/continuation.pt'))
        self.assertEqual(parallel._command(job)[-1], str(self.folder/'L2/continuation.pt'))
        self.assertEqual(parallel._command(self.jobs[1])[-1], str(self.folder/'L2/start.pt'))
        jobs = [job if j['level'] == 2 else j for j in self.jobs]
        with self.assertRaises(subprocess.CalledProcessError):
            parallel.run_parallel(self.cfg, jobs, self.folder, self.flaky_command('CUDA out of memory', 99))
        self.assertEqual((self.folder/'count_2').read_text(), '1')

    def test_a_card_is_owned_by_one_comparison_and_waits_for_room(self):
        held = gpu_guard.claim(0, lambda: None, .01)
        stops = iter([None, None, RuntimeError('stop waiting')])
        def check():
            error = next(stops)
            if error: raise error
        with self.assertRaisesRegex(RuntimeError, 'stop waiting'):
            gpu_guard.claim(0, check, .01)
        held.release()
        gpu_guard.claim(0, lambda: None, .01).release()
        readings = iter([2000, 3000, 20000])
        with patch.object(gpu_guard, 'free_mib', side_effect=lambda index: next(readings)):
            gpu_guard.wait_for_room(0, lambda: None, .001, minimum=15000)
            self.assertEqual(list(readings), [])

    def test_inherited_supervisor_lock_descriptor_reaches_every_worker(self):
        with (self.root/'supervisor.lock').open('a') as lock:
            with patch.dict(os.environ, {'CADRE_LOCK_FD': str(lock.fileno())}):
                result = parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())
        self.assertEqual(result['status'], 'completed')

    def test_failed_worker_cancels_and_reaps_all_peers(self):
        command = self.command('''
import sys, time
from pathlib import Path
folder = Path(sys.argv[1]); (folder/'ready').write_text('ready')
while len(list(folder.parent.glob('L*/ready'))) != 4: time.sleep(.01)
if sys.argv[2] == '2': sys.exit(17)
time.sleep(30)
''')
        with self.assertRaises(subprocess.CalledProcessError):
            parallel.run_parallel(self.cfg, self.jobs, self.folder, command)
        record = json.loads((self.folder/'parallel_execution.json').read_text())
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(len(record['workers']), 4)
        self.assertTrue(all(not parallel._pid_alive(w['pid']) for w in record['workers']))
        self.assertFalse((self.folder/'commit.json').exists())
        with patch.object(parallel.subprocess, 'Popen') as start:
            with self.assertRaisesRegex(ValueError, 'explicit recovery'):
                parallel.run_parallel(self.cfg, self.jobs, self.folder, command)
        start.assert_not_called()

    def test_stop_sentinel_during_trial_cancels_all_workers(self):
        command = self.command('''
import sys, time
from pathlib import Path
folder = Path(sys.argv[1]); (folder/'ready').write_text('ready')
while len(list(folder.parent.glob('L*/ready'))) != 4: time.sleep(.01)
if sys.argv[2] == '1':
    stop = folder.parents[2]/'STOP'
    stop.write_text('user stop')
time.sleep(30)
''')
        with self.assertRaises(parallel.ParallelStopped):
            parallel.run_parallel(self.cfg, self.jobs, self.folder, command)
        record = json.loads((self.folder/'parallel_execution.json').read_text())
        self.assertEqual(record['status'], 'stopped_by_user')
        self.assertTrue(all(not parallel._pid_alive(w['pid']) for w in record['workers']))

    def test_sigterm_cleans_worker_groups_including_stubborn_descendant(self):
        parent_pid = os.getpid()
        command = self.command(f'''
import os, signal, subprocess, sys, time
from pathlib import Path
folder = Path(sys.argv[1]); (folder/'ready').write_text('ready')
while len(list(folder.parent.glob('L*/ready'))) != 4: time.sleep(.01)
if sys.argv[2] == '1':
    child = subprocess.Popen([sys.executable, '-c', 'import signal,time; signal.signal(signal.SIGTERM,signal.SIG_IGN); time.sleep(30)'])
    (folder/'descendant.pid').write_text(str(child.pid))
    time.sleep(.1)
    os.kill({parent_pid}, signal.SIGTERM)
time.sleep(30)
''')
        with self.assertRaises(parallel.ParallelStopped):
            parallel.run_parallel(self.cfg, self.jobs, self.folder, command)
        record = json.loads((self.folder/'parallel_execution.json').read_text())
        self.assertTrue(all(not parallel._pid_alive(w['pid']) for w in record['workers']))
        descendant = int((self.folder/'L1/descendant.pid').read_text())
        stat = Path(f'/proc/{descendant}/stat')
        # Orphan zombies may await the container init process; they cannot run.
        self.assertTrue(not stat.exists() or stat.read_text().split()[2] == 'Z')

    def test_resource_or_device_errors_precede_any_process_launch(self):
        for change in ('overlap', 'missing', 'wrong_branch', 'topology'):
            cfg, jobs = copy.deepcopy(self.cfg), copy.deepcopy(self.jobs)
            if change == 'overlap': cfg['agent_runtime']['multilevel']['parallel']['device_groups'][1] = ['0']
            if change == 'missing': cfg['agent_runtime']['multilevel']['parallel']['device_groups'][3] = ['8']
            if change == 'wrong_branch': jobs[1]['config']['device'] = 'cuda:0'
            if change == 'topology': cfg['expected_world_size'] = 4
            with self.subTest(change=change), patch.object(parallel.subprocess, 'Popen') as start:
                with self.assertRaises(ValueError):
                    parallel.run_parallel(cfg, jobs, self.folder, self.success_command())
                start.assert_not_called()

    def test_only_configured_levels_need_disjoint_gpu_groups(self):
        cfg = copy.deepcopy(self.cfg)
        multilevel = cfg['agent_runtime']['multilevel']
        multilevel.update(levels=[3, 4])
        multilevel['parallel']['device_groups'] = [['0'], ['0'], ['0'], ['2']]
        resources = parallel.resolve_devices(cfg)
        self.assertEqual([resources['groups'][level-1][0]['index'] for level in (3, 4)], ['0', '2'])
        multilevel['parallel']['device_groups'][3] = ['0']
        with self.assertRaisesRegex(ValueError, 'disjoint'):
            parallel.validate_policy(cfg)

    def test_metadata_failure_happens_before_launch_and_receipt_failure_reaps_worker(self):
        with patch.object(parallel, '_sha', side_effect=OSError('hash unavailable')), \
             patch.object(parallel.subprocess, 'Popen') as start:
            with self.assertRaisesRegex(OSError, 'hash unavailable'):
                parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())
        start.assert_not_called()
        (self.folder/'parallel_execution.json').unlink()
        original_write, failed = parallel.write, False
        def fail_one_receipt(path, value):
            nonlocal failed
            if Path(path).name == 'worker_run.json' and not failed:
                failed = True
                raise OSError('receipt unavailable')
            return original_write(path, value)
        with patch.object(parallel, 'write', side_effect=fail_one_receipt):
            with self.assertRaisesRegex(OSError, 'receipt unavailable'):
                parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())
        record = json.loads((self.folder/'parallel_execution.json').read_text())
        self.assertEqual(record['status'], 'failed')
        self.assertEqual(len(record['workers']), 1)
        self.assertFalse(parallel._pid_alive(record['workers'][0]['pid']))

    def test_cuda_mask_and_aliases_preserve_physical_order(self):
        for mask in ('0,1', '1,0,2,3', '', '-1', 'GPU-test-0,0,2,3'):
            with self.subTest(mask=mask), patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': mask}):
                with self.assertRaises(ValueError): parallel.resolve_devices(self.cfg)
        with patch.dict(os.environ, {'CUDA_VISIBLE_DEVICES': ','.join(r['uuid'] for r in INVENTORY)}):
            self.assertEqual(parallel.resolve_devices(self.cfg)['groups'][3], [INVENTORY[3]])

    def test_stop_blocks_launcher_and_comparison_even_before_launch(self):
        (self.root/'status.json').write_text(json.dumps({'status': 'stopped_by_user'}))
        with self.assertRaisesRegex(RuntimeError, 'stopped by user'): launch.check_user_stop(self.root)
        with self.assertRaises(parallel.ParallelStopped): parallel.check_stopped(self.root)
        with patch.object(parallel.subprocess, 'Popen') as start:
            with self.assertRaises(parallel.ParallelStopped):
                parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())
        start.assert_not_called()

    def test_maintenance_stop_does_not_stop_training(self):
        (self.root/'repair_service').mkdir()
        (self.root/'repair_service/STOP').write_text('Disable maintenance only')
        launch.check_user_stop(self.root)
        parallel.check_stopped(self.root)
        (self.root/'STOP').write_text('Stop this experiment')
        with self.assertRaises(RuntimeError): launch.check_user_stop(self.root)
        with self.assertRaises(parallel.ParallelStopped): parallel.check_stopped(self.root)
        self.assertEqual(json.loads((self.root/'status.json').read_text())['status'], 'stopped_by_user')

    def test_direct_single_rank_launch_preserves_owned_process_group(self):
        command = parallel._command(self.jobs[0])
        self.assertEqual(command[1:3], ['-m', 'cadre.framework.train'])
        self.assertNotIn('torch.distributed.run', command)
        command = launch.training_command(self.cfg, sys.executable, self.root/'config.json')
        self.assertEqual(command[1:3], ['-m', 'cadre.framework.train'])
        cfg = copy.deepcopy(self.cfg); cfg['expected_world_size'] = 4
        with self.assertRaises(ValueError): launch.training_command(cfg, sys.executable, self.root/'config.json')

    def test_main_environment_uses_selected_frozen_device_policy_without_trace_import(self):
        source = self.root/'frozen/source'
        module = source/'cadre/framework/parallel_trials.py'
        module.parent.mkdir(parents=True)
        # Freeze the real implementation with only inventory replaced by a CPU
        # fixture. Importing the workspace package instead must fail this test.
        module.write_text(Path(parallel.__file__).read_text() + '\n' +
            'def gpu_inventory():\n    return ' + repr(INVENTORY) + '\n')
        cfg = copy.deepcopy(self.cfg)
        cfg['agent_runtime'].update(source_root=str(source), project_root=str(self.root),
                                      upstream_source=str(self.root/'upstream'))
        (self.root/'config.json').write_text(json.dumps(cfg))
        with patch.object(parallel, 'resolve_devices', side_effect=AssertionError('Wrong runtime import')):
            env = launch.environment(self.root)
        self.assertEqual(env['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
        self.assertEqual(env['CUDA_VISIBLE_DEVICES'], ','.join(row['uuid'] for row in INVENTORY))

    def test_stop_arriving_after_process_exit_is_persisted_before_phase_transition(self):
        (self.root/'status.json').write_text(json.dumps({'status': 'comparison_pending', 'last_logged_update': 900}))
        (self.root/'STOP').write_text('User stopped after child exit')
        with self.assertRaises(RuntimeError): launch.check_user_stop(self.root)
        state = json.loads((self.root/'status.json').read_text())
        self.assertEqual(state['status'], 'stopped_by_user')
        self.assertEqual(state['last_logged_update'], 900)
        self.assertEqual(launch.terminal_status(state['status'], 1, False), 'stopped_by_user')

    def test_live_owner_and_corrupt_completed_receipts_block_relaunch(self):
        (self.folder/'L1/worker_run.json').write_text(json.dumps({'pid': os.getpid()}))
        with patch.object(parallel.subprocess, 'Popen') as start:
            with self.assertRaisesRegex(RuntimeError, 'live process'):
                parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())
        start.assert_not_called()
        (self.folder/'L1/worker_run.json').unlink()
        parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())
        (self.folder/'L2/config.json').write_text('{"changed": true}')
        with self.assertRaisesRegex(ValueError, 'explicit recovery'):
            parallel.run_parallel(self.cfg, self.jobs, self.folder, self.success_command())


class ParallelDispatchTests(unittest.TestCase):
    def test_execute_prepares_both_trials_at_one_cap_before_parallel_dispatch(self):
        from cadre.framework import branch_trials as branches
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cfg = json.loads((ROOT/'configs/tasks/insert_drawer/config.json').read_text())
            cfg['output'] = str(root)
            folder = root/'comparisons/update_000100'
            folder.mkdir(parents=True)
            branches.write(root/'config.json', cfg)
            branches.write(root/'source_snapshot.json', {'fixture': 'no executable worker'})
            branches.write(folder/'agent_context.json', {'fixed_evaluation': {'fixture': 'frozen course'}})
            report = {'agent_context': str(folder/'agent_context.json'),
                      'admitted_candidates': [{'level': level} for level in (4, 3)]}
            branches.write(folder/'report.json', report)
            request = {'update': 100, 'config': branches.ref(root/'config.json'),
                       'source_snapshot': branches.ref(root/'source_snapshot.json'),
                       'report': branches.ref(folder/'report.json')}
            branches.write(folder/'request.json', request)
            branches.write(root/'status.json', {'status': 'comparison_pending',
                                                 'pending_comparison': str(folder/'request.json')})
            events = []
            def prepare(main, incoming, candidate, target, cap):
                self.assertEqual(incoming, request)
                self.assertEqual(cap, 1100)
                target.mkdir()
                events.append(('prepared', candidate['level']))
                return {**copy.deepcopy(main), 'output': str(target), 'updates': cap}
            def dispatch(main, jobs, comparison_folder):
                self.assertEqual(events, [('prepared', 3), ('prepared', 4)])
                self.assertEqual([job['level'] for job in jobs], [3, 4])
                self.assertEqual({job['config']['updates'] for job in jobs}, {1100})
                self.assertEqual(comparison_folder, folder)
                events.append(('parallel', 2))
            def summarize(target, candidate, baseline, episodes):
                self.assertEqual(events[-1], ('parallel', 2))
                level = candidate['level']
                return {'level': level, 'promoted': True, 'end_update': {3: 400, 4: 600}[level],
                        'primary_rate': .8, 'effect_delta': .2, 'retention_delta': 0.}
            continuation = folder/'continuation.pt'
            with patch.object(branches, 'prepare_branch', side_effect=prepare), \
                 patch.object(parallel, 'run_parallel', side_effect=dispatch), \
                 patch.object(branches, 'summarize_branch', side_effect=summarize), \
                 patch.object(branches, 'publish_outcome', return_value=continuation) as publish:
                self.assertEqual(branches.execute(root), continuation)
            # The earliest PPO-update promotion wins, independently of completion order.
            self.assertEqual(publish.call_args.args[-2:], (3, 'first_fixed_promotion'))


if __name__ == '__main__':
    unittest.main()
