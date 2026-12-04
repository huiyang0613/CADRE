"""Experiment namespaces, exact archives, and truthful automation summaries."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import experiment_store as store


class ExperimentStoreTests(unittest.TestCase):
    def test_archive_preserves_bytes_and_only_records_links(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);source=base/'old';source.mkdir()
            store.write(source/'status.json',{'status':'failed','last_logged_update':1900})
            (source/'raw.bin').write_bytes(bytes(range(256)))
            (source/'external').symlink_to('/tmp')
            out=base/'archive';store.archive(out,[source])
            receipt=store.read(out/'archive_manifest.json')
            self.assertEqual(receipt['file_count'],2)
            self.assertEqual((out/'history/old/raw.bin').read_bytes(),(source/'raw.bin').read_bytes())
            self.assertFalse((out/'history/old/external').exists())
            self.assertEqual(receipt['symlink_metadata'][0]['target'],'/tmp')
            for row in receipt['files']:
                self.assertEqual(store.sha(out/row['path']),row['sha256'])
            with self.assertRaises(FileExistsError):store.archive(out,[source])

    def test_fresh_preparation_never_inherits_run_state(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d);cfg=base/'base.json'
            store.write(cfg,{'output':str(base/'old'), 'agent_runtime':{},
                'temporal_evidence':{'history_sources':[]}})
            receipt={'config_sha256':store.sha(cfg),'initial_reward_canonical_sha256':'R0',
                'initialization':{'policy':'fresh','update':0,'checkpoint':None,'memory_imported':False}}
            store.write(cfg.with_suffix('.provenance.json'),receipt)
            out=base/'experiment';launch=store.prepare(cfg,out)
            self.assertEqual(store.read(launch)['output'],str(out/'attempts/attempt_0001'))
            self.assertEqual(store.read(launch.with_suffix('.provenance.json'))['config_sha256'],store.sha(launch))
            self.assertFalse((out/'attempts/attempt_0001').exists())
            self.assertFalse(store.read(out/'experiment.json')['memory_imported'])
            with self.assertRaises(ValueError):store.contained(out,'../../escape')

    def test_admission_is_not_activation_or_successful_repair(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);run=root/'attempts/a'
            store.write(root/'experiment.json',{'schema':'cadre.experiment_store.v1','experiment_id':'test',
                'members':[{'id':'a','path':'attempts/a'}]})
            store.write(run/'feedback/update_001900/method_attempts/v2/report.json',
                {'update':1900,'status':'comparison_ready','admitted_candidates':[{'level':4}]})
            store.write(run/'repairs/incident/result.json',{'status':'needs_attention','training_resumed':False})
            store.refresh(root)
            caps=store.read(root/'capabilities.json')['observed']
            self.assertEqual(caps['candidate_admission'],'observed')
            self.assertEqual(caps['activation'],'not_observed')
            self.assertEqual(caps['parallel_trials_and_selection'],'not_observed')
            self.assertEqual(caps['automatic_repair'],'attempted_not_resumed')
            self.assertFalse(store.read(root/'timeline.json')['events'][0]['canonical'])

if __name__=='__main__':unittest.main()
