import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import unittest

from . import paper1600_merge_control_v3 as control


def put(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value),encoding='utf-8')


def scan(path):
    put(path/'config.json',{'revision':'264a684493dd7740541fa23a5310580a86b6f609','seed':17})
    (path/'new_records.jsonl').write_text('record\n');(path/'candidates.jsonl').write_text('candidate\n')
    sha=control.sha_file(path/'config.json')
    put(path/'checkpoint.json',{'config_sha256':sha,'raw_bytes':7})
    put(path/'complete.json',{'target_reached':True,'semantic_review_complete':False,'ready_for_gpu':False,
        'config_sha256':sha,'candidates_sha256':control.sha_file(path/'candidates.jsonl')})


class MergeControlTests(unittest.TestCase):
    def test_missing_merge_owner_cannot_pass(self):
        with TemporaryDirectory() as tmp, patch.object(control,'CONTROL',Path(tmp)):
            with self.assertRaisesRegex(ValueError,'owner missing'):control.verify_owner()

    def test_incomplete_scan_is_not_ready(self):
        with TemporaryDirectory() as tmp:self.assertFalse(control.scan_ready(Path(tmp)))

    def test_scan_identity_and_review_boundary(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp);scan(path);self.assertTrue(control.scan_ready(path))
            result=json.loads((path/'complete.json').read_text());result['ready_for_gpu']=True
            put(path/'complete.json',result)
            with self.assertRaises(ValueError):control.scan_ready(path)
            result['ready_for_gpu']=False;put(path/'complete.json',result)
            (path/'candidates.jsonl').write_text('different')
            with self.assertRaises(ValueError):control.scan_ready(path)

    def test_no_wait_does_not_start_worker(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp)
            with patch.object(control,'CONTROL',base/'controller'),patch.object(control,'EXTENDED',base/'extended'), \
                 patch.object(control,'sources',return_value={'source':'sha'}),patch.object(control,'budget'):
                value=control.run(wait=False)
                self.assertEqual(value['phase'],'waiting_for_extended_scan')
                self.assertFalse(value['ready_for_gpu'])
                self.assertFalse((base/'controller'/'accepted.json').exists())

    def test_changed_source_stops_resume(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp);put(base/'controller'/'sources.json',{'a':'original'})
            with patch.object(control,'CONTROL',base/'controller'),patch.object(control,'EXTENDED',base/'extended'), \
                 patch.object(control,'sources',return_value={'a':'changed'}),patch.object(control,'budget'):
                with self.assertRaisesRegex(ValueError,'source changed'):control.run(wait=False)

    def test_rejects_false_cpu_terminal_and_gpu_release_claim(self):
        with TemporaryDirectory() as tmp:
            base=Path(tmp);attempt=base/'attempts'/'one';attempt.mkdir(parents=True)
            put(attempt/'launch.json',{'gpu':False});put(attempt/'terminal.json',
                {'ExitCode':1,'Running':False,'Pid':0,'OOMKilled':False})
            put(attempt/'complete.json',{'GPU':False,'passed':True,'business_revoked':False})
            (attempt/'worker.log').write_text('test')
            with patch.object(control,'EXECUTION',base):
                with self.assertRaisesRegex(ValueError,'did not exit'):control._audit(attempt,{})


if __name__=='__main__':unittest.main()
