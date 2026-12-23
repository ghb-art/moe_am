import ast
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from .common import sha_file
from . import paper1600_sealed_bank as sealed


class SealedBankTests(unittest.TestCase):
    def test_inventory_uses_only_recorded_sources(self):
        with TemporaryDirectory() as root:
            root=Path(root);live=root/'live';snap=root/'snapshot'
            (live/'pkg').mkdir(parents=True);(snap/'pkg').mkdir(parents=True)
            (live/'pkg/a.py').write_text('original\n');(snap/'pkg/a.py').write_text('original\n')
            wanted={'pkg/a.py':sha_file(live/'pkg/a.py')}
            (live/'pkg/unrelated-new.py').write_text('new research\n')
            self.assertEqual(sealed.verify_inventory(wanted,live,snap),1)
            (live/'pkg/a.py').write_text('changed\n')
            with self.assertRaises(ValueError):sealed.verify_inventory(wanted,live,snap)
            (live/'pkg/a.py').write_text('original\n');(snap/'pkg/a.py').write_text('changed\n')
            with self.assertRaises(ValueError):sealed.verify_inventory(wanted,live,snap)

    def test_inventory_rejects_parent_escape(self):
        with TemporaryDirectory() as root:
            with self.assertRaises(ValueError):sealed.verify_inventory({'../outside':'0'*64},root,root)

    def test_owner_requires_matching_hash_exit_and_release(self):
        with TemporaryDirectory() as root:
            attempt=Path(root)/'attempt';attempt.mkdir()
            name='moe-am-test';container_id='a'*64
            data={'terminal.json':{'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':False},
                  'release.json':{'released':True,'gpu_release':{'verified':True},'name':name,
                                  'container_id':container_id,'attempt_tag':'a'*32,
                                  'creation':{'released':True},'start':{'released':True}},
                  'complete.json':{'passed':True,'GPU':True,'business_revoked':False,
                                   'container':name,'container_id':container_id}}
            for name,value in data.items():(attempt/name).write_text(json.dumps(value))
            proof={'passed':True,'attempt':str(attempt),
                   **{name+'_sha256':sha_file(attempt/name) for name in data}}
            self.assertEqual(sealed._owner(proof,root,gpu=True),attempt)
            (attempt/'release.json').write_text(json.dumps({'released':False}))
            with self.assertRaises(ValueError):sealed._owner(proof,root,gpu=True)
            proof['release.json_sha256']=sha_file(attempt/'release.json')
            with self.assertRaises(ValueError):sealed._owner(proof,root,gpu=True)

    def test_no_old_dynamic_inventory_or_monkeypatch(self):
        tree=ast.parse(Path(sealed.__file__).read_text())
        calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
        self.assertFalse(any(isinstance(n.func,ast.Attribute) and n.func.attr=='verify_config' for n in calls))
        self.assertFalse(any(isinstance(n.func,ast.Attribute) and n.func.attr=='patch' for n in calls))


if __name__=='__main__':unittest.main()
