import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from collections import namedtuple

from .paper_wildchat_recall import (candidate, eligible, recall_text, append_protected,
                                    _atomic_bytes, _candidate_bytes, budget, check_disk_reserve)
from .wildchat_data import GroupPool
from .coarse_sources import normalize_text, text_sha, input_ids_sha


def row(name, text, turns):
    return {'id':name,'prompt':text,'category':'chat',
        'normalized_text_sha256':text_sha(normalize_text(text)),
        'input_ids_sha256':input_ids_sha([len(text)]),
        'source':{'turn_identifiers':turns}}


class RecallTests(unittest.TestCase):
    def test_recall_is_pending_and_english_only(self):
        source={'language':'English','conversation':[{'role':'user','content':'Good morning!',
                                                      'turn_identifier':'a'}]}
        result=candidate(source,'data/test.parquet',4,lambda text:[1,2])
        self.assertEqual(result['semantic_review_status'],'pending')
        self.assertEqual(result['source']['row_index'],4)
        source['language']='French'
        self.assertIsNone(candidate(source,'data/test.parquet',4,lambda text:[1,2]))

    def test_known_nonchat_and_mixed_intent_not_recalled(self):
        self.assertTrue(recall_text('How have you been?'))
        self.assertFalse(recall_text('Good morning. I need help writing Python code'))
        self.assertFalse(recall_text('Can we chat? Also solve x=2'))
        self.assertFalse(recall_text('What does the attached image show?'))

    def test_component_connected_later_to_old_is_removed(self):
        pool=GroupPool([row('old','original old input sentence',['old-turn'])])
        # A new standalone group is eligible at first.
        pool.add(row('new','a completely fresh candidate',['new-turn']))
        self.assertEqual([r['id'] for r in eligible(pool,1)],['new'])
        # A later turn alias bridges the candidate to an old protected group.
        pool.add(row('bridge','another distinct bridge sentence',['old-turn','new-turn']))
        self.assertEqual(eligible(pool,1),[])

    def test_gsm8k_text_and_token_identity_are_protected(self):
        pool=GroupPool()
        append_protected(pool,[{'id':'gsm-1','prompt':'one two three four five six', 'input_ids':[1,2,3]}])
        old_count=len(pool.records)
        exact=row('new-exact','one two three four five six',['fresh'])
        exact['input_ids_sha256']=input_ids_sha([1,2,3])
        pool.add(exact)
        self.assertEqual(eligible(pool,old_count),[])
        independent=row('new-independent','unrelated fresh candidate question',['u'])
        pool.add(independent)
        self.assertEqual([r['id'] for r in eligible(pool,old_count)],['new-independent'])

    def test_input_length_and_source_identity(self):
        source={'language':'en','conversation':[{'role':'user','content':'Good morning!',
                                                   'turn_identifier':'t'}]}
        self.assertIsNone(candidate(source,'s',1,lambda text:[7]*513))
        a=candidate(source,'s',1,lambda text:[7]);b=candidate(source,'s',1,lambda text:[7])
        self.assertEqual(a['id'],b['id'])
        self.assertFalse(a['truncated'])

    def test_candidate_publication_is_lossless_utf8(self):
        rows=[{'id':'x','prompt':'hello\u2028world'}, {'id':'y','prompt':'你好'}]
        with TemporaryDirectory() as folder:
            path=Path(folder)/'candidates.jsonl';body=_candidate_bytes(rows)
            _atomic_bytes(path,body)
            self.assertEqual(path.read_bytes(),body)
            self.assertEqual(len(list(path.parent.iterdir())),1)

    def test_budget_checks_all_three_caps(self):
        usage=namedtuple('usage','total used free')
        def values(path):return 0
        with patch('moe_am.gamma_gc_budget_guard_v1.tree_bytes',side_effect=values), \
             patch('moe_am.paper_wildchat_recall.shutil.disk_usage',return_value=usage(1<<40,0,21<<30)):
            self.assertEqual(budget(128<<20)['new_bytes'],0)
            with self.assertRaises(RuntimeError):budget(2<<30)
        with patch('moe_am.gamma_gc_budget_guard_v1.tree_bytes',side_effect=values), \
             patch('moe_am.paper_wildchat_recall.shutil.disk_usage',return_value=usage(1<<40,0,20<<30)):
            with self.assertRaises(RuntimeError):budget(1)

    def test_space_checks_use_data_bind_mount_not_container_overlay(self):
        usage=namedtuple('usage','total used free')
        def disk(path):
            # A container's /data directory can have little overlay space,
            # while /opt/moe/data is a different mounted filesystem.
            free=(21 << 30) if str(path)=='/opt/moe/data' else (1 << 30)
            return usage(1 << 40,0,free)
        with patch('moe_am.gamma_gc_budget_guard_v1.tree_bytes',return_value=0), \
             patch('moe_am.paper_wildchat_recall.shutil.disk_usage',side_effect=disk) as observed:
            self.assertEqual(check_disk_reserve(),21 << 30)
            self.assertEqual(budget(128 << 20)['free_bytes'],21 << 30)
            self.assertTrue(observed.call_count>=2)
            self.assertTrue(all(str(call.args[0])=='/opt/moe/data' for call in observed.call_args_list))


if __name__=='__main__':unittest.main()
