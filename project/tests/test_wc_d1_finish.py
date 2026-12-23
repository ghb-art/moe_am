from copy import deepcopy
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from moe_am import wc_d1_finish as finish


class CleanupChecks(TestCase):
    def setUp(self):
        self.cid = 'c'*64
        self.tag = 'b'*32
        self.stage = 'wc-v2-d1-deepseek-dali'
        self.proof = dict(stage=self.stage,attempt='a'*32)
        self.attempt = Path('/example')
        self.cfg = {'image':'sha256:fake'}
        name = 'moe-am-example'
        self.release = dict(attempt_tag=self.tag,container_id=self.cid, name=name,
                            released=True,errors=[],gpu_release=dict(remaining_owned_gpu=[],verified=True))
        self.launch = dict(name=name,gpu=True,attempt_tag=self.tag)
        job = finish.wc_run.EXECUTION/'jobs'/(self.stage+'_'+'a'*32+'.json')
        self.info = dict(Id=self.cid,Name='/'+name,Image=self.cfg['image'],
                         State=dict(Status='exited',Running=False,Pid=0,ExitCode=0,OOMKilled=False),
                         Config=dict(Labels={'moe-am-c4-aux-attempt':self.tag, 'moe-am-experiment':'true'},
                                     Cmd=['/example/kernel_approved.json','--','python3','-B','-m',
                                          'moe_am.wc_run','worker','--job',str(job)]))

    def check(self, info):
        with patch.object(finish,'read_json',return_value=self.launch):
            return finish.validated_container(info,self.attempt,self.cfg,self.proof,self.release)

    def test_only_exact_worker(self):
        self.assertEqual(self.check(self.info),self.cid)
        for field, key, value in [('State','Status','running'),('State','OOMKilled',True),
                                  ('State','ExitCode',1),('State','Pid',232),
                                  ('Config','Cmd',['python3','-m','other'])]:
            other=deepcopy(self.info)
            other[field][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.check(other)
        self.release['gpu_release']['remaining_owned_gpu']=[909]
        with self.assertRaises(ValueError):
            self.check(self.info)

    def test_never_force_or_delete_volumes(self):
        with patch.object(finish, 'read_json',return_value=self.launch), \
            patch.object(finish.subprocess,'check_output',side_effect=[self.cid,finish.json.dumps([self.info])]), \
            patch.object(finish.subprocess,'run') as rm:
            finish.remove_exited(self.attempt,self.cfg,self.proof,self.release)
        self.assertEqual(rm.call_args.args[0],['docker','container','rm',self.cid])

    def test_absent_and_mismatched(self):
        with patch.object(finish.subprocess,'check_output',return_value=''), \
                patch.object(finish.subprocess,'run') as rm:
            self.assertEqual(finish.remove_exited(self.attempt,self.cfg,self.proof,self.release),'already absent')
        rm.assert_not_called()
        self.info['Config']['Labels']['moe-am-c4-aux-attempt']='b'*31+'d'
        with self.assertRaises(ValueError):
            self.check(self.info)
