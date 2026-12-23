import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from .seal import make_sealer, verify_owner


class SealTest(unittest.TestCase):
    def test_owner_terminal_and_gpu_release_are_required(self):
        owner=SimpleNamespace(name='moe-am-gpu-'+'a'*32,tag='a'*32,
                              bound=SimpleNamespace(container_id='b'*64))
        good={'released':True,'terminal_verified':True,'identity_verified':True,
              'create_client_drained':True,'start_client_drained':True,'gpu_release_verified':True,
              'terminal':{'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':False}}
        self.assertEqual(verify_owner('gpu',owner,good)['container_id'],'b'*64)
        for update in ({'gpu_release_verified':False},{'terminal':dict(good['terminal'],ExitCode=1)},
                       {'terminal':dict(good['terminal'],OOMKilled=True)}):
            with self.assertRaises(RuntimeError):verify_owner('gpu',owner,dict(good,**update))

    def test_seal_checks_both_peers_and_wont_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);phase=root/'validation_v2'/'smoke';phase.mkdir(parents=True)
            ids=['a','b'];identity='c'*64
            base={'passed':True,'identity':identity,'mode':'smoke','ordered_ids':ids,'request_count':2,
                  'ack_count':2,'pending':0,'raw_a0_persisted':False,'owner_release_verified':False}
            cpu=dict(base,cuda_initialized=False,model_forward=False,smoke_prediction_oracle_verified=True)
            gpu=dict(base,ack_after_seal=True,smoke_a0_bitwise_verified=True)
            for name,value in (('cpu',cpu),('gpu',gpu)):
                (phase/(name+'_complete.json')).write_text(json.dumps(value))
            owners={k:SimpleNamespace(name='moe-am-'+k+'-'+str(i)*32,tag=str(i)*32,
                                      bound=SimpleNamespace(container_id=str(i)*64))
                    for i,k in enumerate(('cpu','gpu'),1)}
            terminal={'ExitCode':0,'Running':False,'Pid':0,'OOMKilled':False}
            release={'released':True,'terminal_verified':True,'identity_verified':True,
                     'create_client_drained':True,'start_client_drained':True,
                     'gpu_release_verified':True,'terminal':terminal}
            ipc=SimpleNamespace(verify_outputs=lambda *args:True)
            callback=make_sealer(root=root,phase=phase,identity=identity,mode='smoke',ids=ids,owners=owners,
                ipc=ipc,snapshot=lambda value:value==identity,budget=lambda n:None,guard=lambda:None)
            self.assertTrue(callback(identity,(cpu,gpu),{'cpu':release,'gpu':release},[]))
            with self.assertRaises(RuntimeError):callback(identity,(cpu,gpu),{'cpu':release,'gpu':release},[])


if __name__ == '__main__':unittest.main()
