import unittest
from contextlib import nullcontext

from .supervisor import SupervisorError, check_peers, supervise

IDENTITY = 'a' * 64


def peers(mode, ids):
    common = dict(passed=True, identity=IDENTITY, mode=mode, ordered_ids=ids,
                  request_count=len(ids), ack_count=len(ids), pending=0,
                  raw_a0_persisted=False, owner_release_verified=False)
    return (dict(common, cuda_initialized=False, model_forward=False,
                 smoke_prediction_oracle_verified=mode=='smoke'),
            dict(common, ack_after_seal=True, smoke_a0_bitwise_verified=mode=='smoke'))


class Owner:
    def __init__(self, role, *, bad_limits=False, bad_release=False):
        self.role = role; self.status = None; self.reads = 0
        self.bad_limits = bad_limits; self.bad_release = bad_release
        self.stopped = False; self.released = False

    def create(self): self.status = 'created'
    def start(self): self.status = 'running'
    def approve(self): pass
    def inspect(self):
        if self.status == 'running':
            self.reads += 1
            # CPU is observed once by start, once for readiness and then in
            # the drain loop; GPU is observed once by start then at drain.
            threshold = 3 if self.role == 'cpu' else 2
            if self.reads >= threshold: self.status = 'exited'
        if self.status == 'exited':
            return {'status': 'exited', 'exit_code': 0, 'oom_killed': False}
        return {'status': self.status}
    def verify_limits(self, state):
        return dict(cpu_quota=2 if self.role == 'cpu' else 4,
                    memory_limit_bytes=(4 if self.role == 'cpu' else 64) << 30,
                    gpu_device_allowed=self.role == 'gpu', identity_verified=True,
                    kernel_verified=not self.bad_limits, io_limits_verified=True)
    def request_stop(self): self.stopped = True
    def release(self):
        self.released = True
        return dict(released=not self.bad_release, terminal_verified=True,
                    identity_verified=True, create_client_drained=True,
                    start_client_drained=True, gpu_release_verified=True)


class IPC:
    def __init__(self, mode, ids, *, good=True):
        self.mode=mode; self.ids=ids; self.good=good; self.aborted=False
    def prepare(self, identity): self.identity=identity
    def ready(self, identity, state): return True
    def receipts(self, identity): return peers(self.mode,self.ids)
    def verify_outputs(self, cpu, gpu, identity, ids): return self.good
    def abort(self): self.aborted=True


class Monitor:
    def wait(self, *, gpu):
        if not gpu: raise AssertionError('Expected original GPU admission')


class SupervisorTest(unittest.TestCase):
    def run_case(self, mode='smoke', *, bad_limits=False, bad_release=False, good=True):
        ids=[f'r{i}' for i in range(2 if mode == 'smoke' else 80)]
        cpu=Owner('cpu',bad_limits=bad_limits);gpu=Owner('gpu',bad_release=bad_release)
        ipc=IPC(mode,ids,good=good);seals=[]
        args=dict(lock=nullcontext(),monitor=Monitor(),allowed=lambda:True,cpu=cpu,gpu=gpu,
                  ipc=ipc,identity=IDENTITY,mode=mode,ids=ids,budget=lambda:None,
                  snapshot=lambda identity:identity==IDENTITY,
                  seal=lambda identity, receipts, cleanup, events:seals.append(cleanup) or True)
        return args,cpu,gpu,ipc,seals

    def test_both_sizes_are_sealed_only_after_release(self):
        for mode in ('smoke','full'):
            args,cpu,gpu,ipc,seals=self.run_case(mode)
            result=supervise(**args)
            self.assertTrue(result['passed']);self.assertTrue(cpu.released and gpu.released)
            self.assertEqual(len(seals),1)
            self.assertTrue(seals[0]['gpu']['gpu_release_verified'])
            self.assertLess(result['events'].index('ipc:ready'),result['events'].index('gpu:create'))

    def test_missing_release_or_artifact_never_seals(self):
        for kw in ({'bad_release':True},{'good':False},{'bad_limits':True}):
            args,cpu,gpu,ipc,seals=self.run_case(**kw)
            with self.assertRaises(SupervisorError):supervise(**args)
            self.assertEqual(seals,[]);self.assertTrue(cpu.released and gpu.released)
            if not kw.get('bad_release'):self.assertTrue(ipc.aborted)

    def test_peer_mode_counts_and_raw_persistence_are_strict(self):
        ids=['a','b'];cpu,gpu=peers('smoke',ids)
        self.assertTrue(check_peers(cpu,gpu,identity=IDENTITY,mode='smoke',ids=ids))
        for changed in ({'ack_count':1},{'raw_a0_persisted':True},{'mode':'full'},
                        {'ordered_ids':list(reversed(ids))}):
            with self.assertRaises(SupervisorError):
                check_peers(cpu,dict(gpu,**changed),identity=IDENTITY,mode='smoke',ids=ids)


if __name__ == '__main__':unittest.main()
