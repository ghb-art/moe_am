"""CPU-only checks. Build argv but never invoke Docker or the real scheduler."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from moe_am import gamma_async_guard as gamma, guard, local_single_pipeline, wc_dali_build
from moe_am import wc_queue, wc_run as w
from moe_am.common import atomic_json, digest, read_json, sha_file
from moe_am.wc_timing import timing


class WildChatV2(unittest.TestCase):
    def test_roots_and_docker_matrix(self):
        self.assertEqual(w.wc_data.ROOT.name, 'wc_only_v1')
        self.assertEqual(w.ROOT, Path('/opt/moe/data/results/wc_only_v2'))
        self.assertEqual(w.EXECUTION, Path('/opt/moe/data/execution/wc_only_v2'))
        self.assertEqual(wc_queue.STATE.parent, w.ROOT)
        self.assertCountEqual(wc_queue.PLAN, [(f,t) for f in w.FAMILIES for t in (*w.PREP,*w.METHODS)])
        origin = gamma.build_gpu_command
        monitor = SimpleNamespace(extra_mounts=[], path='/lease')
        for family, task in wc_queue.PLAN:
            method = w.PREP.get(task, task)
            large = (family, method) == ('qwen', 'dali')
            memory = 76 if large else 64
            expected = dict(container_cpus=4, container_memory_bytes=memory<<30,
                            min_host_available_bytes=(86 if large else 60)<<30,
                            gpu_sample_budget_bytes=(13 if family == 'deepseek' else 24) * 10**9)
            self.assertEqual(w.resources(family, task), expected)
            self.assertTrue(w.location(family, task, 'd2')[1].startswith('wc-v2-'))
            with self.subTest(family=family, task=task), w.docker_options(family, method, origin):
                argv = gamma.build_gpu_command(monitor, ['python','-B'], name='test', attempt_tag='test',
                                                token='token', approval='/approval')
                for key, val in (('--memory',f'{memory}g'),('--memory-swap',f'{memory}g'),
                                 ('--cpus','4'),('--network','none'),('--gpus','all')):
                    self.assertEqual(argv.count(key), 1)
                    self.assertEqual(argv[argv.index(key)+1], val)
                self.assertIn('OMP_NUM_THREADS=1', argv)
                self.assertIn(w.BASE_IMAGE, argv)
                if method == 'dali':
                    path, = (v for v in argv if v.startswith('PYTHONPATH='))
                    self.assertEqual(path.split(':')[0], 'PYTHONPATH='+str(wc_dali_build.ROOT))
            self.assertEqual(monitor.extra_mounts, [])
            self.assertIs(gamma.build_gpu_command, origin)

    def test_qwen_dali_enforces_admission_container_and_kernel_limits(self):
        state = dict(idle=True, expires_at=time.time()+120, gpu={'free_bytes':38<<30},
                     data_free_bytes=20<<30, host_available_bytes=86<<30)
        limits = dict(Memory=76<<30, MemorySwap=76<<30, NanoCpus=4*10**9,
                      BlkioDeviceReadBps=[dict(Path=d, Rate=128<<20) for d in guard.DEVICES],
                      BlkioDeviceWriteBps=[dict(Path=d, Rate=32<<20) for d in guard.DEVICES])
        original = guard.admission_allowed, guard.verify_limits, guard.kernel_limits
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pid = root/'proc/11'
            group = root/'sys/fs/cgroup/test'
            pid.mkdir(parents=True)
            group.mkdir(parents=True)
            (pid/'cgroup').write_text('0::/test')
            (group/'memory.max').write_text(str(76<<30))
            (group/'cpu.max').write_text('400000 100000')
            (group/'io.max').write_text('1:0 rbps=134217728 wbps=33554432')
            fake_os = SimpleNamespace(stat=lambda _:SimpleNamespace(st_rdev=1), major=lambda _:1, minor=lambda _:0)
            with (patch.multiple(guard, os=fake_os, Path=lambda path:root/path.lstrip('/')),
                  w.docker_options('qwen','dali', gamma.build_gpu_command)):
                self.assertIs(local_single_pipeline.admission_allowed, guard.admission_allowed)
                self.assertTrue(guard.admission_allowed(state, 60, True))
                self.assertFalse(guard.admission_allowed(state, 59, True))
                for update in (dict(idle=False), dict(error='SITE'), dict(expires_at=0),
                               dict(host_available_bytes=(86<<30)-1), dict(gpu={'free_bytes':(38<<30)-1})):
                    self.assertFalse(guard.admission_allowed({**state, **update}, 60, True))
                guard.verify_limits(limits, True)
                for update in (dict(Memory=64<<30),dict(MemorySwap=77<<30),
                               dict(NanoCpus=5*10**9),dict(BlkioDeviceWriteBps=[])):
                    with self.assertRaises(RuntimeError):
                        guard.verify_limits({**limits,**update}, True)
                self.assertEqual(guard.kernel_limits({'Pid':11}, True)['memory.max'], str(76<<30))
                for name, value in [('memory.max',str(64<<30)), ('cpu.max','500000 100000'), ('io.max','')]:
                    path = group/name
                    valid = path.read_text()
                    path.write_text(value)
                    with self.assertRaises(RuntimeError):
                        guard.kernel_limits({'Pid':11}, True)
                    path.write_text(valid)
        self.assertEqual((guard.admission_allowed, guard.verify_limits, guard.kernel_limits), original)
        self.assertIs(local_single_pipeline.admission_allowed, original[0])
        self.assertTrue(guard.admission_allowed(dict(state,host_available_bytes=60<<30), 60, True))

    @unittest.skipUnless(all((m[1]/'model.safetensors.index.json').is_file() for m in w.OLD.MODELS.values())
                         and (wc_dali_build.ROOT/'build.json').is_file(), 'requires pinned inputs and native build')
    def test_two_models_real_sources_and_metadata_with_pending_v2_assets_stubbed(self):
        for family, task in wc_queue.PLAN:
            assets = w.ROOT/'assets'/family
            with (self.subTest(family=family, task=task),
                  patch.object(w, 'accepted', return_value=(assets,{},{})) as dependency,
                  patch.object(w.module('finemoe'), 'verify_maps', return_value={}),
                  patch.object(w.module('promoe'), 'verify', return_value={})):
                cfg = w.configuration(family, task, 'd2')
                method = w.PREP.get(task,task)
                adapter = w.module(method)
                self.assertEqual(cfg, json.loads(json.dumps(cfg)))
                self.assertEqual(cfg['schema'], 'wildchat-only-v2')
                self.assertEqual(cfg['input_directory'], str(w.wc_data.INPUTS))
                self.assertEqual(cfg['implementation']['adapter'], adapter.__name__)
                self.assertEqual(cfg['implementation']['commit'], cfg['public_commit'])
                self.assertEqual(cfg['sources'][Path(adapter.__file__).stem], sha_file(adapter.__file__))
                self.assertEqual(cfg['sources']['wc_run'], sha_file(w.__file__))
                self.assertEqual((cfg['batch_size'], cfg['max_new_tokens']), (1,65))
                if task not in w.PREP:
                    self.assertEqual((cfg['requests'], cfg['split']), (400,'d2'))
                if task == 'dali':
                    self.assertEqual(cfg['options']['native_manifest'], wc_dali_build.verify())
                    self.assertEqual(cfg['implementation']['metadata']['backbone'], adapter.BACKBONE[family])
                    self.assertIn('wc_dali_native', cfg['sources'])
                if task in wc_queue.REQUIRES:
                    dependency.assert_called_once_with(family, wc_queue.REQUIRES[task])
                else:
                    dependency.assert_not_called()

    @unittest.skipUnless(all((m[1]/'model.safetensors.index.json').is_file() for m in w.OLD.MODELS.values())
                         and (wc_dali_build.ROOT/'build.json').is_file(), 'requires pinned inputs and native build')
    def test_d3_ten_configurations_with_pending_assets_stubbed(self):
        self.assertEqual(set(w.METHODS), {'finemoe', 'fate', 'dali', 'mixtral', 'promoe'})
        ordering = digest([row['id'] for row in w.datasets()['d3']])
        for family, cap, k, layers, experts in [('deepseek',13,6,26,64), ('qwen',24,8,40,256)]:
            stream = None
            for method in w.METHODS:
                assets = w.ROOT/'assets'/family
                with (self.subTest(family=family, method=method),
                      patch.object(w, 'accepted', return_value=(assets,{},{})),
                      patch.object(w.module('finemoe'), 'verify_maps', return_value={}),
                      patch.object(w.module('promoe'), 'verify', return_value={})):
                    cfg = w.configuration(family, method, 'd3')
                    self.assertEqual((cfg['requests'], cfg['row_order'], cfg['budget_bytes'],
                                      cfg['top_k'], cfg['batch_size'], cfg['max_new_tokens']),
                                     (1600, ordering, cap * 10**9, k, 1, 65))
                    stream = stream or cfg['input_stream']
                    self.assertEqual(stream, cfg['input_stream'])
                    self.assertEqual(cfg['implementation']['commit'], w.base.METHODS[method])
                    meta = cfg['implementation']['metadata']
                    if method == 'dali':
                        self.assertEqual((meta['window'], meta['swaps'], meta['prefetch']), (4, 8, 4))
                        self.assertIn('INT4' if family == 'deepseek' else 'INT8', meta['expert_weights'])
                        self.assertEqual((meta['calibration_batch_size'],meta['calibration_width']), (16,64))
                        self.assertEqual(meta['calibration_source_sha256'], wc_dali_build.CALIBRATION_SHA)
                        self.assertNotIn('asset_dir', cfg['options'])
                    elif method == 'fate':
                        self.assertEqual(meta['int2_rate'], 0.5 if family == 'deepseek' else 0.3)
                        self.assertEqual(meta['cache'], 'ARC')
                        self.assertEqual(cfg['options']['warmup_requests'], 3)
                    elif method == 'mixtral':
                        self.assertEqual((meta['attention_bits'],meta['routed_expert_bits'],
                                          meta['reduction'],meta['target_per_layer']), (4,2,'FP16',experts//2))
                    elif method == 'finemoe':
                        self.assertEqual((meta['map_size'],meta['prefetch_distance'],meta['layers'],
                                          meta['experts'],meta['top_k']), (1000,6,layers,experts,k))
                    else:
                        data = meta['calibration']
                        self.assertEqual((len(data['train']), len(data['validation']), data['layers'],
                                          data['experts'],data['top_k']), (45,5,layers,experts,k))
                        self.assertFalse(set(data['train']) & set(data['validation']))

    def test_reject_old_configuration_old_receipts_and_missing_v2_assets(self):
        with (TemporaryDirectory() as tmp, patch.object(w, 'ROOT', Path(tmp)/'results'),
              patch.object(w, 'EXECUTION', Path(tmp)/'wc_only_v2')):
            folder, label = w.location('deepseek','mixtral','d2')
            cfg = dict(schema=w.SCHEMA, sources={'wc_run':'updated'})
            old = Path(tmp)/'wc_only_v1/guard/attempts'/('ecf-'+label+'_old')
            atomic_json(w.ROOT/'owners'/(label+'.json'), dict(attempt=str(old)))
            atomic_json(folder/'measurement.json', {})
            with patch.object(w, 'configuration', return_value=cfg):
                for saved in (dict(schema='wildchat-only-v1'),dict(cfg,sources={'wc_run':'old'}),cfg):
                    atomic_json(folder/'config.json',saved)
                    with self.assertRaisesRegex(ValueError,'Invalid WildChat stage receipt'):
                        w.accepted('deepseek','mixtral')
            with patch.object(wc_dali_build, 'verify', return_value={}):
                for task in wc_queue.REQUIRES:
                    with self.assertRaises(FileNotFoundError):
                        w.options('qwen',task)

    def test_worker_warmup_exclusion_and_native_reverification(self):
        dataset = dict(d2=[dict(id='request',category='chat',input_ids_sha256=digest([3]))],
                       calibration=[dict(id='probe', prompt='warmup')])
        adapter = SimpleNamespace(PROMPT='unchanged')
        def run(ctx):
            self.assertEqual(ctx.history, [])
            self.assertEqual(adapter.PROMPT, 'warmup')
            self.assertEqual(ctx.options, dict(probe_id='probe',warmup_requests=3,warmup_preserves_arc=True))
            ctx.emit(ctx.rows[0], dict(generated_ids=[9], model_input_sha256=digest([3]), decode_steps=0,
                                       stop_reason='eos', **timing(0,100,100,102,1)))
            return dict(warmup=dict(probe_id='probe',requests=3,preserves_arc=True,excluded_from_metrics=True))
        adapter.run = Mock(side_effect=run)
        with (TemporaryDirectory() as tmp, patch.object(w,'module',return_value=adapter),
              patch.object(w,'datasets',return_value=dataset), patch.object(w,'status'),
              patch.object(w,'tokens',return_value={'request':digest([3])})):
            cfg = dict(family='deepseek',task='fate',method='fate',split='d2',requests=1,model_directory=tmp,
                       budget_bytes=13*10**9, options=w.options('deepseek','fate'))
            job = dict(binding='binding',attempt_nonce='nonce',stage='stage')
            w.process(cfg,job,Path(tmp),None)
            self.assertEqual(adapter.PROMPT,'unchanged')
            row, = read_json(Path(tmp)/'metrics.json')
            self.assertEqual((row['id'],row['output_sha256']), ('request',digest([9])))
            self.assertNotIn('generated_ids',row)
            self.assertIsNone(row['tpot_ms'])
            cfg.update(task='dali',method='dali',options={'native_manifest':{'build':'old'}})
            with (patch.object(wc_dali_build,'verify',return_value={'build':'new'}),
                  self.assertRaisesRegex(ValueError,'DALI native extensions changed')):
                w.process(cfg,job,Path(tmp),None)
            adapter.run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
