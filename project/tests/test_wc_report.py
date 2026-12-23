"""Temporary D1 and D2 receipts, including the normal owner, guard and file checks."""
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from moe_am import wc_data, wc_report, wc_run
from moe_am.common import digest, sha_file
from moe_am.wc_timing import timing


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, allow_nan=False))
    return sha_file(path)


class _Receipts(unittest.TestCase):
    tier = 'd2'

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.execution = self.root/'execution'
        self.configurations = {}
        self.out = self.root/'reports'/self.tier
        self.cohort = [dict(id=f'wildchat:{index:024x}', category=wc_data.TAGS[index%8],
                            input_ids_sha256=digest([index]), prompt='NEVER_EXPORT_PROMPT')
                       for index in range(wc_data.SIZES[self.tier])]
        self.tokens = {family: {r['id']:digest([family, i]) for i, r in enumerate(self.cohort)}
                       for family in wc_run.FAMILIES}
        for change in (patch.object(wc_run, 'ROOT', self.root),
                       patch.object(wc_run, 'EXECUTION', self.execution),
                       patch.object(wc_run, 'configuration', side_effect=lambda f,t,s:self.configurations[f,t,s]),
                       patch.object(wc_run, 'tokens', side_effect=self.tokens.__getitem__),
                       patch.object(wc_data, 'load', side_effect=lambda tier:{self.tier:self.cohort}[tier])):
            change.start()
            self.addCleanup(change.stop)

    def stage(self, family='deepseek', method='mixtral', edit=None, cfg_edit=None, memory_edit=None, nonce=None):
        folder, stage = wc_run.location(family, method, self.tier)
        nonce = nonce or digest(stage)[:32]
        output = folder/'attempts'/nonce
        ids = [item['id'] for item in self.cohort]
        model, _, budget, top_k, _ = wc_run.OLD.MODELS[family]
        cfg = dict(schema=wc_run.SCHEMA, family=family, task=method, split=self.tier, method=method, model=model,
                   model_index_sha256=wc_run.base.INDEX[family], dataset_manifest=wc_data.MANIFEST,
                   public_commit=wc_run.base.METHODS[method], budget_bytes=budget, top_k=top_k,
                   batch_size=1, max_new_tokens=65, requests=len(ids), row_order=digest(ids),
                   input_stream=digest([self.tokens[family][i] for i in ids]))
        cfg.update(cfg_edit or {})
        self.configurations[family,method,self.tier] = cfg
        binding = digest(cfg)
        rows = []
        for i, source in enumerate(self.cohort):
            first = (i+1)*1_000_000
            steps, span = {1:(1, 2_000_000), 2:(3, 12_000_000)}.get(i, (0, 0))
            result = dict(stop_reason='eos', decode_steps=steps, generated_ids=[7]*(steps+1),
                          model_input_sha256=self.tokens[family][source['id']],
                          diagnostics='NEVER_EXPORT_OUTPUT',
                          **timing(0, first, first+span, first+span+99, steps+1))
            row = wc_run.base.receipt(i, source, result, result['model_input_sha256'], binding, nonce)
            row['output_sha256'] = digest(row.pop('generated_ids'))
            rows.append(row)
        if edit:
            edit(rows)
        files = {'config.json':save(folder/'config.json', cfg)}
        peak = budget - 1_500_000_000 if self.tier == 'd1' else 123
        memory = dict(samples=200, max_sampled_device_used_bytes=peak) if self.tier == 'd1' else {}
        memory.update(memory_edit or {})
        for name, value in (('metrics.json', rows), ('settings.json', {}), ('memory.json', memory)):
            path = output/name
            files[str(path.relative_to(folder))] = save(path, value)
        proof = dict(attempt=nonce, stage=stage, arm=stage, round=0, policy='timing',
                     passed=True, binding=binding, peak_sample_bytes=peak, requests=len(ids), files=files)
        attempt = self.execution/'guard/attempts'/('ecf-'+stage+'_'+nonce)
        limit = wc_run.resources(family, method)['container_memory_bytes']
        save(attempt/'applied_limits.json', dict(Memory=limit, MemorySwap=limit))
        save(attempt/'kernel_limits.json', {'memory.max':str(limit)})
        save(attempt/'complete.json', dict(passed=True))
        owner = dict(attempt=str(attempt), gpu=True, proof=str(folder/'measurement.json'),
                     sha256=save(folder/'measurement.json', proof),
                     terminal_sha256=save(attempt/'terminal.json',
                                          dict(ExitCode=0, Running=False, Pid=0, OOMKilled=False)),
                     release_sha256=save(attempt/'release.json', dict(released=True, gpu_release=dict(verified=True))))
        save(self.root/'owners'/(stage+'.json'), owner)
        return output

    def read(self, filename):
        with (self.out/filename).open(newline='', encoding='utf-8') as stream:
            return list(csv.DictReader(stream))


class Reports(_Receipts):
    def test_complete_matrix_and_no_chat_text(self):
        for family in wc_run.FAMILIES:
            for method in wc_run.METHODS:
                self.stage(family, method)
        result = wc_report.build()
        self.assertEqual((result['accepted'], result['total'], result['complete']), (10, 10, True))
        self.assertEqual(len(self.read('per_request.csv')), 4000)
        self.assertEqual(len(self.read('summary.csv')), 10)
        self.assertEqual(len(self.read('category.csv')), 80)
        self.assertEqual(len({r['attempt'] for r in result['summary']}), 10)
        self.assertIn('10 / 10', (self.out/'report.md').read_text())
        self.assertEqual({p.name for p in self.out.iterdir()},
                         {'per_request.csv', 'summary.csv', 'category.csv', 'report.md'})
        for path in self.out.iterdir():
            self.assertNotIn('NEVER_EXPORT', path.read_text())

    def test_partial_and_statistics(self):
        self.stage()
        with self.assertRaisesRegex(ValueError, '10 accepted'):
            wc_report.build()
        self.assertFalse(self.out.exists())
        result = wc_report.build(partial=True)
        self.assertFalse(result['complete'])
        self.assertEqual(len(result['missing']), 9)
        row, = result['summary']
        self.assertEqual((row['requests'], row['valid_tpot'], row['decode_steps']), (400, 2, 4))
        self.assertEqual(row['generated_tokens'], 404)
        self.assertEqual(row['ttft_mean_ms'], 200.5)
        self.assertEqual(row['ttft_p50_ms'], 200.5)
        self.assertAlmostEqual(row['ttft_p95_ms'], 380.05)
        self.assertAlmostEqual(row['e2e_mean_ms'], 200.535)
        self.assertEqual(row['tpot_mean_ms'], 3)
        self.assertEqual(row['tpot_p50_ms'], 3)
        self.assertAlmostEqual(row['tpot_p95_ms'], 3.9)
        self.assertEqual(row['weighted_tpot_ms'], 3.5)
        reqs = self.read('per_request.csv')
        self.assertEqual([r['id'] for r in reqs], [r['id'] for r in self.cohort])
        self.assertEqual(reqs[0]['tpot_ms'], '')
        self.assertEqual(reqs[0]['ttft_ms'], reqs[0]['e2e_ms'])
        self.assertGreater(float(reqs[0]['request_ms']), float(reqs[0]['e2e_ms']))
        groups = self.read('category.csv')
        self.assertTrue(all(r['requests']=='50' for r in groups))
        self.assertEqual(groups[0]['valid_tpot'], '0')
        self.assertEqual(groups[0]['tpot_mean_ms'], '')
        self.assertEqual(groups[0]['weighted_tpot_ms'], '')
        self.assertEqual(float(groups[1]['tpot_p95_ms']), 2)
        self.assertIn('部分结果', (self.out/'report.md').read_text())
        self.assertEqual(wc_report.build(partial=True), result)

    def test_partial_excludes_unaccepted_hash(self):
        output = self.stage()
        (output/'metrics.json').write_text('[]')
        self.stage('qwen', 'fate')
        result = wc_report.build(partial=True)
        self.assertEqual(result['accepted'], 1)
        self.assertEqual(result['summary'][0]['family'], 'qwen')
        self.assertIn('deepseek/mixtral', result['missing'])

    def test_reject_mixed_attempt_order_inputs_and_clocks_even_with_matching_hashes(self):
        for field, invalid in (('attempt', 'other'), ('binding', digest('other')), ('index', False),
                               ('id', self.cohort[1]['id']), ('category', wc_data.TAGS[1]),
                               ('source_input_sha256', digest('wrong')), ('model_input_sha256', digest('wrong')),
                               ('output_sha256', 'malformed'), ('e2e_ns', 2), ('tpot_ms', 0),
                               ('stop_reason', 'length'), ('ttft_ms', True), ('drain_ms', -1),
                               ('decode_ms', 1), ('prefill_ms', 10)):
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.stage(edit=lambda rows: rows[0].update({field:invalid}))
                wc_report.build(partial=True)
        for edit in (lambda rows: rows.pop(), lambda rows: rows.reverse()):
            self.stage(edit=edit)
            with self.assertRaises(ValueError):
                wc_report.build(partial=True)
        self.assertFalse(self.out.exists())

    def test_reject_wrong_bound_stream_or_repeated_source_id(self):
        for key in ('input_stream', 'row_order'):
            self.stage(cfg_edit={key:digest('wrong')})
            with self.assertRaises(ValueError):
                wc_report.build(partial=True)
        self.cohort[0]['id'] = self.cohort[1]['id']
        with self.assertRaisesRegex(ValueError, '400 distinct'):
            wc_report.build(partial=True)

    def test_model_input_collision_is_rejected_even_with_distinct_source_ids(self):
        tokens = self.tokens['qwen']
        tokens[self.cohort[0]['id']] = tokens[self.cohort[1]['id']]
        self.stage('qwen', 'dali')
        with self.assertRaisesRegex(ValueError, 'input stream'):
            wc_report.build(partial=True)


class D1Reports(_Receipts):
    tier = 'd1'

    def test_full_d1_matrix_memory_and_output_statistics(self):
        for family in wc_run.FAMILIES:
            for method in wc_run.METHODS:
                self.stage(family, method)
        result = wc_report.build(tier='d1')
        self.assertEqual((result['tier'], result['accepted'], result['complete']), ('d1', 10, True))
        self.assertEqual((result['measured_requests'], result['generated_tokens']), (800, 840))
        self.assertEqual(len(self.read('summary.csv')), 10)
        self.assertEqual(len(self.read('per_request.csv')), 800)
        self.assertEqual(len(self.read('category.csv')), 80)
        self.assertEqual(len({row['attempt'] for row in result['summary']}), 10)
        for row in result['summary']:
            budget = wc_run.OLD.MODELS[row['family']][2]
            self.assertEqual(row['budget_bytes'], budget)
            self.assertEqual(row['peak_sample_bytes'], budget - 1_500_000_000)
            self.assertEqual(row['memory_samples'], 200)
            self.assertEqual((row['requests'],row['valid_tpot'],row['generated_tokens']), (80,2,84))
            self.assertEqual((row['decode_steps'],row['eos_requests']), (4,80))
            self.assertEqual(row['mean_generated_tokens'], 1.05)
            self.assertEqual(row['e2e_total_s'], 3.254)
            self.assertAlmostEqual(row['output_tokens_per_e2e_second'], 84 / 3.254)
            self.assertEqual((row['ttft_mean_ms'],row['ttft_p50_ms']), (40.5,40.5))
            self.assertAlmostEqual(row['ttft_p95_ms'], 76.05)
            self.assertEqual((row['tpot_mean_ms'],row['weighted_tpot_ms']), (3,3.5))
        categories = self.read('category.csv')
        self.assertTrue(all(r['requests']=='10' for r in categories))
        self.assertEqual(sum(int(r['generated_tokens']) for r in categories), 840)
        self.assertEqual(categories[0]['valid_tpot'], '0')
        self.assertEqual(categories[0]['tpot_mean_ms'], '')
        self.assertEqual(categories[0]['weighted_tpot_ms'], '')
        self.assertNotIn('peak_sample_bytes', categories[0])
        requests = self.read('per_request.csv')
        self.assertNotIn('peak_sample_bytes', requests[0])
        self.assertEqual(requests[0]['tpot_ms'], '')
        self.assertTrue(all([r['id'] for r in requests[i:i+80]] == [r['id'] for r in self.cohort]
                            for i in range(0, 800, 80)))
        text = (self.out/'report.md').read_text()
        for expected in ('WildChat D1', '10 / 10', '80 个独立请求', '八类各 10 个', '800 次请求',
                         '840 个 token', '11.500 / 13', '22.500 / 24', '未评估回答准确率'):
            self.assertIn(expected, text)
        for path in self.out.iterdir():
            self.assertNotIn('NEVER_EXPORT', path.read_text())
        self.assertFalse((self.root/'reports/d2').exists())

    def test_partial_cli_only_uses_accepted_d1_groups(self):
        self.stage('deepseek', 'fate')
        output = self.stage('qwen', 'dali')
        (output/'memory.json').write_text('{}')
        with self.assertRaisesRegex(ValueError, 'D1 requires all 10 accepted'):
            wc_report.build(tier='d1')
        self.assertFalse(self.out.exists())
        with patch('sys.stdout', new_callable=io.StringIO) as stream:
            wc_report.main(['--tier','d1','--partial'])
        result = json.loads(stream.getvalue())
        self.assertEqual((result['accepted'], result['total'], result['complete']), (1,10,False))
        self.assertEqual(result['measured_requests'], 80)
        self.assertEqual(len(self.read('category.csv')), 8)
        self.assertIn('qwen/dali',result['missing'])
        self.assertIn('部分结果', (self.out/'report.md').read_text())
        self.assertEqual(result, wc_report.build(tier='d1', partial=True))

    def test_reject_invalid_samples_or_peak_even_with_matching_hashes(self):
        for update in ({'samples':0}, {'samples':True}, {'max_sampled_device_used_bytes':22},
                       {'max_sampled_device_used_bytes':11_500_000_000.0}):
            self.stage(memory_edit=update)
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, 'Invalid sampled GPU memory'):
                wc_report.build(tier='d1', partial=True)
        self.assertFalse(self.out.exists())

    def test_reject_memory_modified_after_acceptance(self):
        output = self.stage()
        accepted = wc_run.accepted
        def race(*args):
            result = accepted(*args)
            (output/'memory.json').write_text('{}')
            return result
        with (patch.object(wc_run, 'accepted', side_effect=race),
              self.assertRaisesRegex(ValueError, 'memory.json changed after acceptance')):
            wc_report.build(tier='d1', partial=True)
        self.assertFalse(self.out.exists())

    def test_reject_mixed_requests_incorrect_clocks_and_wrong_generation_limit(self):
        for edit in (lambda rows: rows.pop(), lambda rows: rows.reverse(),
                     lambda rows: rows[3].update(attempt='other'), lambda rows: rows[3].update(ttft_ns=1),
                     lambda rows: rows[3].update(model_input_sha256=digest('other')),
                     lambda rows: rows[3].update(output_sha256='invalid')):
            self.stage(edit=edit)
            with self.assertRaises(ValueError):
                wc_report.build(tier='d1', partial=True)
        self.stage(cfg_edit={'max_new_tokens':64})
        with self.assertRaisesRegex(ValueError, 'Invalid D1 run'):
            wc_report.build(tier='d1', partial=True)
        self.assertFalse(self.out.exists())

    def test_reject_wrong_cohort_and_unknown_tier(self):
        with self.assertRaisesRegex(ValueError, 'd1 or d2'):
            wc_report.build(tier='d3', partial=True)
        self.cohort[0]['category'] = self.cohort[1]['category']
        with self.assertRaisesRegex(ValueError, '80 distinct D1'):
            wc_report.build(tier='d1', partial=True)
        self.cohort[0]['category'] = wc_data.TAGS[0]
        self.cohort[0]['id'] = self.cohort[1]['id']
        with self.assertRaisesRegex(ValueError, '80 distinct D1'):
            wc_report.build(tier='d1', partial=True)
        self.assertFalse(self.out.exists())

    def test_reject_reused_attempt_across_groups(self):
        first = self.stage()
        self.stage('qwen', 'dali', nonce=first.name)
        with self.assertRaisesRegex(ValueError, 'Repeated execution attempt'):
            wc_report.build(tier='d1', partial=True)
        self.assertFalse(self.out.exists())

    def test_length_limited_request_uses_all_tokens_not_drain(self):
        def one_long_request(rows):
            rows[0].update(decode_steps=64, stop_reason='max_new_tokens', output_sha256=digest([7]*65),
                           **timing(0, 1_000_000, 65_000_000, 865_000_000, 65))
        self.stage(edit=one_long_request)
        result = wc_report.build(tier='d1', partial=True)
        row, = result['summary']
        self.assertEqual((row['generated_tokens'], row['decode_steps'], row['valid_tpot']), (148,68,3))
        self.assertEqual(row['eos_requests'], 79)
        self.assertAlmostEqual(row['weighted_tpot_ms'], 78 / 68)
        self.assertAlmostEqual(row['e2e_total_s'], 3.318)
        self.assertAlmostEqual(row['output_tokens_per_e2e_second'], 148 / 3.318)
        self.assertEqual(self.read('per_request.csv')[0]['generated_tokens'], '65')


@unittest.skipUnless((wc_data.INPUTS/'d1.jsonl').is_file(), 'requires frozen WildChat D1 inputs')
class FrozenD1(unittest.TestCase):
    def test_frozen_cohort_and_model_inputs_in_an_empty_results_directory(self):
        rows = wc_data.load('d1')
        self.assertEqual(digest([r['id'] for r in rows]),
                         '54b2a0732b86862899c71e4d834f934527955b1228ceb8029ae4c5402dc6d6ae')
        expected = {'deepseek':'05a20a24911210d16f572c4d804720af521241152bbe2e3532395535cebe5332',
                    'qwen':'e7c429f4e576ab5bbd1837a9831926845c8ad646f512302fb23ceee581721a40'}
        for family in wc_run.FAMILIES:
            tokens = wc_run.tokens(family)
            inputs = [tokens[r['id']] for r in rows]
            self.assertEqual(len(set(inputs)), 80)
            self.assertEqual(digest(inputs), expected[family])
        with TemporaryDirectory() as tmp, patch.object(wc_run, 'ROOT', Path(tmp)):
            result = wc_report.build(tier='d1', partial=True)
            self.assertEqual((result['accepted'], result['total'], result['summary']), (0,10,[]))
            out = Path(tmp)/'reports/d1'
            for filename in ('category.csv', 'per_request.csv', 'summary.csv'):
                self.assertEqual(len((out/filename).read_text().splitlines()), 1)
            self.assertIn('0 / 10', (out/'report.md').read_text())


if __name__ == '__main__':
    unittest.main()
