import csv
from unittest import TestCase
from .test_wc_report import _Receipts
from moe_am import wc_dashboard as dash
from moe_am import wc_report


class D1Dashboard(_Receipts):
    tier = 'd1'

    def test_interactive_report(self):
        for model in ('deepseek','qwen'):
            self.stage(model)
        wc_report.build(tier=self.tier, partial=True)
        target = self.root/'comparison.html'
        dash.publish(self.out, target, self.tier)
        page = target.read_text()
        self.assertIn('WildChat D1', page)
        self.assertIn('八类各 10 题', page)
        self.assertIn('max="80"', page)
        self.assertNotIn('@@', page)
        self.assertNotIn('NEVER_EXPORT', page)
        data = dash.inputs(self.out, 'd1')
        self.assertEqual([group['peak'] for group in data['groups']], [11.5,22.5])
        self.assertEqual(len(data['questions']),80)
        self.assertEqual(data['groups'][0]['rows'][0], [1.0,None,1.0,1])
        with self.assertRaisesRegex(ValueError, 'Wrong benchmark'):
            dash.inputs(self.out, 'd2')

    def test_unpaired_hash(self):
        self.stage('deepseek')
        self.stage('qwen')
        wc_report.build(tier='d1', partial=True)
        path = self.out/'per_request.csv'
        with path.open() as src:
            data = list(csv.DictReader(src))
        data[-1]['source_input_sha256'] = '0'*64
        with path.open('w') as out:
            writer = csv.DictWriter(out, fieldnames=data[0])
            writer.writeheader()
            writer.writerows(data)
        with self.assertRaisesRegex(ValueError, 'Unpaired'):
            dash.inputs(self.out, 'd1')


class D2Dashboard(_Receipts):
    def test_legacy(self):
        self.stage()
        wc_report.build(partial=True)
        data = dash.inputs(self.out)
        self.assertEqual(len(data['questions']),400)
        self.assertNotIn('peak', data['groups'][0])


class Config(TestCase):
    def test_consistent_tiers(self):
        for key, n in wc_report.TIERS.items():
            self.assertEqual(n, wc_report.wc_data.SIZES[key])
