"""Exercise the D1 scheduler with no containers, models, or persistent state."""
from pathlib import Path
from subprocess import CompletedProcess
import tempfile
import unittest
from unittest.mock import patch

from moe_am import wc_queue as q, wc_report


class WildChatQueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for target, name, value in [
                (q.r, 'ROOT', self.root), (q.r, 'EXECUTION', self.root/'execution'),
                (q.r.OLD, 'require_controller_limits', lambda: None),
                (q.time, 'sleep', lambda _: None)]:
            ctx = patch.object(target, name, value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_plan(self):
        self.assertEqual(q.state_path('d1'), self.root/'queue-d1.json')
        self.assertEqual(q.state_path('d2'), q.STATE)
        self.assertEqual(q.PLAN[0], ('deepseek', 'mixtral'))
        self.assertEqual(q.D1_PLAN[0], ('deepseek', 'dali'))
        self.assertCountEqual(q.D1_PLAN, [(model, method) for model in ('deepseek', 'qwen')
            for method in ('maps', 'calibrate', 'dali', 'fate', 'mixtral', 'finemoe', 'promoe')])
        for model in q.r.FAMILIES:
            for method, prep in q.REQUIRES.items():
                self.assertLess(q.D1_PLAN.index((model, prep)), q.D1_PLAN.index((model, method)))
        with self.assertRaises(ValueError):
            q.state_path('d3')

    def test_queue(self):
        with patch.object(q.subprocess, 'run', return_value=CompletedProcess([], 0)) as run, \
                patch.object(wc_report, 'build', return_value={'complete':True, 'accepted':10}) as report:
            q.run('d1')
        report.assert_called_once_with(tier='d1')
        state = q.current('d1')['queue']
        self.assertEqual(state['phase'], 'complete')
        self.assertEqual(state['total_requests'], 800)
        self.assertEqual(state['measured_requests'], 800)
        self.assertEqual(state['accepted'], state['plan'])
        self.assertEqual(len(run.call_args_list), 24)
        for call in run.call_args_list:
            argv = call.args[0]
            self.assertEqual(argv[argv.index('--tier')+1], 'd1')

    def test_missing_asset(self):
        def fake(argv):
            if '--task' in argv and 'qwen' in argv:
                self.assertNotIn('promoe', argv)
                self.assertNotIn('finemoe', argv)
                if argv[argv.index('--task')+1] in q.r.PREP:
                    return CompletedProcess(argv, 1)
            return CompletedProcess(argv, 0)

        with patch.object(q.subprocess, 'run', side_effect=fake), \
                self.assertRaisesRegex(RuntimeError, 'qwen/promoe'):
            q.run('d1')
        state = q.current('d1')['queue']
        self.assertEqual(state['phase'], 'attention')
        self.assertEqual(state['measured_requests'], 640)
        self.assertIn('qwen/fate', state['accepted'])
        self.assertIn('deepseek/promoe', state['accepted'])
        self.assertEqual(state['failures']['qwen/finemoe'], 'missing verified maps')

    def test_cli(self):
        with patch.object(q.subprocess, 'run') as launch, \
                patch.object(q.sys, 'argv', ['wc_queue', 'launch', '--tier', 'd1']):
            q.main()
        self.assertEqual(launch.call_args.args[0][-4:], [q.ENTRY, 'run', '--tier', 'd1'])
        with patch.object(q, 'run') as run, patch.object(q.sys, 'argv', ['wc_queue', 'run']):
            q.main()
        run.assert_called_once_with('d2')
