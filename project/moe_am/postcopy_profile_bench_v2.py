"""Same bounded three-request diagnostic, with aggregated GC telemetry.

Only new paths are written. The completed CPU profiler capability probe is
read-only reused; the failed v1 model diagnostic is retained as failure.
"""
from contextlib import contextmanager
from pathlib import Path
import ast
import inspect
import textwrap
import unittest

from .common import atomic_json, check_lease, now, read_json, sha_file
from . import postcopy_profile_bench as base

ROOT = Path('/opt/moe/data/results/deepseek_postcopy_profile_v2')
EX = Path('/opt/moe/data/execution/deepseek_postcopy_profile_v2')
ORIGINAL_ROOT = base.ROOT
BASE_CONFIG = base.config
BASE_LAUNCH = base.launch
FILES = ('moe_am/postcopy_profile_bench_v2.py', 'moe_am/prefetch_postcopy_profile_v2.py',
         'tests/test_prefetch_postcopy_profile_v2.py', 'tests/test_postcopy_profile_bench_v2.py', *base.FILES)
CPU_IDENTITIES = {
    'cpu/complete.json': '583b5946572319ae863cbf6e11fc77fccd97479dfaaf8b02dcb4755c8bf106c6',
    'phases/audit.json': '98dfa05b793b68e980d4d57697b7f7849a84f89e84d01f2ea9fafab03b9dbd86',
    'receipts/audit.json': 'df9d3eb92d731af6cb379fc6787b29dc4140b311939db254d84a5318d12690b9',
    'config.json': 'd0d88dd175b0f150d3c26e4c318977f739d36cfc82f2c5b71474d087ae8387a2',
}
require = base.require


def reused_cpu():
    from .speculating_experts import usable
    require(all(sha_file(ORIGINAL_ROOT/name) == wanted for name, wanted in CPU_IDENTITIES.items()),
            'Actual sealed CPU contract inputs changed')
    receipt = read_json(ORIGINAL_ROOT/'receipts/audit.json')
    stage = read_json(ORIGINAL_ROOT/'phases/audit.json')
    attempt = Path(receipt['attempt'])
    require(receipt['passed'] and stage['passed'] and receipt['identity'] == stage['identity']
            and receipt['output_sha256'] == CPU_IDENTITIES['phases/audit.json']
            and receipt['terminal_sha256'] == sha_file(attempt/'terminal.json')
            and receipt['release_sha256'] == sha_file(attempt/'release.json') and usable(attempt, False),
            'CPU capability must have actually exited/released normally')
    contract = read_json(ORIGINAL_ROOT/'cpu/complete.json')
    require(stage['result']['tests'] == 15 and stage['result']['profiler_contract'] == contract
            and contract['passed'] and not contract['cuda_initialized']
            and contract['all_threads_supported'] and contract['worker_capture_supported']
            and contract['worker_ATen_recorded'] and contract['worker_marker_recorded'],
            'Actual existing-thread profiler capability is missing')
    return contract


def config():
    reused_cpu()
    return BASE_CONFIG()


def worker(phase, lease):
    import torch
    torch.set_num_threads(1)
    check_lease(lease)
    cfg = config()
    contract = reused_cpu()
    if phase == 'audit':
        tests = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromNames(
            ('tests.test_prefetch_postcopy_profile_v2', 'tests.test_postcopy_profile_bench_v2')))
        require(tests.wasSuccessful() and not tests.skipped and not torch.cuda.is_initialized(),
                'New bounded-GC contracts failed or initialized CUDA')
        result = dict(passed=True, tests=tests.testsRun, cuda_initialized=False, profiler_contract=contract,
                      original_CPU_probe_reused=True, original_CPU_artifacts=CPU_IDENTITIES)
    else:
        from .prefetch_postcopy_profile_v2 import measure
        result = measure(lease, experiment=base, contract=contract)
    require(result['passed'] and config() == cfg, 'Frozen diagnostic source/result changed')
    base.budget()
    atomic_json(ROOT/'phases'/(phase+'.json'), dict(passed=True, identity=cfg['identity'], result=result, at=now()))


def adapted_launch():
    """Only change the explicit CLI worker module; all guards are retained."""
    original = textwrap.dedent(inspect.getsource(BASE_LAUNCH))
    before, after = "'moe_am.postcopy_profile_bench'", "'moe_am.postcopy_profile_bench_v2'"
    require(original.count(before) == 1, 'CLI module adaptation boundary changed')
    changed = original.replace(before, after, 1)
    require(ast.dump(ast.parse(changed.replace(after, before, 1)), include_attributes=False)
            == ast.dump(ast.parse(original), include_attributes=False), 'Diagnostic changed resource guard logic')
    namespace = dict(BASE_LAUNCH.__globals__)
    exec(compile(changed, __file__+'<same-guard-cli>', 'exec'), namespace)
    return namespace['launch']


@contextmanager
def installed():
    names = dict(ROOT=ROOT, EX=EX, FILES=FILES, config=config, worker=worker)
    previous = {name: getattr(base, name) for name in (*names, 'launch')}
    try:
        for name, value in names.items():
            setattr(base, name, value)
        base.launch = adapted_launch()
        yield
    finally:
        for name, value in previous.items():
            setattr(base, name, value)


def main():
    with installed():
        base.main()


if __name__ == '__main__':
    main()
