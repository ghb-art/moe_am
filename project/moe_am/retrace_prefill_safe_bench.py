"""Evaluate protected, residual-guided Prefill against B without altering the live 1600 run."""

from argparse import ArgumentParser
import fcntl
from pathlib import Path
from shutil import copyfile
import shlex
import subprocess
from time import sleep
from unittest.mock import patch
from uuid import uuid4

from paper80_v2.resident import _derive
from . import retrace_prefill_ablation as prior, retrace_prefill_safe as policy
from . import retrace_prefill_wildchat1600 as full
from .common import atomic_json, now, read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_prefill_safe_bench'
UNIT = 'moe-retrace-prefill-safe-20261215-v1'
ROOT = prior.ROOT.with_name('deepseek_retrace_prefill_safe_v1')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
SOURCE = prior.SOURCE
FILES = ('retrace_prefill_safe.py', 'retrace_prefill_safe_native.py',
         'retrace_prefill_safe_checks.py', Path(__file__).name)
ARMS = {'B': 'B 驻留优先和滚动加载', 'D': 'D 单位置残差预测和驻留保护'}
launch = rebind(prior.launch, ENTRY=ENTRY, UNIT=UNIT)
budget = rebind(prior.budget, ROOT=ROOT, EXECUTION=EXECUTION)
progress = rebind(prior.progress, ROOT=ROOT)
accepted = rebind(prior.accepted, ROOT=ROOT)
timings = rebind(prior.timings, accepted=accepted)
stage = rebind(full.stage, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, budget=budget, progress=progress)
wait_for_space = rebind(full.wait_for_space, ROOT=ROOT, budget=budget)
run_arm = rebind(full.run_arm, stage=stage, EXECUTION=EXECUTION, wait_for_space=wait_for_space)


class Requests(prior.Requests):
    # Keep the original A as the immutable correctness reference for both arms.
    __init__ = rebind(prior.Requests.__init__, ROOT=ROOT)
    progress = rebind(prior.Requests.progress, progress=progress)
    save = _derive(prior.Requests.save, ((
        'upstream.alpha.verify_native(result, self.reference(row))',
        "result['detail'] = stats.get('prefill_detail')\n"
        "    result['prefill_demand'] = stats['prefill_demand_copies']\n"
        "    if (self.method == 'D') != (result['detail'] is not None):\n"
        "        raise ValueError('Missing or unexpected Prefill diagnostics')\n"
        "    upstream.alpha.verify_native(result, self.reference(row))",
    ),), ROOT=ROOT)


def deep_engine(run, lifetime):
    lifetime.enter_context(patch.object(prior.upstream, 'deep_adapter', full.repaired.previous.deep_adapter))
    lifetime.enter_context(patch.object(prior.runtime, 'rolling_prompt', full.repaired.rolling_prompt))
    policy.engine(run, lifetime, budget)


def execute(action, path):
    job = read_json(path)
    if job['arm'] not in ARMS or job['phase'] not in ('screen', 'confirm'):
        raise ValueError('Unexpected Prefill worker')
    with patch.multiple(prior.queue, ENTRY=ENTRY, ROOT=ROOT, EXECUTION=EXECUTION):
        if action == 'worker':
            rebind(prior.worker, Requests=Requests)(path)
        else:
            rebind(prior.live.engine, Requests=Requests, deep_engine=deep_engine)(path)


def build():
    from .retrace_prefill_safe_checks import build_and_check
    ref = read_json(prior.ROOT / 'native.json')
    source = Path(ref['binary']).parent
    if not ref['passed'] or sha_file(source / 'build.json') != ref['build_sha256']:
        raise ValueError('The source cache differs from the accepted B/C engine')
    prior.queue.checked_outputs(source, read_json(source / 'build.json')['files'])
    parent = EXECUTION / 'native'
    parent.mkdir(exist_ok=True)
    config = read_json(prior.ROOT / 'screen/B/config.json')
    result = build_and_check(source, parent / uuid4().hex, config['author_path'])
    atomic_json(ROOT / 'native.json', dict(result, sources={name: sha_file(SOURCE / name) for name in FILES}))


def prepare():
    from .retrace_prefill_safe_checks import test_policy

    test_policy()
    wait_for_space()
    sources = dict(read_json(full.ROOT / 'schedule.json')['sources'])
    sources.update({name: sha_file(SOURCE / name) for name in FILES})
    prior.queue.checked_outputs(SOURCE, sources)
    cpu = rebind(prior.queue.stage_attempt, ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, publish=progress)
    progress('checking_cpu_contracts')
    cpu('prefill-safe-build', ROOT / 'native.json', ['python3', '-B', '-m', ENTRY, 'build'])
    native = read_json(ROOT / 'native.json')
    if not native['passed'] or native['cuda_initialized']:
        raise ValueError('CPU verification did not pass')
    prior.queue.checked_outputs(SOURCE, native['sources'])
    binary = Path(native['binary'])
    if sha_file(binary) != native['binary_sha256'] or sha_file(binary.parent / 'build.json') != native['build_sha256']:
        raise ValueError('Native Prefill build changed')
    prior.queue.checked_outputs(binary.parent, read_json(binary.parent / 'build.json')['files'])
    rows = prior.cohorts()
    controls = {}
    for phase, records in rows.items():
        original = prior.accepted(phase, 'A')
        if [x['id'] for x in original[0]] != [x['id'] for x in records]:
            raise ValueError('Different request order in the paired reference')
        controls[phase] = sha_file(prior.ROOT / phase / 'A/measurement.json')
    config, reference = prior.upstream_configuration()
    configs = {}
    for phase, arm, cfg in rebind(prior.configurations, ARMS=ARMS)(config, reference, rows, sources, binary):
        changed = arm == 'D'
        configs[phase, arm] = dict(cfg, prefill_samples=int(changed), prefill_position='last' if changed else None,
            prefill_speculation_cap=policy.MAX_COPIES if changed else 0, rolling_demand=3,
            prefill_mode=ARMS[arm], prompt_history='length bucket, protect >= 1/2 or unknown' if changed else None,
            control_sha256=controls[phase])
    prior.freeze(ROOT / 'schedule.json', dict(order=list(ARMS), sources=sources, control_sha256=controls,
        prefill_groups=config['groups'], waiting_for=str(full.ROOT / 'complete.json'),
        screen='paired 16; advance B/D to 80 only for lower mean TTFT in D', decode_unchanged=True))
    snapshot = EXECUTION / 'source'
    snapshot.mkdir(exist_ok=True)
    for name in sources:
        if not (snapshot / name).exists():
            copyfile(SOURCE / name, snapshot / name)
    prior.queue.checked_outputs(snapshot, sources)
    (ROOT / 'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
    return configs


def report(panels):
    out = ROOT / 'report'
    lines = ['# DeepSeek-V2-Lite · Prefill 驻留保护与跨层预取', '',
        '同序 WildChat、13 GB 采样上限、428 个分层槽。两组 Decode 不变。'
        'D 以提示词末位为查询，在有可用槽位的预测组复用八组残差检索与完整目标层概率。'
        '仅从过去已结束的同长度区间请求统计真实激活。单层最多启动三笔，通道同时最多一笔预取。', '',
        'TTFT 从生成开始到首个 Token 到达 CPU。TPOT 按每题首尾 Token 间隔计算。'
        '独立权重等待只取两道诊断题。每组一轮，配对区间只反映这批请求之间的变化。', '']
    for phase, panel in panels.items():
        lines += ['## ' + ('16 题筛选' if phase == 'screen' else '80 题复测'), '',
            '| 方法 | TTFT ms/题 | Prefill H2D 次/题 | 诊断等待 ms/题 | TPOT ms/Token |',
            '|---|---:|---:|---:|---:|']
        for arm, row in panel['averages'].items():
            lines.append(f"| {ARMS[arm]} | {row['ttft_ms']:.3f} | {row['prefill_weight_copies']:.2f} | "
                         f"{row['weight_wait_ms']:.3f} | {row['tpot_ms']:.3f} |")
        lines.append('')
        for metric, label in [('ttft_ms', 'TTFT 每题'), ('tpot_ms', 'TPOT 每 Token')]:
            p = panel['paired']['D-B'][metric]
            lines.append(f"{label} D 减 B 为 {p['per_request']:+.3f} ms，配对 95% 区间 "
                         f"[{p['lower95']:+.3f}, {p['upper95']:+.3f}] ms。")
        d = panel['accounting']
        lines += [f"共启动 {d['started']} 笔预测复制，真实使用 {d['used']} 笔，未使用 {d['unused']} 笔。"
                  f"换出 {d['victims']} 个驻留专家，其中 {d['reloaded']} 个在该层需重新搬回。"
                  '真实使用仅表示属于本层全提示词真实需求集合，不表示在 Gate 前已就绪。', '']
    if 'confirm' not in panels:
        lines += ['16 题只用于筛选。仅当 D 的平均 TTFT 小于 B 时才运行 80 题配对复测。', '']
    else:
        lines += ['80 题结果单独解读。未自动改变正式配置。', '']
    atomic_json(out / 'metrics.json', panels)
    tmp = out / 'summary.tmp'
    tmp.write_text('\n'.join(lines), encoding='utf-8')
    tmp.replace(out / 'summary.md')


def run():
    prior.queue.require_controller_limits()
    EXECUTION.mkdir(parents=True, exist_ok=True)
    with (EXECUTION / 'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        seal = ROOT / 'complete.json'
        if seal.exists():
            prior.queue.checked_outputs(ROOT, read_json(seal)['files'])
            return
        configs = prepare()
        progress('waiting_for_prefill_1600', cpu_passed=True)
        previous = full.ROOT / 'complete.json'
        while not previous.is_file():
            sleep(30)
        with (full.EXECUTION / 'controller.lock').open('rb') as previous_lock:
            fcntl.flock(previous_lock, fcntl.LOCK_SH)
            if (full.EXECUTION / 'gpu_inflight_or_unknown.json').exists():
                raise RuntimeError('The 1600 comparison has unverified GPU ownership')
            proof = read_json(previous)
            if not proof['passed'] or proof['requests'] != 4800:
                raise ValueError('The 1600 comparison did not complete')
            prior.queue.checked_outputs(full.ROOT, proof['files'])
        files = ['schedule.json', 'native.json', 'REPRODUCE.txt', 'report/metrics.json', 'report/summary.md']
        panels = {}
        for phase in ('screen', 'confirm'):
            data = {}
            for arm in ARMS:
                cfg = configs[phase, arm]
                folder = ROOT / phase / arm
                prior.freeze(folder / 'config.json', cfg)
                if accepted(phase, arm) is None:
                    run_arm(phase, arm, cfg)
                data[arm] = accepted(phase, arm)[0]
                files.extend((f'{phase}/{arm}/config.json', f'{phase}/{arm}/measurement.json',
                              f'owners/prefill-{phase}-{arm}.json'))
            if any(any(a[k] != b[k] for k in prior.NATIVE_FIELDS) for a, b in zip(data['B'], data['D'], strict=True)):
                raise ValueError('Decode prediction, native route or generation changed')
            panel = timings(phase, tuple(ARMS))
            panel['accounting'] = {key: sum(x['detail'].get(key, 0) for x in data['D'])
                for key in ('started', 'used', 'unused', 'victims', 'reloaded', 'entry_missing',
                            'issued_groups', 'scored_groups', 'no_victim', 'net_demand_avoided_at_same_entry')}
            panels[phase] = panel
            report(panels)
            if phase == 'screen' and panel['paired']['D-B']['ttft_ms']['per_request'] >= 0:
                break
        atomic_json(seal, dict(passed=True, phases=list(panels), files={p: sha_file(ROOT/p) for p in files}, at=now()))
        progress('complete', phases=list(panels))


if __name__ == '__main__':
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'build', 'worker', 'engine', 'status', 'audit'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'status':
        print(read_json(ROOT / 'status.json') if (ROOT / 'status.json').exists() else {'phase': 'not_started'})
    elif args.action == 'build':
        build()
    elif args.action == 'audit':
        from .retrace_prefill_safe_checks import test_policy
        test_policy()
        print(dict(policy='passed', storage=budget(full.RESERVE), command=launch()))
    elif args.action in ('worker', 'engine'):
        execute(args.action, args.job)
    else:
        try:
            run()
        except Exception as error:
            progress('interrupted', error=repr(error))
            raise
