"""Resolve actual model-kernel overlap on the same first WildChat prompt, eight steps."""

import argparse
from bisect import bisect_right
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path
import shlex
import shutil
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import paired67, paired67_timeline
from .cache_followup_live import require
from .cache_followup_queue import checked_outputs, stage_attempt
from .common import atomic_json, digest, now, read_json, sha_file
from .paired67_report import load_probe, interval_sum, intersection

ROOT, EXEC = paired67.ROOT, paired67.EXEC
ENTRY = 'moe_am.paired67_kernel'
UNIT = 'moe-wildchat-paired67-kernel-v1'
TOKEN_REGION = 'paired67-kernel/token/'
SHARED_REGION = 'paired67-kernel/shared/'


class KernelTrace:
    def __init__(self, probe, profiler):
        self.probe, self.profiler = probe, profiler

    def finish(self, result):
        trace = self.probe.finish(result)
        kineto = self.profiler.profiler.kineto_results
        events = kineto.events() if kineto is not None else ()
        cuda = self.probe.ctx.torch.autograd.DeviceType.CUDA
        trace['kernel'] = kernel_overlap(events, cuda, result['decode_steps'])
        return trace


@contextmanager
def capture(ctx):
    """Only this diagnostic enables Kineto and whole-token launch regions."""
    torch = ctx.torch
    scopes = {}
    with paired67_timeline.capture(ctx) as probe, ExitStack() as stack:
        def enter(*_):
            step = probe.step
            if step is not None:
                tag = torch.profiler.record_function(f'{TOKEN_REGION}{step}')
                tag.__enter__()
                scopes[step] = tag

        def leave(*_):
            step = probe.step
            if step is not None:
                scopes.pop(step).__exit__(None, None, None)

        model = ctx.model
        stack.callback(model.register_forward_pre_hook(enter).remove)
        stack.callback(model.register_forward_hook(leave, prepend=True).remove)
        shared = {id(group[2].shared_experts): l for l, group in ctx.modules.items() if l}
        old_call = torch.nn.Module._call_impl

        def call(module, *args, **kwargs):
            layer = shared.get(id(module))
            if probe.step is not None and layer is not None and 'forward' not in vars(module):
                early = 'routed_end' not in probe.layers[probe.step, layer]
                with torch.profiler.record_function(f'{SHARED_REGION}{probe.step}/{layer}/{int(early)}'):
                    return old_call(module, *args, **kwargs)
            return old_call(module, *args, **kwargs)

        stack.enter_context(patch.object(torch.nn.Module, '_call_impl', call))
        profiler = stack.enter_context(torch.profiler.profile(activities=[
            torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]))
        try:
            yield KernelTrace(probe, profiler)
            require(not scopes, 'Decode profiler regions did not close')
        finally:
            for tag in reversed(tuple(scopes.values())):
                tag.__exit__(None, None, None)


def regions(events, cuda, prefix):
    return sorted((event.start_ns(), event.end_ns(), event.start_thread_id(),
                   event.name().removeprefix(prefix)) for event in events
                  if event.device_type() != cuda and event.name().startswith(prefix))


def kernel_overlap(events, cuda, steps):
    token = regions(events, cuda, TOKEN_REGION)
    shared = regions(events, cuda, SHARED_REGION)
    reason = None
    if len(token) != steps or not token or len({r[2] for r in token}) != 1:
        reason = 'Incomplete CPU decode annotations'
    elif len(shared) != steps*26:
        reason = 'Incomplete shared expert annotations'
    if reason:
        return dict(measured=False, reason=reason)
    owner = token[0][2]
    launches, shared_launches = {}, {}
    token_starts = [r[0] for r in token]
    shared_starts = [r[0] for r in shared]
    for event in events:
        if event.device_type() == cuda or event.start_thread_id() != owner or event.correlation_id() <= 0:
            continue
        start = event.start_ns()
        t = bisect_right(token_starts, start)-1
        if t < 0 or start >= token[t][1]:
            continue
        launches[event.correlation_id()] = int(token[t][3])
        j = bisect_right(shared_starts, start)-1
        if j >= 0 and start < shared[j][1]:
            shared_launches[event.correlation_id()] = shared[j][3]

    compute, work, copies, streams = defaultdict(list), defaultdict(list), [], set()
    for event in events:
        if event.device_type() != cuda:
            continue
        row = event.start_ns(), event.end_ns()
        name = event.name()
        if row[1] <= row[0]:
            continue
        if name.startswith('Memcpy') and ('HtoD' in name or 'H2D' in name):
            copies.append(row)
        if name.startswith(('Memcpy', 'Memset')):
            continue
        correlation = event.linked_correlation_id()
        if correlation in launches:
            compute[launches[correlation]].append(row)
            streams.add((event.device_index(), event.device_resource_id()))
        if correlation in shared_launches:
            work[shared_launches[correlation]].append(row)
    if len(streams) != 1 or set(compute) != set(range(steps)) or len(work) != len(shared) or not copies:
        return dict(measured=False, reason='Incomplete kernel, shared or H2D CUPTI coverage',
                    tokens=len(compute), shared=len(work), copies=len(copies), streams=len(streams))
    rows = []
    for s in range(steps):
        windows = compute[s]
        early = [span for key, spans in work.items() if key.startswith(f'{s}/') and key.endswith('/1')
                 for span in spans]
        scope = [(min(x[0] for x in windows), max(x[1] for x in windows))]
        rows.append(dict(step=s, kernels=len(windows), model_compute_ns=interval_sum(windows),
                         expert_and_input_h2d_ns=intersection(scope, copies),
                         model_compute_h2d_overlap_ns=intersection(windows, copies),
                         early_shared_compute_ns=interval_sum(early),
                         early_shared_h2d_overlap_ns=intersection(early, copies)))
    return dict(measured=True, steps=steps, rows=rows)


def prepare_worker():
    original = paired67.worker
    import inspect
    source = inspect.getsource(original)
    start = source.index("        paired((0, 1), 'smoke')")
    end = source.index('\n    with ExitStack() as stack:', start)
    return _derive(original, (
        ('from . import paired67_timeline as timeline', 'from . import paired67_kernel as timeline'),
        ("    stage = ROOT/'run'", "    stage = ROOT/'kernel'"),
        ("'paired67_' + job['attempt_nonce']", "'paired67_kernel_' + job['attempt_nonce']"),
        ("short=phase=='smoke'", "short=True"),
        ("            scopes.enter_context(active['ids'].install_capture())",
         "            scopes.enter_context(active['ids'].install_capture())\n"
         "            if active['smoke']:\n"
         "                scopes.enter_context(patch.object(holder['compute'], 'audit', True))"),
        ("                result['_smoke'] = verify_smoke(ctx, truth, result, bitwise_equal, torch)",
         "                result['_smoke'] = verify_smoke(ctx, truth, result, bitwise_equal, torch)\n"
         "            if active['smoke']:\n"
         "                checked = holder['compute'].validate(result['decode_steps'])\n"
         "                result['_shared_bitwise'] = checked['bitwise_shared_checks']"),
        ("item.update(audited_forecasts=result.get('_smoke', 0))",
         "item.update(audited_forecasts=result.get('_smoke', 0), "
         "bitwise_shared_checks=result.get('_shared_bitwise', 0))"),
        (source[start:end],
         "        paired((0,), 'smoke')\n"
         "        holder['ctx'].cpu_history.reset_stream()\n"
         "        run_rows = paired((0,), 'diagnostic')\n"
         "        return dict(completed=len(run_rows), arm=arm)\n"),
        ("completed['completed'] == 176", "completed['completed'] == 2"),
        ('rows=176', 'rows=2'), ('completed=176', 'completed=2'),
    ))



def worker(path):
    job = read_json(path)
    require(job['profile_source_sha256'] == sha_file(__file__), 'Profiler source changed')
    prepare_worker()(path)


def command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == paired67.ENTRY else arg
            for arg in paired67.command()]


def run():
    from .paper1600_run_control import require_controller_limits

    require_controller_limits()
    parent = ROOT/'complete.json'
    cfg = read_json(ROOT/'config.json')
    result = read_json(parent)
    require(result['passed'] and result['config_sha256'] == sha_file(ROOT/'config.json'),
            'Complete and release the main experiment first')
    checked_outputs(ROOT/'report', result['files'])
    paired67.budget(12 << 20)
    proof = ROOT/'kernel/complete.json'
    invocation = ROOT/'kernel_reproduce.txt'
    invocation.write_text(shlex.join(command())+'\n', encoding='utf-8')
    shutil.copyfile(__file__, EXEC/'source/moe_am/paired67_kernel.py')
    attempt = _derive(stage_attempt, (("'moe_am.cache_followup_live'", repr(ENTRY)),),
                      ROOT=ROOT, EXECUTION=EXEC, budget=paired67.budget,
                      publish=lambda phase, **values: atomic_json(ROOT/'kernel_status.json',
                          dict(phase=phase, updated=now(), **values)))
    atomic_json(ROOT/'kernel_status.json', dict(phase='waiting_or_running', updated=now()))
    job = dict(stage='diagnostic', arm='grid', policy='lru', round=0, binding=digest(cfg),
        config_sha256=sha_file(ROOT/'config.json'), output=str(ROOT/'kernel'),
        profile_source_sha256=sha_file(__file__))
    value = attempt('paired67_kernel', proof, None, gpu=True, job=job)
    require(value['rows'] == 2, 'Incomplete kernel probes')
    results = {m: load_probe(proof.parent, 0, m)['kernel'] for m in paired67.METHODS}
    atomic_json(proof.parent/'overlap.json', dict(results=results, proof_sha256=sha_file(proof),
                                                parent_sha256=sha_file(parent)))
    combined(ROOT, results)
    atomic_json(ROOT/'kernel_status.json', dict(phase='complete', updated=now()))


def combined(root, profiles):
    from statistics import fmean
    import re
    from .paired67_report import read_csv

    base = root/'report'
    text = (base/'summary.md').read_text(encoding='utf-8')
    text = re.sub(r'优先选其槽作为受害者 [^，]+，', '',
                  text)
    text += ('\n正式轮沿用关闭逐次驱逐回调的计时设置，队列 2 的优先驱逐次数未测。'
             '晋升与超过三条后的移除由队列直接记账。\n')
    quality = [r for r in read_csv(base/'quality_by_layer.csv') if r['main']=='True']
    text += ('\n| 预测目标 | Top-6 Recall | 完整 Top-6 命中 | 预取候选覆盖真实专家 |\n'
             '|---|---:|---:|---:|\n')
    for parity, name in ((1, '近层 Top-6'), (0, '远层 Top-7')):
        subset = [r for r in quality if int(r['layer']) % 2 == parity]
        metrics = ' | '.join(f"{fmean(float(r[k]) for r in subset):.2%}"
                             for k in ('recall', 'exact', 'offer_coverage'))
        text += f'| {name} | {metrics} |\n'
    rows = read_csv(base/'phase_by_request.csv')
    paired = [r for r in rows if r['method']=='paired67' and r['group_worker_on_active_model_brackets_lower']]
    if paired:
        overlap = fmean(float(r['group_worker_on_active_model_brackets_lower']) for r in paired)
        text += (f'\n在时钟校准通过的 {len(paired)} 题中，'
                 f'后台组处理时间有 **{overlap:.2%}** 落入保守校准的 attention、Gate 与路由区间。'
                 '后台组处理包括等真实输入，模型区间也包含主线程提交间隙。\n')
    trace_files = [load_probe(root/'run', pos, 'paired67') for pos in paired67.DIAGNOSTIC]
    forecasts = [r for trace in trace_files for r in trace['forecasts']]
    copy_count = sum(len(r['started_generations']) for r in forecasts)
    not_used = sum(int(expert) not in r['actual'] for r in forecasts for expert in r['started_generations'])
    early_routed = sum(r['forced_shared'] and len(r['true_ready'])==6 for r in forecasts)
    text += (f'\n8 题诊断发起 **{copy_count:,}** 笔预取，其中 **{not_used:,}** 笔未被同一 Token、同一层的 Gate 选中。'
             f'另有 **{early_routed}** 个层步在补齐前五的同时，已经能提交全部真实路由计算。\n')
    text += '\n## 实际 CUDA kernel 与 H2D 核对\n\n'
    text += ('固定首题各 8 个真实 decode 步。CUPTI 按实际 kernel 和 H2D 区间计算交集。'
             '此短诊断保留探针成本，主性能用 80 题的无探针正式计时。\n\n')
    text += ('| 方法 | 模型 kernel ms/Token | kernel 与 H2D 交叠 ms/Token | '
             '前移共享 kernel ms/Token | 其中与 H2D 交叠 ms/Token |\n'
             '|---|---:|---:|---:|---:|\n')
    for method, name in zip(paired67.METHODS, ('按需 LRU', '双层 67'), strict=True):
        result = profiles[method]
        if result['measured']:
            rows = result['rows']
            cols = ('model_compute_ns', 'model_compute_h2d_overlap_ns',
                    'early_shared_compute_ns', 'early_shared_h2d_overlap_ns')
            values = ' | '.join(f'{fmean(r[k] for r in rows)/1e6:.3f}' for k in cols)
            text += f'| {name} | {values} |\n'
        else:
            text += f"| {name} | 未测 | 未测 | 未测 | 未测 |\n"
    for method, profile in profiles.items():
        if not profile['measured']:
            text += f"\n{method} 的实际 kernel 交叠未测，原因是 {profile['reason']}。\n"
    counts = {r['method']:int(r['bitwise_shared_checks']) for r in read_csv(root/'kernel/smoke.csv')}
    text += (f"\n新鲜短跑中，按需 LRU 和双层 67 分别核对了 **{counts['lru']}** 和 "
             f"**{counts['paired67']}** 次前移共享分支输出。已核对的 BF16 输出逐位一致。\n")
    path = base/'verified_summary.md'
    path.write_text(text, encoding='utf-8')
    atomic_json(root/'kernel/supplement.json', dict(passed=True, report_sha256=sha_file(path),
        main_report_sha256=sha_file(base/'summary.md'), profile_sha256=sha_file(root/'kernel/overlap.json')))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('run', 'worker'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.phase == 'worker':
        worker(args.job)
    else:
        run()


if __name__ == '__main__':
    main()
