"""Matched full-request pilot for delaying the 6544 actor wake until dense FFN input."""
import argparse
from contextlib import ExitStack, contextmanager
from csv import DictWriter
import fcntl
from pathlib import Path
import shlex
import shutil
from statistics import fmean

from paper80_v2.resident import _derive
from . import projected_cause as previous, paired_residual_6788 as measured
from .cache_followup_live import require
from .cache_followup_queue import stage_attempt, checked_outputs
from .common import atomic_json, digest, read_json, sha_file
from .warm_block_layer_probe import Probe

ROOT = previous.ROOT.with_name('deepseek_projected_group_entry_pilot_v1')
EXECUTION = previous.EXECUTION.with_name(ROOT.name)
ENTRY = 'moe_am.projected_group_pilot'
UNIT = 'moe-projected-group-entry-20261126-v1'
FILES = ('projected_group_pilot.py', 'projected_defer_begin.py')
METHODS = ('lru', 'new6544', 'deferred_begin')
ORDERS = (METHODS, METHODS[::-1], (METHODS[1], METHODS[2], METHODS[0]))
publish = _derive(measured.retained.publish, (), ROOT=ROOT)
budget = _derive(previous.previous.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)


def command():
    return [f'--unit={UNIT}' if x.startswith('--unit=') else ENTRY if x == previous.ENTRY else x for x in previous.launch_command()]


@contextmanager
def opening(ctx):
    """Use the same root marker and physical dense boundaries; resolve on request completion."""
    probe = Probe(ctx, False)
    block, _, ffn, _ = ctx.modules[0]
    with ExitStack() as stack:
        stack.callback(ctx.model.register_forward_pre_hook(probe.root_enter, prepend=True, with_kwargs=True).remove)
        stack.callback(ctx.model.register_forward_hook(probe.root_exit).remove)
        stack.callback(block.register_forward_pre_hook(probe.hook(0, 'enter'), prepend=True).remove)
        stack.callback(ffn.register_forward_hook(probe.hook(0, 'ffn_end'), prepend=True).remove)
        yield probe


def execute(ctx, arm, args, *, active, **options):
    from . import projected_defer_begin
    label = active['method']
    with ExitStack() as stack:
        defer = stack.enter_context(projected_defer_begin.installed()) if label == 'deferred_begin' else None
        probe = stack.enter_context(opening(ctx)) if active.get('opening') else None
        mapped = dict(active, method='new6544') if defer is not None else active
        result = measured.execute_request(ctx, arm, args, active=mapped, **options)
    steps = result['decode_steps']
    if defer is not None:
        require(defer.paired_tokens == steps, 'Deferred begin failed to cover every real token')
    if probe is not None:
        require(probe.calls == steps+1 and len(probe.layers) == steps, 'Incomplete opening probe')
        result['_opening_ms'] = [[probe.tokens[t][0][0].elapsed_time(probe.layers[t,0][stage][0])
                                  for stage in ('enter', 'ffn_end')] for t in range(steps)]
    return result


def schedule(cfg, stage, _):
    return [(i,name) for i,order in enumerate(cfg['pilot_orders']) for name in order]


def validate(item, expected):
    fields = measured.NATIVE
    if item['method'] != 'lru':
        fields = (*fields, 'anchor_metadata_sha256', 'prediction_sha256')
    require(all(str(item[k]) == expected[k] for k in fields), 'Native or 6544 forecast reference changed')


def make_worker():
    def add(original, edits, **scope):
        edits = (*edits,
            ("'residual6788_' + job['attempt_nonce']", "'entrypilot_' + job['attempt_nonce']"),
            ("active['method'] in ('new6544', 'new6788') else ordinary", "active['method'] != 'lru' else ordinary"),
            ("size = PREFIX if stage == 'screen' else 80", "size = cfg['pilot_size']"),
            ("active.update(method=method, short=True, trace=False)", "active.update(method=method, short=True, trace=False, opening=False)"),
            ('                if round_no == 0:', '                if round_no < 0:'),
            ("active.update(short=False, trace=False)", "active.update(short=False, trace=False, opening=(round_no == 2))"),
            ("                    results.append(item)\n                    del result", "                    if active['opening']:\n                        name = f'opening{index}.json'\n                        atomic_json(folder/name, result.pop('_opening_ms'))\n                        files[name] = sha_file(folder/name)\n                    results.append(item)\n                    del result"),
        )
        scope.update(ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, schedule=schedule,
                     compare_formal=validate, execute_request=execute)
        return _derive(original, edits, **scope)
    def wrap(original, edits, **scope):
        return _derive(original, edits, _derive=add, **scope)
    return _derive(measured.make_worker, (), _derive=wrap)()


def report(cfg):
    root = ROOT/'full'
    entries = []
    for run, method in schedule(cfg, 'full', None):
        _, rows = measured.retained.prior.read_cell(root,cfg,run,method,cfg['pilot_size'])
        for i,row in enumerate(rows):
            item = dict(method=method, run=run+1, request_id=row['id'], steps=int(row['decode_steps']),
                        decode_ms_per_token=float(row['decode_ms'])/int(row['decode_steps']), request_ms=float(row['request_ms']),
                        demand=int(row['decode_demand_copies']), prefetch=int(row['decode_prefetch_copies']),
                        token_to_dense_ms=None, token_to_dense_ffn_ms=None)
            if run == 2:
                opening_rows = read_json(root/f'r{run}'/method/f'opening{i}.json')
                require(len(opening_rows)==item['steps'], 'Missing dense observations')
                item.update(token_to_dense_ms=fmean(v[0] for v in opening_rows),token_to_dense_ffn_ms=fmean(v[1] for v in opening_rows))
            entries.append(item)
    output = ROOT/'report'
    output.mkdir(exist_ok=True)
    with (output/'requests.csv').open('w',newline='') as out:
        writer = DictWriter(out,fieldnames=list(entries[0])); writer.writeheader(); writer.writerows(entries)
    lines = ['# Token 开头后台唤醒小试', '', '相同的前两道 WildChat 请求，每组每轮预热后重置，两道之间保留缓存。两轮无探针正反序，一轮独立诊断。请求等权。', '',
             '| 方法 | 无探针 decode ms/Token | 完整请求 ms | Token 至 dense 入口 ms | Token 至 dense FFN 输出 ms |', '|---|---:|---:|---:|---:|']
    for method in METHODS:
        quiet=[r for r in entries if r['method']==method and r['run']!=3]
        diagnosed=[r for r in entries if r['method']==method and r['run']==3]
        values = [fmean(r[k] for r in group) for group,k in [(quiet,'decode_ms_per_token'),(quiet,'request_ms'),(diagnosed,'token_to_dense_ms'),(diagnosed,'token_to_dense_ffn_ms')]]
        lines.append('| '+ method +' | '+' | '.join(f'{x:.3f}' for x in values)+' |')
    lines += ['', '每次请求对照原生路由、生成及停止原因，预测组同时核对历史匹配和预测 ID 摘要。第 0 层 CUDA 标记只在独立诊断中开启。两题小试用于判断这一次改动的效果。']
    (output/'summary.md').write_text('\n'.join(lines)+'\n')
    return {n:sha_file(output/n) for n in ('summary.md','requests.csv')}


def run():
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    ROOT.mkdir(exist_ok=True); (EXECUTION/'source').mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists(): return
        try:
            require(read_json(previous.ROOT/'complete.json')['passed'], 'Missing sealed precursor')
            cfg=read_json(previous.ROOT/'config.json')
            additions={f'moe_am/{n}':sha_file(previous.PROJECT/'moe_am'/n) for n in FILES}
            cfg.update(sources={**cfg['sources'],**additions}, pilot_size=2, pilot_orders=[list(v) for v in ORDERS],
                       pilot_method='Delay only the existing begin to the first1 handoff; two identical full prompts per stream')
            path=ROOT/'config.json'
            require(not path.exists() or read_json(path)==cfg,'Pilot source identity changed')
            budget(8<<20); atomic_json(path,cfg)
            for name in FILES: shutil.copyfile(previous.PROJECT/'moe_am'/name,EXECUTION/'source'/name)
            (ROOT/'REPRODUCE.txt').write_text(shlex.join(command())+'\n')
            attempt=_derive(stage_attempt,(("'moe_am.cache_followup_live'",repr(ENTRY)),),ROOT=ROOT,EXECUTION=EXECUTION,publish=publish,budget=budget)
            out=ROOT/'full'; job=dict(stage='timing',arm='grid',policy='lru',round=0,binding=digest(cfg),experiment_stage='full',selected_optimization=None,output=str(out),config_sha256=sha_file(path))
            publish('pilot'); attempt('entry',out/'complete.json',None,gpu=True,job=job)
            require(read_json(out/'complete.json')['rows']==18,'Incomplete pilot')
            files=report(cfg); checked_outputs(ROOT/'report',files)
            atomic_json(ROOT/'complete.json',dict(passed=True,files=files,worker=sha_file(out/'complete.json'),owner=sha_file(ROOT/'owners/entry.json')))
            publish('complete')
        except BaseException as exc:
            publish('interrupted',error=repr(exc)); raise


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__); cli.add_argument('action',choices=('worker','run','status')); cli.add_argument('--job',type=Path)
    args=cli.parse_args()
    if args.action=='worker': make_worker()(args.job)
    elif args.action=='run': run()
    else:
        for p in (ROOT/'status.json',ROOT/'full/progress.json'):
            if p.exists(): print(p.read_text())
