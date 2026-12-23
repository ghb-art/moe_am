"""Test projected residual 6788, projected 6544 and ordinary demand LRU."""
import argparse
from functools import partial
from pathlib import Path
import shlex

from paper80_v2.resident import _derive

from . import paired_residual_6544 as retained, paired_residual_6788_rank as rank
from . import paired_residual_6788_runtime as runtime, warm_block_6788 as legacy
from .cache_followup_live import require
from .cache_followup_queue import checked_outputs, usable
from .common import digest, read_json, sha_file

ROOT = retained.ROOT.with_name('deepseek_wildchat_lru24g_paired_residual_6788_v1')
EXECUTION = retained.EXECUTION.with_name(ROOT.name)
BUILD = EXECUTION/'native'
UNIT = 'moe-wildchat-residual-6788-20261126-v1'
ENTRY = 'moe_am.paired_residual_6788'
METHODS = ('lru', 'new6544', 'new6788')
RUN_ORDER = ('new6788', 'new6544', 'lru')
FILES = ('paired_residual_6788.py', 'paired_residual_6788_rank.py',
         'paired_residual_6788_runtime.py', 'paired_residual_6788_report.py')
NATIVE = retained.single.NATIVE

budget = _derive(retained.budget, (), ROOT=ROOT, EXECUTION=EXECUTION)
publish = _derive(retained.publish, (), ROOT=ROOT)
schedule = _derive(retained.schedule, (), RUN_ORDER=RUN_ORDER)
accepted = _derive(retained.accepted, (('owners/paired_residual_6544.json', 'owners/paired_residual_6788.json'),),
                   ROOT=ROOT, METHODS=METHODS)


def configuration():
    ref_path = retained.ROOT/'config.json'
    ref = read_json(ref_path)
    seal = read_json(retained.ROOT/'complete.json')
    report = retained.ROOT/'report/complete.json'
    require(ref == retained.configuration() and seal['passed'] and seal['requests'] == 80
            and seal['config_sha256'] == sha_file(ref_path) and seal['report_sha256'] == sha_file(report),
            'The verified projected 6544 comparison changed')
    checked_outputs(report.parent, read_json(report)['files'])
    retained.accepted(ref)
    historic_path = legacy.ROOT/'config.json'
    historic = read_json(historic_path)
    wide_seal = read_json(legacy.ROOT/'complete.json')
    require(wide_seal['passed'] and wide_seal['config_sha256'] == sha_file(historic_path)
            and historic['order_sha256'] == ref['order_sha256']
            and historic['caps'] == list(runtime.wide.CAPS), 'The recorded 6788 strategy changed')
    checked_outputs(legacy.ROOT/'report', wide_seal['files'])
    names = [f'moe_am/{name}' for name in FILES]
    sources = {**ref['sources'], **{name: sha_file(retained.PROJECT/name) for name in names}}
    for name in ('moe_am/warm_block_6788_policy.py', 'moe_am/warm_block_wide_route.cpp'):
        require(sha_file(retained.PROJECT/name) == historic['sources'][name], 'The retained wide policy changed')
        sources[name] = historic['sources'][name]
    return dict(ref, sources=sources, new_sources=names, order=list(RUN_ORDER),
                prediction_caps=dict(new6544=ref['prediction_caps'], new6788=list(runtime.wide.CAPS)),
                projected_6544_complete_sha256=sha_file(retained.ROOT/'complete.json'),
                historic_6788_complete_sha256=sha_file(legacy.ROOT/'complete.json'),
                rank_extension='Same native unsorted Top-6; choose remaining ranks from unchanged probabilities',
                copy_diagnostic='Two eight-step smokes in the 6788 arm, outside formal timing')


def references(cfg):
    require(sha_file(retained.ROOT/'complete.json') == cfg['projected_6544_complete_sha256'],
            'Projected 6544 identity changed')
    cells = retained.accepted(read_json(retained.ROOT/'config.json'))
    short = read_json(retained.ROOT/'full/r0/new6544/diagnostic.json')
    return cells['new6544'][1], short


def compare_formal(item, ref):
    require(all(str(item[k]) == ref[k] for k in NATIVE), 'Native output changed in the wide comparison')
    if item['method'] == 'lru':
        return
    keys = ('prediction_sha256', 'anchor_metadata_sha256')
    require(all(item[k] == ref[k] for k in keys), 'Widening the offer changed the projected Top-6')
    for position in range(1, 5):
        for suffix in ('main_events', 'top6_hits', 'top6_exact'):
            field = f'h{position}_{suffix}'
            require(str(item[field]) == ref[field], 'Projected Top-6 quality was not reproduced')
        field = f'h{position}_prefix_hits'
        expected = int(ref[field])
        require(item[field] >= expected if item['method'] == 'new6788' else item[field] == expected,
                'The new offer failed to cover the original prefix')


def smoke_record(item, result, index, ref):
    method = item['method']
    value = retained.smoke_record(item, result, index, 'lru' if method == 'lru' else 'new6544', ref)
    require(value['native'] == ref[index]['native'], 'Native smoke labels changed')
    if method != 'lru':
        require(value['anchor_sha256'] == ref[index]['anchor_sha256'], 'Smoke anchor selected another row')
    if method == 'new6788':
        copies = result['_copy_probe']
        require(len(copies) == item['decode_prefetch_copies'], 'Short physical copy timeline is incomplete')
        value['copy_probe'] = copies
    return value


def execute_request(ctx, arm, args, *, active, policy, counts, demand, rows_api, **options):
    if active['method'] != 'new6788':
        return retained.execute_request(ctx, arm, args, active=active, policy=policy, counts=counts,
                                        demand=demand, rows_api=rows_api, **options)
    return runtime.execute_request(ctx, arm, args, directory=BUILD, active=active, **options)


def make_worker():
    make = _derive(retained.make_worker, (
        ("active['method']=='new6544' else ordinary", "active['method'] in ('new6544', 'new6788') else ordinary"),
        ("'residual6544_'", "'residual6788_'"),
        ('smoke_record(item, result, index, method, old_smoke)',
         'smoke_record(item, result, index, old_smoke)'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, schedule=schedule, references=references,
       compare_formal=compare_formal, smoke_record=smoke_record, execute_request=execute_request)
    return make()


def verify_rank(cfg):
    path = ROOT/'rank_contract.json'
    proof = read_json(path)
    owner = read_json(ROOT/'owners/rank_contract.json')
    require(proof['passed'] and proof['cases'] == 433 and not proof['cuda_initialized']
            and proof['binding'] == digest(cfg) and proof['build_sha256'] == sha_file(BUILD/'build.json')
            and not owner['gpu'] and owner['sha256'] == sha_file(path) and usable(Path(owner['attempt']), False),
            'Missing fixed-image rank verification')


def launch_command():
    return [f'--unit={UNIT}' if arg.startswith('--unit=') else ENTRY if arg == retained.ENTRY else arg
            for arg in retained.launch_command()]


def run():
    from .paired_residual_6788_report import report

    execute = _derive(retained.run, (
        ('    from .paired_residual_6544_report import report\n', ''),
        ('            publish(\'full\')',
         "            publish('rank_contract')\n"
         "            attempt('rank_contract', ROOT/'rank_contract.json',"
         " ['python3', '-B', '-m', ENTRY, 'contract'])\n"
         "            verify_rank(cfg)\n"
         "            publish('full')"),
        ("'paired_residual_6544'", "'paired_residual_6788'"),
        ("owners/paired_residual_6544.json", "owners/paired_residual_6788.json"),
    ), ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY, FILES=FILES, configuration=configuration,
       budget=budget, launch_command=launch_command, publish=publish, verify_rank=verify_rank,
       accepted=accepted, report=report)
    execute()


main = _derive(retained.main, (
    ("('run', 'worker', 'status')", "('run', 'contract', 'worker', 'status')"),
    ("    elif args.action == 'worker':", "    elif args.action == 'contract':\n"
     "        rank_contract()\n"
     "    elif args.action == 'worker':"),
), ROOT=ROOT, run=run, rank_contract=partial(rank.contract, BUILD, ROOT), make_worker=make_worker)


if __name__ == '__main__':
    main()
