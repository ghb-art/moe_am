"""Bind fixed reference worker to CPU tests and prior 80k/native smokes."""
from pathlib import Path
from .common import atomic_json, read_json, sha_file
from .local_single_projection_reference4 import PRIOR

BASE=Path('/opt/moe/data/execution/local_single_cpp_projection_smoke_v1/config.json')
TEST=Path('/opt/moe/data/execution/local_single_projection_reference4_v1/tests/complete.json')
OUTPUT=Path('/opt/moe/data/results/local_single_projection_reference4_v1')
EXECUTION=Path('/opt/moe/data/execution/local_single_projection_reference4_v1')
PREVIOUS=(
    (Path('/opt/moe/data/results/local_single_cpu_score_equivalence_v1'), 'score_buffer_equivalence',
     {'requests':50, 'events':80000, 'score_buffer_mismatches':0, 'prior_gpu_reference_mismatches':0}),
    (Path('/opt/moe/data/results/local_single_aten_router_smoke_v1'), 'aten_router_smoke',
     {'compared_events':3200, 'candidate_state_norm_logits_probability_weights_top6_mismatches':0,
      'all_native_branch_gate_and_token_checks_passed':True}),
    (Path('/opt/moe/data/results/local_single_cpp_projection_smoke_v1'), 'cpp_projection_smoke',
     {'compared_events':400, 'two_row':400, 'five_row':350, 'candidate_state_top6_mismatches':0,
      'all_native_branch_gate_and_token_checks_passed':True}),
)


def prerequisites(previous=PREVIOUS, test=TEST):
    bound=[PRIOR]
    for root, stage, expected in previous:
        cfg=read_json(root/'run_config.json'); receipt_path=root/'receipts'/f'{stage}.json'
        receipt=read_json(receipt_path); name=f'{stage}/summary.json'; summary_path=root/name
        if (receipt.get('passed') is not True or receipt.get('stage') != stage or
            receipt.get('identity') != cfg.get('identity') or
            receipt.get('outputs',{}).get(name) != sha_file(summary_path)):
            raise ValueError('Prior stage receipt/summary identity differs: '+stage)
        summary=read_json(summary_path)
        if summary.get('passed') is not True or any(summary.get(k) != v for k,v in expected.items()):
            raise ValueError('Prior evidence incomplete: '+stage)
        bound.extend((root/'run_config.json', receipt_path, summary_path))
    record=read_json(test)
    if record.get('passed') is not True or record.get('gpu_requested') is not False:
        raise ValueError('CPU contract receipt incomplete')
    sources=record.get('source_sha256')
    if not sources: raise ValueError('CPU contract sources missing')
    for name,want in sources.items():
        if sha_file(Path(name)) != want: raise ValueError('Tested source differs: '+name)
    log=Path(record['attempt'])/'worker.log'
    if sha_file(log) != record.get('worker_log_sha256'): raise ValueError('CPU test log differs')
    return bound+[test,log]


def build():
    bound=prerequisites(); cfg=read_json(BASE)
    cfg.update(output_dir=str(OUTPUT),execution_dir=str(EXECUTION),
               worker_module='moe_am.local_single_projection_reference4',
               stages=[{'name':'projection_reference4','gpu':False}],worker_options={})
    cfg['sources']=sorted(set(cfg['sources'])|{'moe_am/local_single_projection_reference4.py',
        'moe_am/local_single_projection_reference4_config.py',
        'moe_am/local_single_projection_reference4_tests.py',
        'moe_am/local_single_projection_reference4_controller.py',
        'tests/test_local_single_projection_reference4.py'})
    cfg['inputs'].update({str(path):sha_file(path) for path in bound})
    target=EXECUTION/'config.json'
    if target.exists() and read_json(target)!=cfg: raise ValueError('Existing reference configuration differs')
    atomic_json(target,cfg); return target


if __name__ == '__main__': print(build())
