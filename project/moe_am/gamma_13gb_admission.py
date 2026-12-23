"""CPU-only admission audit for a strict 13,000,000,000-byte GPU experiment.

This program never imports torch, creates a CUDA context, launches a model or
changes a platform service.  It reports evidence and deliberately has no path
that grants GPU admission: new, externally enforced isolation must first be
independently verified and a new scientific run identity prepared.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess


RESULTS = Path('/opt/moe/data/results')
OUTPUT = RESULTS/'deepseek_gamma_async_13gb_v1'
GAMMA = RESULTS/'deepseek_gamma_async_system_v1'
PRIOR = RESULTS/'deepseek_13gb_native_smoke_v5'
LIMIT = 13_000_000_000


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''): h.update(block)
    return h.hexdigest()


def read_json(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file(): raise ValueError('Missing or unsafe file: '+str(path))
    with path.open(encoding='utf-8') as f: return json.load(f)


def verify_output_receipt(path, root):
    root, path = Path(root).resolve(), Path(path)
    receipt = read_json(path)
    if receipt.get('passed') is not True or not isinstance(receipt.get('outputs'), dict) or not receipt['outputs']:
        raise ValueError('Invalid or incomplete output receipt: '+str(path))
    for relative, expected in receipt['outputs'].items():
        p = root/relative
        if (Path(relative).is_absolute() or p.is_symlink() or not p.resolve().is_relative_to(root)
                or not p.is_file() or file_sha(p) != expected):
            raise ValueError('Missing, unsafe or changed output: '+str(relative))
    return {'receipt_sha256':file_sha(path), 'outputs_verified':len(receipt['outputs'])}


def memory_check(plan, *, index_bytes, arena_bytes):
    fields = ('fixed_nonrouted_bytes','per_expert_bytes','expert_slots','kv_reserve',
              'workspace_reserve','prediction_reserve','allocator_slack',
              'external_context_reserve','total_gpu_limit')
    if any(type(plan.get(k)) is not int or plan[k] < 0 for k in fields): raise ValueError('Invalid memory plan')
    if any(type(x) is not int or x < 0 for x in (index_bytes, arena_bytes)): raise ValueError('Invalid size')
    old = (plan['fixed_nonrouted_bytes'] + plan['per_expert_bytes']*plan['expert_slots']
           + plan['kv_reserve'] + plan['workspace_reserve'] + plan['prediction_reserve']
           + plan['allocator_slack'])
    known = index_bytes + arena_bytes
    # The old predictor reserve is replaced by the larger of its value and the
    # two known, distinct storages. Graphs, gate, transient and allocator effects
    # remain unaccounted for: this is a lower bound, not a safe configuration.
    revised = old - plan['prediction_reserve'] + max(plan['prediction_reserve'], known)
    allowed = plan['total_gpu_limit'] - plan['external_context_reserve']
    return {'total_gpu_limit_bytes':plan['total_gpu_limit'], 'old_allocator_limit_bytes':allowed,
            'old_planned_allocator_bytes':old, 'old_expert_slots':plan['expert_slots'],
            'old_expert_slot_payload_bytes':plan['per_expert_bytes']*plan['expert_slots'],
            'old_predictor_reserve_bytes':plan['prediction_reserve'],
            'gamma_gpu_history_index_bytes':index_bytes, 'gamma_snapshot_arena_bytes':arena_bytes,
            'predictor_minimum_known_bytes':known, 'revised_lower_bound_allocator_bytes':revised,
            'lower_bound_exceeds_old_allocator_limit_bytes':max(0,revised-allowed),
            'old_320_slots_fit_with_recorded_predictor_lower_bound':revised <= allowed,
            'limitations':'Known lower bound only. Graphs, Gate, KV variation, CUDA context and temporary peaks require separate accounting; no replacement cache size is certified.'}


def hard_limit_decision(*, controllers, mig):
    # Detecting a kernel capability or a device partition is not proof that the
    # experiment has an assigned, enforced per-process allocation envelope.
    return {'admitted':False, 'verified_process_hard_limit':False,
            'cgroup_dmem_controller_listed':'dmem' in controllers.split(), 'reported_mig_mode':mig,
            'reason':'No independently verified hard isolation covers all process GPU usage, including non-PyTorch/context/transient allocations.',
            'sampling_is_not_hard_enforcement':True,
            'unlock_conditions':[
                'Obtain independently verified enforcement or a conservative provable bound covering every experiment-related GPU allocation at all times, with total at most 13,000,000,000 bytes.',
                'Verify attribution and account for CUDA context, model, expert transfers, KV, predictor, Graph pools and transient/workspace allocations.',
                'Retain platform GPU priority and validate isolation/preemption without modifying platform services.',
                'Prepare a new source/configuration identity, then run native-output and real-model five-arm correctness smoke before measurement.'
            ]}


def command(args):
    try:
        p = subprocess.run(args, check=False, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           text=True, timeout=8)
        return {'returncode':p.returncode, 'stdout':p.stdout.strip()[:3000], 'stderr':p.stderr.strip()[:3000]}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {'returncode':None, 'stdout':'', 'stderr':type(exc).__name__+': '+str(exc)}


def read_host_evidence():
    try: controllers = Path('/sys/fs/cgroup/cgroup.controllers').read_text().strip()
    except OSError as e: controllers = ''; controller_error = str(e)
    else: controller_error = None
    # nvidia-smi is a read-only NVML query; it does not initialize a CUDA context.
    gpu = command(['nvidia-smi','--query-gpu=name,memory.total,driver_version,mig.mode.current','--format=csv,noheader'])
    memory_limits = command(['nvidia-smi','memory-limits','--help'])
    mig = gpu['stdout'].split(',')[-1].strip() if gpu['returncode'] == 0 else 'unknown'
    return {'kernel':platform.release(), 'cgroup_controllers':controllers, 'cgroup_error':controller_error,
            'nvidia_smi_query':gpu, 'nvidia_smi_memory_limits':memory_limits, 'mig_mode':mig,
            'method':'Read-only kernel/cgroup and NVML metadata; no CUDA context or model was created.'}


def prior_evidence():
    prior_receipt = PRIOR/'receipts'/'native_13gb_smoke.json'
    old_checked = verify_output_receipt(prior_receipt, PRIOR)
    old = read_json(PRIOR/'native_13gb_smoke'/'summary.json')
    if old.get('passed') is not True or old.get('identity') != read_json(prior_receipt).get('identity'):
        raise ValueError('Old 13G native receipt/summary identity differs')
    config = read_json(GAMMA/'system_config.json'); identity = config.get('identity')
    if not identity or config.get('model_revision') != '604d5664dddd88a0433dbae533b7fe9472482de0':
        raise ValueError('Prior gamma experiment identity differs')
    stages = {}
    for stage in ('fixed_gpu','full_devices','smoke','request','profile','report'):
        receipt_path = GAMMA/'receipts'/(stage+'.json'); receipt = read_json(receipt_path)
        complete_path = GAMMA/('accuracy/'+stage if stage in ('fixed_gpu','full_devices') else stage)/'complete.json'
        complete = read_json(complete_path)
        if (receipt.get('passed') is not True or receipt.get('identity') != identity
                or receipt.get('stage') != stage or receipt.get('stage_receipt_sha256') != file_sha(complete_path)
                or complete.get('passed') is not True or complete.get('identity') != identity
                or complete.get('stage') != stage):
            raise ValueError('Prior gamma stage receipt mismatch: '+stage)
        stages[stage] = {'receipt_sha256':file_sha(receipt_path), 'stage_sha256':file_sha(complete_path)}
        if stage in ('fixed_gpu','full_devices'):
            if len(complete.get('request_receipts',{})) != 50: raise ValueError('Prior accuracy coverage differs')
            summary = complete_path.parent/'summary.json'
            if file_sha(summary) != complete.get('summary_sha256'): raise ValueError('Prior accuracy summary changed')
            summary_data = read_json(summary)
            if summary_data.get('requests') != 50 or summary_data.get('events_including_first_decode') != 80000:
                raise ValueError('Prior accuracy event coverage differs')
            stages[stage]['summary_sha256'] = file_sha(summary)
    request_complete = read_json(GAMMA/'request'/'complete.json')
    attempt = Path(request_complete['attempt'])
    if attempt.is_absolute() or not (GAMMA/attempt).resolve().is_relative_to(GAMMA.resolve()): raise ValueError('Unsafe old attempt')
    setup_path = GAMMA/attempt/'setup.json'
    rel = str(setup_path.relative_to(GAMMA))
    if request_complete.get('outputs',{}).get(rel) != file_sha(setup_path): raise ValueError('Old request setup changed')
    setup = read_json(setup_path)
    return {'old_13gb':{'receipt':str(prior_receipt), **old_checked,
                        'identity':old['identity'], 'passed':old['passed'], 'allocator_cap':old['allocator_cap'],
                        'memory_plan':old['memory_plan'], 'sampled_memory':old['sampled_memory'],
                        'scope':old['memory_scope'], 'decode_steps':old['decode_steps']},
            'gamma':{'identity':identity, 'config_path':str(GAMMA/'system_config.json'),
                     'config_sha256':file_sha(GAMMA/'system_config.json'), 'stage_receipts':stages,
                     'setup_path':str(setup_path), 'setup_sha256':file_sha(setup_path),
                     'gpu_history_index_bytes':setup['gpu_history_index_bytes'],
                     'gpu_snapshot_arena_bytes':setup['gpu_snapshot_arena_bytes'],
                     'model_device_distribution':setup['device_distribution'],
                     'scope':'Verified six completed stage receipts and two 50-request summaries; not a fresh re-hash of all individual trace/event files.'}}


def write_audit(root, data, markdown):
    root = Path(root)
    if root.is_symlink(): raise ValueError('Output directory is a symlink')
    root.mkdir(parents=True, exist_ok=True)
    for path in (root/'admission_audit.json', root/'admission_audit.md'):
        if path.exists() or path.is_symlink(): raise FileExistsError('Refuse to overwrite: '+str(path))
    # Small new artifacts; no previously committed artifact is overwritten.
    for path, content in ((root/'admission_audit.json',json.dumps(data,ensure_ascii=False,indent=2)+'\n'),
                          (root/'admission_audit.md',markdown)):
        with path.open('x', encoding='utf-8') as f:
            f.write(content); f.flush(); os.fsync(f.fileno())


def run():
    from .history_v2_budget import v2_budget
    v2_budget(additional=4 << 20,limit_bytes=24 << 30)
    old,host = prior_evidence(),read_host_evidence()
    check = memory_check(old['old_13gb']['memory_plan'], index_bytes=old['gamma']['gpu_history_index_bytes'],
                         arena_bytes=old['gamma']['gpu_snapshot_arena_bytes'])
    decision = hard_limit_decision(controllers=host['cgroup_controllers'],mig=host['mig_mode'])
    data = {'created_utc':datetime.now(timezone.utc).isoformat(), 'limit_bytes':LIMIT,
            'scope':'CPU-only admission; no GPU work launched', 'source_sha256':file_sha(__file__),
            'prior':old, 'host':host, 'memory_check':check, 'decision':decision}
    md = ('# DeepSeek 13 GB 五组对照：准入审计\n\n'
          '结论：**未通过 GPU 准入**。当前没有经过独立验证的机制，将实验进程所有 GPU 占用在任意时刻严格限制在 '
          '13,000,000,000 字节以内。此审计没有启动 GPU 实验，也没有修改平台服务。\n\n'
          f"本机内核：`{host['kernel']}`；cgroup 控制器：`{host['cgroup_controllers']}`；MIG 状态：`{host['mig_mode']}`。"
          '旧 PyTorch allocator 上限加外部预留和 NVML 有限频率采样，不能证明上下文或采样间瞬时峰值满足总进程硬上限。'
          '旧 smoke 收据本身标明 `hard_process_limit=false`。\n\n'
          f"旧计划 320 个专家槽的 PyTorch 预算为 {check['old_planned_allocator_bytes']:,} 字节，"
          f"加上本轮已知 GPU 历史索引与快照所需的最低替换预算后至少 {check['revised_lower_bound_allocator_bytes']:,} 字节，"
          f"超过旧 allocator 限额 {check['old_allocator_limit_bytes']:,} 字节；Graph、Gate 和临时峰值还未计入这一最低值。"
          '因此不能直接把上一轮五组实现放进旧 320 槽方案。\n\n'
          '已核对原 13 GB smoke 输出 SHA、上一轮六项阶段收据及两项 50 请求准确率摘要 SHA。'
          '这些历史结果不可充当新一轮 13 GB 五组计时。\n\n'
          '重新解锁需要经过验证的全进程硬隔离或覆盖全部分配的保守可证明上界，随后重新核算统一五组内存、'
          '保留业务优先并运行新的真实模型正确性 smoke。详细证据和完整限制见同目录 JSON。\n')
    write_audit(OUTPUT,data,md)
    print(json.dumps({'admitted':False,'audit_json':str(OUTPUT/'admission_audit.json'),
                      'audit_md':str(OUTPUT/'admission_audit.md'),'source_sha256':file_sha(__file__)},ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('audit',)); parser.parse_args(); run()


if __name__ == '__main__': main()
