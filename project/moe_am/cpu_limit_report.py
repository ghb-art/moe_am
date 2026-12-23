"""CPU-only bounds over sealed v5/probe/DMA evidence; never runs a model."""
import csv
import math
from pathlib import Path

from .common import atomic_json, now, read_json, sha_file

SYSTEM = Path('/opt/moe/data/results/deepseek_cpu_executor_v5/system')
DMA = Path('/opt/moe/data/results/deepseek_cpu_dma_diagnostic_v1')
PROBE = Path('/opt/moe/data/results/deepseek_13gb_transfer_probe_v1')
NVIDIA = 'https://docs.nvidia.com/cuda/archive/13.0.2/cuda-c-best-practices-guide/index.html#pinned-memory'
PCISIG = 'https://pcisig.com/sites/default/files/files/PCI-SIG-Seamless_Transition_to_PCIe_5.0_in_System_Implementations_FINAL.pdf'
LINE_RATE = 16e9 * 16 * (128/130) / 8


def rate(hardware):
    if (hardware.get('name') != 'NVIDIA L20' or hardware.get('max_link_generation') != 4
            or hardware.get('max_link_width') != 16 or not hardware.get('current_generation_is_idle_sample')
            or not math.isclose(hardware.get('line_rate_bytes_per_second', 0), LINE_RATE, rel_tol=1e-12)):
        raise ValueError('Expected the explicit L20 Gen4x16 hardware snapshot')
    return LINE_RATE


def reference(byte_count, beta):
    if (isinstance(byte_count, bool) or not isinstance(byte_count, (int, float))
            or not math.isfinite(byte_count) or byte_count < 0 or not math.isfinite(beta) or beta <= 0):
        raise ValueError('Finite nonnegative actual bytes and positive bandwidth required')
    return 1000 * byte_count / beta


def relaxation(h2d, kernel, overlap):
    if any(not math.isfinite(x) or x < 0 for x in (h2d, kernel, overlap)) or overlap > min(h2d, kernel):
        raise ValueError('Invalid same-trace service/overlap intervals')
    return max(h2d, kernel), min(h2d, kernel)-overlap


def load(path, inputs):
    value = read_json(path); inputs[str(path)] = sha_file(path); return value


def sealed(root, inputs):
    c = load(root/'run_config.json', inputs); s = load(root/'report/summary.json', inputs)
    p = load(root/'report/publication.json', inputs)
    if (not s.get('passed') or not s.get('complete') or s.get('identity') != c.get('identity')
            or s.get('config_sha256') != inputs[str(root/'run_config.json')]
            or not p.get('passed') or p.get('summary_sha256') != inputs[str(root/'report/summary.json')]):
        raise ValueError('Complete config/report/publication SHA evidence required')
    for name, expected in c['sources'].items():
        path = Path('/opt/moe/project')/(name.replace('.', '/')+'.py') if name.startswith('tests.') else Path(__file__).with_name(name)
        if sha_file(path) != expected: raise ValueError('Frozen source differs: '+name)
    return c, s


def assemble(root):
    inputs = {}; hardware = load(root/'hardware.json', inputs); beta = rate(hardware)
    _, system = sealed(SYSTEM, inputs); _, diagnostic = sealed(DMA, inputs)
    if system.get('trials') != 60 or system.get('release_groups') != 12 or not diagnostic.get('profile_only'):
        raise ValueError('Verified60-trial system and separate profile-only diagnostic required')
    config = load(PROBE/'run_config.json', inputs); stage = load(PROBE/'stages/h2d_transfer_probe.json', inputs)
    receipt = load(PROBE/'receipts/h2d_transfer_probe.json', inputs)
    probe = load(PROBE/'h2d_transfer_probe/summary.json', inputs)
    if (not stage.get('passed') or not receipt.get('passed') or not probe.get('passed')
            or any(v.get('identity') != config.get('identity') for v in (stage, receipt, probe))
            or stage.get('worker_receipt_sha256') != inputs[str(PROBE/'receipts/h2d_transfer_probe.json')]
            or receipt['outputs'].get('h2d_transfer_probe/summary.json') != inputs[str(PROBE/'h2d_transfer_probe/summary.json')]):
        raise ValueError('Old pinned-probe stage/receipt/summary binding differs')
    attempt = load(Path(stage['attempt'])/'complete.json', inputs)
    if (inputs[str(Path(stage['attempt'])/'complete.json')] != stage.get('attempt_sha256')
            or not attempt.get('passed') or attempt.get('exit_code') != 0): raise ValueError('Historical probe attempt exit/SHA differs')
    if not any(v.get('uuid') == hardware.get('uuid') and str(v.get('pcie_gen_current')) == '4'
               and str(v.get('pcie_width_current')) == '16' for v in probe['memory_observations']):
        raise ValueError('Historical active Gen4x16 observation must match this UUID')
    samples = [v for v in probe['warm_summary'] if v['memory'] == 'pinned' and v['mode'] == 'one_contiguous_six']
    if len(samples) != 1 or samples[0]['samples'] != 30: raise ValueError('Pinned contiguous-six30-sample reference missing')
    empirical = samples[0]['payload_bytes']/(samples[0]['gpu_ms']['mean']/1000)
    from .cpu_iteration_analysis import load_iteration
    verified = load_iteration('v5', SYSTEM)
    if not verified.get('available') or verified['summary_sha256'] != inputs[str(SYSTEM/'report/summary.json')]:
        raise ValueError('Request CSV/raw60-event manifests differ')
    csv_path = SYSTEM/'report/by_request.csv'; inputs[str(csv_path)] = sha_file(csv_path)
    with csv_path.open(newline='') as stream: requests = list(csv.DictReader(stream))
    rows = []
    for item in requests:
        if item['arm'] not in ('demand_native', 'specialized'): continue
        for phase, bytes_key, time_key in (('decode', 'decode_h2d_bytes', 'decode_ms'), ('request', 'total_h2d_bytes', 'actual_trial_wall_ms')):
            size = float(item[bytes_key]); rows.append({'scope': 'fixed_observed_request_bytes', 'arm': item['arm'], 'request_id': item['request_id'],
                'phase': phase, 'bytes': size, 'observed_ms': float(item[time_key]), 'physical_bound_ms': reference(size, beta),
                'empirical_reference_ms': reference(size, empirical), 'conditional_work_bound_ms': None, 'additional_overlap_ceiling_ms': None})
    if len(rows) != 20: raise ValueError('Two arms x five requests x two scopes required')
    for group in diagnostic['groups']:
        trial_path = DMA/group['arm']/'timing'/group['mode']/'0'/group['request_id'].replace(':', '_')/'trial.json'
        trial = load(trial_path, inputs); directory = Path(trial['dma_capture']); a = load(directory/'activity.json', inputs)
        cap = load(directory/'capture.json', inputs)
        if (inputs[str(trial_path)] != group['trial_sha256'] or inputs[str(directory/'activity.json')] != trial['dma_activity_sha256']
                or inputs[str(directory/'capture.json')] != trial['dma_capture_sha256'] or not cap.get('prefill_gpu_drain_completed')
                or cap.get('decode_forwards_covered') != 8 or a != group['activity'] or not a.get('passed') or len(a['devices']) != 1):
            raise ValueError('Same-trace diagnostic metadata or coverage differs')
        v = a['devices'][0]; h = v['directions']['HtoD']; k = v['selected_kernels']; work, extra = relaxation(h['interval_union_ms'], k['interval_union_ms'], v['htod_selected_kernel_overlap_ms'])
        rows.append({'scope': 'eight_decode_activity_slice_only', 'arm': group['arm'], 'request_id': group['request_id'], 'phase': 'profile_only',
            'bytes': h['bytes'], 'observed_ms': v['activity_span_ms'], 'physical_bound_ms': reference(h['bytes'], beta),
            'empirical_reference_ms': reference(h['bytes'], empirical), 'conditional_work_bound_ms': work, 'additional_overlap_ceiling_ms': extra})
    return {'passed': True, 'at': now(), 'source_sha256': sha_file(__file__), 'inputs': inputs, 'hardware': hardware,
        'line_rate_bytes_per_second': beta, 'empirical_reference_bytes_per_second': empirical, 'empirical_reference_is_lower_bound': False,
        'rows': rows, 'raw_request_manifest_sha256': verified['raw_manifest_sha256'], 'tight_dag_bound_ms': None,
        'tight_dag_reason': 'Missing same-clock CPU release/ID-ready, slot/lease generations and exact compute/copy dependencies; no tight DAG solved.',
        'oracle_min_transfers': None, 'oracle_reason': 'Would change current LRU/prediction rules or reveal future truth; not implemented/measured in this round.',
        'interpretation': 'Fixed actual bytes only. PCIe encoding line-rate ceiling omits transaction overhead. Empirical old-probe reference is not a bound. Fixed-service max(H2D,kernel) relaxes all dependencies and is not achievable latency. No8-to64 extrapolation.',
        'references': {'cuda_pinned': NVIDIA, 'pcisig_gen4_rate': PCISIG}}


def report():
    from .cpu_completion_iteration import ROOT, space
    value = assemble(ROOT); space(1 << 20); out = ROOT/'limits'; out.mkdir(parents=True, exist_ok=True)
    with (out/'bounds.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(value['rows'][0])); writer.writeheader(); writer.writerows(value['rows'])
    lines = ['# 当前固定规则下的边界', '', '这是旧已封存数据的只读分析，不是v6新性能测量。物理带宽下界、经验参照与条件工作量松界分别报告。',
        f"硬件快照确认L20最大Gen4×16。单向编码后线速上界16 GT/s×16×128/130÷8={value['line_rate_bytes_per_second']/1e9:.6f} GB/s，尚未扣除包头等开销；idle Gen1不能解释已有满载搬运慢。[PCI-SIG官方说明]({PCISIG})。", '',
        f"旧pinned六连续专家复制实测约{value['empirical_reference_bytes_per_second']/1e9:.6f} GB/s，仅作经验参照，不是硬件能力上界或数学下界。Pinned及异步stream有利于传输和重叠，但不保证自动重叠。[CUDA13.0.2官方文档]({NVIDIA})。", '',
        '| 范围 | 方法 | 请求 | 实测ms | 固定字节物理下界ms | 经验参照ms | 条件工作量松界ms |', '|---|---|---|---:|---:|---:|---:|']
    for r in value['rows']:
        loose = '未测' if r['conditional_work_bound_ms'] is None else f"{r['conditional_work_bound_ms']:.3f}"
        lines.append(f"| {r['phase']} | {r['arm']} | {r['request_id']} | {r['observed_ms']:.3f} | {r['physical_bound_ms']:.3f} | {r['empirical_reference_ms']:.3f} | {loose} |")
    full = [r['physical_bound_ms'] for r in value['rows'] if r['arm'] == 'specialized' and r['phase'] == 'request']
    work = next(r['conditional_work_bound_ms'] for r in value['rows'] if r['arm'] == 'specialized' and r['phase'] == 'profile_only')
    lines += ['', f'B/线速仅约束同一批实际H2D字节的传输，不代表GPU/CPU依赖及缓存约束已消失。对后台每请求实际H2D字节计算的物理下界均值为{sum(full)/len(full)/1000:.3f}秒；这是纯搬运乐观下界，不是可达请求目标。预取时序改变实际搬运量后须重算。',
        f'8步窗口内max(H2D服务时长,kernel服务时长)为{work:.2f}ms，是固定服务时长、放松依赖的条件松界。不能把H2D与kernel相加，不能把这个窗口外推64步，也不能把无CUDA活动区间全归CPU。',
        '紧致依赖DAG与先知缓存界均未测（JSON为null并附原因）。本轮不实现Belady、完美预测或新缓存策略。']
    (out/'summary.md').write_text('\n'.join(lines)+'\n'); value['outputs'] = {p.name: sha_file(p) for p in (out/'bounds.csv', out/'summary.md')}
    atomic_json(out/'summary.json', value); return value


if __name__ == '__main__':
    import json
    print(json.dumps(report(), ensure_ascii=False))
