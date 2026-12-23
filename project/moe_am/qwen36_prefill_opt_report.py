"""Verify native Qwen predictions and compare prompt latency with Mixtral Offloading."""

import csv
from datetime import datetime
from pathlib import Path
from random import Random
from statistics import fmean
from types import SimpleNamespace

from . import qwen36_prefill_opt as campaign, qwen36_residual_adapt_report as previous
from . import qwen36_wildchat_report as baseline
from .cache_followup_queue import checked_outputs
from .common import atomic_json, digest, read_json, sha_file
from .deepseek_grouped_13g import rebind


LABELS = dict(reference='原适配版', resident='驻留优先＋批量整理', direct='驻留优先＋权重直传',
              mixtral='Mixtral Offloading')
LOAD = rebind(baseline.load, base=SimpleNamespace(ROOT=campaign.ROOT))
NATIVE = ('id', 'input_ids', 'generated_ids', 'stop_reason', 'decode_steps', 'native_sha256')


def require_same(rows, reference, keys):
    for row, old in zip(rows, reference, strict=True):
        for key in keys:
            if row[key] != old[key]:
                raise ValueError(f"{row['id']}: Qwen changed {key}")


def metrics(rows, setup, proof):
    ttft = sorted(row['ttft_ms'] for row in rows)
    recall = [row['recall'] for row in rows if row.get('recall') is not None]
    exact = [row['exact'] for row in rows if row.get('exact') is not None]
    return dict(requests=len(rows), ttft_ms=fmean(ttft), ttft_p95_ms=ttft[(95*len(ttft)+99)//100-1],
                prefill_ms=fmean(row['native_prefill_ms'] for row in rows),
                decode_ms_token=sum(row['decode_ms'] for row in rows)/sum(row['decode_steps'] for row in rows),
                request_seconds=fmean(row['request_ms'] for row in rows)/1000,
                prefill_copies=fmean(row['prefill_demand_copies'] for row in rows),
                recall=fmean(recall) if recall else None, exact=fmean(exact) if exact else None,
                sampled_gpu_bytes=proof['peak_sample_bytes'], host_peak_bytes=proof.get('host_peak_bytes'),
                pinned_bytes=setup.get('host_pinned_total_bytes', setup.get('pinned_host_arenas_bytes',
                                                                          setup['pinned_staging_bytes'])),
                initialization_seconds=setup['initialized_seconds'])


def run_data(arm):
    ids = [item['id'] for item in campaign.requests(arm)]
    result = LOAD(arm, ids)
    if result is None and arm == 'confirm':
        return review_confirmation_exit(ids)
    if result is None:
        raise ValueError(f'Qwen {arm} requires an accepted process exit and GPU release')
    return result


def review_confirmation_exit(ids):
    """Review already written measurements after a zero-exit revocation warning."""
    from .gamma_async_guard import BoundContainer
    from .speculating_experts import usable

    folder = campaign.ROOT/'confirm'
    cfg_path, proof_path = folder/'config.json', folder/'timing.json'
    cfg, proof = read_json(cfg_path), read_json(proof_path)
    stamp = digest(cfg)
    if (cfg != campaign.configuration('confirm') or cfg['ids'] != ids
            or proof['passed'] is not True or proof['requests'] != len(ids)
            or proof['peak_sample_bytes'] > cfg['gpu_sample_bytes']):
        raise ValueError('A complete frozen Qwen confirmation is required')
    label = 'qw36-confirm-timing-'+stamp[:8]
    attempts = list((campaign.EXECUTION/'guard/attempts').glob('ecf-'+label+'_*'))
    if len(attempts) != 1 or not usable(attempts[0], True):
        raise ValueError('Verify the exact Qwen container exit and GPU release')
    launch_path, done_path, terminal_path, release_path = (
        attempts[0]/name for name in ('launch.json', 'complete.json', 'terminal.json', 'release.json'))
    launch, done, terminal, release = (read_json(path) for path in
                                      (launch_path, done_path, terminal_path, release_path))
    if (done['passed'] is not False or done['business_revoked'] is not True or done['failure'] is not None
            or done['exit_code'] != 0 or terminal['Status'] != 'exited'
            or release['gpu_release']['remaining_owned_gpu']
            or launch['attempt_tag'] != release['attempt_tag'] or launch['name'] != done['container']):
        raise ValueError('Unexpected Qwen confirmation exit warning')
    data = Path(proof['results'])
    nonce = data.name
    if data != folder/'attempts'/nonce:
        raise ValueError('Qwen request records are outside the bound attempt')
    job_path = campaign.EXECUTION/'jobs'/f'{label}_{nonce}.json'
    job = read_json(job_path)
    hint_path = campaign.EXECUTION/'jobs'/f'done_{nonce}.json'
    hint = read_json(hint_path)
    identity = dict(stage='timing', arm='confirm', policy='timing', round=0, binding=stamp)
    if (str(job_path) not in launch['argv'] or job['attempt_nonce'] != nonce
            or job['hint_stage'] != label or job['identity'] != digest(identity)
            or any(job[k] != v or proof[k] != v for k, v in identity.items())
            or hint['nonce'] != nonce or hint['identity'] != job['identity']
            or hint['stage'] != label or hint['resources_closed'] is not True
            or hint['completed'] != len(ids)+len(cfg['smoke'])):
        raise ValueError('The completed Qwen results do not match the launched job')
    records = [data/'timing'/f'{i+1:03d}.json' for i in range(len(ids))]
    science = [data/'setup.json', *(data/f'smoke_{i}.json' for i in range(len(cfg['smoke']))), *records]
    if (set(proof['files']) != {str(p.relative_to(folder)) for p in science}
            or max(p.stat().st_mtime for p in science) > proof_path.stat().st_mtime
            or proof_path.stat().st_mtime > datetime.fromisoformat(hint['at']).timestamp()
            or datetime.fromisoformat(hint['at']) >= datetime.fromisoformat(terminal['FinishedAt'])):
        raise ValueError('Qwen measurements must precede the resource-closed hint and exit')
    checked_outputs(folder, proof['files'])
    rows = [read_json(path) for path in records]
    if [row['id'] for row in rows] != ids:
        raise ValueError('Qwen confirmation request order changed')
    review = campaign.ROOT/'exit_review.json'
    record = dict(attempt=str(attempts[0]), container_id=done['container_id'], requests=len(ids),
                  raw_controller_warning='business_revoked', measured_before_worker_exit=True,
                  docker_state=terminal, released=release['gpu_release']['verified'],
                  sha256={str(path): sha_file(path) for path in
                          (launch_path, done_path, terminal_path, release_path, cfg_path, proof_path, job_path, hint_path)})
    if review.is_file():
        if read_json(review) != record:
            raise ValueError('Qwen confirmation exit evidence changed')
    else:
        owner = BoundContainer(launch['name'], launch['attempt_tag'])
        inspected = owner.inspect(launch['name'])
        if (inspected is None or inspected[0] != terminal
                or owner.container_id != done['container_id'] or owner.container_id != release['container_id']):
            raise ValueError('Fresh Docker state differs from the Qwen terminal receipt')
        atomic_json(review, record)
    return rows, read_json(science[0]), proof


def smoke(proof):
    folder = Path(proof['results'])
    return [read_json(folder/f'smoke_{i}.json') for i in range(2)]


def screen():
    attempts = {arm: run_data(arm) for arm in campaign.SCREEN}
    reference, _, proof = attempts['reference']
    for arm, (rows, _, check) in attempts.items():
        if arm == 'reference':
            continue
        require_same(rows, reference, (*NATIVE, 'prediction_sha256', 'layers'))
        require_same(smoke(check), smoke(proof),
                     (*NATIVE, 'prediction_sha256', 'prefill_gate_sha256', 'prefill_moe_sha256'))
    table = {arm: metrics(*result) for arm, result in attempts.items()}
    winner = min(table, key=lambda arm: table[arm]['ttft_ms'])
    result = dict(chosen=winner, methods=table, prompt_gate_and_moe_equal=True, predictions_equal=True)
    target = campaign.ROOT/'screen.json'
    campaign.budget(128 << 10)
    if target.is_file() and read_json(target) != result:
        raise ValueError('The Qwen prefill screening selection changed')
    if not target.is_file():
        atomic_json(target, result)
    print(result, flush=True)
    return result


def differences(rows, other):
    difference = [r['ttft_ms'] - s['ttft_ms'] for r, s in zip(rows, other, strict=True)]
    decode_difference = [r['decode_ms'] - s['decode_ms'] for r, s in zip(rows, other, strict=True)]
    steps = [r['decode_steps'] for r in rows]
    rng = Random(17)
    samples = [[rng.randrange(len(rows)) for _ in rows] for _ in range(2000)]
    return dict(ttft_delta=fmean(difference),
                ttft_ci95=baseline.interval(samples, lambda indices: fmean(difference[i] for i in indices)),
                decode_delta=sum(decode_difference)/sum(steps),
                decode_ci95=baseline.interval(samples, lambda ids: sum(decode_difference[i] for i in ids)/
                                              sum(steps[i] for i in ids)))


def table_rows(table):
    lines = ['| 方法 | Prefill ms | TTFT ms | TTFT P95 ms | Decode ms/Token | 请求秒 | Prefill 搬运专家/题 |',
             '|---|---:|---:|---:|---:|---:|---:|']
    for arm, item in table.items():
        lines.append(f"| {LABELS[arm]} | {item['prefill_ms']:.2f} | {item['ttft_ms']:.2f} | "
                     f"{item['ttft_p95_ms']:.2f} | {item['decode_ms_token']:.3f} | {item['request_seconds']:.3f} | "
                     f"{item['prefill_copies']:.1f} |")
    return lines


def report():
    campaign.budget(2 << 20)
    selection = read_json(campaign.ROOT/'screen.json')
    chosen = selection['chosen']
    lines = ['# Qwen3.6 Prefill 优化 · 24 GB', '',
             '全部版本使用原生 BF16 Gate、逐层残差预测和原有预取上限。'
             '驻留优先版在每层先登记全批真实需求，优先计算已驻留的专家，并滚动提交最多三名缺失专家。'
             '权重直传版在此基础上固定 Qwen 的两路 CPU 权重，prefill 从主存直接发起 H2D。'
             '专家输出按升序逐项 BF16 累加。', '',
             '## 16 题筛选', '',
             *table_rows(selection['methods']), '',
             '两条带探针的短测中，全部 40 层的 prefill Gate 和 MoE 输出逐位一致。'
             '正式筛选的生成、路由和预测 ID 一致。']
    output = dict(screen=selection, confirm=None)
    if chosen != 'reference':
        new, setup, proof = run_data('confirm')
        ids = [row['id'] for row in new]
        old, old_setup, old_proof = previous.load_adapted('adapted', ids)
        mix, mix_setup, mix_proof = baseline.load('mixtral', ids)
        require_same(new, old, (*NATIVE, 'layers', 'recall', 'exact'))
        require_same(new, mix, NATIVE)
        ref_screen = run_data('reference')[2]
        require_same(smoke(proof), smoke(ref_screen),
                     (*NATIVE, 'prediction_sha256', 'prefill_gate_sha256', 'prefill_moe_sha256'))
        if setup['slots'] != old_setup['slots']:
            raise ValueError('The prefill change must keep the same 2,400 expert slots')
        full = {'reference': metrics(old, old_setup, old_proof), chosen: metrics(new, setup, proof),
                'mixtral': metrics(mix, mix_setup, mix_proof)}
        paired = {'reference': differences(new, old), 'mixtral': differences(new, mix)}
        output.update(confirm=full, paired=paired, chosen=chosen, native_matches=len(ids),
                      prediction_metric_matches=len(ids), bootstrap_seed=17, bootstrap_repetitions=2000,
                      confirmation_config_sha256=sha_file(campaign.ROOT/'confirm/config.json'))
        lines += ['', '## 同序 80 题确认', '', *table_rows(full), '']
        for arm, values in paired.items():
            lo, hi = values['ttft_ci95']
            lines.append(f"相对{LABELS[arm]}的 TTFT 变化为 {values['ttft_delta']:+.2f} ms，"
                         f"95% 请求级配对区间 [{lo:+.2f}, {hi:+.2f}]。")
        item = full[chosen]
        lines += ['', f"Recall@8 {item['recall']:.2f}%，完整 Top-8 {item['exact']:.2f}%。"
                  f"80 题生成、路由及逐层预测统计一致。新版固定 CPU 内存约 {item['pinned_bytes']/2**30:.2f} GiB，"
                  f"初始化 {item['initialization_seconds']:.2f} 秒，"
                  f"宿主 cgroup 峰值 {item['host_peak_bytes']/2**30:.2f} GiB，"
                  f"显存采样峰值 {item['sampled_gpu_bytes']/1e9:.3f} GB。",
                  '', '80 题的两个参照来自已验收的独立时段。'
                  'Prefill 搬运按专家权重计数，直传每个专家的两路投影分开提交。']
        exit_review = campaign.ROOT/'exit_review.json'
        if exit_review.is_file():
            output['confirmation_exit_review_sha256'] = sha_file(exit_review)
            lines += ['', '80 题完整写入且 worker 确认资源关闭后，外层控制器记录许可撤销告警。'
                      '独立核对了同一容器的退出码 0、GPU 释放和全部文件摘要，保留原控制器告警。']
        detail = [dict(id=row['id'], category=row['category'], input_tokens=len(row['input_ids']),
                       old_ttft_ms=prior['ttft_ms'], new_ttft_ms=row['ttft_ms'], mixtral_ttft_ms=base['ttft_ms'],
                       old_prefill_copies=prior['prefill_demand_copies'], new_prefill_copies=row['prefill_demand_copies'],
                       mixtral_prefill_copies=base['prefill_demand_copies'])
                  for row, prior, base in zip(new, old, mix, strict=True)]
        with (campaign.ROOT/'by_request.csv').open('w', newline='', encoding='utf-8') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(detail[0]))
            writer.writeheader()
            writer.writerows(detail)
    atomic_json(campaign.ROOT/'metrics.json', output)
    path = campaign.ROOT/'summary.md'
    path.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    return path
