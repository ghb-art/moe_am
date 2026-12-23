"""Check kernel timing against layer markers and resolve CPU tail overlap."""

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from . import deepseek_shifted_timeline as timeline
from .cache_followup_live import write_csv
from .cache_followup_queue import checked_outputs
from .common import atomic_json, read_json, sha_file
from .gap80_probe import EVENT_RESOLUTION_NS
from .residual_anchor_report import paired
from .shifted_phase_report import cpu_metrics, load
from .shifted_phase_runtime import EDITED


KERNEL_EDGES = {
    'attention': ('enter_gpu_us', 'attention_end_gpu_us'),
    'gate': ('gate_enter_gpu_us', 'gate_end_gpu_us'),
    'routed': ('routed_start_gpu_us', 'routed_end_gpu_us'),
}


def layer_rows(diag):
    rows = timeline.unpack('layers', diag['timeline']['layers'])
    return {tuple(r[:2]): dict(zip(timeline.FIELDS['layers'], r, strict=True)) for r in rows}


def kernel_evidence(items, layers):
    for role, (begin, end) in KERNEL_EDGES.items():
        by_method, valid = {}, {}
        for method, item in items.items():
            rows = {(row['step'], row['layer']): row for row in item['diagnostic']['kernels']
                    if row['role']==role}
            by_method[method] = rows
            valid[method] = {
                key for key, row in rows.items()
                if row['kernel_envelope_ns'] <= 1000*(layers[method][key][end]-layers[method][key][begin])
                + 2*EVENT_RESOLUTION_NS
            }
        common = set.intersection(*valid.values())
        for method, rows in by_method.items():
            steps = items[method]['decode_steps']
            k = [rows[key] for key in common]
            yield dict(method=method, role=role, total_rows=len(rows), valid_rows=len(valid[method]),
                       common_rows=len(common), kernel_active_ms_per_token=sum(r['active_ns'] for r in rows.values())/(steps*1e6)
                       if rows else None,
                       common_interval_us=fmean(r['kernel_envelope_ns']/1000 for r in k) if k else None,
                       common_h2d_overlap_us=fmean(r['h2d_overlap_ns']/1000 for r in k) if k and
                       all(r['h2d_overlap_ns'] is not None for r in k) else None,
                       common_lower_host_launch_gap_us=fmean(r['late_host_launch_lower_ns']/1000 for r in k)
                       if k and all(r['late_host_launch_lower_ns'] is not None for r in k) else None)


def queue_evidence(item, layers):
    diag, steps = item['diagnostic'], item['decode_steps']
    spans = defaultdict(dict)
    for tag, step, _layer, begin, end, _cpu in diag['cpu_spans']:
        if tag in ('capture_embedding', 'history_prepare', 'history_commit'):
            spans[tag][step] = begin, end
    embedding = spans['capture_embedding']
    durable = spans['history_commit']
    preparation = spans['history_prepare']
    sampled = sorted(set(durable)&set(preparation)&{s-1 for s in embedding})
    before_embed = sum(preparation[s][0] <= embedding[s+1][0] < durable[s][1] for s in sampled)
    def elapsed(layer, end, begin):
        return layers[layer][end] - layers[layer][begin]

    dense = [elapsed((s, 0), 'exit_gpu_us', 'attention_end_gpu_us') for s in range(steps)]
    entry = [elapsed((s, 0), 'enter_gpu_us', 'token_enter_gpu_us') for s in range(steps)]
    tail = [elapsed(k, 'exit_gpu_us', 'routed_end_gpu_us') for k in layers if k[1]]
    transfer = list(diag['d2h_streams'].values())
    return dict(entry_first_ms=entry[0]/1000, entry_later_ms=fmean(entry[1:])/1000,
                dense_post_attention_ms_per_token=fmean(dense)/1000,
                moe_tail_ms_per_token=sum(tail)/(steps*1000), previous_history_active_at_embedding=before_embed,
                comparable_history_boundaries=len(sampled),
                d2h_activities_per_token=sum(r[0] for r in transfer)/steps,
                d2h_activity_ms_per_token=sum(r[1] for r in transfer)/(steps*1e6),
                shared_runs_before_routed=sum(r['role']=='shared_early' for r in diag['kernels']))


def paired_timings(root, config):
    comparisons = (
        ('cache_only', 'demand', (0,)), ('input_only', 'cache_only', (0,)),
        ('score_only', 'input_only', (0,)), ('full', 'score_only', (0,)),
        *((method, 'demand', (0,)) for method in EDITED),
        *((method, 'full', (0, 1)) for method in EDITED),
    )
    for method, ref, rounds in comparisons:
        samples = []
        for i, rid in enumerate(config['ids']):
            ds = []
            for number in rounds:
                candidate, control = (read_json(root/f'timing/{number}/{arm}/{i:03d}.json') for arm in (method, ref))
                if candidate['id'] != rid or control['id'] != rid:
                    raise ValueError('Timing pair order changed')
                ds.append(candidate['decode_ms_per_token']-control['decode_ms_per_token'])
            samples.append((candidate['category'], fmean(ds)))
        yield dict(method=method, reference=ref, rounds=len(rounds),
                   faster_requests=sum(value < 0 for _, value in samples), **paired(samples, stratified=False))


def run(root):
    config = read_json(root/'config.json')
    complete = read_json(root/'complete.json')
    if not complete['passed'] or sha_file(root/'measurement.json') != complete['measurement_sha256']:
        raise ValueError('Missing sealed phase measurements')
    checked_outputs(root, complete['files'])
    kernels, queue, host = [], [], []
    for rid, episodes in load(root, 'smoke', tuple(config['methods']), config['smoke_ids']):
        all_layers = {m: layer_rows(e['diagnostic']) for m, e in episodes.items()}
        kernels.extend(dict(id=rid, **r) for r in kernel_evidence(episodes, all_layers))
        for method, item in episodes.items():
            queue.append(dict(id=rid, method=method, **queue_evidence(item, all_layers[method])))
            host.extend(dict(id=rid, method=method, **r) for r in cpu_metrics(item['diagnostic'], item['decode_steps']))
    output = root/'analysis'
    output.mkdir(exist_ok=True)
    results = {'checked_kernels': kernels, 'entry_tail_and_transfers': queue, 'host_calls': host,
               'paired_decode': list(paired_timings(root, config))}
    for name, rows in results.items():
        write_csv(output/(name+'.csv'), rows)
    atomic_json(output/'complete.json', dict(
        phase_measurement_sha256=complete['measurement_sha256'],
        source_sha256=sha_file(Path(__file__)),
        files={name+'.csv': sha_file(output/(name+'.csv')) for name in results},
        notes=['CUPTI inter-kernel envelopes exceeding their corresponding model-stream interval '
               'plus 8 microseconds are excluded from aligned gap comparisons.',
               'Active kernel time uses individual CUDA activity durations.',
               'The host launch gap is a lower bound and the two host CPU clocks do not establish GIL attribution.',
               'Decode intervals resample four complete requests after averaging their paired timing rounds.']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    run(parser.parse_args().root)
