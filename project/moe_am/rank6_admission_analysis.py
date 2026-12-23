"""Independent analysis of real, paired rank-six admission timing trials.

This uses only committed trial results and per-trial NVML samples. Simulated
cache replay is deliberately not read or pooled with the real timing data.
"""
from collections import Counter, defaultdict
from pathlib import Path
import argparse
import json
import random
import statistics

from .common import atomic_json, read_json, sha_file
from .local_single_pipeline import check_stage, check_worker_receipt, verify
from .deepseek_13gb_lru_timing_analysis_v4 import audit_memory, _quantile
from .deepseek_13gb_demand_overlap_smoke import validate_policy_counts

ROOT = Path('/opt/moe/data/results/rank6_admission_timing_v1')
STAGE = 'rank6_paired_timing'
POLICIES = ('baseline', 'skip_rank6')
STATS = ('demand_hits','demand_inflight_hits','demand_misses','prefetch_started',
         'prefetch_skipped','evictions','transfer_waits')


def _ids(value, name):
    if (not isinstance(value, (list, tuple)) or len(value) != 6 or
            any(type(x) is not int or not 0 <= x < 64 for x in value) or len(set(value)) != 6):
        raise ValueError('Expected six unique expert IDs: ' + name)
    return tuple(value)


def audit_trial(row, job):
    """Validate routing coverage, causal rank order and native-demand accounting."""
    if (row.get('job') != job or row.get('tokens_equal_saved') is not True
            or row.get('native_gate_ids_equal_saved') is not True):
        raise ValueError('Trial identity, generated Token or native Gate validation differs')
    policy = job.get('policy'); steps = row.get('decode_forwards'); tokens = row.get('generated_token_ids')
    if (policy not in POLICIES or type(steps) is not int or steps < 1
            or not isinstance(tokens, list) or len(tokens) != steps + 1
            or any(type(x) is not int or x < 0 for x in tokens)
            or not isinstance(row.get('generated_text'), str)
            or row.get('stop_reason') not in ('eos', 'max_new_tokens')):
        raise ValueError('Incomplete model output or stop reason')
    for field in ('request_wall_ns', 'prefill_ns', 'decode_ns'):
        if type(row.get(field)) is not int or row[field] <= 0:
            raise ValueError('Invalid timing metric: ' + field)
    token_rows = row.get('token_rows'); predicted = row.get('prediction_events'); overlap = row.get('overlap_events')
    if (not isinstance(token_rows, list) or len(token_rows) != steps
            or [x.get('decode_step') for x in token_rows] != list(range(steps))
            or not isinstance(predicted, list) or not isinstance(overlap, list)):
        raise ValueError('Incomplete token-level coverage')
    indexed = {}
    for event in predicted:
        if not isinstance(event, dict): raise ValueError('Malformed prediction event')
        key = (event.get('step'), event.get('layer'))
        if (type(key[0]) is not int or not 0 <= key[0] < steps or type(key[1]) is not int
                or not 2 <= key[1] <= 26 or key in indexed):
            raise ValueError('Invalid or duplicate prediction coordinate')
        indexed[key] = event
    if set(indexed) != {(s, l) for s in range(steps) for l in range(2, 27)}:
        raise ValueError('Expected 25 LocalFirst predictions for each decode')
    frequency = defaultdict(Counter); starts = skips = rank6_skips = 0
    opportunities = Counter(); prediction_overlap = 0
    for step in range(steps):
        committed = {}
        for layer in range(2, 27):
            event = indexed[(step, layer)]
            ids = _ids(event.get('predicted_ids'), 'predicted')
            native = _ids(event.get('native_ids'), 'actual Gate')
            ranked = _ids(event.get('ranked_by_past_frequency'), 'frequency rank')
            if set(ranked) != set(ids) or ranked != tuple(sorted(ids, key=lambda x: (-frequency[layer][x], x))):
                raise ValueError('Prediction ranking is not determined by completed past tokens')
            resident = event.get('already_present_or_inflight')
            if (not isinstance(resident, (list, tuple)) or len(set(resident)) != len(resident)
                    or not set(resident) <= set(ranked)):
                raise ValueError('Invalid resident/in-flight predicted expert list')
            missing = [x for x in ranked if x not in set(resident)]
            expected_rank = ranked.index(missing[0]) + 1 if missing else None
            observed_rank=event.get('selected_rank')
            if ((observed_rank is not None and type(observed_rank) is not int)
                    or observed_rank != expected_rank
                    or event.get('pre_filter_missing_expert') != (missing[0] if missing else None)):
                raise ValueError('Selected rank is not first missing predicted expert')
            if expected_rank is not None: opportunities[expected_rank] += 1
            skip = event.get('rank6_skipped')
            if type(skip) is not bool or skip != (policy == 'skip_rank6' and expected_rank == 6):
                raise ValueError('Rank-six admission decision differs')
            chosen = event.get('chosen_nonresident'); actions = event.get('actions')
            wanted = [] if skip or not missing else [missing[0]]
            if not isinstance(chosen, (list, tuple)) or list(chosen) != wanted:
                raise ValueError('Actual admission candidate differs from frozen rule')
            if not isinstance(actions, list) or len(actions) != len(wanted):
                raise ValueError('Prefetch actions do not match selected candidates')
            for action in actions:
                if (not isinstance(action, dict) or action.get('expert') != wanted[0]
                        or type(action.get('started')) is not bool
                        or action.get('status') not in ('started_not_proven_complete', 'skipped')
                        or (action['status'] == 'started_not_proven_complete') != action['started']):
                    raise ValueError('Invalid predicted prefetch action')
                starts += int(action['started']); skips += int(not action['started'])
            overlap_count=len(set(ids) & set(native))
            if type(event.get('predicted_overlap')) is not int or event['predicted_overlap']!=overlap_count:
                raise ValueError('Prediction/native Top6 overlap differs')
            rank6_skips += int(skip); prediction_overlap += overlap_count
            committed[layer] = native
        # Only publish the actual selection after the entire token is complete.
        for layer, ids in committed.items(): frequency[layer].update(ids)
    for token in token_rows:
        native = token.get('native_expert_demand', {})
        if (type(native.get('demand_hits')) is not int or type(native.get('demand_misses')) is not int
                or native['demand_hits'] + native['demand_misses'] != 26 * 6):
            raise ValueError('Per-token native demand coverage differs')
        for field in ('token_wall_ns','prediction_cpu_ready_sum_ns','prefetch_submit_sum_ns','history_commit_ns'):
            if type(token.get(field)) is not int or token[field]<0:
                raise ValueError('Missing or invalid per-token timing: '+field)
    native = row.get('decode_expert_demand', {})
    if any(type(native.get(k)) is not int or native[k] < 0 for k in STATS):
        raise ValueError('Invalid logical demand/prefetch counters')
    if native['demand_hits'] + native['demand_misses'] != steps * 26 * 6:
        raise ValueError('Total native demand coverage differs')
    if native['prefetch_started'] != starts or native['prefetch_skipped'] != skips:
        raise ValueError('Predicted prefetch actions do not match cache counters')
    if row.get('rank6_audit')!={'events':steps*25,'rank6_candidates':opportunities[6],
                                'rank6_skipped':rank6_skips}:
        raise ValueError('Rank-six worker audit does not match independent event reconstruction')
    saved = row.get('overlap_accounting', {})
    reconstructed = validate_policy_counts(1, overlap, predicted, {k: 0 for k in STATS}, native,
                                           0, saved.get('transport_started'), steps=steps)
    if reconstructed != saved:
        raise ValueError('Demand-overlap or transport accounting does not reproduce')
    return {'prediction_count': steps * 25, 'rank6_skipped': rank6_skips,
            'selected_rank_opportunities': {str(i): opportunities[i] for i in range(1, 7)},
            'prediction_native_overlap': prediction_overlap,
            'actual_demand_overlap': reconstructed['actual_demand_lookahead']}


def summarize(results, memories, ids, *, seed=17):
    expected = {(rid, round_, policy) for rid in ids for round_ in range(4) for policy in POLICIES}
    if len(ids) != 5 or len(set(ids)) != 5 or len(memories) != 40:
        raise ValueError('Expected five requests and 40 complete memory audits')
    entries = {}; diagnostics = {}
    for row in results:
        job = row['job']; key = (job['request_id'], job['round'], job['policy'])
        if key in entries: raise ValueError('Duplicate timing trial')
        diagnostics[key] = audit_trial(row, job); entries[key] = row
    if set(entries) != expected: raise ValueError('Expected exactly 5 × 4 × 2 trials')
    policies = {}
    for policy in POLICIES:
        group = [entries[(rid, r, policy)] for rid in ids for r in range(4)]
        diagnostics_group = [diagnostics[(rid, r, policy)] for rid in ids for r in range(4)]
        request = [x['request_wall_ns']/1e6 for x in group]
        token_samples=[t for item in group for t in item['token_rows']]
        policies[policy] = {'trials':20, 'request_ms_mean':statistics.mean(request),
            'request_ms_p50':_quantile(request,.5), 'request_ms_p95':_quantile(request,.95),
            'prefill_ms_mean':statistics.mean(x['prefill_ns']/1e6 for x in group),
            'decode_ms_mean':statistics.mean(x['decode_ns']/1e6 for x in group),
            'ms_per_decode_mean':statistics.mean(x['decode_ns']/1e6/x['decode_forwards'] for x in group),
            'prediction_cpu_ready_ms_per_token':statistics.mean(x['prediction_cpu_ready_sum_ns']/1e6 for x in token_samples),
            'prefetch_submission_ms_per_token':statistics.mean(x['prefetch_submit_sum_ns']/1e6 for x in token_samples),
            'history_commit_ms_per_token':statistics.mean(x['history_commit_ns']/1e6 for x in token_samples),
            'prediction_events':sum(x['prediction_count'] for x in diagnostics_group),
            'rank6_skipped':sum(x['rank6_skipped'] for x in diagnostics_group),
            'prediction_native_overlap':sum(x['prediction_native_overlap'] for x in diagnostics_group),
            'selected_rank_opportunities':{str(i):sum(x['selected_rank_opportunities'][str(i)]
                for x in diagnostics_group) for i in range(1,7)},
            'demand_hits':sum(x['decode_expert_demand']['demand_hits'] for x in group),
            'demand_inflight_hits':sum(x['decode_expert_demand']['demand_inflight_hits'] for x in group),
            'demand_misses':sum(x['decode_expert_demand']['demand_misses'] for x in group),
            'predicted_prefetch_started':sum(x['decode_expert_demand']['prefetch_started'] for x in group),
            'actual_demand_overlap_totals':{k:sum(x['actual_demand_overlap'][k] for x in diagnostics_group)
                                           for k in diagnostics_group[0]['actual_demand_overlap']}}
    per_request = []; delta_metrics = ('request_delta_ms','decode_delta_ms','demand_misses_delta',
                                       'predicted_prefetch_delta','total_loads_delta')
    for rid in ids:
        pairs=[]; frozen_output=None
        for r in range(4):
            base=entries[(rid,r,'baseline')]; exp=entries[(rid,r,'skip_rank6')]
            for item in (base,exp):
                output=(item['generated_token_ids'],item['generated_text'],item['stop_reason'],item['decode_forwards'])
                if frozen_output is None:frozen_output=output
                elif output != frozen_output:raise ValueError('A request generated different outputs across trials')
            b=base['decode_expert_demand'];e=exp['decode_expert_demand']
            pairs.append({'round':r,'request_delta_ms':(exp['request_wall_ns']-base['request_wall_ns'])/1e6,
                'decode_delta_ms':(exp['decode_ns']-base['decode_ns'])/1e6,
                'demand_misses_delta':e['demand_misses']-b['demand_misses'],
                'predicted_prefetch_delta':e['prefetch_started']-b['prefetch_started'],
                'total_loads_delta':(e['demand_misses']+e['prefetch_started'])-(b['demand_misses']+b['prefetch_started']),
                'rank6_skipped':diagnostics[(rid,r,'skip_rank6')]['rank6_skipped']})
        per_request.append({'request_id':rid,'rounds':pairs,
            **{'mean_'+name:statistics.mean(x[name] for x in pairs) for name in delta_metrics}})
    effects={}
    for i,metric in enumerate(delta_metrics):
        delta=[x['mean_'+metric] for x in per_request];rng=random.Random(seed+i)
        boot=[statistics.mean(rng.choice(delta) for _ in delta) for _ in range(2000)]
        effects[metric]={'mean':statistics.mean(delta),'paired_request_bootstrap_95':[_quantile(boot,.025),_quantile(boot,.975)]}
    coverage={'trial_count':40,'minimum_device_samples':min(x['device_sample_count'] for x in memories),
        'minimum_process_samples':min(x['process_sample_count'] for x in memories),
        'max_device_sample_gap_ms':max(x['max_device_sample_gap_ms'] for x in memories),
        'max_process_sample_gap_ms':max(x['max_process_sample_gap_ms'] for x in memories),
        'sampled_device_peak_bytes':max(x['sampled_device_peak_bytes'] for x in memories),
        'sampled_compute_process_sum_peak_bytes':max(x['sampled_compute_process_sum_peak_bytes'] for x in memories),
        'torch_peak_allocated_bytes':max(x['gpu_after']['peak_allocated'] for x in results),
        'torch_peak_reserved_bytes':max(x['gpu_after']['peak_reserved'] for x in results)}
    coverage['by_policy']={p:{'sampled_device_peak_bytes':max(m['sampled_device_peak_bytes']
        for r,m in zip(results,memories) if r['job']['policy']==p),
        'sampled_compute_process_sum_peak_bytes':max(m['sampled_compute_process_sum_peak_bytes']
        for r,m in zip(results,memories) if r['job']['policy']==p),
        'torch_peak_allocated_bytes':max(r['gpu_after']['peak_allocated'] for r in results if r['job']['policy']==p),
        'torch_peak_reserved_bytes':max(r['gpu_after']['peak_reserved'] for r in results if r['job']['policy']==p)}
        for p in POLICIES}
    return {'policies':policies,'paired_requests':per_request,'skip_minus_baseline_effects':effects,
        'bootstrap_scope':'5 paired requests; four rounds averaged within each request; 2000 resamples; conditional only',
        'interpretation':'Only paired real same-worker timing is compared; simulated results and earlier timing '
                         'are not pooled. Full request wall time is primary. Demand-inflight is not completed hit. '
                         'Instrumented component totals do not replace independently measured wall time.',
        'memory_coverage':coverage,'memory_scope':'NVML finite sampling is not an instantaneous hard limit; '
                         'visible compute-process sums are not automatically attributed to this worker.'}


def run():
    from .rank6_admission_timing import ROOT as worker_root, STAGE as worker_stage, POLICIES as worker_policies
    from .rank6_admission_timing import checked_trial, schedule, trial_key
    if Path(worker_root) != ROOT or worker_stage != STAGE or set(worker_policies) != set(POLICIES):
        raise ValueError('Unexpected frozen real-timing worker identity')
    record=read_json(ROOT/'run_config.json');verify(record,ROOT)
    if not check_stage(ROOT,STAGE,record['identity']):raise ValueError('Formal rank6 paired timing is incomplete')
    check_worker_receipt(ROOT,STAGE,record['identity'])
    summary=read_json(ROOT/STAGE/'summary.json');setup=read_json(ROOT/STAGE/'setup.json')
    if summary.get('scope_tag')!='formal_full_requests' or summary.get('trial_count')!=40:
        raise ValueError('Expected exactly 40 committed real timing trials')
    ids=[]
    for job in setup['schedule']:
        if job['request_id'] not in ids:ids.append(job['request_id'])
    jobs=schedule(ids,list(POLICIES),rounds=4,seed=17)
    if jobs!=setup['schedule']:raise ValueError('Frozen request schedule differs')
    uuid=setup['cuda_nvml_device_binding']['cuda_uuid'];results=[];memory=[]
    for job in jobs:
        folder=ROOT/STAGE/'trials'/trial_key(job);result=checked_trial(folder,record['identity'],job)
        if result is None:raise ValueError('A committed trial is missing')
        results.append(result);memory.append(audit_memory(read_json(folder/'memory_samples.json'),job,uuid))
    report=summarize(results,memory,ids);report.update(identity=record['identity'],
        timing_config_sha256=sha_file(ROOT/'run_config.json'),formal_summary_sha256=sha_file(ROOT/STAGE/'summary.json'),
        frozen_timing_source_sha256=sha_file(ROOT/'source_snapshot/moe_am/rank6_admission_timing.py'),
        per_trial_memory_audits=[{'job':job,**m} for job,m in zip(jobs,memory)])
    output=ROOT/STAGE/'independent_analysis.json'
    if output.exists() and read_json(output)!=report:raise ValueError('Existing analysis differs')
    atomic_json(output,report)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('command',choices=('run',));parser.parse_args()
    result=run();print(json.dumps({'passed':True,'trials':result['memory_coverage']['trial_count']}))


if __name__=='__main__':main()
