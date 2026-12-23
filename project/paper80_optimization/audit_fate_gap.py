"""Compare the sealed 80-question local and Fate runs on the model's CPU clock.

python3 -m paper80_optimization.audit_fate_gap
"""
import gzip
import json
from statistics import fmean

from moe_am.common import atomic_json, read_json, sha_file
from moe_am.paper_wildchat_events import unpack
from moe_am.paper_wildchat_supervisor import budget
from .report import STREAMS, TEST, load, paired_system, reference


def read_request_logs(folder, summaries, commit_sha):
    block = folder / 'block-0000-0080'
    if sha_file(block/'commit.json') != commit_sha:
        raise ValueError(f'Block receipt differs for {folder}')
    files = read_json(block/'commit.json')['files']
    result = []
    for i, summary in enumerate(summaries):
        base = f'requests/{i:04d}/'
        for name in ('predictions.pwc', 'prediction_times.json.gz'):
            if sha_file(block/(base+name)) != files[base+name]:
                raise ValueError(f'Changed event record at {folder} {i}')
        rid, _, events = unpack((block/(base+'predictions.pwc')).read_bytes())
        with gzip.open(block/(base+'prediction_times.json.gz'), 'rt') as source:
            times = json.load(source)
        if rid != summary['request_id'] or len(times) != len(events) or len(times) != 26*summary['decode_steps']:
            raise ValueError(f'Event count or identity differs for {rid}')
        enqueued = {}
        queue, core, surrounding = [], [], []
        recalls, exact, first_fine = [], [], 0
        for event, (step, layer, cpu, start, pickup, ready) in zip(events, times, strict=True):
            if ((event['decode_step'],event['target_layer']) != (step,layer)
                    or (step,layer) in enqueued or not start <= pickup <= ready or not 0 <= cpu <= ready-pickup):
                raise ValueError(f'Inconsistent CPU timestamps at {rid}, {step}, {layer}')
            enqueued[step,layer] = start
            queue.append((pickup-start)/1e6)
            core.append(cpu/1e6)
            surrounding.append((ready-pickup-cpu)/1e6)
            if layer == 1 and event['candidate_source'] == 'fine':
                first_fine += 1
            if step > 0 and layer >= 2:
                recalls.append(event['recall_at_6'])
                exact.append(event['exact_match'])
        # For target l, publishing the forecast input for l+1 happens in
        # l's pre-FFN norm hook (Local) or norm output hook (Fate). Both
        # precede l's real Gate. There is no l+1 timestamp for target 26.
        margins = [(enqueued[step,layer+1]-ready)/1e6
                   for step,layer,_,_,_,ready in times if 2 <= layer <= 25]
        result.append(dict(queue_ms=fmean(queue),core_ms=fmean(core),surrounding_ms=fmean(surrounding),
                           first_layer_fine=first_fine, mean_margin_ms=fmean(margins),
                           earlier=sum(x>0 for x in margins), compared=len(margins),
                           recall_2_26=fmean(recalls),exact_2_26=fmean(exact)))
    return result


def main():
    accepted = read_json(TEST/'accepted.json')
    local_dir = STREAMS/'paper80_opt_v1_optimized'/'local'
    local = load(local_dir)
    demand, fate = reference('demand'), reference('fate')
    logs = {'optimized_local': [read_request_logs(local_dir,local,accepted['artifact']['commit_sha256'][0])],
            'fate': []}
    for i in (1,2,3):
        folder = STREAMS/f'repeat_round_{i:02d}'/'fate'
        receipt = read_json(TEST.parent/'owners'/f'repeat_r{i}_fate.json')
        logs['fate'].append(read_request_logs(folder,load(folder),receipt['artifact']['commit_sha256'][0]))
    stats = {}
    for arm, runs in logs.items():
        rows = [row for run in runs for row in run]
        part = {k: fmean(r[k] for r in rows)
                for k in ('queue_ms','core_ms','surrounding_ms','mean_margin_ms','recall_2_26','exact_2_26')}
        part.update(earlier=sum(r['earlier'] for r in rows),compared=sum(r['compared'] for r in rows),
                    earlier_request_equal=fmean(r['earlier']/r['compared'] for r in rows),
                    first_layer_fine_hits=sum(r['first_layer_fine'] for r in rows))
        stats[arm] = part
    steps = sum(row['decode_steps'] for row in local)
    lru_copies = sum(r['demand_copies_per_request'] for r in demand)
    metrics = ('request_ms','ms_per_token','demand_copies_per_request','prefetch_copies_per_request')
    report = dict(source_sha256=sha_file(__file__), acceptance_sha256=sha_file(TEST/'accepted.json'),
                  unique_requests=len(local),decode_steps=steps, rounds={'optimized_local':1,'fate':3,'demand':3},
                  lru_nonresident_visits=steps*25*6,lru_demand_copies_per_80=lru_copies,
                  timing_and_quality=stats,
                  means={name:{m:fmean(r[m] for r in rows) for m in metrics}
                         for name,rows in [('optimized_local',local),('fate',fate),('demand',demand)]},
                  optimized_minus_fate={m:paired_system(fate,local,m,block_size=1,draws=2000,seed=17)
                                        for m in ('ms_per_token','request_ms')},
                  margin_definition='CPU next-layer input publication minus current forecast CPU-ready; '
                                    'layers 2..25, all decode steps. Positive implies IDs available '
                                    'before target Gate. Does not measure H2D start, finish or GPU residency.')
    budget(32 << 10)
    atomic_json(TEST/'fate_gap_audit.json', report)
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
