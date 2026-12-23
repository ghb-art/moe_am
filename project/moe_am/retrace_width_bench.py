"""Real warmed WildChat-80 inference with fixed layers per lookup, one model at a time."""

from argparse import ArgumentParser
from collections import Counter
import fcntl
import json
from math import isfinite
from pathlib import Path
import shlex
from shutil import copyfile, disk_usage
import subprocess
from unittest.mock import patch

from paper80_v2.resident import _derive
from . import retrace_prefill_ablation as prior, retrace_span_bench as spanbench
from . import retrace_unified_1600 as unified, retrace_hyperparams as hp
from . import qwen36_wildchat_24g as data, retrace_width_qwen as qwen
from . import retrace_width_deep as deep, retrace_qwen_nvml_recovery as nvml
from .common import atomic_json, check_lease, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_width_report import report

ENTRY = 'moe_am.retrace_width_bench'
UNIT = 'moe-retrace-width80-20261216-v1'
ROOT = prior.ROOT.with_name('deepseek_qwen36_retrace_width80_v1')
EXECUTION = prior.EXECUTION.with_name(ROOT.name)
HISTORY = ROOT/'qwen/history'
SOURCE = Path(__file__).resolve().parent
BASES = dict(deepseek=spanbench.BASE, qwen=unified.ROOT/'qwen/ours/config.json',
             history=unified.HISTORY/'config.json')
ORIGINAL = dict(deepseek=unified.ROOT/'deepseek/probability', qwen=unified.ROOT/'qwen/ours')
COMMON = [1, 2, 3, 4, 5, 6, 8, 13, 26]
WIDTHS = dict(deepseek=COMMON, qwen=COMMON+[40])
ARMS = [(family, f'h{h}') for family in WIDTHS for h in WIDTHS[family]]
ARMS.insert(len(COMMON), ('qwen', 'history'))
launch = rebind(prior.launch, ENTRY=ENTRY, UNIT=UNIT)
progress = rebind(prior.progress, ROOT=ROOT)
accepted = rebind(prior.accepted, ROOT=ROOT)


def budget(additional=0):
    return prior.storage.budget(additional, root=ROOT, execution=EXECUTION)


def original(family, index):
    folder = unified.HISTORY if family == 'history' else ORIGINAL[family]
    return folder/'requests'/f'{index:04d}.json'


def plan():
    rows = data.requests()
    if (sha_file(data.DATASET) != data.DATA_SHA or len(rows) != 80 or
            sorted(Counter(r['category'] for r in rows).values()) != [10]*8):
        raise ValueError('Expected the original balanced WildChat-80 release')
    full, _ = prior.queue.cohort()
    chosen, _ = unified.history.inputs(rows)
    history = qwen.history_rows()
    if (len(history) != 259 or {x['document_group'] for x in history} & {x['document_group'] for x in rows}):
        raise ValueError('The Qwen construction pool or holdout changed')
    sources, reference = {}, {}
    for key, path in BASES.items():
        cfg = read_json(path)
        prior.queue.checked_outputs(SOURCE, cfg['queue_sources'])
        sources.update(cfg['queue_sources'])
        prior.queue.checked_outputs(Path('/'), {k.lstrip('/'):v for k,v in cfg['reference_files'].items()})
        if (cfg['expert_slots'], cfg['gpu_sample_bytes'], cfg['top_k'], cfg['scale'],
                cfg.get('coarse_records',cfg.get('coarse')), cfg.get('fine_records',cfg.get('fine'))) != (
                *((428,13_000_000_000,6) if key=='deepseek' else (2400,24_000_000_000,8)),1.,384,64):
            raise ValueError(f'Unexpected original settings for {key}')
        pool, sample = (chosen,history) if key == 'history' else (full,rows)
        by_id = {r['id']:i for i,r in enumerate(pool)}
        refs = {}
        for row in sample:
            i = by_id[row['id']]
            path = original(key,i)
            item = read_json(path)
            if (row != pool[i] or item['id'] != row['id'] or item['source_input_sha256'] != row['input_ids_sha256']):
                raise ValueError('The native reference does not cover the input')
            refs[row['id']] = [i,sha_file(path)]
        reference[key] = refs
    for name in (*spanbench.FILES, 'retrace_width_bench.py', 'retrace_width_report.py',
                 'retrace_width_qwen.py', 'retrace_width_deep.py', 'retrace_qwen_bank_recovery.py',
                 'retrace_qwen_nvml_recovery.py', 'retrace_prefill_ablation.py', 'retrace_prefill_runtime.py'):
        sources[name] = sha_file(SOURCE/name)
    return dict(widths=WIDTHS, order=[list(pair) for pair in ARMS], sources=sources,
                baselines={k:sha_file(p) for k,p in BASES.items()}, input_sha256=data.DATA_SHA,
                reference=reference, ids=[r['id'] for r in rows], history_ids=[x['id'] for x in history],
                coordinates_sha256=digest(qwen.coordinates()), bank_sha256=sha_file(unified.HISTORY/'bank.json'),
                primary='request-mean decode_ms / actual_steps, no forced continuation after EOS',
                candidates='native top-k; fixed physical admission and cache parameters for every H',
                groups='contiguous from first routed layer; short final group; source immediately before group')


def configuration(family, arm, schedule):
    key = 'history' if arm == 'history' else family
    cfg = read_json(BASES[key])
    ids = schedule['history_ids' if arm=='history' else 'ids']
    if arm != 'history':
        width = int(arm[1:])
        if width not in WIDTHS[family]:
            raise ValueError('Unknown width')
        cfg.update(width=width, input_path=str(data.DATASET), input_sha256=data.DATA_SHA,
                   decode_reference=str(ORIGINAL[family]))
        if family == 'deepseek':
            cfg = spanbench.span.configure(dict(cfg,caps=[6]*26), [*range(width,26,width),26])
            cfg['reference_files'][cfg['cache_extension']] = sha_file(Path(cfg['cache_extension']))
        else:
            groups = [list(range(i,min(i+width,40))) for i in range(0,40,width)]
            cfg.update(groups=groups, sources=['embedding']+[g[-1] for g in groups[:-1]],
                       grouping_sha256=digest(groups), prefetch_caps={str(i):8 for i in range(40)},
                       history_bank=str(HISTORY), history_ids=schedule['history_ids'],
                       history_sha256=schedule['coordinates_sha256'], evaluation_source=str(data.DATASET),
                       evaluation_sha256=data.DATA_SHA, single_layer_accuracy=width==1,
                       retest='Fixed-width groups over all 40 routed layers', smoke=ids[:2])
    cfg.update(requests=len(ids), request_ids=ids, ids=ids, order_sha256=prior.queue.order_sha256(ids),
               width_arm=arm, width_binding=digest(schedule), queue_sources=schedule['sources'])
    cfg['reference_files'].update({str(BASES[key]):schedule['baselines'][key],
        str(unified.HISTORY/'bank.json'):schedule['bank_sha256']})
    return cfg


class Requests:
    def __init__(self, job):
        self.job, self.family, self.arm = job, job['family'], job['arm']
        self.method, self.phase = job['method'], job['phase']
        self.folder = ROOT/self.family/self.arm
        self.cfg = read_json(self.folder/'config.json')
        self.schedule = read_json(ROOT/'schedule.json')
        self.building = self.arm == 'history'
        self.rows = qwen.history_rows() if self.building else data.requests()
        if (job['binding'] != digest(self.cfg) or self.cfg['width_binding'] != digest(self.schedule)
                or self.cfg['width_arm'] != self.arm or self.method != self.cfg['method']
                or self.cfg['request_ids'] != [r['id'] for r in self.rows]
                or sha_file(data.DATASET) != self.schedule['input_sha256']):
            raise ValueError('Width, input sequence or experiment identity changed')
        if self.building:
            self.attempt = EXECUTION/'workers'/job['attempt_nonce']
            done = prior.queue.completed_rows(self.folder, self.rows, job['binding'])
            prior.queue.checked_outputs(self.folder, {r['payload']:r['payload_sha256'] for r in done})
            self.index = len(done)
            self.points = qwen.coordinates()
        else:
            # Do not splice timings with a different initial cache or history.
            self.attempt = self.folder/'attempts'/job['attempt_nonce']
            self.index = 0
        self.pending = self.rows[self.index:]

    def guard(self):
        check_lease(self.job['lease_path'])

    def progress(self, phase):
        progress(phase, family=self.family, arm=self.arm, completed=self.index,
                 total=len(self.rows), attempt=str(self.attempt))

    def reference(self, row):
        key = 'history' if self.building else self.family
        i, sha = self.schedule['reference'][key][row['id']]
        path = original(key, i)
        if sha_file(path) != sha:
            raise ValueError('Changed native reference')
        ref = read_json(path)
        return dict(ref, decode_steps=ref['n_decode']) if self.building else ref

    def verify_smoke(self, observed):
        if self.arm != 'h1':
            baseline = accepted(self.family, 'h1')[1]
            for old,new in zip(baseline,observed,strict=True):
                if any(old[k]!=new[k] for k in prior.SMOKE_FIELDS if k!='forecast_sha256'):
                    raise ValueError('The group width changed smoke outputs or native routes')

    def save(self, item, *more):
        self.guard()
        row = self.rows[self.index]
        if disk_usage(ROOT).free < prior.storage.FREE_RESERVE + (4<<20):
            raise RuntimeError('20 GiB free disk reserve would be violated')
        ds = self.family == 'deepseek'
        stats = more[0] if ds else item
        steps = item['decode_steps']
        record = dict(index=self.index, binding=self.job['binding'], id=item['id'], category=row['category'],
                      source_input_sha256=row['input_ids_sha256'], attempt=self.attempt.name,
                      model_input_sha256=item['input_ids_sha256'] if ds else digest(item['input_ids']),
                      native_sha256=digest(stats['native_ids']) if ds else item['native_sha256'],
                      generated_ids=item['generated_ids'], stop_reason=item['stop_reason'], decode_steps=steps)
        unified.alpha.verify_native(record, self.reference(row))
        if len(item['generated_ids']) != steps+1 or not 0 <= steps <= 64:
            raise ValueError('Invalid generation length')
        if self.building:
            positions, batch = more
            if (positions != [s for rid,s in self.points if rid==row['id']]
                    or tuple(batch.shape) != (len(positions),42,2048) or batch.device.type != 'cpu'
                    or str(batch.dtype) != 'torch.bfloat16'):
                raise ValueError('Invalid fixed Qwen representative records')
            out = self.folder
            path = out/'vectors'/f'{self.index:04d}.safetensors'
            unified.history.save_tensors(path, vectors=batch)
            record.update(document_group=row['document_group'],positions=positions,
                          payload=str(path.relative_to(out)),payload_sha256=sha_file(path))
        else:
            out = self.attempt
            if ds:
                record.update(deep.metrics(self,item,stats))
                record.update(prompt_routes_sha256=stats['prompt_routes_sha256'],forecast_sha256=digest(stats['ranked_ids']))
                if len(stats['ranked_ids']) != steps*26 or stats['forecast_events'] != steps*26:
                    raise ValueError('Missing DeepSeek forecasts')
            else:
                record.update(forecast_sha256=item['prediction_sha256'],predictor_core_ms=item['predictor_core_ms'],
                              predictor_ready_ms=item['predictor_ready_ms'])
            record.update(ttft_ms=item['ttft_ms'], prefill_ms=item['prefill_ms'] if ds else item['native_prefill_ms'],
                          decode_ms=item['decode_ms'] if steps else None, tpot_ms=item['tpot_ms'] if steps else None,
                          request_ms=item['request_ms']+item.get('drain_ms',0),
                          forecast_events=steps*(26 if ds else 40))
            record.update({k:stats[k] for k in ('recall','exact','decode_demand_copies','decode_prefetch_copies')})
            record['decode_total_copies'] = record['decode_demand_copies']+record['decode_prefetch_copies']
            for k in ('layers','cold_recall','cold_exact','prefill_demand_copies','on_time_forecasts'):
                if k in stats:
                    record[k] = stats[k]
            if any(not isfinite(v) or v<0 for k,v in record.items() if k.endswith('_ms') and v is not None):
                raise ValueError('Invalid request timing')
            from .retrace_width_report import _row
            _row(record)
        atomic_json(out/'requests'/f'{self.index:04d}.json',record)
        self.index += 1
        if self.index==1 or self.index%5==0 or self.index==len(self.rows):
            self.progress('history' if self.building else 'measuring')
            print(f'{self.family}/{self.arm} {self.index}/{len(self.rows)}', flush=True)


def deep_engine(run, lifetime):
    lifetime.enter_context(deep.measure(run))
    rebind(spanbench.deep_engine, budget=budget)(run,lifetime)


def qwen_engine(run, lifetime):
    from . import cache_transfer_probe
    lifetime.enter_context(patch.object(cache_transfer_probe, 'nvml_snapshot', nvml.nvml_reader(lifetime)))
    (qwen.collect if run.building else qwen.engine)(run, lifetime)


def history_worker():
    return _derive(prior.live.worker, ((
        "    atomic_json(run.folder / 'measurement.json', dict(",
        "    files.update({r['payload']:r['payload_sha256'] for r in receipts})\n"
        "    atomic_json(run.folder / 'measurement.json', dict(",
    ),), Requests=Requests)


def execute(action,path):
    job = read_json(path)
    building = job['method']=='history'

    def notify(family,method,phase,**details):
        progress(phase,family=family,arm=job['arm'],**details)

    with patch.multiple(prior.queue,ENTRY=ENTRY,ROOT=ROOT,EXECUTION=EXECUTION,
                        COUNT=259 if building else 80,progress=notify,budget=budget):
        if action=='worker':
            worker = history_worker() if building else rebind(prior.worker,Requests=Requests)
            worker(path)
        else:
            rebind(prior.live.engine,Requests=Requests,deep_engine=deep_engine,qwen_engine=qwen_engine)(path)


def guarded_stage(cfg):
    return _derive(prior.queue.stage_attempt, (
        ("'moe_am.cache_followup_live'", repr(ENTRY)),
        ('from .paper1600_run_control import MODEL_PATH', 'MODEL_PATH = model_path'),
        ("if done['passed'] is not True or not usable(path,gpu):",
         "if not usable(path,gpu) or (done['passed'] is not True and not recover(path,job,proof)):"),
        ("                raise RuntimeError(f'{label}: scientific result saved but platform revoked before clean exit; inspect {path}')",
         '                return accept(path)'),
    ), ROOT=ROOT, EXECUTION=EXECUTION, budget=budget, model_path=Path(cfg['model_directory']),
        publish=progress, recover=rebind(hp.recover_completed,TIMING_REQUESTS=cfg['requests']))


def stage(family,arm,cfg):
    label = f'prefill-{family}-{arm}'
    job = dict(stage=label,arm=arm,phase=family,family=family,method=cfg['method'],
               policy='timing',round=0,binding=digest(cfg))
    progress('waiting_for_gpu',family=family,arm=arm,total=cfg['requests'])
    proof = guarded_stage(cfg)(label,ROOT/family/arm/'measurement.json',None,gpu=True,job=job)
    if proof['peak_sample_bytes'] > cfg['gpu_sample_bytes'] or proof['requests'] != cfg['requests']:
        raise ValueError('GPU budget or request count out of bounds')
    if arm=='history':
        receipts = prior.queue.completed_rows(HISTORY,qwen.history_rows(),job['binding'])
        if tuple((r['id'],p) for r in receipts for p in r['positions']) != qwen.coordinates():
            raise ValueError('Recovered coordinates do not match the deployed Qwen coarse bank')
        return None
    return accepted(family,arm)[0]


def run():
    prior.queue.require_controller_limits()
    ROOT.mkdir(parents=True,exist_ok=True)
    EXECUTION.mkdir(parents=True,exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (ROOT/'complete.json').exists():
            prior.queue.checked_outputs(ROOT,read_json(ROOT/'complete.json')['files'])
            return
        if (EXECUTION/'gpu_inflight_or_unknown.json').exists():
            raise RuntimeError('Previous experiment GPU release remains unconfirmed')
        budget(160<<20)
        progress('checking_inputs')
        schedule = plan()
        hp.freeze(ROOT/'schedule.json',schedule)
        saved = EXECUTION/'source'
        saved.mkdir(exist_ok=True)
        for name in schedule['sources']:
            if not (saved/name).exists():
                copyfile(SOURCE/name,saved/name)
        prior.queue.checked_outputs(saved,schedule['sources'])
        (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch())+'\n',encoding='utf-8')
        results = {}
        if not (ROOT/'summary.json').exists():
            report(ROOT,results,WIDTHS)
        for family,arm in ARMS:
            cfg = configuration(family,arm,schedule)
            budget((80 if arm=='history' else 12)<<20)
            hp.freeze(ROOT/family/arm/'config.json',cfg)
            print('Starting',family,arm,flush=True)
            records = stage(family,arm,cfg)
            if records is not None:
                if family=='deepseek' and (family,1) in results:
                    for row,ref in zip(records,results[family,1],strict=True):
                        if row['prompt_routes_sha256']!=ref['prompt_routes_sha256']:
                            raise ValueError('Native prefill routing changed')
                results[family,int(arm[1:])] = records
                summary = report(ROOT,results,WIDTHS)
                print('Accepted', family,arm,summary['models'][family]['arms'][arm[1:]]['decode_ms_per_token'],flush=True)
        if not summary['complete']:
            raise ValueError('Incomplete grouping sweep')
        files = ['schedule.json','summary.json','summary.csv','report.md','REPRODUCE.txt']
        files += [f'{f}/{a}/{name}.json' for f,a in ARMS for name in ('measurement','config')]
        atomic_json(ROOT/'complete.json',dict(passed=True,at=now(),storage=budget(),requests=80*len(results),
                    files={name:sha_file(ROOT/name) for name in files}))
        progress('complete',report=str(ROOT/'report.md'))


def status():
    info = dict(unit=prior.service_state(UNIT),root=str(ROOT),planned_requests=80*(len(ARMS)-1))
    current = read_json(ROOT/'status.json') if (ROOT/'status.json').exists() else {}
    info['current'] = current
    done = [f'{f}/{a}' for f,a in ARMS if a!='history' and (ROOT/'owners'/f'prefill-{f}-{a}.json').exists()]
    info.update(accepted=done,accepted_requests=len(done)*80,history_saved=len(list((HISTORY/'requests').glob('*.json'))))
    if current.get('attempt') and current.get('phase')=='measuring':
        info['current_attempt_requests'] = len(list((Path(current['attempt'])/'requests').glob('*.json')))
    print(json.dumps(info,indent=2,ensure_ascii=False))


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('launch','status','run','worker','engine','audit'))
    parser.add_argument('--job',type=Path)
    args = parser.parse_args()
    if args.action=='launch':
        subprocess.run(launch(),check=True)
    elif args.action=='status':
        status()
    elif args.action=='audit':
        schedule = plan()
        history_worker()
        for family,arm in ARMS:
            cfg = configuration(family,arm,schedule)
            guarded_stage(cfg)
            print(family,arm,cfg['requests'],len(cfg['groups']) if arm!='history' else 'representative sources')
        print('schedule',digest(schedule),budget(160<<20))
    elif args.action=='run':
        try:
            run()
        except Exception as exc:
            if not isinstance(exc,BlockingIOError) and ROOT.exists():
                progress('failed',reason=repr(exc))
            raise
    else:
        execute(args.action,args.job)


if __name__=='__main__':
    main()
