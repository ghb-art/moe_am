"""Summarize only completed, same-identity thread comparison stages."""
from pathlib import Path
from .common import atomic_json,check_lease,read_json
from .local_single_cpu_benchmark import _csv
from .local_single_pipeline import budget,check_worker_receipt,validate_config,verify


def report_rows(summaries):
    rows=[]
    for n in (1,2,4):
        smoke,run=summaries[n]
        if (smoke.get('passed') is not True or smoke.get('threads')!=n or smoke.get('compared_events')!=400
                or smoke.get('candidate_state_top6_mismatches')!=0
                or smoke.get('sealed_4_thread_candidate_state_top6_match') is not True
                or smoke.get('sealed_4_thread_comparisons')!=800 or run.get('passed') is not True
                or run.get('threads')!=n or run.get('trials')!=40):
            raise ValueError('Thread group is incomplete or mismatched')
        quality=run['main_accuracy_and_gate_entry_deadline']
        rows.append({'threads':n,'pure_mean_ms':run['request_mean_ms']['pure'],
            'packet_mean_ms':run['request_mean_ms']['cpu_packet'],
            'packet_vs_pure_ratio':run['paired_vs_pure']['ratio_of_request_means'],
            'paired_ratio_ci95_low':run['paired_vs_pure']['ratio_ci95_low'],
            'paired_ratio_ci95_high':run['paired_vs_pure']['ratio_ci95_high'],
            'recall_at_6':quality['native_recall_at_6'],'exact_match':quality['native_exact_match'],
            'on_time_fraction':quality['on_time_fraction'],'late_fraction':quality['late_fraction'],
            'uncertain_fraction':quality['uncertain_fraction'],'unmeasured_fraction':quality['unmeasured_fraction'],
            'event_mismatch_fraction':quality['top6_mismatch_fraction']})
    return rows


def run(job):
    if job.get('stage')!='threads_report' or job.get('gpu') is not False:
        raise ValueError('Expected guarded CPU-only thread report')
    root=Path(job['output_dir']);config=read_json(job['run_config_path'])
    if config.get('identity')!=job.get('identity'):raise ValueError('Report identity differs')
    verify(config,root);_,execution,_,_=validate_config(config['config'])
    check_lease(job['lease_path']);budget(2<<20,execution=execution)
    summaries={};evidence=[]
    for n in (1,2,4):
        for part in ('smoke','benchmark'):
            check_worker_receipt(root,f'threads_{n}_{part}',job['identity'])
        smoke=read_json(root/f'threads_{n}_smoke/summary.json')
        bench=read_json(root/f'threads_{n}_benchmark/summary.json')
        summaries[n]=(smoke,bench)
    rows=report_rows(summaries)
    base=root/'threads_report';base.mkdir(parents=True,exist_ok=True)
    _csv(base/'thread_counts.csv',rows)
    atomic_json(base/'summary.json',{'passed':True,'groups':rows,
        'note':'Within each thread count pure and packet are paired. Counts use separate guarded processes at different times; cross-count comparisons are exploratory. Observed limits are not active-thread counts.'})
    from .local_single_benchmark import _stage_receipt
    return _stage_receipt(job,[base/'thread_counts.csv',base/'summary.json'],groups=3)


def main():
    import argparse
    from .common import BusinessBusy
    parser=argparse.ArgumentParser();parser.add_argument('--job',required=True);args=parser.parse_args()
    try:run(read_json(args.job))
    except BusinessBusy:raise SystemExit(75)


if __name__=='__main__':main()
