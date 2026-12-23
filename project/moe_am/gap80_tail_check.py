"""Cross-check opportunities after two or more issues in the frozen repeat80."""
import gzip
import json
from collections import Counter
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .gap80_analysis import _origin, _timelines
from .gap80_crosscheck import free_segments, union_length


def check_request(payload, audit):
    copies = {_origin(r): r for r in payload['copies'] if r['kind'] == 'prefetch' and r['phase'] == 'decode'}
    cut = audit['copy_median_ns']
    timelines = _timelines(payload) if audit['clock_valid'] and cut else None
    stats = Counter()
    gaps = []
    examples = []
    for row in payload['forecasts']:
        observed = row['ingest_ns']
        cutoff = row['cutoff_ns']
        if (observed is None or cutoff is None or observed >= cutoff or row['ready_ns'] is None
                or row['ready_ns'] >= cutoff or not row['missing_ids']):
            continue
        prefix = []
        for e in row['missing_ids']:
            entry = copies.get((row['step'], row['layer'], e))
            if entry is None:
                break
            prefix.append(entry)
        else:
            if len(prefix) >= 2:
                stats['all_missing_issued'] += 1
            continue
        if len(prefix) < 2:
            continue
        rank = len(prefix) + 1
        stats['unissued_after_physical_prefix'] += 1
        stats[f'rank_{rank}_unissued'] += 1
        if any((row['step'],row['layer'],later) in copies for later in row['missing_ids'][rank:]):
            stats['later_rank_physically_issued'] += 1
        if not timelines:
            stats['clock_or_reference_unknown'] += 1
            continue
        start = max(row['ready_ns'], observed, row['inspect_end_ns'] or observed,
                    *(p['end_hi_ns'] for p in prefix))
        if cutoff <= start:
            continue
        stats['has_positive_window'] += 1
        possible = [(a,b) for a,b in free_segments(timelines[2], start, cutoff) if b-a >= cut]
        if possible:
            stats['screened_p50'] += 1
            stats[f'rank_{rank}_screened_p50'] += 1
            stats['screened_p90'] += int(any(b-a >= audit['copy_p90_ns'] for a,b in possible))
            stats['selected_screened_p50'] += int(e in row['native_ids'])
            gaps.extend(possible)
            examples.append(dict(request_id=payload['request_id'], step=row['step'], layer=row['layer'],
                                 missing_rank=rank, expert=e, selected=e in row['native_ids'],
                                 max_gap_ns=max(b-a for a,b in possible)))
    stats['screened_p50_union_ns'] = union_length(gaps)
    return stats, examples


def run(root):
    from .gap80_control import budget
    complete = read_json(root / 'complete.json')
    stage = root/'diagnostic/complete.json'
    if complete['completed'] != 80 or complete['diagnostic_sha256'] != sha_file(stage):
        raise ValueError('Expected completed, sealed cohort')
    primary=read_json(stage)
    total=Counter()
    examples=[]
    for name, expected in sorted(primary['ledger'].items()):
        receipt = Path(primary['stream_path'])/name
        if sha_file(receipt) != expected:
            raise ValueError('Block changed')
        hashes=read_json(receipt)['files']
        for name in sorted(n for n in hashes if n.endswith('/diagnostic.json')):
            path = receipt.parent / name
            timeline = path.with_name('timeline.json.gz')
            if sha_file(path)!=hashes[name] or sha_file(timeline)!=hashes[str(timeline.relative_to(receipt.parent))]:
                raise ValueError('Input trace changed')
            summary=read_json(path)
            with gzip.open(timeline,'rt') as fh:
                trace=json.load(fh)
            if summary['index']!=total['requests'] or trace['request_id']!=summary['request_id']:
                raise ValueError('Request identity differs')
            counts, found=check_request(trace, summary['analysis'])
            total.update(counts)
            examples.extend(found)
            total['requests']+=1
    if total['requests'] != 80:
        raise ValueError('Incomplete cohort')
    budget(65536)
    output = root/'report/crosscheck/third_and_later.json'
    atomic_json(output, dict(scopes='first unissued missing candidate after 2+ physical issues; once per target',
                             stage_sha256=sha_file(stage),script_sha256=sha_file(Path(__file__)),counts=total,
                             examples=examples))
    return output


if __name__=='__main__':
    from .gap80_control import ROOT
    from .paper1600_run_control import require_controller_limits
    require_controller_limits()
    print(run(ROOT))
