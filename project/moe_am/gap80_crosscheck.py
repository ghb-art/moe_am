"""Read sealed repeat80 request traces and audit unissued first and second candidates."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .gap80_analysis import Occupancy, _origin, _pct, _timelines, _write_rows

FIRST = 'first_unstarted'
SECOND = 'second_unstarted'
NONE_ISSUED = 'no_physical_prefetch_for_target'
SCOPES = (FIRST, NONE_ISSUED, SECOND, 'combined')
INTERVALS = ('observed_window', 'gpu_clear', 'screened_clear', 'screened_p50',
             'screened_p90', 'screened_p50_candidate_used', 'screened_p50_some_missing_used')


def free_segments(occupied, start, end):
    """Yield contiguous half-open gaps. The occupancy already unites all layers."""
    cursor = start
    spans = occupied.spans
    for i in range(bisect_right(occupied.ends, start), len(spans)):
        left, right = spans[i]
        if cursor >= end or left >= end:
            break
        if cursor < left:
            yield cursor, left
        cursor = max(cursor, right)
    if cursor < end:
        yield cursor, end


def union_length(intervals):
    return sum(right-left for left, right in Occupancy(intervals).spans)


def evaluate(payload, audit):
    """Return aggregate counts and disjoint time unions independently for this request."""
    median, p90 = audit['copy_median_ns'], audit['copy_p90_ns']
    timelines = (_timelines(payload) if audit['clock_valid'] and median and p90 else None)
    prefetched = {_origin(row): row for row in payload['copies']
                  if row['kind'] == 'prefetch' and row['phase'] == 'decode'}
    targets_with_issue = {key[:2] for key in prefetched}
    counts = {scope: Counter() for scope in SCOPES}
    layers = defaultdict(Counter)
    segments = {scope: defaultdict(list) for scope in SCOPES}
    expected = audit['counts']
    for f in payload['forecasts']:
        key = (f['step'], f['layer'])
        cutoff, ready, observed = f['cutoff_ns'], f['ready_ns'], f['ingest_ns']
        if ready is None or cutoff is None or ready >= cutoff or observed is None or observed >= cutoff:
            continue
        missing = f['missing_ids']
        if not missing:
            continue
        first = prefetched.get((*key, missing[0]))
        if first is None:
            scope, candidate = FIRST, missing[0]
        elif len(missing) >= 2 and (*key, missing[1]) not in prefetched:
            scope, candidate = SECOND, missing[1]
        else:
            continue
        stats = Counter(unsubmitted=1)
        if scope == FIRST and len(missing) >= 2 and (*key, missing[1]) not in prefetched:
            stats['first_unstarted_with_unstarted_second'] = 1
        native = f['native_ids']
        used = native is not None and candidate in native
        used_any = native is not None and any(e in native and (*key,e) not in prefetched for e in missing)
        actions = f.get('actions', {})
        action = actions.get(str(candidate), actions.get(candidate))
        if action == 'deadline_before_start':
            disposition = 'deadline_before_start'
        elif action in ('merged_ready', 'merged_inflight'):
            disposition = 'merged'
        else:
            disposition = 'other_or_unknown'
        stats['action_'+disposition] = 1
        stats['native_truth_known'] = int(native is not None)
        stats['candidate_used'] = int(used)
        stats['some_missing_used'] = int(used_any)
        # Never reopen an expired window. For a second copy the first must already
        # be complete under the retained single-inflight rule. Preserve the host
        # window definition of the primary diagnostic, including inspection proof.
        interval_sets = defaultdict(list)
        if timelines:
            gpu, _, screened, _ = timelines
            start = max(ready, observed, f.get('inspect_end_ns') or observed)
            if scope == SECOND:
                start = max(start, first['end_hi_ns'])
            stats['clock_measured'] = 1
            if start < cutoff:
                stats['positive_window'] = 1
                interval_sets['observed_window'].append((start, cutoff))
                interval_sets['gpu_clear'].extend(free_segments(gpu, start, cutoff))
                clean = list(free_segments(screened, start, cutoff))
                interval_sets['screened_clear'].extend(clean)
                for threshold, limit in (('p50',median),('p90',p90)):
                    long_enough = [(a,b) for a,b in clean if b-a >= limit]
                    if long_enough:
                        stats['fit_'+threshold] = 1
                        stats['fit_'+threshold+'_action_'+disposition] = 1
                        if disposition == 'deadline_before_start' and used:
                            stats['fit_'+threshold+'_deadline_candidate_used'] = 1
                        stats['fit_'+threshold+'_candidate_used'] = int(used)
                        stats['fit_'+threshold+'_some_missing_used'] = int(used_any)
                        interval_sets['screened_'+threshold].extend(long_enough)
                        if threshold == 'p50':
                            if used:
                                interval_sets['screened_p50_candidate_used'].extend(long_enough)
                            if used_any:
                                interval_sets['screened_p50_some_missing_used'].extend(long_enough)
        else:
            stats['unknown_clock_or_reference'] = 1
        groups = [scope, 'combined']
        if scope == FIRST and key not in targets_with_issue:
            groups.append(NONE_ISSUED)
            layers[NONE_ISSUED, f['layer']].update(stats)
        for group in groups:
            counts[group].update(stats)
            for field, values in interval_sets.items():
                segments[group][field].extend(values)
        layers[scope, f['layer']].update(stats)
    # The frozen table only labels 'first_not_issued' after confirming two missing
    # candidates and excluding a second physical issue. This audit also includes
    # the case of only one missing candidate and a missing first with later issues.
    if counts[FIRST]['first_unstarted_with_unstarted_second'] != expected.get('outcome_first_not_issued',0):
        raise ValueError('First candidate counts disagree with primary trace analysis')
    for field, primary in (('fit_p50','outcome_screened_opening'),
                           ('fit_p90','screened_gap_p90'),
                           ('fit_p50_candidate_used','selected_second_screened_median')):
        if counts[SECOND][field] != expected.get(primary,0):
            raise ValueError(f'Second candidate {field} differs from primary trace analysis')
    demand_spans = {(d['step'], d['layer']): d for d in payload['demands']}
    first_native = demand_spans.get((0, 1))
    last_native = demand_spans.get((payload['decode_steps']-1, 26))
    for scope in SCOPES:
        c = counts[scope]
        if first_native and last_native:
            lo, hi = first_native['ready_ns'], last_native['submitted_ns']
            if hi < lo:
                raise ValueError('Invalid first-to-last native demand span')
            c['native_span_ns'] = hi-lo
            c['native_span_requests'] = 1
            if timelines:
                c['calibrated_native_span_ns'] = hi-lo
                c['within_native_span_screened_p50_ns'] = union_length(
                    (max(lo, a), min(hi, b)) for a,b in segments[scope]['screened_p50'])
                c['within_native_span_selected_screened_p50_ns'] = union_length(
                    (max(lo, a), min(hi, b)) for a,b in segments[scope]['screened_p50_candidate_used'])

        for name in INTERVALS:
            c[name+'_ns'] = union_length(segments[scope][name])
        if not c['screened_p90_ns'] <= c['screened_p50_ns'] <= c['screened_clear_ns'] <= c['gpu_clear_ns'] <= c['observed_window_ns']:
            raise ValueError('Cross-check time unions are not nested')
    return counts, layers


def run(root):
    done=read_json(root/'complete.json')
    stage=root/'diagnostic/complete.json'
    if (not done.get('passed') or done.get('completed') != 80
            or done['diagnostic_sha256'] != sha_file(stage)
            or done['report_sha256'] != sha_file(root/'report/summary.md')):
        raise ValueError('Wait for all 80 sealed requests and completed primary report')
    primary = read_json(stage)
    stream = Path(primary['stream_path'])
    if not stream.resolve().is_relative_to(root.resolve()):
        raise ValueError('Unrecognized diagnostic stream path')
    totals={key:Counter() for key in SCOPES}
    layer_totals=defaultdict(Counter)
    rows=[]
    seen=0
    for name, expected_commit in sorted(primary['ledger'].items()):
        commit=stream/name
        if sha_file(commit) != expected_commit:
            raise ValueError('Sealed block identity differs')
        hashes=read_json(commit)['files']
        for entry in sorted(k for k in hashes if k.endswith('/diagnostic.json')):
            summary=commit.parent/entry
            if sha_file(summary)!=hashes[entry]:
                raise ValueError('Diagnostic summary changed')
            row=read_json(summary)
            tr_name=str(Path(entry).with_name('timeline.json.gz'))
            tr=commit.parent/tr_name
            if sha_file(tr)!=hashes[tr_name]:
                raise ValueError('Physical trace identity differs')
            with gzip.open(tr,'rt',encoding='utf8') as fh:
                payload=json.load(fh)
            if row['index']!=seen or payload['request_id']!=row['request_id'] or payload['decode_steps']!=row['decode_steps']:
                raise ValueError('Unexpected trace identity or order')
            counts,layers=evaluate(payload,row['analysis'])
            seen+=1
            for key, c in counts.items():
                totals[key].update(c)
                rows.append(dict(scope=key,index=row['index'],request_id=row['request_id'],
                                 category=row['category'],decode_steps=row['decode_steps'],**c))
            for key,c in layers.items():
                layer_totals[key].update(c)
    if seen!=80:
        raise ValueError(f'Expected 80 requests, got {seen}')
    out=root/'report/crosscheck'
    out.mkdir(exist_ok=True)
    fields = set().union(*totals.values())
    for row in rows:
        for field in fields:
            row.setdefault(field,0)
    _write_rows(out/'by_request.csv',rows)
    _write_rows(out/'by_layer.csv',[dict(scope=s,layer=l,**{f:layer_totals[s,l][f] for f in sorted(fields)
                                                       if not f.endswith('_ns')})
                                   for s in (FIRST, NONE_ISSUED, SECOND) for l in range(2,27)])
    atomic_json(out/'summary.json',dict(stage_sha256=sha_file(stage),
                                       analyzer_sha256=sha_file(Path(__file__)),
                                       completion_sha256=sha_file(root/'complete.json'),
                                       requests=seen,scopes=totals))
    lines=['# 第一、第二个未发起缺失候选的空档核对','',
           '复用相同 80 题的物理复制轨迹。第一类为截止前已检查出缺失候选，但第一个缺失候选没有发起物理复制。'
           '第二类为第一个缺失候选已发起，第二个缺失候选没有发起。两类以实际调度分数顺序定义。单列的整层零发起是第一类的子集，不另加到合计中。', '',
           '| 情形 | 事件数 | 时钟/参照未知 | 足容一笔 P50 的事件数 | 其中该候选被真实选中 | 其中至少一个未发缺失候选被选中 | 足容一笔 P90 |',
           '|---|---:|---:|---:|---:|---:|---:|']
    names={FIRST:'第一缺失候选未发起',NONE_ISSUED:'其中该目标层零笔实际预取',SECOND:'第二缺失候选未发起','combined':'两类合计'}
    for scope,c in totals.items():
        fields2=('unsubmitted','unknown_clock_or_reference','fit_p50','fit_p50_candidate_used',
                 'fit_p50_some_missing_used','fit_p90')
        lines.append('| '+names[scope]+' | '+' | '.join(f'{c[f]:,}' for f in fields2)+' |')
    lines+=['','| 情形 | 研究窗口并集 ms | GPU 专家流无复制 ms | 已扣提交及需求的连续空档合计 ms | 其中单段≥P50 ms | 占研究窗口 |',
            '|---|---:|---:|---:|---:|---:|']
    for scope,c in totals.items():
        keys=('observed_window_ns','gpu_clear_ns','screened_clear_ns','screened_p50_ns')
        lines.append('| '+names[scope]+' | '+' | '.join(f'{c[k]/1e6:,.3f}' for k in keys)+' | '+
                     _pct(c['screened_p50_ns'],c['observed_window_ns'])+' |')
    c=totals['combined']
    lines += ['',f'在两类足容 P50 的事件中，调度器最后记录“截止前未启动”有 {c["fit_p50_action_deadline_before_start"]:,} 次，'
              f'其中预定候选后来确实被真实 Gate 选中的有 {c["fit_p50_deadline_candidate_used"]:,} 次。另有 '
              f'{c["fit_p50_action_merged"]:,} 次后来复用了已有或在途副本，以及 {c["fit_p50_action_other_or_unknown"]:,} 次其他或未知。','',f'合并两类和各层的重叠窗口后，在已观测筛选条件内，单段可容纳 P50 复制的时间为 '
              f'{c["screened_p50_ns"]/1e6:,.3f} ms。只保留该次预定候选后来被真实选中的窗口，则为 '
              f'{c["screened_p50_candidate_used_ns"]/1e6:,.3f} ms。各请求独立计算区间并集，然后累加；这里不重复计算跨层重叠时间。','',
              f'更广的观测区间从每请求首个 decode 的物理第 1 层真实需求可见，到末个 decode 的物理第 26 层需求提交结束。'
              f'共 {c["native_span_requests"]} 条有此区间，测得 {c["native_span_ns"]/1e9:,.3f} 秒。'
              f'其中校准及复制参照有效区间为 {c["calibrated_native_span_ns"]/1e9:,.3f} 秒，区间内已筛选的 P50 空档合计 '
              f'{c["within_native_span_screened_p50_ns"]/1e6:,.3f} ms，约占 '
              f'{_pct(c["within_native_span_screened_p50_ns"],c["calibrated_native_span_ns"])}；'
              f'限定为预定候选后来确实被选中，占 '
              f'{_pct(c["within_native_span_selected_screened_p50_ns"],c["calibrated_native_span_ns"])}。'
              '该区间不包括首层需求之前及末层需求提交之后的一小段 decode 工作。','',
              '上表分母是已知时钟、已检查缺失候选、对第二候选还要求第一笔确定完成，至本层 Gate 入口之间的正长度研究窗口并集。'
              '它只覆盖能定义候选机会的时间。P50/P90 参照均来自本请求实际 decode 专家复制。每段必须独立达到时长门槛，之后才合并计算总时间。'
              '同一连续空档不论有几个候选都只计一次。空档时长表示候选窗口内观测到的时间；下一笔权重仍受槽位、锁、主机排队、真实需求优先及复制后续依赖影响，'
              '因而不能将该时间换算为减少的推理耗时。', '',
              '[逐请求](by_request.csv) · [逐层](by_layer.csv) · [不重复时间与计数](summary.json)', '']
    (out/'summary.md').write_text('\n'.join(lines),encoding='utf8')
    return out/'summary.md'


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    print(run(parser.parse_args().root))
