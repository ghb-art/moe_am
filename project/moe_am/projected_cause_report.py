"""Explain dense and grouped-layer slowdowns using aligned host, GPU and prior 80-request evidence."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from .cache_followup_live import require, write_csv
from .common import atomic_json, read_json, sha_file
from .projected_progress import ROOT as LONG

METHODS = ('lru', 'new6544', 'new6788')
NAMES = ('按需 LRU', '新版 6544', '新版 6788')
ANCHORS = {1, 5, 9, 13, 17, 21, 25}
MOES = set(range(1, 27))
ROLES = {'embedding': {0}, 'dense_norm': {0}, 'dense_ffn': {0}, 'attention': {0, *MOES},
         'routed': MOES, 'shared': MOES, 'gate': MOES, 'head': {-1}}
NS = 1e6


def load_csv(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def prior_results():
    seal = read_json(LONG/'complete.json')
    evidence = LONG/'report'
    require(seal['passed'] and sha_file(evidence/'complete.json') == seal['report_sha256'],
            'Earlier complete layer comparison has changed')
    hashes = read_json(evidence/'complete.json')['files']
    names = ('by_layer', 'phase_totals', 'matched_no_wait')
    paths = [evidence/(name+'.csv') for name in names]
    require(all(sha_file(p) == hashes[p.name] for p in paths), 'Unverified source CSV')
    return [load_csv(p) for p in paths]


def fmt(x, decimals=3, signed=False):
    if x is None:
        return '—'
    return format(x, ('+' if signed else '')+'.'+str(decimals)+'f')


def short_samples(root):
    out, identities, digest = {}, {}, {}
    for phase, round_no in [('host', 0), ('kernel', 1)]:
        for m in METHODS:
            samples = []
            for index in range(2):
                rel = f'full/r{round_no}/{m}/sample{index}.json'
                p = root/rel
                d = read_json(p)
                phase_label = 'host' if round_no == 0 else 'kernels'
                require(d['method'] == m and d['index'] == index and d['steps'] == 8 and d['phase'] == phase_label,
                        f'Wrong short sample identity in {p}')
                identity = d['id'], d['native']
                identities.setdefault(index, identity)
                require(identities[index] == identity, 'Short samples must have identical native references')
                if m != 'lru':
                    key = index, 'forecast'
                    identities.setdefault(key, d['forecast_sha256'])
                    require(identities[key] == d['forecast_sha256'], 'Rank extension changed the forecast')
                samples.append(d['measurement'])
                digest[rel] = sha_file(p)
            out[phase, m] = samples
    return out, digest


def host_stats(samples):
    rows = []
    for m in METHODS:
        recordings = samples['host', m]
        for sample in recordings:
            require(len(sample['rows']) == 8 and [r['step'] for r in sample['rows']] == list(range(8)),
                    'Incomplete host marker coverage')
        kinds = {'phases': recordings[0]['phase_order'], 'nested': recordings[0]['nested_fields']}
        for part, keys in kinds.items():
            for k in keys:
                for start, stop, scope in [(0,8,'all'),(0,1,'first'),(1,8,'later')]:
                    values = []
                    for sample in recordings:
                        for r in sample['rows'][start:stop]:
                            v = r[part].get(k)
                            if v is not None:
                                require(len(v) == 2 and min(v) >= 0, 'Negative/incomplete host duration')
                                values.append(v)
                    rows.append(dict(method=m,kind=part,phase=k,steps=scope,observations=len(values),
                                     wall_ms=fmean(v[0] for v in values)/NS if values else None,
                                     thread_cpu_ms=fmean(v[1] for v in values)/NS if values else None))
    return rows


def kernel_stats(samples):
    summaries, statuses = [], []
    indices = {}
    for m in METHODS:
        lookup = {}
        for i, record in enumerate(samples['kernel', m]):
            statuses.append(dict(method=m,index=i,coverage=record['coverage'],reason=record.get('reason'),
                                 gpu_activities=record['gpu_activities'],observed_role_rows=len(record['kernel_rows'])))
            for r in record['kernel_rows']:
                role = 'shared' if r['role'] in ('shared_early','shared_late') else r['role']
                key=i,r['step'],r['layer'],role
                require(key not in lookup, 'Two roles claim the same kernel interval')
                lookup[key]=r
        indices[m]=lookup
    for role, ids in ROLES.items():
        scopes = [('all',ids)] + [(str(i),{i}) for i in sorted(ids)]
        if len(ids)>1:
            scopes += [('trigger_moe',ids & ANCHORS), ('other_moe',ids & (MOES - ANCHORS))]
        for scope,layers in scopes:
            keys = [(index,step,layer,role) for index in (0,1) for step in range(8) for layer in layers]
            common=[key for key in keys if all(key in indices[m] for m in METHODS)]
            for m in METHODS:
                values=[indices[m][k] for k in common]
                valid=len(values)==len(keys)
                def per_token(field):
                    return sum(r[field] for r in values)/16 if valid and all(r[field] is not None for r in values) else None
                def ms(field):
                    n=per_token(field)
                    return n/NS if n is not None else None
                support=sum(r['launch_timestamp_pairs'] for r in values)
                pairs=sum(r['consecutive_pairs'] for r in values)
                late=sum(r.get('late_host_launch_lower_ns') or 0 for r in values)
                summaries.append(dict(method=m,role=role,layer=scope,expected_layer_steps=len(keys),
                                      observed_layer_steps=sum(k in indices[m] for k in keys),
                                      paired_layer_steps=len(common),kernels_per_token=per_token('kernels'),
                                      kernel_ms_token=ms('active_ns'),internal_gap_ms_token=ms('between_kernel_ns'),
                                      h2d_overlap_ms_token=ms('h2d_overlap_ns'),
                                      api_pairs=support,pairs=pairs,
                                      observed_late_submit_lower_ms_token=late/(16*NS) if valid and support else None))
    return summaries,statuses


def long_layers(source):
    by_layer = {(int(r['layer']),r['method']):r for r in source}
    rows = []
    for layer in range(27):
        for phase in ('enter_to_ffn_ms', 'attention_ms','attention_to_gate_ms','gate_ms','ids_handoff_ms',
                      'lease_prep_ms','pre_routed_ms','weight_dependency_ms','routed_remaining_ms',
                      'post_routed_ms','dense_ffn_ms'):
            if by_layer[layer,'lru'].get(phase) in ('',None):
                continue
            values={m:float(by_layer[layer,m][phase]) for m in METHODS}
            rows.append(dict(layer=layer,trigger=int(layer in ANCHORS),phase=phase,**values,
                             new6544_minus_lru=values['new6544']-values['lru'],
                             new6788_minus_6544=values['new6788']-values['new6544']))
    return by_layer,rows


def kernel_windows(samples, kernel_rows):
    """CUDA-event envelopes and CUPTI kernel durations from the same forwards."""
    from .warm_block_layer_report import stages
    out = []
    for m in METHODS:
        layers = defaultdict(lambda: defaultdict(list))
        for sample in samples['kernel',m]:
            timeline = sample['model_timeline']['tokens']
            require(len(timeline) == 8, 'Model-stream and kernel token counts differ')
            for _, _, token_layers in timeline:
                require(len(token_layers) == 27, 'Missing model-stream layer')
                for layer,(marks, _, wait, _, _) in enumerate(token_layers):
                    for k,t in stages(marks,wait,layer).items():
                        layers[layer][k].append(t)
        for r in kernel_rows:
            if r['method'] != m or r['role'] not in ('routed','attention','gate','dense_ffn'):
                continue
            role,scope = r['role'],r['layer']
            ids = ROLES[role]
            if scope != 'all':
                ids = ids & (ANCHORS if scope=='trigger_moe' else MOES-ANCHORS if scope=='other_moe' else {int(scope)})
            def ms(phase):
                return sum(fmean(layers[i][phase]) for i in ids)/NS
            wait = ms('weight_dependency') if role=='routed' else None
            span = ms('routed_remaining')+wait if role=='routed' else ms(role)
            out.append(dict(method=m,role=role,layer=scope,model_stream_ms=span,
                            explicit_weight_wait_ms=wait,kernel_active_ms=r['kernel_ms_token'],
                            internal_gap_ms=r['internal_gap_ms_token'],
                            late_host_launch_lower_ms=r['observed_late_submit_lower_ms_token']))
    return out


def cells(vals,precision=3):
    return ' | '.join(fmt(v,precision) for v in vals)


HOST_LABELS = {
    'root_call_to_prior_marker':'根入口至原计时标记（原边界之前）',
    'prior_marker_to_inner_model':'原根标记至主干模型入口','inner_model_to_embedding':'主干模型入口至 embedding 调用',
    'embedding_entry_to_output':'embedding 调用至输出','embedding_output_hooks':'embedding 输出回调',
    'embedding_exit_to_dense_block':'embedding 回调结束至第 0 层入口（含位置编码准备）',
    'dense_block_to_attention':'第 0 层入口至 attention 调用','dense_attention_entry_to_output':'第 0 层 attention 调用至输出',
    'dense_attention_output_hooks':'attention 输出回调','attention_exit_to_dense_norm':'attention 回调结束至归一化调用',
    'dense_norm_prehooks_and_forward':'dense 归一化前回调及前向','dense_norm_output_hooks':'dense 归一化输出回调',
    'dense_norm_exit_to_ffn':'dense 归一化结束至 FFN 调用','dense_ffn_entry_to_output':'dense FFN 调用至输出',
    'dense_ffn_output_hooks':'dense FFN 输出回调','dense_residual_and_block_exit':'FFN 回调结束至残差相加与层返回',
    'dispatch_before':'根前置分派检查','dispatch_after':'根分派恢复','dispatch_identity_check':'核对真实分派身份',
    'dispatch_context_check':'核对分派上下文','observer_pre_lru':'LRU 的 Token 开始回调',
    'observer_pre_predict':'预测器的 Token 开始回调','observer_lease':'平台资源状态检查',
    'publish_begin_and_enqueue':'准备并发布 begin','actor_submit_begin':'begin 入队',
    'actor_submit_first1':'首层真实输入入队','rotary_before_dense':'位置编码模块',
}


def write_summary(folder, data, long, host, kernels):
    by_layer, layer_rows = long
    kindex={(r['role'],r['layer'],r['method']):r for r in kernels}
    host_index={(r['kind'],r['phase'],r['method']):r for r in host if r['steps']=='all'}
    names=list(data['host','new6544'][0]['phase_order'])
    lines=['# 三种执行路径从第 0 层起的时间差','',
           '80 道 WildChat 的原始逐层轨迹用于定位差异。另对相同两道题、每题前 8 次真实 decode，分别观测模型主线程及实际 GPU kernel。'
           '每种运行方式的两组短测独立执行。所有差值均在相同测量方式、相同输入和对齐的真实步内计算。','',
           '## 80 题的第 0 层进度','',
           '| 模型流区间，ms/Token | 按需 LRU | 6544 | 6788 |','|---|---:|---:|---:|']
    vals={m:by_layer[0,m] for m in METHODS}
    for label, value in [('Token 入口至第 0 层入口',lambda r:float(r['ffn_from_token_ms'])-float(r['enter_to_ffn_ms'])),
                         ('第 0 层入口至 attention 输出',lambda r:float(r['attention_ms'])),
                         ('attention 输出至 dense FFN 输出',lambda r:float(r['dense_ffn_ms'])),
                         ('Token 入口至第 0 层 FFN 输出',lambda r:float(r['ffn_from_token_ms']))]:
        lines.append('| '+label+' | '+cells(value(vals[m]) for m in METHODS)+' |')
    lines.extend(['','第 0 层没有路由专家。预测路径在模型入口发布开始消息，保留 embedding 与第 0 层 attention 的真实输出，'
                  '在 dense FFN 前将两条向量交给后台；每条 BF16 向量 4,096 字节。第 1 层的专家已经驻留，'
                  '它的输入用于维护历史；这一步的历史键投影推迟至第一个预测组提交之后。','',
                  '## 两题的主线程时间','',
                  '每格为主线程墙钟 / 该线程实际占用 CPU 的毫秒数。区间按 hook 顺序划分。墙钟与线程 CPU 的差可包含阻塞、'
                  '等待或失去调度，无法仅凭两只时钟归给某一把锁。未经过的嵌套操作留空。','',
                  '| 区间 | 按需 LRU | 6544 | 6788 |','|---|---:|---:|---:|'])
    for phase in names:
        def host_cell(m):
            r=host_index.get(('phases',phase,m))
            return '—' if r is None or not r['observations'] else f"{r['wall_ms']:.3f} / {r['thread_cpu_ms']:.3f}"
        lines.append(f"| {HOST_LABELS.get(phase,phase)} | "+' | '.join(host_cell(m) for m in METHODS)+' |')
    # Root dispatch hooks registered by the measured request may run before the old root marker.
    # Restrict the explanation to the same boundaries; never add nested timings to parent phases.
    root_seg=names[names.index('prior_marker_to_inner_model'):names.index('dense_block_to_attention')]
    for m,ml in zip(METHODS[1:],NAMES[1:]):
        diff=lambda k,f:host_index['phases',k,m][f]-host_index['phases',k,'lru'][f]
        top=max(root_seg,key=lambda k:diff(k,'wall_ms'))
        lines.extend(['', f"{ml} 从原根标记到第 0 层入口，主线程墙钟比 LRU 增加 {sum(diff(k,'wall_ms') for k in root_seg):+.3f} ms，"
                         f"该线程 CPU 时间差为 {sum(diff(k,'thread_cpu_ms') for k in root_seg):+.3f} ms。"
                         f"最大的区间差出现在{HOST_LABELS[top]}（墙钟 {diff(top,'wall_ms'):+.3f} ms，线程 CPU {diff(top,'thread_cpu_ms'):+.3f} ms）。"])
    lines.extend(['','以下主线程调用可嵌套；它们的耗时单独列示。','',
                  '| 调用 | 按需 LRU | 6544 | 6788 |','|---|---:|---:|---:|'])
    for k in data['host','new6544'][0]['nested_fields']:
        values=[host_index.get(('nested',k,m)) for m in METHODS]
        if any(v and v['observations'] for v in values):
            lines.append(f"| {HOST_LABELS.get(k,k)} | "+' | '.join(
                f"{r['wall_ms']:.3f} / {r['thread_cpu_ms']:.3f}" if r and r['observations'] else '—' for r in values)+' |')
    lines.extend(['','[主线程原始区间汇总，含首步、后续步和嵌套操作](host_phases.csv)','',
                  '## 两题真实 GPU kernel 与 kernel 间隔','',
                  '各表项均按 16 个 decode 步平均。attention 包含输入归一化及其相关调用。'
                  '间隔取本角色同一模型流相邻 kernel 之间的时间，其中可能有其他工作。最后一列使用模型线程 CUDA launch API 与下一 kernel 的关联，'
                  '只给出已能证明主线程尚未调用 launch 的时间下界。仅在三个方法相同角色完整覆盖时给数值。','',
                  '| 角色（范围） | 方法 | kernel 数/Token | kernel 执行 ms | 相邻 kernel 间隔 ms | 有关联 API 的相邻对/总对 | 晚发射下界 ms |',
                  '|---|---|---:|---:|---:|---:|---:|'])
    for role,scope,desc in [('embedding','0','词嵌入'),('attention','0','第 0 层 attention'),('dense_norm','0','第 0 层 FFN 前归一化'),
                             ('dense_ffn','0','第 0 层 dense FFN'),('attention','all','全部 attention'),
                             ('gate','all','全部真实 Gate'),('routed','all','全部路由专家'),('shared','all','全部共享专家')]:
        for m,ml in zip(METHODS,NAMES):
            r=kindex[role,scope,m]
            lines.append(f"| {desc} | {ml} | {fmt(r['kernels_per_token'],1)} | {fmt(r['kernel_ms_token'])} | "
                         f"{fmt(r['internal_gap_ms_token'])} | {r['api_pairs']}/{r['pairs']} | "
                         f"{fmt(r['observed_late_submit_lower_ms_token'])} |")
    lines.extend(['','下列是同一短测内的差值。相邻 kernel 的启动间隔与 GPU 执行区分统计；'
                  '其他流正在复制专家或模型线程处理预取，均可能与此区间重叠。','',
                  '| 对照减基线 | 路由专家 kernel 执行差 ms/Token | 路由角色相邻 kernel 间隔差 ms/Token |'
                  ' attention kernel 执行差 ms/Token | attention 角色相邻 kernel 间隔差 ms/Token |','|---|---:|---:|---:|---:|'])
    for m,ref in (('new6544','lru'),('new6788','lru'),('new6788','new6544')):
        differences=[]
        for role in ('routed','attention'):
            x,y=kindex[role,'all',m], kindex[role,'all',ref]
            for field in ('kernel_ms_token','internal_gap_ms_token'):
                differences.append(x[field]-y[field] if x[field] is not None and y[field] is not None else None)
        lines.append('| '+NAMES[METHODS.index(m)]+' 减 '+NAMES[METHODS.index(ref)]+' | '+' | '.join(fmt(d,3,True) for d in differences)+' |')
    lines.extend(['','[按物理层和触发位置的 kernel 明细](kernel_roles.csv) · [CUPTI 覆盖与缺失原因](kernel_coverage.csv)','',
                  '## 后续层的集中位置','',
                  '| 80题，第 1–26 层的层内 FFN 用时差合计 | 6544 减 LRU | 6788 减 LRU |',
                  '|---|---:|---:|'])
    for label,subset in [('七个预测触发层（1、5、9、13、17、21、25）',ANCHORS),('其他十九个 MoE 层',MOES-ANCHORS)]:
        rows=[r for r in layer_rows if r['phase']=='enter_to_ffn_ms' and r['layer'] in subset]
        lines.append(f"| {label} | "+' | '.join(f"{sum(r[m]-r['lru'] for r in rows):+.3f} ms" for m in METHODS[1:])+' |')
    lines.extend(['','在触发层，同一历史行用于后续四层的预测。当前实现先给出最近目标，再逐个计算并发布更深目标，同时维护真实历史；'
                  '其余层仍观测真实分支与原生 Gate。调度器也会处理到期预取、驻留命中及补搬。各区间可以看出差距积累在哪里，'
                  '具体一次等锁、线程争用或内存带宽影响需对应的独立观测。','',
                  '[同一短测的模型流区间与实际计算](kernel_windows.csv) · [80 题逐层阶段差](layer_phases_80.csv) · '
                  '[80 题主报告与无等待层步](../../deepseek_wildchat_projected_layer_progress_v2/report/summary.md)',''])
    (folder/'summary.md').write_text('\n'.join(lines),encoding='utf-8')


def report(root):
    root=Path(root)
    folder=root/'report'
    folder.mkdir(exist_ok=True,parents=True)
    prev=prior_results()
    samples,digests=short_samples(root)
    long=long_layers(prev[0])
    host=host_stats(samples)
    kernels,statuses=kernel_stats(samples)
    tables={'host_phases.csv':host,'kernel_roles.csv':kernels,'kernel_coverage.csv':statuses,
            'kernel_windows.csv':kernel_windows(samples,kernels),
            'layer_phases_80.csv':long[1]}
    for name,rows in tables.items():
        write_csv(folder/name,rows)
    write_summary(folder,samples,long,host,kernels)
    proof=folder/'complete.json'
    atomic_json(proof,dict(passed=True,requests=2,steps_per_request=8,methods=list(METHODS),samples=digests,
                           earlier_report_sha256=sha_file(LONG/'report/complete.json'),
                           files={name:sha_file(folder/name) for name in (*tables,'summary.md')}))
    return proof
