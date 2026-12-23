"""Read-only execution/storage appendix for the fixed WildChat coarse bank.

This module imports no scientific implementation and reads no tensor payloads.
It supplements, rather than changes, the frozen scientific report. Missing
measurements remain null: a container lifetime is not model load or export time.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import struct
import tempfile


STAGES = (200, 400, 800, 1000)
DEFAULT_ROOT = Path('/opt/moe/data/results/deepseek_wildchat_coarse_v1')
DEFAULT_EXECUTION = Path('/opt/moe/data/execution/deepseek_wildchat_coarse_v1')
_MAX_JSON = 32 << 20
_MAX_HEADER = 8 << 20
_WIDTH = {'BOOL': 1, 'U8': 1, 'I8': 1, 'U16': 2, 'I16': 2,
          'F16': 2, 'BF16': 2, 'U32': 4, 'I32': 4, 'F32': 4,
          'U64': 8, 'I64': 8, 'F64': 8}
_GROUP = {**dict.fromkeys(('a', 'ffn', 'values_a', 'values_m'), 'raw_a_m'),
          **dict.fromkeys(('keys_a', 'keys_m'), 'retrieval_keys'),
          'flags': 'validity_flags',
          **dict.fromkeys(('router_residual', 'dense_m0', 'attention_a0'), 'validation_state'),
          **dict.fromkeys(('expert_ids', 'expert_weights', 'router_logits'), 'native_route_labels'),
          **dict.fromkeys(('decode_steps', 'absolute_positions', 'input_token_ids',
                           'next_token_ids'), 'token_metadata')}


def timestamp_ns(value):
    """Parse ISO UTC/offset timestamps without discarding Docker nanoseconds."""
    if not isinstance(value, str) or value.startswith('0001-'):
        return None
    match = re.fullmatch(r'(\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d)(?:\.(\d{1,9}))?(Z|[+-]\d\d:\d\d)', value)
    if not match:
        return None
    base, fraction, zone = match.groups()
    try:
        dt = datetime.fromisoformat(base + ('+00:00' if zone == 'Z' else zone))
        epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
        delta = dt.astimezone(timezone.utc) - epoch
    except ValueError:
        return None
    return ((delta.days * 86400 + delta.seconds) * 1_000_000_000
            + int((fraction or '').ljust(9, '0')))


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False).encode()).hexdigest()


def _seconds(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def _duration(start, end):
    return (end - start) / 1e9 if start is not None and end is not None and end >= start else None


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent,
                                     prefix='.' + path.name, delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write('\n')
    os.replace(temporary, path)


def _write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if fields:
            writer.writeheader()
            for row in rows:
                writer.writerow({k: json.dumps(v, ensure_ascii=False, sort_keys=True)
                                 if isinstance(v, (dict, list)) else v for k, v in row.items()})


def _plain_files(root, excluded=None):
    """Never follow directory or file symlinks, including model references."""
    for folder, dirs, files in os.walk(root, followlinks=False):
        dirs[:] = sorted(d for d in dirs if not (Path(folder) / d).is_symlink()
                         and (excluded is None or Path(folder) / d != excluded))
        for name in sorted(files):
            path = Path(folder) / name
            if not path.is_symlink() and stat.S_ISREG(path.stat().st_mode):
                yield path


class _Reader:
    def __init__(self, roots):
        self.roots = tuple(Path(p).resolve() for p in roots)
        self.sources = {}

    def owned(self, path):
        path = Path(path)
        if path.is_symlink():
            raise ValueError('Input symlink is outside the plain-file audit boundary: ' + str(path))
        resolved = path.resolve()
        if not any(resolved.is_relative_to(root) for root in self.roots):
            raise ValueError('Audit input is outside its own result/execution roots: ' + str(path))
        return resolved

    def read(self, path, optional=True):
        path = self.owned(path)
        if not path.exists() and optional:
            return {}
        if not path.is_file() or path.stat().st_size > _MAX_JSON:
            raise ValueError('Missing or oversized JSON receipt: ' + str(path))
        data = path.read_bytes()
        self.sources[str(path)] = hashlib.sha256(data).hexdigest()
        value = json.loads(data)
        if not isinstance(value, dict):
            raise ValueError('Receipt must be a JSON object: ' + str(path))
        return value


def safetensor_header(path):
    """Account for bytes from the actual header and stat, without reading data."""
    path = Path(path)
    size = path.stat().st_size
    with path.open('rb') as stream:
        first = stream.read(8)
        if len(first) != 8:
            raise ValueError('Truncated safetensors header')
        length = struct.unpack('<Q', first)[0]
        if length < 2 or length > _MAX_HEADER or 8 + length > size:
            raise ValueError('Invalid/oversized safetensors header length')
        encoded = stream.read(length)
    header = json.loads(encoded)
    if not isinstance(header, dict):
        raise ValueError('Safetensors header is not an object')
    tensors, spans = [], []
    for name, tensor in header.items():
        if name == '__metadata__':
            continue
        if not isinstance(tensor, dict):
            raise ValueError('Invalid tensor descriptor')
        dtype, shape, offsets = tensor.get('dtype'), tensor.get('shape'), tensor.get('data_offsets')
        if dtype not in _WIDTH or not isinstance(shape, list) or any(type(n) is not int or n < 0 for n in shape):
            raise ValueError('Unsupported dtype or invalid shape')
        if not isinstance(offsets, list) or len(offsets) != 2 or any(type(n) is not int for n in offsets):
            raise ValueError('Invalid tensor offsets')
        begin, end = offsets
        payload = math.prod(shape) * _WIDTH[dtype]
        if begin < 0 or end < begin or end - begin != payload or 8 + length + end > size:
            raise ValueError('Tensor payload does not agree with shape/offsets/file size')
        spans.append((begin, end))
        tensors.append({'tensor': name, 'category': _GROUP.get(name, 'other_tensor_payload'),
                        'dtype': dtype, 'shape': shape, 'payload_bytes': payload})
    previous = 0
    for begin, end in sorted(spans):
        if begin != previous:
            raise ValueError('Tensor offsets overlap or contain an unexplained gap')
        previous = end
    return {'header_bytes': 8 + length, 'tensor_payload_bytes': sum(t['payload_bytes'] for t in tensors),
            'unclassified_trailing_bytes': size - (8 + length + previous),
            'header_sha256': hashlib.sha256(first + encoded).hexdigest(), 'tensors': tensors}


def _phase(path, launch):
    argv = launch.get('argv', [])
    if any('coarse_execution_audit' in str(arg) for arg in argv):
        return 'execution-audit', 'supplement'
    name = re.sub(r'_\d{8}T\d{6}_[0-9a-f]+$', '', path.name)
    return name.removeprefix('wildchat-'), 'core'


def _attempts(root, execution, reader):
    # Archived phase seals can bind an older attempt to its exact source set.
    seals = {}
    receipt_dirs = [root / 'receipts']
    for folder, dirs, _ in os.walk(execution / 'superseded', followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(folder) / d).is_symlink()]
        if Path(folder).name == 'receipts':
            receipt_dirs.append(Path(folder))
            dirs[:] = []
    for directory in receipt_dirs:
        for path in sorted(directory.glob('*.json')):
            value = reader.read(path)
            if value.get('attempt'):
                attempt = reader.owned(value['attempt'])
                seals[str(attempt)] = (path, value)
    rows = []
    for path in sorted((execution / 'guard' / 'attempts').glob('*')):
        if not path.is_dir() or path.is_symlink():
            continue
        launch = reader.read(path / 'launch.json')
        terminal = reader.read(path / 'terminal.json')
        complete = reader.read(path / 'complete.json')
        release = reader.read(path / 'release.json')
        phase, role = _phase(path, launch)
        started, finished = timestamp_ns(terminal.get('StartedAt')), timestamp_ns(terminal.get('FinishedAt'))
        wall = _duration(started, finished)
        exit_code = terminal.get('ExitCode') if terminal else complete.get('exit_code')
        terminal_valid = bool(terminal) and terminal.get('Running') is False and wall is not None
        if complete.get('business_revoked'):
            state = 'revoked'
        elif terminal_valid and exit_code != 0:
            state = 'failed'
        elif terminal_valid and exit_code == 0 and complete.get('passed') is True and release.get('released') is True:
            state = 'success'
        else:
            state = 'incomplete'
        bound = seals.get(str(path.resolve()))
        sources = bound[1].get('sources') if bound else None
        row = {'attempt': str(path), 'phase': phase, 'role': role, 'state': state,
               'launched_at': launch.get('time'), 'launch_ns': timestamp_ns(launch.get('time')),
               'started_at': terminal.get('StartedAt'), 'started_ns': started,
               'finished_at': terminal.get('FinishedAt'), 'finished_ns': finished,
               'guard_complete_at': complete.get('time'), 'container_wall_s': wall,
               'duration_reason': None if wall is not None else 'No valid completed Docker start/finish interval',
               'gpu_requested': launch.get('gpu', complete.get('GPU')), 'exit_code': exit_code,
               'oom_killed': terminal.get('OOMKilled'), 'business_revoked': complete.get('business_revoked'),
               'resource_release_verified': release.get('released'), 'terminal_present': bool(terminal),
               'guard_complete_present': bool(complete),
               'source_sha256': _digest(sources) if sources else None,
               'source_receipt': str(bound[0]) if bound else None,
               'source_reason': None if sources else 'No exact-attempt bound source receipt; latest sources not attributed retroactively'}
        rows.append(row)
    return rows


def _phase_costs(attempts):
    phases = defaultdict(list)
    for row in attempts:
        phases[(row['role'], row['phase'])].append(row)
    result = []
    for (role, phase), rows in sorted(phases.items()):
        counts = Counter(r['state'] for r in rows)
        row = {'phase': phase, 'role': role, 'attempts': len(rows),
               **{state + '_attempts': counts[state] for state in ('success', 'failed', 'revoked', 'incomplete')}}
        for state in ('success', 'failed', 'revoked', 'incomplete'):
            times = [r['container_wall_s'] for r in rows if r['state'] == state and r['container_wall_s'] is not None]
            row[state + '_known_container_wall_s'] = sum(times) if times else None
        row['unknown_container_intervals'] = sum(r['container_wall_s'] is None for r in rows)
        result.append(row)
    return result


def _union_ns(intervals):
    total, stop = 0, None
    for start, end in sorted(intervals):
        if stop is None or start > stop:
            total += end - start
        elif end > stop:
            total += end - stop
        stop = end if stop is None else max(stop, end)
    return total


def _markers(root, reader):
    names = ['prepare_complete.json', 'collection/smoke/complete.json',
             'collection/validation/complete.json', 'report/publication.json', 'complete.json']
    for n in STAGES:
        names.extend((f'collection/build/complete_{n:04d}.json', f'selection/{n}/complete.json',
                      f'validation/{n}/complete.json'))
    return [{'path': name, 'passed': reader.read(root / name).get('passed') is True} for name in names]


def _memory_row(phase, path, value):
    return {'phase': phase, 'source_path': str(path),
            'rss_snapshot_bytes': value.get('rss_bytes'), 'pss_snapshot_bytes': value.get('pss_bytes'),
            'process_lifetime_ru_maxrss_bytes': value.get('peak_rss_bytes'),
            'gpu_finite_sample_peak_bytes': value.get('sampled_device_peak_bytes'),
            'gpu_peak_allocated_bytes': value.get('torch_peak_allocated_bytes'),
            'gpu_peak_reserved_bytes': value.get('torch_peak_reserved_bytes'),
            'gpu_sample_target_bytes': value.get('sampled_gpu_target_bytes'),
            'gpu_sample_count': value.get('samples'),
            'semantics': 'RSS/PSS are snapshots; ru_maxrss is process-lifetime high-water, not a phase delta; GPU finite-rate sample is not a hard bound',
            'isolated_temporary_peak_bytes': None,
            'temporary_reason': 'No isolated temporary/copy/workspace peak was instrumented; payload bytes are not RAM peak'}


def _stage_data(root, reader):
    costs, memory, captures = [], [], []
    seen_captures = set()
    phases = [('smoke', None), ('validation', None)] + [('build', n) for n in STAGES]
    for kind, n in phases:
        directory, suffix = root / 'collection' / kind, f'_{n:04d}' if n is not None else ''
        phase = 'smoke' if kind == 'smoke' else 'collect-' + kind + (f'-{n}' if n else '')
        setup_path, memory_path = directory / ('setup' + suffix + '.json'), directory / ('memory' + suffix + '.json')
        setup, mem = reader.read(setup_path), reader.read(memory_path)
        manifest = reader.read(directory / ('trace_manifest' + suffix + '.json'))
        worker = reader.read(root / 'worker_receipts' / (phase + '.json'))
        if not any((setup, mem, manifest, worker)):
            continue
        elapsed = []
        for item in manifest.get('traces', []):
            path = Path(item['metadata_path'])
            if not path.is_absolute():
                path = directory / path
            metadata = reader.read(path, optional=False)
            if item.get('metadata_sha256') and reader.sources[str(path.resolve())] != item['metadata_sha256']:
                raise ValueError('Accepted request metadata SHA changed: ' + str(path))
            key = (kind, str(item.get('id', item.get('request_id'))))
            seconds = _seconds(metadata.get('collection_wall_seconds'))
            elapsed.append(seconds)
            if key not in seen_captures:
                captures.append({'kind': kind, 'first_stage': n, 'request_id': key[1],
                                 'category': item.get('category'), 'n_decode': metadata.get('n_decode'),
                                 'accepted_capture_wall_s': seconds, 'metadata_path': str(path),
                                 'scope': 'Hooked generation, CPU keys, serialization and hash; not pure model decode'})
                seen_captures.add(key)
        costs.append({'phase': phase, 'successful_worker_wall_s': _seconds(worker.get('wall_seconds')),
                      'successful_science_elapsed_s': None, 'latest_setup_wall_s': _seconds(setup.get('setup_seconds')),
                      'accepted_cumulative_capture_s': sum(elapsed) if elapsed and all(x is not None for x in elapsed) else None,
                      'capture_requests': len(elapsed), 'isolated_model_load_s': None,
                      'isolated_key_build_s': None, 'isolated_export_s': None,
                      'unmeasured_reason': 'Setup includes model/assets/tokenizer/Gate preparation; keys included in captures; no isolated model/key/export timer',
                      'source_sha256': _digest(worker['sources']) if worker.get('sources') else None})
        if mem:
            memory.append(_memory_row(phase, memory_path, mem))
    for kind in ('selection', 'validation'):
        for n in STAGES:
            directory = root / kind / str(n)
            proof = reader.read(directory / 'complete.json')
            detail = reader.read(directory / 'selection.json') if kind == 'selection' else proof
            if not proof and not detail:
                continue
            phase = ('select-' if kind == 'selection' else 'validate-') + str(n)
            worker = reader.read(root / 'worker_receipts' / (phase + '.json'))
            costs.append({'phase': phase, 'successful_worker_wall_s': _seconds(worker.get('wall_seconds')) if worker.get('passed') else None,
                          'successful_science_elapsed_s': _seconds(proof.get('elapsed_s')) if proof.get('passed') else None,
                          'selection_current_attempt_inner_s': _seconds(detail.get('elapsed_this_attempt_s')),
                          'isolated_model_load_s': None, 'isolated_key_build_s': None, 'isolated_export_s': None,
                          'unmeasured_reason': 'Successful receipt excludes earlier interrupted attempts; export/load/temporary costs were not isolated and are not inferred by subtraction',
                          'source_sha256': _digest(worker['sources']) if worker.get('sources') else None,
                          'binding_id': proof.get('binding_id')})
            if detail.get('memory'):
                memory.append(_memory_row(phase, directory / ('selection.json' if kind == 'selection' else 'complete.json'), detail['memory']))
    for phase in ('contracts', 'prepare', 'report'):
        path = root / 'worker_receipts' / (phase + '.json')
        worker = reader.read(path)
        if worker:
            costs.append({'phase': phase, 'successful_worker_wall_s': _seconds(worker.get('wall_seconds')) if worker.get('passed') else None,
                          'source_sha256': _digest(worker['sources']) if worker.get('sources') else None})
    return costs, memory, captures


def _storage(root, execution, output):
    files, tensors, seen = [], [], {}
    for scope, directory in (('results', root), ('execution', execution)):
        for path in _plain_files(directory, excluded=output):
            info = path.stat()
            identity = (info.st_dev, info.st_ino)
            unique = identity not in seen
            row = {'scope': scope, 'path': str(path), 'file_bytes': info.st_size,
                   'allocated_filesystem_bytes': info.st_blocks * 512, 'unique_storage': unique,
                   'same_inode_as': seen.get(identity), 'tensor_payload_bytes': None,
                   'safetensors_header_bytes': None, 'tensor_breakdown_error': None,
                   'classification': 'metadata_json' if path.suffix in ('.json', '.jsonl') else 'other_file'}
            seen.setdefault(identity, str(path))
            if path.suffix == '.safetensors':
                row['classification'] = 'safetensors'
                try:
                    detail = safetensor_header(path)
                    row.update(tensor_payload_bytes=detail['tensor_payload_bytes'],
                               safetensors_header_bytes=detail['header_bytes'],
                               unclassified_trailing_bytes=detail['unclassified_trailing_bytes'],
                               header_sha256=detail['header_sha256'])
                    for value in detail['tensors']:
                        tensors.append({'path': str(path), 'unique_storage': unique, **value})
                except (ValueError, OSError, struct.error) as error:
                    row['tensor_breakdown_error'] = str(error)
            files.append(row)
    categories = defaultdict(int)
    for row in tensors:
        if row['unique_storage']:
            categories[row['category']] += row['payload_bytes']
    unique_files = [row for row in files if row['unique_storage']]
    result = {'file_entries': len(files), 'unique_inodes': len(unique_files),
              'unique_file_bytes': sum(r['file_bytes'] for r in unique_files),
              'unique_allocated_filesystem_bytes': sum(r['allocated_filesystem_bytes'] for r in unique_files),
              'tensor_payload_by_category_bytes': dict(categories),
              'parsed_tensor_payload_bytes': sum(categories.values()),
              'safetensors_header_bytes': sum(r['safetensors_header_bytes'] or 0 for r in unique_files),
              'metadata_json_jsonl_file_bytes': sum(r['file_bytes'] for r in unique_files if r['classification'] == 'metadata_json'),
              'unparsed_safetensors_files': sum(r['tensor_breakdown_error'] is not None for r in unique_files),
              'scope': 'Actual files under own ROOT+EXEC only; symlinks and this output directory excluded; hardlinks counted once. Filesystem bytes are not resident RAM.'}
    return files, tensors, result


def buildreport(root=DEFAULT_ROOT, execution=DEFAULT_EXECUTION, output=None, final=False):
    """Build a derived appendix; final=True requires every core completion marker."""
    root, execution = Path(root).resolve(), Path(execution).resolve()
    output = Path(output).resolve() if output is not None else root / 'execution_audit'
    if not output.is_relative_to(root) or output == root:
        raise ValueError('Audit output must be a new subdirectory of its own results ROOT')
    reader = _Reader((root, execution))
    observed_at = _utc_now()
    markers = _markers(root, reader)
    core_complete = all(row['passed'] for row in markers)
    if final and not core_complete:
        raise ValueError('Final execution audit requires all core completion markers')
    attempts = _attempts(root, execution, reader)
    costs, memory, captures = _stage_data(root, reader)
    files, tensors, storage = _storage(root, execution, output)
    core = [r for r in attempts if r['role'] == 'core']
    starts = [r['launch_ns'] for r in core if r['launch_ns'] is not None]
    intervals = [(r['started_ns'], r['finished_ns']) for r in core if r['container_wall_s'] is not None]
    complete_receipt = reader.read(root / 'complete.json')
    final_anchors = [timestamp_ns(complete_receipt.get('at'))] + [end for _, end in intervals]
    final_anchors = [n for n in final_anchors if n is not None]
    end = max(final_anchors) if final and final_anchors else timestamp_ns(observed_at)
    begin = min(starts) if starts else None
    envelope = {'state': 'complete' if final else 'observed_incomplete',
                'core_markers_complete': core_complete, 'start_ns': begin, 'end_ns': end,
                'envelope_wall_s': _duration(begin, end), 'observed_at': observed_at,
                'known_container_interval_union_s': _union_ns(intervals) / 1e9,
                'known_container_interval_sum_s': sum(r['container_wall_s'] for r in core if r['container_wall_s'] is not None),
                'unknown_container_intervals': sum(r['container_wall_s'] is None for r in core),
                'scope': 'Earliest recorded own core launch to core completion/latest known core exit (final), or observed_at (incomplete); includes intervening waits/retries, excludes earlier code development and unrecorded prelaunch wait. Sum/union of container intervals are separate, not campaign wall.'}
    capture_times = [r['accepted_capture_wall_s'] for r in captures]
    summary = {'schema': 'coarse-execution-audit-v1', 'passed': True, 'final': bool(final),
               'root': str(root), 'execution': str(execution), 'observed_at': observed_at,
               'campaign': envelope, 'core_markers': markers, 'attempt_count': len(attempts),
               'storage': storage, 'unique_accepted_capture_count': len(captures),
               'unique_accepted_capture_wall_s': sum(capture_times) if capture_times and all(v is not None for v in capture_times) else None,
               'unmeasured': {'isolated_model_load_s': None, 'isolated_key_construction_s': None,
                              'isolated_export_s': None, 'isolated_temporary_peak_bytes': None,
                              'reason': 'No separate timers/peak instrumentation exist in frozen receipts; not inferred from payloads or differences of overlapping timers'},
               'helper_source': {'path': str(Path(__file__).resolve()),
                                 'sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()},
               'input_receipt_sha256': reader.sources}
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (('attempts', attempts), ('phase_costs', _phase_costs(attempts)),
                       ('stage_costs', costs), ('accepted_request_costs', captures),
                       ('memory', memory), ('storage_files', files), ('tensor_payloads', tensors)):
        _write_csv(output / (name + '.csv'), rows)
    _write_json(output / 'summary.json', summary)
    def display(value):
        return '未测/未知' if value is None else f'{value:.6f}' if isinstance(value, float) else str(value)
    text = ('# WildChat 固定粗库执行与存储附录\n\n'
            f'状态：{"核心实验完成后的最终附录" if final else "截至观察时点的未完成附录"}。'
            '本附录只读取已有结果与自身执行记录，不调用模型或 GPU，不补做性能实验。\n\n'
            f'已记录自身 attempt {len(attempts)} 次。以首次可核验启动为起点的日历跨度为 '
            f'{display(envelope["envelope_wall_s"])} 秒；已知容器区间并集 '
            f'{display(envelope["known_container_interval_union_s"])} 秒。两者口径不同，不以 worker 时长之和冒充整轮墙钟。'
            f'缺少完整 Docker 起止区间 {envelope["unknown_container_intervals"]} 次，未补零。\n\n'
            'attempts.csv 保留退出、撤销、释放与来源绑定；phase_costs.csv 分列成功、失败、撤销和未完成尝试。'
            'stage_costs.csv 中选择和验证 elapsed 只代表该次成功调用，失败恢复成本在 attempt 表单列。'
            'accepted_request_costs.csv 对累计建库清单去重；采集成本包含 CPU 建键、保存和校验，不能称为纯 decode 延迟。\n\n'
            f'唯一 inode 实际文件 {storage["unique_file_bytes"]} 字节，已解析 tensor payload '
            f'{storage["parsed_tensor_payload_bytes"]} 字节；原始 a/m、FP32 键、标记及辅助标签分别列于 tensor_payloads.csv。'
            '文件大小、磁盘分配块与进程内存不是同一指标，硬链接只计一次；输出目录不计入输入存储。\n\n'
            'memory.csv 的 RSS/PSS 是记录时点快照，ru_maxrss 是进程生命周期高水位，不能当作阶段独立增量；'
            'GPU allocated/reserved 与有限频率采样峰值分别保留，采样目标不等于瞬时硬上限。'
            '独立模型加载、键构建、导出和临时/副本/工作区峰值未单独测量，明确留空，不从总时间相减或 payload 大小推断。\n\n'
            '全部来源收据 SHA 与本附录独立源码 SHA 见 summary.json；本附录不改变冻结科学版本。\n')
    (output / 'summary.md').write_text(text, encoding='utf-8')
    outputs = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.iterdir())
               if p.is_file() and p.name != 'publication.json'}
    _write_json(output / 'publication.json', {'passed': True, 'final': bool(final),
        'at': _utc_now(), 'helper_source_sha256': summary['helper_source']['sha256'], 'outputs': outputs})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--execution', type=Path, default=DEFAULT_EXECUTION)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    result = buildreport(args.root, args.execution, args.output, final=args.final)
    print(json.dumps({'passed': result['passed'], 'final': result['final'],
                      'attempts': result['attempt_count'], 'campaign': result['campaign']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
