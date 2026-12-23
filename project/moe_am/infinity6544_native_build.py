"""Stage the pinned native runtime with bounded, deadline-aware prefetch."""
import difflib
import json
import os
from pathlib import Path
import shutil
import subprocess

from .common import atomic_json, sha_file

UPSTREAM = Path('/dev/shm/moe_inf_a306c25_1127')
STAGE = UPSTREAM.with_name('moe_inf_a306c25_6544_1127')
BUILD = Path('/opt/moe/data/execution/deepseek_infinity_6544_v1/native')
EXTENSION = '_store.cpython-312-x86_64-linux-gnu.so'
ORIGINAL = '9eede867eb115b5e1f1fd2fae43491076baf791779b55aea0a3394b41b573741'


def change(path, edits, patch):
    original = (UPSTREAM / path).read_text()
    updated = original
    for before, after, count in edits:
        if updated.count(before) != count:
            raise ValueError(f'Upstream source differs in {path}: {before!r}')
        updated = updated.replace(before, after)
    (STAGE / path).write_text(updated)
    patch.extend(difflib.unified_diff(original.splitlines(keepends=True),
                                      updated.splitlines(keepends=True),
                                      f'a/{path}', f'b/{path}'))


def edit_sources():
    patch = []
    path = 'core/prefetch/task_scheduler.h'
    change(path, [
        ('      unified_queue_[priority].clear();\n',
         '      unified_queue_[priority].clear();\n', 2),
        ('    std::lock_guard<std::mutex> lock(unified_mutex_);\n'
         '    for (std::uint32_t priority = 1; priority < NUM_PRIORITY; priority++) {',
         '    std::lock_guard<std::mutex> lock(unified_mutex_);\n'
         '    CancelAllScheduledLocked();\n'
         '    for (std::uint32_t priority = 1; priority < NUM_PRIORITY; priority++) {', 1),
        ('  std::int64_t GetInflightPrefetchBytes();',
         '  std::int64_t GetInflightPrefetchBytes();\n'
         '  void SetScheduledDemandActive(bool active);', 1),
        ('  void GPUThreadFunc(int gpu_id, int thread_id);',
         '  void GPUThreadFunc(int gpu_id, int thread_id);\n'
         '  void RunScheduled(const TaskPtr& task);\n'
         '  void CancelAllScheduledLocked();\n'
         '  void FinishScheduledLocked(const TaskPtr& task, const char* outcome,\n'
         '                             std::int64_t transfer_ns, std::int64_t bytes);', 1),
        ('  std::mutex prefetch_accounting_mutex_;\n'
         '  PrefetchQueueAccounting prefetch_accounting_;\n'
         '  std::unordered_map<std::uint32_t, std::uint64_t> tensor_generation_;\n'
         '  std::unordered_map<std::uint32_t, std::int64_t> tensor_layer_;',
         '  // Access these with unified_mutex_. The GPU worker runs one copy.\n'
         '  std::deque<TaskPtr> scheduled_prefetch_;\n'
         '  std::int64_t scheduled_bytes_ = 0;\n'
         '  bool scheduled_demand_active_ = false;', 1),
    ], patch)
    path = 'core/prefetch/task_scheduler.cpp'
    original = (UPSTREAM / path).read_text()
    start = original.index('PrefetchAdmission ArcherTaskPool::AdmitPrefetchTasks(')
    end = original.index('std::string ArcherTaskPool::DebugString(', start)
    implementation = Path(__file__).with_name('infinity6544_scheduled.inc').read_text()
    change(path, [
        (original[start:end], implementation + '\n', 1),
        ('    if (task == nullptr) {\n      lock.unlock();\n      SKIP_TO_NEXT_ITERATION',
         '    if (task == nullptr && !scheduled_demand_active_ &&\n'
         '        !scheduled_prefetch_.empty() &&\n'
         '        scheduled_prefetch_.front()->dst_device.index() == gpu_id) {\n'
         '      auto scheduled = scheduled_prefetch_.front();\n'
         '      scheduled_prefetch_.pop_front();\n'
         '      lock.unlock();\n'
         '      RunScheduled(scheduled);\n'
         '      continue;\n'
         '    }\n\n'
         '    if (task == nullptr) {\n      lock.unlock();\n      SKIP_TO_NEXT_ITERATION', 1),
    ], patch)
    path = 'core/model/model_topology.h'
    change(path, [('  static std::atomic<std::int64_t> expert_h2d_bytes_total_;',
                   '  static std::atomic<std::int64_t> expert_h2d_bytes_total_;\n'
                   '  static std::atomic<std::int64_t> routed_h2d_bytes_total_;', 1)], patch)
    path = 'core/model/model_topology.cpp'
    original = (UPSTREAM / path).read_text()
    import re
    sites = re.findall(r'(?m)^( +)ArcherTopologyHandle::expert_h2d_bytes_total_\.fetch_add\(\n'
                       r' +byte_size, std::memory_order_relaxed\);', original)
    if len(sites) != 3:
        raise ValueError('Expected the three native node H2D branches')
    transfer_edits = []
    for pad in dict.fromkeys(sites):
        line = (pad + 'ArcherTopologyHandle::expert_h2d_bytes_total_.fetch_add(\n' +
                pad + '    byte_size, std::memory_order_relaxed);')
        transfer_edits.append((line, line + '\n' + pad + 'if (is_sparse) {\n' +
            pad + '  ArcherTopologyHandle::routed_h2d_bytes_total_.fetch_add(\n' +
            pad + '      byte_size, std::memory_order_relaxed);\n' + pad + '}', sites.count(pad)))
    change(path, [
        ('std::atomic<std::int64_t> ArcherTopologyHandle::expert_h2d_bytes_total_{0};',
         'std::atomic<std::int64_t> ArcherTopologyHandle::expert_h2d_bytes_total_{0};\n'
         'std::atomic<std::int64_t> ArcherTopologyHandle::routed_h2d_bytes_total_{0};', 1),
        ('  expert_h2d_bytes_total_.store(0, std::memory_order_relaxed);',
         '  expert_h2d_bytes_total_.store(0, std::memory_order_relaxed);\n'
         '  routed_h2d_bytes_total_.store(0, std::memory_order_relaxed);', 1),
        *transfer_edits,
    ], patch)
    path = 'core/python/py_archer_prefetch.cpp'
    change(path, [('  py::class_<PrefetchAdmission>(m, "prefetch_admission")',
                   '  m.def("set_6544_demand_active", [](bool active) {\n'
                   '    kTaskPool->SetScheduledDemandActive(active);\n'
                   '  });\n'
                   '  m.def("routed_h2d_bytes_total", [] {\n'
                   '    return ArcherTopologyHandle::routed_h2d_bytes_total_.load(\n'
                   '        std::memory_order_relaxed);\n'
                   '  });\n\n'
                   '  py::class_<PrefetchAdmission>(m, "prefetch_admission")', 1)], patch)
    (BUILD / 'scheduled_prefetch.patch').write_text(''.join(patch))


def build():
    if sha_file(UPSTREAM / 'moe_infinity' / EXTENSION) != ORIGINAL:
        raise ValueError('Pinned upstream module changed')
    BUILD.mkdir(parents=True, exist_ok=True)
    STAGE.mkdir()
    shutil.copytree(UPSTREAM, STAGE, dirs_exist_ok=True, symlinks=True,
                    ignore=shutil.ignore_patterns('*mmap*', '*.log', '__pycache__'))
    edit_sources()
    # Keep the compiler/options identical. Only build the upstream _store extension.
    setup = (STAGE / 'setup.py').read_text()
    marker = '    ext_modules=ext_modules,'
    if setup.count(marker) != 1:
        raise ValueError('Unexpected setuptools extension list')
    (STAGE / 'setup.py').write_text(setup.replace(
        marker, '    ext_modules=[ext for ext in ext_modules if ext.name == "moe_infinity._store"],'))
    command = (UPSTREAM / 'build_pinned4.sh').read_text()
    command = command.replace(str(UPSTREAM), str(STAGE))
    command = command.replace('moe-official-lru-pin-build4-20261127', 'moe-infinity-6544-build-v1')
    (BUILD / 'build.sh').write_text(command)
    with (BUILD / 'build.log').open('wb') as log:
        subprocess.run(['/bin/bash', str(BUILD / 'build.sh')], stdout=log, stderr=subprocess.STDOUT, check=True)
    binary = STAGE / 'moe_infinity' / EXTENSION
    if sha_file(binary) == ORIGINAL:
        raise RuntimeError('Build did not produce the experiment module')
    with binary.open('rb') as source, (BUILD / (EXTENSION + '.gz')).open('wb') as dest:
        subprocess.run(['gzip', '-n', '-c'], stdin=source, stdout=dest, check=True)
    atomic_json(BUILD / 'build.json', dict(passed=True, sha256=sha_file(binary),
        original_sha256=ORIGINAL, patch_sha256=sha_file(BUILD / 'scheduled_prefetch.patch'),
        archive_sha256=sha_file(BUILD / (EXTENSION + '.gz')), stage=str(STAGE)))


if __name__ == '__main__':
    build()
