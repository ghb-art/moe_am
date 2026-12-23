"""Repair the native demand/prefetch ownership race in an isolated build."""

import difflib
from pathlib import Path
import shutil
import subprocess

from .common import atomic_json, read_json, sha_file
from .infinity6544_native_build import BUILD as PREVIOUS_BUILD, EXTENSION, STAGE as PREVIOUS_STAGE


STAGE = PREVIOUS_STAGE.with_name('moe_inf_residual_anchor_1127')
BUILD = PREVIOUS_BUILD.parents[1]/'deepseek_residual_anchor_v3'/'native'
DISPATCHER = Path('core/parallel/expert_dispatcher.cpp')


def repair(source):
    before = (
        '  {\n'
        '    auto expected = NodeExecState::IDLE;\n'
        '    if (!expert_node->node->exec_state.compare_exchange_strong(\n'
        '            expected, NodeExecState::FETCHING, std::memory_order_acq_rel)) {\n'
        '      if (expert_node->node->is_prefetching.load(std::memory_order_acquire)) {'
    )
    after = (
        '  for (;;) {\n'
        '    auto expected = NodeExecState::IDLE;\n'
        '    if (expert_node->node->exec_state.compare_exchange_strong(\n'
        '            expected, NodeExecState::FETCHING, std::memory_order_acq_rel)) break;\n'
        '    {\n'
        '      if (expert_node->node->is_prefetching.load(std::memory_order_acquire)) {'
    )
    failure = '      DLOG_FATAL(\n          "ExpertDispatcher::Enqueue: exec_state CAS failed'
    retry = (
        '      // The prefetch may have released its claim between the failed CAS and the flag read.\n'
        '      if (expert_node->node->exec_state.load(std::memory_order_acquire) == NodeExecState::IDLE)\n'
        '        continue;\n'
    ) + failure
    old_wait = (
        '        while (expert_node->node->exec_state.load(std::memory_order_acquire) !=\n'
        '                   NodeExecState::IDLE &&\n'
        '               !main_thread_stop_flag_.load(std::memory_order_acquire)) {\n'
        '          std::this_thread::sleep_for(std::chrono::microseconds(10));\n'
        '        }\n'
        '        if (main_thread_stop_flag_.load(std::memory_order_acquire)) break;\n'
        '        {\n'
        '          auto expected = NodeExecState::IDLE;\n'
        '          expert_node->node->exec_state.compare_exchange_strong(\n'
        '              expected, NodeExecState::FETCHING, std::memory_order_acq_rel);\n'
        '        }\n'
        '        expert_node->node->pending_dispatches.fetch_sub(\n'
        '            1, std::memory_order_acq_rel);'
    )
    new_wait = (
        '        bool claimed = false;\n'
        '        while (!main_thread_stop_flag_.load(std::memory_order_acquire)) {\n'
        '          auto expected = NodeExecState::IDLE;\n'
        '          if (expert_node->node->exec_state.compare_exchange_strong(\n'
        '                  expected, NodeExecState::FETCHING, std::memory_order_acq_rel)) {\n'
        '            claimed = true;\n'
        '            break;\n'
        '          }\n'
        '          std::this_thread::sleep_for(std::chrono::microseconds(10));\n'
        '        }\n'
        '        expert_node->node->pending_dispatches.fetch_sub(\n'
        '            1, std::memory_order_acq_rel);\n'
        '        if (!claimed) break;'
    )
    for old, new in ((before, after), (failure, retry), (old_wait, new_wait)):
        if source.count(old) != 1:
            raise ValueError('The pinned native dispatch implementation changed')
        source = source.replace(old, new)
    return source


def build():
    from .paper_wildchat_supervisor import budget

    budget(16 << 20, root=BUILD.parent.parent.parent/'results'/BUILD.parent.name,
           execution=BUILD.parent)
    previous = read_json(PREVIOUS_BUILD/'build.json')
    if previous['sha256'] != sha_file(PREVIOUS_STAGE/'moe_infinity'/EXTENSION):
        raise ValueError('The original native engine binary changed')
    BUILD.mkdir(parents=True, exist_ok=True)
    if (BUILD/'complete.json').is_file():
        return verify()
    if not STAGE.exists():
        shutil.copytree(PREVIOUS_STAGE, STAGE, symlinks=True,
                        ignore=shutil.ignore_patterns('__pycache__', '*.log'))
    original = (PREVIOUS_STAGE/DISPATCHER).read_text()
    updated = repair(original)
    target = STAGE/DISPATCHER
    if target.read_text() != updated:
        target.write_text(updated)
    patch = BUILD/'dispatch_ownership.patch'
    patch.write_text(''.join(difflib.unified_diff(
        original.splitlines(keepends=True), updated.splitlines(keepends=True),
        f'a/{DISPATCHER}', f'b/{DISPATCHER}')))
    script = BUILD/'build.sh'
    script.write_text((PREVIOUS_BUILD/'build.sh').read_text().replace(
        str(PREVIOUS_STAGE), str(STAGE)).replace(
        'moe-infinity-6544-build-v1', 'moe-residual-anchor-native-build-v1'))
    with (BUILD/'build.log').open('wb') as output:
        subprocess.run(['/bin/bash', str(script)], stdout=output, stderr=subprocess.STDOUT, check=True)
    binary = STAGE/'moe_infinity'/EXTENSION
    if previous['sha256'] == sha_file(binary):
        raise ValueError('The dispatch repair was not linked')
    archive = BUILD/(EXTENSION+'.gz')
    with binary.open('rb') as source, archive.open('wb') as output:
        subprocess.run(['gzip', '-n', '-c'], stdin=source, stdout=output, check=True)
    proof = dict(old_sha256=previous['sha256'], native_sha256=sha_file(binary),
                 cpp_sha256=sha_file(target), patch_sha256=sha_file(patch),
                 archive_sha256=sha_file(archive), builder_sha256=sha_file(Path(__file__)))
    atomic_json(BUILD/'complete.json', proof)
    return verify()


def verify():
    proof = read_json(BUILD/'complete.json')
    files = {'native_sha256': STAGE/'moe_infinity'/EXTENSION, 'cpp_sha256': STAGE/DISPATCHER,
             'patch_sha256': BUILD/'dispatch_ownership.patch',
             'archive_sha256': BUILD/(EXTENSION+'.gz'), 'builder_sha256': Path(__file__)}
    if any(sha_file(path) != proof[key] for key, path in files.items()):
        raise ValueError('The repaired native engine differs from the build receipt')
    return proof


if __name__ == '__main__':
    print(build())
