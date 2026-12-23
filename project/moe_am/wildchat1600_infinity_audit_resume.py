"""Resume the Qwen author backend with its existing numerical audit contract."""

from argparse import ArgumentParser
from collections import Counter
import hashlib
from pathlib import Path
import shutil
import subprocess
from time import monotonic
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import qwen36_wildchat_retest as retest
from . import wildchat1600_infinity_restart as repair
from . import wildchat1600_queue as queue
from . import wildchat1600_runtime as runtime
from .common import atomic_json, digest, read_json, sha_file
from .qwen36_spec import EXPERTS, LAYERS, TOP_K


ENTRY = 'moe_am.wildchat1600_infinity_audit_resume'
UNIT = 'moe-wildchat1600-two-models-v9'
SOURCE = Path(__file__)
PREFIX = 11
PREVIOUS_WORKER = '6f41c369fb934d7d92e966a4290204b9'
PREVIOUS_ATTEMPT = queue.EXECUTION / 'guard/attempts/ecf-w1600-qwen-infinity_20261208T184906_c2e47070'
RECEIPT = queue.EXECUTION / 'recovery/qwen-infinity-numerical-audit.json'
FIELDS = ('generated_ids', 'stop_reason', 'decode_steps', 'native_sha256')

rebind = repair.rebind
launch = rebind(queue.launch, UNIT=UNIT, ENTRY=ENTRY)


def compare(result, reference):
    changed = [key for key in FIELDS if result[key] != reference[key]]
    first = None
    if 'generated_ids' in changed:
        old, new = reference['generated_ids'], result['generated_ids']
        first = next((i for i, (a, b) in enumerate(zip(old, new), 1) if a != b), min(len(old), len(new)) + 1)
    return dict(changed_fields=changed, first_changed_generated_token=first)


def verify_native_routes(result, routes):
    ids = routes.numpy()
    steps = result['decode_steps']
    if ids.dtype.name != 'int64' or (tuple(ids.shape) != (steps, LAYERS, TOP_K) if steps else ids.size != 0):
        raise ValueError('The native route grid failed the Qwen Top-8 shape check')
    if steps:
        sorted_ids = ids.copy()
        sorted_ids.sort(axis=-1)
        if ((sorted_ids[..., 0] < 0).any() or (sorted_ids[..., -1] >= EXPERTS).any()
                or (sorted_ids[..., 1:] == sorted_ids[..., :-1]).any()):
            raise ValueError('The author backend returned an invalid native expert set')
    if hashlib.sha256(ids.tobytes()).hexdigest() != result['native_sha256']:
        raise ValueError('The Qwen native route grid differs from its recorded identity')


def audit(index, result):
    path = f'{index:04d}.json'
    reference = read_json(queue.directory('qwen', 'ours') / 'requests' / path)
    if digest(result['input_ids']) != reference['model_input_sha256']:
        raise ValueError(f'The Qwen author backend changed the frozen model input for request {index + 1}')
    values = dict(bf16_reference=compare(result, reference))
    if index < repair.OLD_COUNT:
        values['previous_infinity'] = compare(result, read_json(repair.ARCHIVE / 'requests' / path))
    result['native_audit'] = values


class AuditedRequests(runtime.Requests):
    save = _derive(runtime.Requests.save, ((
        "    path = self.folder / 'requests' / f'{self.index:04d}.json'",
        "    values['native_audit'] = item['native_audit']\n"
        "    path = self.folder / 'requests' / f'{self.index:04d}.json'",
    ),))


def qwen_engine(run, lifetime):
    measure = retest.measure

    def measure_with_audit(model, tokenizer, backend, scorer, bank, row, guard, maximum):
        if run.index == PREFIX:
            # Recover the EAM and cache context of the failed request. The saved
            # prefix remains the source of the first eleven timing receipts.
            started = monotonic()
            replayed = []
            queue.progress(*repair.TARGET, 'replaying_prefix', completed=PREFIX, total=queue.COUNT)
            for index, prefix_row in enumerate(run.rows[:PREFIX]):
                guard()
                output, route = measure(model, tokenizer, backend, scorer, bank, prefix_row, guard, maximum)
                verify_native_routes(output, route)
                saved = read_json(run.folder / 'requests' / f'{index:04d}.json')
                if digest(output['input_ids']) != saved['model_input_sha256']:
                    raise ValueError('The replayed prefix changed the frozen model input')
                replayed.append(dict(request=index + 1, **compare(output, saved)))
            atomic_json(run.attempt / 'resume_prefix.json', dict(rows=replayed, seconds=monotonic()-started))
            queue.progress(*repair.TARGET, 'measuring', completed=PREFIX, total=queue.COUNT)
        result, routes = measure(model, tokenizer, backend, scorer, bank, row, guard, maximum)
        verify_native_routes(result, routes)
        return result, routes

    # Only the audit callback changes in the frozen 7 GB engine adapter.
    with patch.object(retest, 'measure', measure_with_audit):
        rebind(repair.qwen_engine, verify_prefix=audit)(run, lifetime)


def prepare():
    queue.budget(16 << 20)
    release = read_json(PREVIOUS_ATTEMPT / 'release.json')
    end = read_json(PREVIOUS_ATTEMPT / 'terminal.json')
    log = queue.EXECUTION / 'workers' / PREVIOUS_WORKER / 'engine.log'
    if (not release['released'] or not release['gpu_release']['verified'] or release['gpu_release']['remaining_owned_gpu']
            or end['Pid'] != 0 or end['Running'] or end['OOMKilled'] or end['ExitCode'] != 1
            or 'The memory repair changed the original generation or route at request 12' not in log.read_text()):
        raise ValueError('The previous interrupted attempt does not match the numerical audit failure')
    rows, stream = queue.cohort()
    folder = queue.directory(*repair.TARGET)
    cfg = repair.configuration(*repair.TARGET, rows, stream, verify_reference=True)
    done = queue.completed_rows(folder, rows, digest(cfg))
    if (read_json(folder / 'config.json') != cfg or len(done) < PREFIX
            or any(row['attempt'] != PREVIOUS_WORKER for row in done[:PREFIX])):
        raise ValueError('The saved Infinity prefix or 7 GB runtime has changed')
    snapshot = queue.EXECUTION / 'source' / SOURCE.name
    if not snapshot.exists():
        shutil.copyfile(SOURCE, snapshot)
    if sha_file(SOURCE) != sha_file(snapshot):
        raise ValueError('The Qwen audit adapter changed after preparation')
    receipt = dict(source_sha256=sha_file(SOURCE), frozen_config_sha256=sha_file(folder / 'config.json'),
                   allocator_repair_sha256=sha_file(repair.RECEIPT), release_sha256=sha_file(PREVIOUS_ATTEMPT / 'release.json'),
                   prefix_receipts={f'{i:04d}.json': sha_file(folder / 'requests' / f'{i:04d}.json') for i in range(PREFIX)},
                   next_request=PREFIX + 1, original_policy='qwen36_wildchat_retest.verify_smoke')
    if RECEIPT.exists() and read_json(RECEIPT) != receipt:
        raise ValueError('The Qwen numerical audit provenance changed')
    atomic_json(RECEIPT, receipt)


def report(rows):
    repair.report(rows)
    accepted = queue.accepted(*repair.TARGET, rows)
    if accepted is not None:
        results, _ = accepted
        count = {'previous_infinity': Counter(), 'bf16_reference': Counter()}
        samples = Counter()
        for row in results:
            path = f"{row['index']:04d}.json"
            values = row.get('native_audit')
            if values is None:
                if row['index'] >= PREFIX:
                    raise ValueError('A resumed request is missing its numerical audit')
                values = dict(previous_infinity=compare(row, read_json(repair.ARCHIVE / 'requests' / path)),
                              bf16_reference=compare(row, read_json(queue.directory('qwen', 'ours') / 'requests' / path)))
            for ref, comparison in values.items():
                samples[ref] += 1
                count[ref].update(comparison['changed_fields'])
        directory = queue.ROOT / 'report'
        atomic_json(directory / 'qwen_infinity_numerical_audit.json', dict(compared=samples, differing_requests=count))
        path = directory / 'summary.md'
        text = path.read_text(encoding='utf-8') + (
            'MoE-Infinity 使用作者的原生分派与专家合并。以逐题收据报告生成和路由差异，'
            '同一请求的生成长度以该后端实际输出为准。'
            '续跑时重放前 11 题以恢复运行上下文，前 11 题沿用已保存的正式计时。'
            '完整统计见 [Qwen MoE-Infinity 数值核对](qwen_infinity_numerical_audit.json)。\n')
        tmp = path.with_suffix('.audit.tmp')
        tmp.write_text(text, encoding='utf-8')
        tmp.replace(path)


def run_stage(family, method, cfg):
    if (family, method) == repair.TARGET:
        rebind(queue.run_stage, ENTRY=ENTRY)(family, method, cfg)
    else:
        repair.run_stage(family, method, cfg)


def run():
    queue.require_controller_limits()
    prepare()
    rebind(repair.run, launch=launch, report=report, run_stage=run_stage)()


def execute(action, path):
    job = read_json(path)
    if (job['family'], job['method']) != repair.TARGET or sha_file(SOURCE) != read_json(RECEIPT)['source_sha256']:
        raise ValueError('The numerical audit is scoped to the frozen Qwen Infinity stage')
    if action == 'worker':
        with patch.object(queue, 'ENTRY', ENTRY):
            runtime.worker(path)
    else:
        rebind(runtime.engine, Requests=AuditedRequests, qwen_engine=qwen_engine)(path)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('launch', 'run', 'worker', 'engine', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    if args.action == 'launch':
        subprocess.run(launch(), check=True)
    elif args.action == 'run':
        run()
    elif args.action == 'status':
        print(read_json(queue.ROOT / 'status.json'))
    else:
        execute(args.action, args.job)


if __name__ == '__main__':
    main()
