"""Run the ReTrace feedback and joint-admission comparison on the frozen 80 prompts."""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
import fcntl
from pathlib import Path
import shlex
import shutil
from statistics import median
import subprocess
from unittest.mock import patch
from uuid import uuid4

from paper80_v2.resident import _derive

from . import retrace_review_80 as review
from .common import atomic_json, digest, now, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .retrace_feedback_core import MEMORY, NEIGHBORS, TEMPERATURE
from .retrace_feedback_runtime import PRIOR_STRENGTH, RANK_PRIOR, REUSE_MEMORY
from .retrace_pack_confirm import ROOT as HOLDOUT, Requests as HoldoutRequests
from .wildchat_oneahead_data import read_rows


PREVIOUS = review.ROOT
ROOT = PREVIOUS.with_name('deepseek_retrace_feedback80_v1')
EXECUTION = review.EXECUTION.with_name(ROOT.name)
UNIT = 'moe-retrace-feedback80-20261213-v1'
ENTRY = 'moe_am.retrace_feedback_80'
ARMS = ('demand', 'packed', 'static3', 'progressive', 'joint')
SOURCES = (*review.SOURCES, 'retrace_pack_confirm.py', 'retrace_feedback_core.py',
           'retrace_feedback_native.py', 'retrace_feedback_runtime.py',
           'retrace_feedback_report.py', Path(__file__).name)
HOLDOUT_SHA = '36a15767aa34a7a44aadef5507cd487c5dd454f7da163c46c4683c4cf86833a6'
NATIVE = ROOT / 'utility_native.json'
launch = rebind(review.launch, ENTRY=ENTRY, UNIT=UNIT)


def cohort(policy):
    if policy != 'timing':
        raise ValueError('Feedback arms use one fixed 80-prompt comparison')
    proof = read_json(HOLDOUT / 'inputs/cohort.json')
    inputs = HOLDOUT / 'inputs/holdout.jsonl'
    fingerprint = sha_file(inputs)
    rows = read_rows(inputs)
    if fingerprint != HOLDOUT_SHA or fingerprint != proof['frozen']['sha256'] or len(rows) != 80:
        raise ValueError('The frozen independent WildChat inputs differ')
    return rows, dict(path=str(inputs), rows_sha256=fingerprint,
                      order_sha256=review.QUEUE.order_sha256([row['id'] for row in rows]))


def schedule():
    return [(f'r0-{arm}', arm, 'timing', 0) for arm in ARMS]


@contextmanager
def study():
    with patch.multiple(review, ROOT=ROOT, EXECUTION=EXECUTION, ENTRY=ENTRY,
                        cohort=cohort, schedule=schedule):
        yield


def forecast_receipt(saved, config, stats):
    if 'initial_layers' in stats:
        steps = saved['decode_steps']
        anchors = [group['targets'][0] for group in config['groups']]
        ranked = stats['ranked_ids']
        if len(ranked) != 26 * steps:
            raise ValueError('Incomplete forecast fingerprint at request commit')
        saved.update(initial_layers=stats['initial_layers'], cutoff_layers=stats['cutoff_layers'],
                     group_head_sha256=digest([ranked[t*26 + l-1] for t in range(steps) for l in anchors]))
    if 'utility' in stats:
        if stats['utility'].get('copies_started', 0) != saved['decode_prefetch_copies']:
            raise ValueError('Utility decisions and native speculative copy counts differ')
        saved['utility'] = stats['utility']


class Requests(HoldoutRequests):
    save = _derive(review.Requests.save, (
        ("    path = self.folder / 'requests' / f'{self.index:04d}.json'",
         '    if stats is not None:\n'
         '        forecast_receipt(saved, self.cfg, stats)\n'
         "    path = self.folder / 'requests' / f'{self.index:04d}.json'"),
    ), forecast_receipt=forecast_receipt)


def utility_inputs():
    directory = PREVIOUS/'system/diag-probability'
    proof = directory/'measurement.json'
    document = read_json(proof)
    if not document['passed'] or document['requests'] != 8:
        raise ValueError('Expected eight frozen calibration diagnostics')
    review.QUEUE.checked_outputs(directory, document['files'])
    windows = defaultdict(list)
    for path in sorted(document['files']):
        row = read_json(directory/path)
        for _, layer, offered, gate, ids, accepted, _ in row['diagnostics']['cpu_boundaries']:
            if accepted and gate is not None and ids is not None and offered < gate <= ids:
                windows[str(layer)].append(gate - offered)
    if set(windows) != {str(layer) for layer in range(1, 27)}:
        raise ValueError('No historical pre-Gate lead estimate for every layer')
    return dict(source=str(proof), source_sha256=sha_file(proof),
                window_ns={layer: median(observed) for layer, observed in windows.items()},
                samples={layer: len(observed) for layer, observed in windows.items()},
                rank_prior=list(RANK_PRIOR), prior_count=PRIOR_STRENGTH, reuse_memory=REUSE_MEMORY)


def configuration():
    for root in (PREVIOUS, HOLDOUT):
        proof = read_json(root/'complete.json')
        if not proof['passed']:
            raise ValueError(f'Incomplete reference study {root.name}')
        review.QUEUE.checked_outputs(root, proof['files'])
    native = read_json(PREVIOUS/'native.json')
    formal = native['builds']['formal']
    review.QUEUE.checked_outputs(Path('/'), {formal['path'].lstrip('/'): formal['sha256'],
                                            formal['manifest'].lstrip('/'): formal['manifest_sha256']})
    reference = HOLDOUT/'system/r0-packed/config.json'
    baseline = read_json(reference)
    if (baseline['expert_slots'], baseline['gpu_sample_bytes'], baseline['history_pack_slots'],
            baseline['coarse_records'], baseline['fine_records']) != (428, 13000000000, 1, 384, 64):
        raise ValueError('The accepted packed baseline has different experiment settings')
    _, inputs = cohort('timing')
    return dict(inputs=inputs, holdout_sha256=sha_file(HOLDOUT/'complete.json'),
                source_config=str(reference), source_config_sha256=sha_file(reference),
                groups=baseline['groups'], copy_ns=baseline['rank6_score']['copy_ns'],
                feedback=dict(neighbors=NEIGHBORS, memory=MEMORY, temperature=TEMPERATURE),
                utility=utility_inputs(), native=native,
                sources={name: sha_file(review.SOURCE/name) for name in SOURCES},
                schedule=[list(entry) for entry in schedule()])


def build():
    from .retrace_feedback_native import build as compile_native

    compile_native(PREVIOUS/'native.json', EXECUTION/'native'/uuid4().hex, NATIVE)


def case_configuration(cfg, arm, policy):
    spec = review.config(arm, policy, cfg['sources'], None)
    expected = read_json(Path(cfg['source_config']))
    for name in ('groups', 'caps', 'rank6_score', 'model_revision', 'expert_slots',
                 'layer_slots', 'allocator_bytes', 'gpu_sample_bytes', 'timing_nodes'):
        if spec.get(name) != expected.get(name):
            raise ValueError(f'An arm changed the matched {name} setting')
    spec.update(history_pack_slots=int(arm != 'demand'), feedback_mode=arm)
    spec['reference_files'].update({cfg['source_config']: cfg['source_config_sha256'],
                                   str(HOLDOUT/'complete.json'): cfg['holdout_sha256']})
    if arm == 'joint':
        native = read_json(NATIVE)
        spec.update(cache_extension=native['path'], utility_windows=cfg['utility']['window_ns'])
        spec['reference_files'].update({native['path']: native['sha256'],
                                        native['manifest']: native['manifest_sha256']})
    return spec


def deep_engine(run, lifetime):
    from .retrace_feedback_runtime import build_engine

    build_engine(run, lifetime, review.budget)


def run():
    from .retrace_feedback_report import report

    review.QUEUE.require_controller_limits()
    EXECUTION.mkdir(exist_ok=True)
    ROOT.mkdir(exist_ok=True)
    with (EXECUTION/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        complete = ROOT/'complete.json'
        if complete.exists():
            review.QUEUE.checked_outputs(ROOT, read_json(complete)['files'])
            return
        try:
            review.budget(32 << 20)
            cfg = configuration()
            review.previous.freeze(ROOT/'config.json', cfg)
            review.previous.freeze(ROOT/'native.json', cfg['native'])
            snapshot = EXECUTION/'source'
            snapshot.mkdir(exist_ok=True)
            for name in SOURCES:
                if not (snapshot/name).exists():
                    shutil.copyfile(review.SOURCE/name, snapshot/name)
            review.QUEUE.checked_outputs(snapshot, cfg['sources'])
            (ROOT/'REPRODUCE.txt').write_text(shlex.join(launch()) + '\n', encoding='utf-8')
            for label, arm, policy, round_no in schedule():
                if arm == 'joint':
                    stage = rebind(review.previous.stage, ROOT=ROOT, EXECUTION=EXECUTION,
                                   budget=review.budget, publish=review.progress)
                    review.progress('building_utility_native', case=label)
                    stage('utility-native', NATIVE, ['python3', '-B', '-m', ENTRY, 'build'])
                spec = case_configuration(cfg, arm, policy)
                review.run_stage(label, arm, policy, round_no, spec)
                report()
            atomic_json(complete, dict(passed=True, files=report(), at=now(),
                                       requests=80 * len(schedule()), budget=review.budget()))
            review.progress('complete', cases=len(schedule()))
        except Exception as error:
            review.progress('interrupted', error=repr(error))
            raise


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('audit', 'launch', 'run', 'build', 'worker', 'engine', 'report', 'status'))
    parser.add_argument('--job', type=Path)
    args = parser.parse_args()
    with study():
        if args.action == 'audit':
            cfg = configuration()
            print(dict(requests=len(cohort('timing')[0]), arms=ARMS, input_sha256=cfg['inputs']['rows_sha256'],
                       window_layers=len(cfg['utility']['window_ns']), budget=review.budget(32 << 20)))
        elif args.action == 'launch':
            subprocess.run(launch(), check=True)
        elif args.action == 'run':
            run()
        elif args.action == 'build':
            build()
        elif args.action == 'report':
            from .retrace_feedback_report import report

            report()
        elif args.action == 'status':
            path = ROOT/'status.json'
            print(dict(state=read_json(path) if path.exists() else None, scheduled=len(schedule()),
                       sealed=[label for label, *_ in schedule() if (ROOT/'owners'/(label+'.json')).exists()]))
        else:
            job = read_json(args.job)
            with review.workspace(job):
                action = review.worker if args.action == 'worker' else review.engine
                rebind(action, Requests=Requests, deep_engine=deep_engine)(args.job)


if __name__ == '__main__':
    main()
