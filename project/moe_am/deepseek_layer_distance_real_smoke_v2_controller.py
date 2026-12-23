"""One-shot guarded native smoke controller; never automatically retry."""
import argparse
import fcntl
import json
from pathlib import Path
import signal

from .common import atomic_json, now, read_json, sha_file
from .guard import run_container
from .history_prediction import configure
from .local_single_pipeline import (MODEL, REVISION, BudgetMonitor, _write_status, budget,
    check_stage, check_worker_receipt, freeze, status, validate_config, verify)
from .deepseek_layer_distance_real_smoke_v2 import ROOT, STAGE


def once(monitor, argv, *, runner=run_container):
    """A business revocation or worker failure propagates; no retry loop."""
    return runner(monitor, argv, gpu=True, label='layer-distance-real-smoke-v2-one-shot')


def run(config):
    output, execution, module, stages = validate_config(config)
    if (output != ROOT or execution != Path('/opt/moe/data/execution/deepseek_layer_distance_real_smoke_v2')
            or stages != [{'name': STAGE, 'gpu': True}]
            or module != 'moe_am.deepseek_layer_distance_real_smoke_v2'
            or config.get('worker_options') != {}):
        raise ValueError('Expected exactly the dedicated layer-distance real smoke stage')
    budget(64 << 20, execution=execution)
    output.mkdir(parents=True, exist_ok=True); execution.mkdir(parents=True, exist_ok=True)
    with (output/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            record = freeze(config)
            if check_stage(output, STAGE, record['identity']):
                return
            marker = output/'one_shot_started.json'
            if marker.exists():
                raise RuntimeError('This one-shot attempt already started; audit before a new run')
            with BudgetMonitor(directory=execution/'guard', execution=execution) as monitor:
                configure(monitor, output, MODEL)
                verify(record, output); budget(32 << 20, execution=execution)
                _write_status(output, STAGE, monitor)
                job = dict(config.get('worker_options', {}), stage=STAGE, gpu=True,
                    output_dir=str(output), model_path=str(MODEL), model_revision=REVISION,
                    identity=record['identity'], lease_path=str(monitor.path),
                    run_config_path=str(output/'run_config.json'))
                job_path = execution/'jobs'/(STAGE+'.json')
                atomic_json(job_path, job)
                atomic_json(marker, {'identity': record['identity'], 'started_at': now(),
                                     'automatic_retry': False})
                attempt = once(monitor, ['python', '-m', module, '--job', str(job_path)])
                verify(record, output); budget(execution=execution)
                receipt = check_worker_receipt(output, STAGE, record['identity'])
                atomic_json(output/'stages'/(STAGE+'.json'), {'stage': STAGE,
                    'identity': record['identity'], 'passed': True,
                    'worker_receipt_sha256': sha_file(receipt), 'attempt': str(attempt),
                    'attempt_sha256': sha_file(attempt/'complete.json'), 'completed_at': now()})
            _write_status(output, 'complete', identity=record['identity'])
        except BaseException as error:
            _write_status(output, 'stopped_error', error_type=type(error).__name__, error=str(error))
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('run', 'status'))
    parser.add_argument('--config', type=Path)
    args = parser.parse_args()
    if args.command == 'status':
        print(json.dumps(status(ROOT), ensure_ascii=False, indent=2)); return
    if args.config is None:
        parser.error('run requires --config')
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    run(read_json(args.config))


if __name__ == '__main__':
    main()
