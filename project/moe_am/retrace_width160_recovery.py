"""Resume the 160-prompt sweep with bounded Qwen checkpoint reads at startup."""
from pathlib import Path
from shutil import copyfile
import sys
from time import monotonic, sleep
from unittest.mock import patch

from paper80_v2.resident import _derive
from . import retrace_width160 as sweep
from .common import read_json, sha_file
from .deepseek_grouped_13g import rebind

ENTRY = 'moe_am.retrace_width160_recovery'
SOURCE = Path(__file__).resolve()
SNAPSHOT = sweep.EXECUTION/'source'/SOURCE.name
RECORD = sweep.ROOT/'recovery'/'qwen_pin.json'
CHUNK = 16 << 20
launch = rebind(sweep.launch, ENTRY=ENTRY)
guarded_stage = rebind(sweep.guarded_stage, ENTRY=ENTRY)
stage = rebind(sweep.stage, guarded_stage=guarded_stage)
original_qwen = sweep.base.qwen_engine


def copy_projection(pinned, source, guard):
    """Retain one contiguous pinned allocation per projection, copying along axis 0."""
    if source.shape != pinned.shape or source.dtype != pinned.dtype or not len(source):
        raise ValueError('Invalid Qwen projection')
    per_row = source[0].nbytes
    if not 0 < per_row <= CHUNK:
        raise ValueError('Unsupported Qwen projection row size')
    stride = CHUNK // per_row
    for i in range(0, len(source), stride):
        pinned[i:i+stride].copy_(source[i:i+stride])
        sleep(0)
        guard()


def qwen_engine(run, lifetime):
    from . import qwen36_prefill_cache as cache, qwen36_grouped_runtime as runtime

    def mark(phase, layer=None, name=None):
        print('Qwen init', phase, layer, name, round(monotonic(), 3), flush=True)

    def read_pages(weight, guard, name):
        import torch
        if weight.nbytes <= CHUNK:
            return
        mark('read checkpoint pages', name=name)
        # Fault in the mapped file before CUDA may hold a driver lock for the copy.
        raw = memoryview(weight.view(torch.uint8).numpy()).cast('B')
        for offset in range(0, len(raw), CHUNK):
            part = raw[offset:offset+CHUNK]
            sum(part[::4096])
            _ = part[-1]
            guard()

    load = _derive(runtime.load_model, ((
        '                    gpu_bytes += weight.nbytes',
        '                    gpu_bytes += weight.nbytes\n                    read_pages(weight, guard, name)',
    ),), read_pages=read_pages)
    bounded = _derive(cache.pin_projections, (
        ('for _, _, block, _ in modules.values():', 'for layer, (_, _, block, _) in modules.items():'),
        ('            pinned = torch.empty_like(source, pin_memory=True)',
         "            mark('allocate', layer, name)\n            pinned = torch.empty_like(source, pin_memory=True)"),
        ('            pinned.copy_(source)',
         "            mark('copy', layer, name)\n            copy_projection(pinned, source, guard)"),
    ), mark=mark, copy_projection=copy_projection)
    mark('load')
    with (patch.object(runtime, 'load_model', load),
          patch.object(cache, 'pin_projections', bounded)):
        original_qwen(run, lifetime)


def record():
    sweep.prior.queue.require_controller_limits()
    sweep.budget(96 << 20)
    if not SNAPSHOT.exists():
        copyfile(SOURCE, SNAPSHOT)
    if sha_file(SOURCE) != sha_file(SNAPSHOT):
        raise ValueError('Changed Qwen initialization adapter')
    sweep.base.hp.freeze(RECORD, dict(source=str(SNAPSHOT), sha256=sha_file(SNAPSHOT),
        schedule=sha_file(sweep.ROOT/'schedule.json'), chunk_bytes=CHUNK,
        scope='Qwen initialization only, pre-touch large fixed tensors and chunk CPU copies to unchanged pinned allocations',
        faults=['2c9f345e4b764e359c7176938771fe56', '585632a0429d46e7b0393a3cf911b10d']))


def main():
    if sys.argv[1:2] == ['run']:
        record()
    elif sys.argv[1:2] in (['worker'], ['engine']):
        record_info = read_json(RECORD)
        if (sha_file(SOURCE) != record_info['sha256'] or sha_file(SNAPSHOT) != record_info['sha256']
                or sha_file(sweep.ROOT/'schedule.json') != record_info['schedule']):
            raise ValueError('Recovery source or plan changed')
    with (patch.multiple(sweep, ENTRY=ENTRY, launch=launch, guarded_stage=guarded_stage, stage=stage),
          patch.object(sweep.base, 'qwen_engine', qwen_engine)):
        sweep.main()


if __name__ == '__main__':
    main()
