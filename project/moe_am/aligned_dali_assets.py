"""Offline DALI recovery archive. Never launches a model, converter or build script."""

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import stat
from tempfile import TemporaryDirectory
import zipfile

from .aligned_dali import CUDA, CONFIG_HASH, RESULT, WORK, verify
from .common import read_json, sha_file
from .paper_wildchat_supervisor import budget
from .spec import BASE_IMAGE


SHM = Path('/dev/shm')
EXECUTION = Path('/opt/moe/data/execution/aligned_five_v1')
RESULTS = Path('/opt/moe/data/results/aligned_five_v1')
DESTINATION = EXECUTION / 'assets/dali'
LIMIT = 230 << 20
ARCHIVE = 'dali.zip'
RECEIPT = 'manifest.json'
MANIFEST_SHA256 = 'b4c985be70ac618f04523c8ceeec6cac940c70557827128be9202cda67e9d443'
COMPILER = Path('moe_inf_a306c25_1127/compiler')
DALI = WORK.relative_to(SHM)
LINKS = {'libcuda.so': '/dali-cuda12/stubs/libcuda.so', 'libcudart.so': f'{CUDA}/lib/libcudart.so.13'}
TREES = ('source/ktransformers', 'source/third_party', 'source/greedy_cuda', 'python')
TOOLS = ('prepare-source.py', 'convert-checkpoint.py', 'build-cuda.py', 'check-cpu.py',
         'llama-shared/libllama.so', 'source/README.md', 'source/LICENSE')
CUDA_TREES = ('bin', 'nvvm', 'include/crt', 'include/cccl')


def allowance(amount):
    if not 0 <= amount <= LIMIT:
        raise ValueError('DALI recovery archive exceeds 230 MiB')
    return budget(amount, root=RESULTS, execution=EXECUTION)


def binding():
    path = RESULT / 'timing/deepseek/config.json'
    if sha_file(path) != CONFIG_HASH['deepseek']:
        raise ValueError('DALI v4 receipt changed')
    return read_json(path)


def inputs(root, config):
    """Select only runtime trees, converter tools, compiler mounts and their licenses."""
    files = {DALI / name for name in (*TOOLS, *config['vendor_files'])}
    trees = [root / DALI / part for part in TREES]
    trees += [root / COMPILER / 'nvidia/cu13' / part for part in CUDA_TREES]
    trees += sorted((root / COMPILER).glob('*.dist-info'))
    for tree in trees:
        if tree.is_symlink() or not tree.is_dir():
            raise ValueError(f'Missing original DALI dependency: {tree}')
        for path in tree.rglob('*'):
            if path.is_symlink():
                raise ValueError(f'Unexpected symlink in DALI source: {path}')
            if path.is_dir() or {'__pycache__', '.git'} & set(path.parts):
                continue
            if path.suffix.lower() in {'.gguf', '.safetensors', '.log', '.pyc', '.pyo', '.pt', '.o'}:
                continue
            files.add(path.relative_to(root))
    for link, expected in LINKS.items():
        if os.readlink(root / DALI / 'lib' / link) != expected:
            raise ValueError(f'Original DALI linker target changed: {link}')
    return sorted(files)


def pack(root, stage, config):
    records = {}
    path = stage / ARCHIVE
    with zipfile.ZipFile(path, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for relative in inputs(root, config):
            source = root / relative
            mode = source.lstat().st_mode
            if not stat.S_ISREG(mode):
                raise ValueError(f'Expected regular file: {source}')
            item = zipfile.ZipInfo(relative.as_posix())
            item.compress_type = zipfile.ZIP_DEFLATED
            data = source.read_bytes()
            records[item.filename] = [len(data), bool(mode & 0o111), hashlib.sha256(data).hexdigest()]
            archive.writestr(item, data)
            if path.stat().st_size > LIMIT:
                raise ValueError('DALI recovery archive exceeds 230 MiB')
    record = dict(schema=1, image=BASE_IMAGE, config=CONFIG_HASH['deepseek'],
                  gguf_sha256=config['gguf_sha256'], gguf_bytes=config['gguf_bytes'],
                  archive_sha256=sha_file(path), files=records)
    with (stage / RECEIPT).open('x') as output:
        json.dump(record, output, sort_keys=True, separators=(',', ':'))


def checked_path(name):
    part = PurePosixPath(name)
    if (part.as_posix() != name or part.is_absolute() or '..' in part.parts or '\\' in name
            or not any(part.is_relative_to(parent) and part != parent for parent in (DALI, COMPILER))
            or part.is_relative_to(DALI / 'model') or part.is_relative_to(DALI / 'lib')
            or part.suffix.lower() in {'.log', '.gguf', '.safetensors'}):
        raise ValueError(f'Unsafe DALI recovery member: {name}')
    return part


def validate(folder, config, *, extract_to=None):
    """Check every member, not just the ZIP checksum. Never follow links from the ZIP."""
    path, meta = folder / ARCHIVE, folder / RECEIPT
    size = path.stat().st_size + meta.stat().st_size
    if size > LIMIT:
        raise ValueError('DALI recovery package exceeds 230 MiB')
    if folder == DESTINATION and sha_file(meta) != MANIFEST_SHA256:
        raise ValueError('DALI recovery manifest does not match the original archive')
    record = read_json(meta)
    if (record['schema'] != 1 or record['image'] != BASE_IMAGE or record['config'] != CONFIG_HASH['deepseek']
            or record['gguf_sha256'] != config['gguf_sha256'] or record['gguf_bytes'] != config['gguf_bytes']
            or record['archive_sha256'] != sha_file(path)):
        raise ValueError('DALI archive checksum or binding mismatch')
    files = record['files']
    for name, expected in config['vendor_files'].items():
        if files[str(DALI / name)][2] != expected:
            raise ValueError(f'Unexpected DALI dependency: {name}')
    required = [DALI / tool for tool in TOOLS]
    required += [COMPILER / 'nvidia/cu13' / tool for tool in ('bin/nvcc', 'nvvm/bin/cicc')]
    if any(str(name) not in files for name in required):
        raise ValueError('Incomplete DALI recovery tools')
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(files):
            raise ValueError('Unexpected recovery members')
        for member in archive.infolist():
            relative = checked_path(member.filename)
            length, executable, expected = files[member.filename]
            if member.file_size != length or type(executable) is not bool or member.is_dir():
                raise ValueError(f'Invalid recovery metadata: {relative}')
            data = archive.read(member)
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f'Corrupt recovery member: {relative}')
            if extract_to is not None:
                dest = extract_to / relative
                dest.parent.mkdir(parents=True, exist_ok=True)
                with dest.open('xb') as output:
                    output.write(data)
                dest.chmod(0o755 if executable else 0o644)
    return dict(files=len(files), bytes=size, archive_sha256=record['archive_sha256'],
                manifest_sha256=sha_file(meta), unpacked_bytes=sum(item[0] for item in files.values()))


def create():
    if DESTINATION.exists() or DESTINATION.is_symlink():
        raise FileExistsError(DESTINATION)
    allowance(LIMIT)
    config = verify('deepseek')
    verify('qwen')
    with TemporaryDirectory(prefix='dali-backup-', dir=SHM) as temporary:
        stage = Path(temporary)
        pack(SHM, stage, config)
        report = validate(stage, config)
        allowance(report['bytes'])
        DESTINATION.mkdir(mode=0o700, parents=True, exist_ok=False)
        try:
            for name in (ARCHIVE, RECEIPT):
                with (stage / name).open('rb') as source, (DESTINATION / name).open('xb') as output:
                    shutil.copyfileobj(source, output, 1 << 20)
                    output.flush()
                    os.fsync(output.fileno())
            if validate(DESTINATION, config) != report:
                raise ValueError('Published DALI archive differs from the staged copy')
            return dict(report, budget=allowance(0))
        except BaseException:
            # Only this invocation's newly created output can be rolled back.
            for name in (ARCHIVE, RECEIPT):
                (DESTINATION / name).unlink(missing_ok=True)
            DESTINATION.rmdir()
            raise


def restore(folder, root, config):
    """Require two new, private trees. No extraction into existing dependencies."""
    targets = [root / DALI, root / COMPILER]
    if any(t.exists() or t.is_symlink() for t in targets) or (root / COMPILER.parent).is_symlink():
        raise FileExistsError('Refusing to replace existing DALI or compiler paths')
    report = validate(folder, config)
    created = []
    try:
        for target in targets:
            target.mkdir(mode=0o700, parents=True, exist_ok=False)
            created.append(target)
        if validate(folder, config, extract_to=root) != report:
            raise ValueError('Recovery package changed during restoration')
        lib = root / DALI / 'lib'
        lib.mkdir()
        for name, link in LINKS.items():
            (lib / name).symlink_to(link)
        (root / DALI / 'model').mkdir()
        for name, (_, _, checksum) in read_json(folder / RECEIPT)['files'].items():
            if sha_file(root / checked_path(name)) != checksum:
                raise ValueError(f'Failed DALI readback: {name}')
    except BaseException:
        for target in created:
            shutil.rmtree(target)
        raise
    return dict(report, restored=[str(t) for t in targets], gguf_restored=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['create', 'verify', 'restore', 'rehearse'])
    action = parser.parse_args().action
    if action == 'create':
        result = create()
    elif action == 'verify':
        result = dict(validate(DESTINATION, binding()), budget=allowance(0))
    elif action == 'restore':
        result = restore(DESTINATION, SHM, binding())
    else:
        with TemporaryDirectory(prefix='dali-restore-', dir=SHM) as temporary:
            result = restore(DESTINATION, Path(temporary), binding())
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    main()
