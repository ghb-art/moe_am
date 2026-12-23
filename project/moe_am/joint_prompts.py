"""Prepare common DeepSeek/Qwen3 text without changing historical prompts."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

from . import prompts as legacy
from .common import BusinessBusy, atomic_json, check_lease, digest, load_requests, now, read_json, sha_file
from .joint_spec import MODELS
from .spec import DATASETS

ALIASES = ('deepseek', 'qwen3', 'mixtral')
PROTOCOL = 'joint-qwen3-shared-prompts-native-special-tokens-v2'
TOKENIZER_FILES = legacy.TOKENIZER_FILES
common_prefix = legacy.common_prefix
encode_all = legacy.encode_all
reservoir_unique = legacy.reservoir_unique
sample_task_rows = legacy.sample_task_rows
_iter_c4 = legacy._iter_c4
_task_source_rows = legacy._task_source_rows
_output_path = legacy._output_path


def _load_tokenizers(model_paths=None):
    from transformers import AutoTokenizer

    overrides = model_paths or {}
    if set(overrides) - set(ALIASES):
        raise ValueError('Unknown joint tokenizer alias; Qwen3.5 is not an active tokenizer')
    tokenizers, fingerprints = {}, {}
    for alias in ALIASES:
        spec = MODELS[alias]
        path = Path(overrides.get(alias, spec['path'])).resolve()
        tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False)
        files = {name: sha_file(path / name) for name in TOKENIZER_FILES if (path / name).is_file()}
        if not ('tokenizer.json' in files or 'tokenizer.model' in files):
            raise ValueError('Incomplete joint tokenizer: ' + alias)
        tokenizers[alias] = tokenizer
        fingerprints[alias] = dict(path=str(path), repo=spec['repo'], revision=spec['revision'],
                                   **{'class': type(tokenizer).__module__ + '.' + type(tokenizer).__name__},
                                   files_sha256=files, add_special_tokens=True, truncation=False)
    return tokenizers, fingerprints


def _sha_text(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def _manifest_path(path):
    return Path(str(path) + '.manifest.json')


def _protect_output(path, parent_path):
    paths = [Path(path).resolve(), _manifest_path(path).resolve(),
             Path(str(path) + '.manifest.pending.json').resolve()]
    protected_models = [Path(spec['path']).resolve() for spec in MODELS.values()]
    protected_models.append(Path('/opt/moe/project/models').resolve())
    for target in paths:
        if any(target.is_relative_to(model) for model in protected_models):
            raise ValueError('Prompt output cannot overwrite preserved model assets')
    if parent_path is not None:
        parent_path = Path(parent_path).resolve()
        protected = {parent_path, _manifest_path(parent_path).resolve(),
                     Path(str(parent_path) + '.manifest.pending.json').resolve()}
        if any(target in protected for target in paths):
            raise ValueError('Prompt output cannot overwrite the historical parent JSONL or manifest')


def _read_parent(parent_path, dataset, number, lease_path):
    if parent_path is None:
        return None
    parent_path = Path(parent_path).resolve()
    if not parent_path.is_file() or not _manifest_path(parent_path).is_file():
        raise ValueError('Explicit parent prompts require an existing JSONL and preparation manifest')
    manifest_path = _manifest_path(parent_path)
    manifest = read_json(manifest_path)
    payload = parent_path.read_bytes()
    sha = hashlib.sha256(payload).hexdigest()
    if (manifest.get('passed') is not True or manifest.get('dataset') != dataset
            or manifest.get('dataset_spec') != DATASETS[dataset]
            or manifest.get('jsonl_sha256') != sha):
        raise ValueError('Historical parent identity or digest differs from its pinned source manifest')
    if manifest.get('reference_answers_codes_tests_in_generation_inputs') is not False:
        raise ValueError('Parent preparation must exclude reference answers, code and tests from inputs')
    rows = load_requests(parent_path)
    entries = manifest.get('requests', [])
    if len(rows) != number or len(entries) != number or manifest.get('request_count') != number:
        raise ValueError('Historical parent request count differs from the requested panel')
    seen_full = set()
    for row, entry in zip(rows, entries):
        check_lease(lease_path)
        source = entry.get('source', {})
        full_sha = source.get('full_document_sha256')
        if (str(entry.get('id')) != row['id'] or entry.get('prompt_sha256') != _sha_text(row['prompt'])
                or not isinstance(full_sha, str) or len(full_sha) != 64 or full_sha in seen_full):
            raise ValueError('Historical parent requests are misaligned or repeat source documents')
        if dataset != 'c4' and (source.get('input_field') != ('question' if dataset == 'gsm8k' else 'text')
                                or full_sha != entry['prompt_sha256']):
            raise ValueError('Historical task prompts must be complete question/description text')
        seen_full.add(full_sha)
    return dict(path=parent_path, manifest_path=manifest_path, payload=payload, sha256=sha,
                manifest_sha256=sha_file(manifest_path), manifest=manifest, rows=rows)


def _parent_identity(parent):
    if parent is None:
        return None
    return dict(path=str(parent['path']), jsonl_sha256=parent['sha256'],
                manifest_path=str(parent['manifest_path']), manifest_sha256=parent['manifest_sha256'])


def _configuration(dataset, number, seed, maximum, fingerprints, parent):
    return dict(protocol=PROTOCOL, dataset=dataset, dataset_spec=DATASETS[dataset],
                num_requests=number, seed=seed, max_input_tokens=maximum, tokenizers=fingerprints,
                parent=_parent_identity(parent), special_tokens='native_add_special_tokens_true',
                chat_template=False, transformers_version=legacy._dependency_version('transformers'),
                tokenizers_version=legacy._dependency_version('tokenizers'),
                implementation_sha256={name: sha_file(Path(__file__).with_name(name))
                                       for name in ('joint_prompts.py', 'prompts.py', 'joint_spec.py', 'spec.py')},
                c4_prefix_algorithm='unicode_prefix_max8192_then_reencode_proportional_shrink')


def _validate_existing(path, manifest, configuration, tokenizers, parent, lease_path):
    if (manifest.get('configuration') != configuration
            or manifest.get('tokenizers') != configuration['tokenizers']
            or manifest.get('dataset') != configuration['dataset']
            or manifest.get('dataset_spec') != configuration['dataset_spec']):
        raise ValueError('Existing joint manifest has changed identity or tokenizer fingerprints')
    legacy._validate_existing(path, manifest, configuration, tokenizers, lease_path)
    if manifest.get('parent') != _parent_identity(parent):
        raise ValueError('Existing joint parent provenance differs')
    expected_reuse = parent is not None and sha_file(path) == parent['sha256']
    if (manifest.get('parent_reused_unmodified') is not expected_reuse
            or manifest.get('old_trace_reuse_eligible') is not expected_reuse):
        raise ValueError('Existing joint parent reuse flag differs from the actual JSONL bytes')


def _check_parent_unchanged(parent):
    if parent is not None and (sha_file(parent['path']) != parent['sha256']
                               or sha_file(parent['manifest_path']) != parent['manifest_sha256']):
        raise ValueError('Historical parent changed during new prompt preparation')


def _select(dataset, parent, tokenizers, number, seed, maximum, lease_path):
    source_files = []
    changes = []
    if parent is not None:
        selected = []
        too_long = []
        for row, old in zip(parent['rows'], parent['manifest']['requests']):
            check_lease(lease_path)
            ids = encode_all(row['prompt'], tokenizers, lease_path)
            counts = {k: len(v) for k, v in ids.items()}
            source = dict(old['source'])
            prompt = row['prompt']
            if max(counts.values()) > maximum:
                too_long.append(row['id'])
                if dataset == 'c4':
                    prompt, ids = common_prefix(prompt, tokenizers, maximum, lease_path)
                    changes.append(dict(id=row['id'], reason='new_tokenizer_common_limit',
                                        old_prompt_sha256=_sha_text(row['prompt']), new_prompt_sha256=_sha_text(prompt),
                                        old_characters=len(row['prompt']), new_characters=len(prompt),
                                        before_token_counts=counts, after_token_counts={k: len(v) for k, v in ids.items()}))
                    source.update(parent_prompt_sha256=old['prompt_sha256'], prefix_char_end=len(prompt))
            selected.append(dict(id=row['id'], prompt=prompt, token_ids=ids, source=source))
        if not too_long or dataset == 'c4':
            audit = dict(parent_sampling_audit=parent['manifest'].get('sampling_audit'),
                         validated_parent_requests=number, overlong_parent_requests=len(too_long),
                         parent_request_ids_preserved=True)
            source_files = parent['manifest'].get('source_files', [])
            algorithm = ('historical_frozen_sample_byte_identical_after_joint_revalidation' if not changes
                         else 'historical_C4_sample_preserved_with_deterministic_common_prefix_shrink')
            return selected, audit, source_files, algorithm, changes
        # Tasks are resampled from complete source inputs rather than truncated.
        rows, receipt = _task_source_rows(dataset, lease_path)
        selected, audit = sample_task_rows(rows, dataset, tokenizers, number, seed, maximum, lease_path)
        source_files.append(receipt)
        old_map = {r['id']: r for r in parent['rows']}
        new_map = {r['id']: r for r in selected}
        changes = [dict(reason='complete_task_reselection_for_new_tokenizer_limit',
                        overlong_parent_request_ids=too_long,
                        removed_request_ids=sorted(set(old_map) - set(new_map)),
                        added_request_ids=sorted(set(new_map) - set(old_map)))]
        return selected, audit, source_files, 'seeded_resample_after_new_complete_task_length_filter', changes
    if dataset == 'c4':
        sampled, audit = reservoir_unique(_iter_c4(lease_path, source_files), number, seed, lease_path)
        selected = []
        for item in sampled:
            check_lease(lease_path)
            prompt, ids = common_prefix(item['text'], tokenizers, maximum, lease_path)
            source = dict(item['source'], prefix_char_end=len(prompt), full_text_characters=len(item['text']))
            identity = f"c4:en:validation:{Path(source['filename']).name}:{source['row_index']}"
            selected.append(dict(id=identity, prompt=prompt, token_ids=ids, source=source))
        algorithm = 'Algorithm_R_seeded_uniform_reservoir_over_unique_nonempty_full_documents'
    else:
        rows, receipt = _task_source_rows(dataset, lease_path)
        source_files.append(receipt)
        selected, audit = sample_task_rows(rows, dataset, tokenizers, number, seed, maximum, lease_path)
        algorithm = 'seeded_random_sample_without_replacement_after_complete_task_length_filter'
    return selected, audit, source_files, algorithm, changes


def prepare(dataset, output_path, model_paths=None, num_requests=64, seed=42,
            max_input_tokens=512, lease_path=None, parent_prompts=None):
    if dataset not in DATASETS or num_requests < 1 or max_input_tokens < 1:
        raise ValueError('Unknown dataset or invalid joint preparation parameters')
    check_lease(lease_path)
    parent_path = Path(parent_prompts).resolve() if parent_prompts is not None else None
    _protect_output(output_path, parent_path)
    parent = _read_parent(parent_path, dataset, num_requests, lease_path)
    tokenizers, fingerprints = _load_tokenizers(model_paths)
    if set(tokenizers) != set(ALIASES) or set(fingerprints) != set(ALIASES):
        raise ValueError('Exactly DeepSeek, Qwen3 and Mixtral pinned tokenizers are required')
    output, fallback = _output_path(output_path)
    _protect_output(output, parent_path)
    manifest_path = _manifest_path(output)
    pending_path = Path(str(output) + '.manifest.pending.json')
    configuration = _configuration(dataset, num_requests, seed, max_input_tokens, fingerprints, parent)
    if output.exists() or manifest_path.exists():
        if not output.is_file():
            raise ValueError('Joint prompt manifest exists without its JSONL')
        if manifest_path.is_file():
            manifest = read_json(manifest_path)
        elif pending_path.is_file():
            manifest = read_json(pending_path)
        else:
            raise ValueError('Existing JSONL lacks a joint manifest; refusing overwrite')
        _validate_existing(output, manifest, configuration, tokenizers, parent, lease_path)
        _check_parent_unchanged(parent)
        if pending_path.exists() and read_json(pending_path).get('jsonl_sha256') != manifest['jsonl_sha256']:
            raise ValueError('Pending joint manifest differs from committed prompts')
        check_lease(lease_path)
        if not manifest_path.exists():
            atomic_json(manifest_path, manifest)
        pending_path.unlink(missing_ok=True)
        print(json.dumps(dict(phase='joint_prompts_reused', dataset=dataset, prepared_jsonl=str(output),
                              manifest=str(manifest_path), parent_reused_unmodified=manifest['parent_reused_unmodified'])), flush=True)
        return output
    if pending_path.exists() and read_json(pending_path).get('configuration_sha256') != digest(configuration):
        raise ValueError('Pending joint preparation belongs to another configuration')
    selected, audit, source_files, algorithm, changes = _select(
        dataset, parent, tokenizers, num_requests, seed, max_input_tokens, lease_path)
    if len(selected) != num_requests or len({r['id'] for r in selected}) != num_requests:
        raise ValueError('Joint selected requests do not form a distinct complete panel')
    if any(set(r['token_ids']) != set(ALIASES) or max(map(len, r['token_ids'].values())) > max_input_tokens for r in selected):
        raise ValueError('Joint input exceeds its new common tokenizer contract')
    unchanged = parent is not None and not changes
    payload = parent['payload'] if unchanged else legacy._jsonl_bytes(selected)
    entries = [dict(id=r['id'], prompt_sha256=_sha_text(r['prompt']), source=r['source'],
                    token_ids=r['token_ids'], token_counts={k: len(v) for k, v in r['token_ids'].items()}) for r in selected]
    full_documents = [entry['source'].get('full_document_sha256') for entry in entries]
    if (any(not isinstance(value, str) or len(value) != 64 for value in full_documents)
            or len(set(full_documents)) != num_requests):
        raise ValueError('Joint preparation requires distinct, identified full source documents')
    manifest = dict(passed=True, created_utc=now(), dataset=dataset, dataset_spec=DATASETS[dataset],
                    configuration=configuration, configuration_sha256=digest(configuration),
                    tokenizers=fingerprints, sampling_algorithm=algorithm, sampling_audit=audit,
                    source_files=source_files, source_row_index_base=0,
                    jsonl_sha256=hashlib.sha256(payload).hexdigest(), request_count=num_requests,
                    requests=entries, parent=_parent_identity(parent), parent_reused_unmodified=unchanged,
                    prompt_changes=changes, old_trace_reuse_eligible=unchanged,
                    unique_full_document_count=len({r['source']['full_document_sha256'] for r in entries}),
                    unique_prompt_count=len({r['prompt_sha256'] for r in entries}),
                    requested_output_path=str(Path(output_path).absolute()), actual_output_path=str(output),
                    permission_fallback_used=fallback, reference_answers_codes_tests_in_generation_inputs=False,
                    C4_full_shards_saved=False, training_split_read=False)
    _check_parent_unchanged(parent)
    check_lease(lease_path)
    atomic_json(pending_path, manifest)
    fd, temporary = tempfile.mkstemp(prefix='.' + output.name, dir=output.parent)
    try:
        with os.fdopen(fd, 'wb') as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        check_lease(lease_path)
        os.replace(temporary, output)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    _validate_existing(output, manifest, configuration, tokenizers, parent, lease_path)
    _check_parent_unchanged(parent)
    check_lease(lease_path)
    atomic_json(manifest_path, manifest)
    pending_path.unlink(missing_ok=True)
    print(json.dumps(dict(phase='joint_prompts_prepared', dataset=dataset, prepared_jsonl=str(output),
                          manifest=str(manifest_path), requests=num_requests,
                          parent_reused_unmodified=unchanged, prompt_changed_count=len(changes))), flush=True)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', choices=DATASETS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--parent-prompts', type=Path)
    parser.add_argument('--num-requests', type=int, default=64)
    parser.add_argument('--max-input-tokens', type=int, default=512)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lease-path', type=Path)
    parser.add_argument('--model-path', action='append', default=[])
    args = parser.parse_args()
    overrides = {}
    for value in args.model_path:
        if '=' not in value:
            parser.error('--model-path requires ALIAS=PATH')
        alias, path = value.split('=', 1)
        if alias not in ALIASES or alias in overrides:
            parser.error('Only distinct deepseek/qwen3/mixtral model path aliases are accepted')
        overrides[alias] = path
    try:
        prepare(args.dataset, args.output, overrides, args.num_requests, args.seed,
                args.max_input_tokens, args.lease_path, args.parent_prompts)
    except BusinessBusy:
        raise SystemExit(75)


if __name__ == '__main__':
    main()
