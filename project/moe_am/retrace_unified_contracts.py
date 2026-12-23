"""CPU checks for the two new live adapters and the Qwen native cache build."""

from contextlib import ExitStack
from tempfile import TemporaryDirectory
from pathlib import Path
import sys
from types import SimpleNamespace


def check_deep(torch):
    import numpy as np

    from .grouped_fine_history import GroupHeadHistory
    from .retrace_unified_history import DeepHistory

    def coord(name, step, group=None):
        return dict(request_id=name, document_group=group or name, decode_step=step)

    keys = np.zeros((26, 3, 64), np.float32)
    keys[:, :, 0] = 1
    values = np.zeros((3, 27, 4), np.uint16)
    values[0, 0, 0] = 0x3f80
    delta = np.zeros((26, 3, 64), np.float32)
    template = SimpleNamespace(coarse=dict(keys_a=keys, keys_m=keys, values_a=values, values_m=values,
        flags=np.full((26, 3), 0x55, np.uint8)), coarse_coordinates=[coord(n, 1) for n in ('a', 'b', 'c')],
        capacity=2, dots=SimpleNamespace(single=lambda matrix, key, _, out: np.dot(matrix, key, out=out)),
        coarse_delta=delta, fine_delta=np.empty((26, 2, 64), np.float32))
    old, new = (cls(template, (1, 3)) for cls in (GroupHeadHistory, DeepHistory))
    assert all(isinstance(value, torch.Tensor) for bank in (new.coarse, new.fine) for value in bank.values())
    assert new.coarse['keys_a'].data_ptr() == new.coarse['keys_m'].data_ptr()
    assert new.coarse_delta.data_ptr() == torch.from_numpy(delta).data_ptr()
    query = keys[0, 0]
    rec_keys = keys[:2, 0].copy()
    record = dict(a=values[0], m=values[0], keys_a=rec_keys, keys_m=rec_keys, flags=np.full(2, 0x55, np.uint8))

    def compare(key, step, rid='z', group='z', cutoff=None):
        args = dict(request_id=rid, group=group, step=step, cutoff=cutoff)
        first, second = (bank.match(0, key, key, **args) for bank in (old, new))
        assert first == second
        return second

    assert compare(query, 0)['coordinate'] == coord('a', 1)
    assert compare(query, 1, group='a')['coordinate'] == coord('b', 1)
    assert compare(query * 0, 1)['fallback_reason'] == 'zero_query'
    assert compare(np.full_like(query, np.inf), 1)['fallback_reason'] == 'nonfinite_query'
    for name, step in (('0', 0), ('0', 1), ('1', 1), ('2', 1)):
        first, second = (bank.commit(record, coord(name, step)) for bank in (old, new))
        assert first == second
        if name == '1':
            assert compare(query, 2)['coordinate'] == coord('0', 1)
    assert compare(query, 1, rid='0')['coordinate'] == coord('2', 1)
    assert compare(query, 2, cutoff=1)['source'] == 'coarse'
    m, _ = new.values(compare(query, 2), 1)
    assert int(m[0]) == 0x3f80 and new.lru_slots == old.lru_slots


def check_qwen(torch):
    from .qwen36_group_live import GROUPED, GROUPS
    from .retrace_unified_history import QwenHistory

    keys = torch.zeros(len(GROUPS), 2, 256)
    keys[:, :, 0] = 1
    deltas = torch.zeros(2, 40, 256)
    coords = [('a', 1), ('b', 1)]
    scorer = SimpleNamespace(torch=torch, table=lambda state, a, m, **kwargs: (state, a, torch.tensor(True)))
    first, second = (cls(scorer, ((keys, deltas), coords)) for cls in (GROUPED.history, QwenHistory))
    key = keys[0, 0]
    for rid in ('0', '1', '2'):
        for step in range(1, 33):
            for bank in (first, second):
                bank.commit(rid, f'group {rid}', step, keys[:, 0], deltas[0], None, (None, None))
            old, new = (bank.match(0, key, rid, f'group {rid}', step) for bank in (first, second))
            assert old[0] == new[0] and torch.equal(old[1], new[1])
            assert list(first.clock.items()) == list(second.clock.items())


def verify(execution):
    import torch
    from transformers import AutoTokenizer

    from . import retrace_wildchat_bank as history
    from .qwen36_finemoe_cache import AUTHOR
    from .qwen36_group_live import GROUPED, CAPS
    from . import qwen36_group_live as grouped
    from .retrace_unified_1600 import REFERENCES, configuration, deep_adapter, queue, qwen_adapter
    from .retrace_unified_prefetch import Admission, build_qwen, install_deep, priority, qwen_actor
    from .finemoe_residual_copies import install

    torch.set_num_threads(1)
    with torch.inference_mode():
        check_deep(torch)
        check_qwen(torch)
    rows, stream = queue.cohort()
    sources, plan = history.inputs(rows)
    deep, qwen = (configuration(family, rows, stream, plan) for family in REFERENCES)
    tokenizer = AutoTokenizer.from_pretrained(history.spec.MODEL_PATH, local_files_only=True)
    lengths = [len(tokenizer.encode(row['prompt'], add_special_tokens=True, truncation=False)) for row in sources]
    assert len(lengths) == len(plan['request_ids']) and max(lengths) <= 512
    assert history.sample_positions(64) == [32, 16, 48, 8]
    assert history.sample_positions(2) == [1] and history.sample_positions(1) == []
    assert priority(3, 1, .60, 1) < priority(2, 0, .29, 1)
    policy = qwen['rank6_score']
    layer = policy['boundary_layers'][0]
    admission = Admission(policy, {(0, layer): 901_000})
    row = dict(step=1, target=layer, cpu_ready_ns=1_000_000, ranked_prediction_ids=[1, 2, 3, 4],
               states_at_owner_ingest={4: 'missing'})
    assert admission.rule({}, row, 4)[-1] == 1
    rule = admission.rule({(0, layer): {'cpu_ready_ns': 1000}}, row, 4)
    assert rule[1] == 900_000 and rule[-1] == -1
    assert admission.record(row, True, learn=True) and admission.probability(layer, 4) > rule[2]
    assert qwen_actor(grouped, None, policy, CAPS).__mro__[1] is grouped.Actor
    assert GROUPED.history is not None
    with TemporaryDirectory(dir=execution) as tmp:
        binary = build_qwen(AUTHOR, Path(tmp) / 'qwen')
        assert binary.stat().st_size > 0
    sys.path.insert(0, deep['author_path'])
    install(Path(deep['cache_extension']))
    with ExitStack() as lifetime:
        install_deep(lifetime)
        deep_adapter(lifetime)
        qwen_adapter(SimpleNamespace(cfg=qwen), lifetime)
    if torch.cuda.is_initialized():
        raise RuntimeError('The tensor and dispatch contracts initialized CUDA')
    return dict(passed=True, cuda_initialized=False, tensor_history=True, lru_visibility=True,
                shared_priority=True, conditional_admission=True, compiled_qwen_native=True,
                deep_scheduler_hooks=True, independent_wildchat_prompts=len(sources),
                qwen_build_input_max_tokens=max(lengths), qwen_build_retained_positions=history.RETAIN)
