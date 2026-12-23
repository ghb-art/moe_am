"""Extend the fixed projected rank with two optional prefetch positions."""
from pathlib import Path

from paper80_v2.resident import _derive

from . import paired_residual_live_runtime as retained, wildchat_ready_cpu as builder
from .cache_followup_live import require
from .common import atomic_json, digest, read_json, sha_file

NAME = 'moe_paired_residual_rank_wide_v1'


def translation_unit():
    original = Path(__file__).with_name('paired_residual_speed.cpp')
    source = original.read_text()
    helpers = original.with_name('warm_block_wide_route.cpp').read_text()
    start = source.index('std::tuple<Tensor, Tensor> rank(')
    end = source.index('\nclass DotProducts', start)
    rank = source[start:end]
    for before, after in (
        ('std::tuple<Tensor, Tensor> rank(', 'std::tuple<Tensor, Tensor, std::vector<int64_t>> rank_wide('),
        ('float scale) {', 'float scale, int count) {'),
        ('return {Tensor(), Tensor()};', 'return {Tensor(), Tensor(), {}};'),
        ('auto selected = at::topk(at::softmax(logits, -1, at::kFloat), 6, -1, true, false);',
         'auto probability = at::softmax(logits, -1, at::kFloat);\n'
         '    auto selected = at::topk(probability, 6, -1, true, false);'),
        ('std::get<0>(selected).reshape({6})};',
         'std::get<0>(selected).reshape({6}), remaining(probability, std::get<1>(selected), count)};'),
    ):
        require(rank.count(before) == 1, 'The retained residual rank changed')
        rank = rank.replace(before, after)
    return (source[:source.index('namespace {')] + 'namespace {\nconstexpr int experts = 64;\n'
            + helpers.replace(' E>', ' experts>').replace('j < E;', 'j < experts;') + '\n' + rank
            + '}\n\nPYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {\n'
            '    m.def("rank_wide", &rank_wide);\n}\n')


def identity(directory):
    source = directory/'rank_wide.cpp'
    require(source.read_text() == translation_unit(), 'The rank extension source differs')
    return dict(source_sha256=sha_file(source),
                reference_sha256=sha_file(Path(__file__).with_name('paired_residual_speed.cpp')))


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'rank_wide.cpp').write_text(translation_unit(), encoding='utf-8')
    compile_rank = _derive(builder.build, (
        ("source = Path.cwd(), Path(__file__).with_suffix('.cpp')",
         "source = Path.cwd(), directory/'rank_wide.cpp'"),
    ), NAME=NAME, verify_source=lambda: identity(directory))
    return compile_rank(directory)


def load(directory):
    load_rank = _derive(builder.load, (), NAME=NAME, verify_source=lambda: identity(directory),
                        REFERENCE_SHA256=identity(directory)['reference_sha256'])
    return load_rank(directory)


def check_native(original, wide):
    import torch

    seed = torch.Generator().manual_seed(17)
    cases = 0
    with torch.inference_mode():
        for index in range(48):
            if index % 3 == 0:
                base = torch.randn(1, 1, 64, generator=seed)
                delta = torch.randn(64, generator=seed)
            elif index % 3 == 1:
                base = torch.randint(0, 5, (1, 1, 64), generator=seed).float()
                delta = torch.zeros(64)
            else:
                base = torch.zeros(1, 1, 64)
                delta = torch.zeros(64)
            for scale in (0., .5, 1.):
                ids, probabilities = original.rank(base, delta, scale)
                logits = torch.add(base, delta, alpha=scale) if scale else base
                all_probs = logits.softmax(-1).reshape(64).tolist()
                remaining = set(range(64)) - set(ids.tolist())
                ordered = sorted(remaining, key=lambda e: (-all_probs[e], e))
                for extra in (0, 1, 2):
                    selected, scores, tail = wide.rank_wide(base, delta, scale, extra)
                    require(torch.equal(ids, selected)
                            and torch.equal(probabilities.view(torch.int32), scores.view(torch.int32))
                            and tail == ordered[:extra], 'A wider rank changed the original six or a tie order')
                    cases += 1
    nonfinite = torch.zeros(1, 1, 64)
    nonfinite[..., 0] = float('nan')
    require(wide.rank_wide(nonfinite, torch.zeros(64), 1., 2) == (None, None, []),
            'The wider rank returned candidates after nonfinite logits')
    return cases + 1


def contract(directory, root):
    import os
    import torch

    require(os.environ.get('CUDA_VISIBLE_DEVICES') == '' and not torch.cuda.is_initialized(),
            'The rank contract runs in the fixed CPU-only container')
    torch.set_num_threads(1)
    config = read_json(root/'config.json')
    build(directory)
    cases = check_native(retained.load_native(config['extension']), load(directory))
    require(not torch.cuda.is_initialized(), 'The rank contract initialized CUDA')
    atomic_json(root/'rank_contract.json', dict(passed=True, cases=cases, cuda_initialized=False,
                binding=digest(config), build_sha256=sha_file(directory/'build.json')))
