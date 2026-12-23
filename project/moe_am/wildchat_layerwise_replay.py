"""Independent one-layer forecasts on the drained BF16 request buffers."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import paper1600_checkpoint
from .common import atomic_json, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .grouped_budget_compare import forecast_quality


save_projected = _derive(paper1600_checkpoint.save, ((
    "flags=state.fine['flags'][:, order].transpose(1, 0))",
    "flags=state.fine['flags'][:, order].transpose(1, 0), delta=state.fine_delta[:, order])",
),))
restore_projected = _derive(paper1600_checkpoint.restore, ((
    '        restored = history.state.restore(fine, loader)',
    "        restored = history.state.restore(fine, loader)\n"
    "        history.state.fine_delta[:, fine['lru_slots']] = data['delta']",
),))


class DeepSeekReplay:
    def __init__(self, run, budget):
        from . import deepseek_shifted_groups as shifted
        from .grouped_fine_history import GroupHeadRequest
        from .residual_history_projection_reuse_runtime import source_for_history
        from .shifted_compact_history import CompactHistory

        self.targets = tuple(range(1, 27))
        self.plan = shifted.Layout(tuple((target - 1, (target,)) for target in self.targets))
        prefix = rebind(shifted.first_prefix, PLAN=self.plan)

        class SingleRequest(GroupHeadRequest):
            def project_delta(self, phases, destination):
                req = self.request
                add = prefix(req.a, req.m)[0]
                for layer, projection in req.predictor.projections.items():
                    if layer == 1:
                        delta = projection.contribution(add, add.new_zeros(()))
                    else:
                        base = source_for_history(self, layer, projection, phases[layer - 1])
                        delta = projection.base(phases[layer]) - base
                    destination[layer - 1] = delta.reshape(-1).numpy()

        self.request_type = SingleRequest
        previous_plan = shifted.PLAN
        with patch.object(shifted, 'PLAN', self.plan):
            load = shifted.loader(previous_plan)
            with load(run.cfg['predictor'], Path(run.cfg['model_directory']), run.guard, budget,
                      run.rows, ('shifted',)) as banks:
                self.predictor = banks['shifted']
                self.predictor.state = CompactHistory(self.predictor.state)
        state = self.predictor.state
        state.bindings.update(model_revision=run.cfg['model_revision'], source_revision=run.job['binding'],
                              coarse_sha256=run.cfg['single_coarse_sha256'])
        self.history = SimpleNamespace(state=state, _request=None, completed_requests={})

    def score(self, engine, row, steps):
        import torch
        from .residual_anchor_core import reconstruct

        events = {}

        def publish(step, target, ranked, _offered):
            events[step, target] = ranked

        # The enclosing native stream has already installed the shared matcher.
        with torch.inference_mode():
            request = self.request_type(self.predictor, row, publish)
            for step, fields in enumerate(engine.buffers.values[:steps]):
                phases = tuple(reconstruct(fields))
                for target in self.targets:
                    request.consume(step, target, phases[target - 1])
                request.consume(step, None, fields)
                request.commit_prepared(step)
            request.close()
        self.history.completed_requests[row['id']] = steps
        return forecast_quality(events, engine.native, self.targets, 6)

    def save(self, directory, end, total, budget):
        save_projected(directory, self.history, None, stream_position=end, stream_total=total,
                       random_state=None, budget=budget)

    def restore(self, directory, end):
        if restore_projected(directory, self.history, None)['stream_position'] != end:
            raise ValueError('DeepSeek fine history belongs to another request boundary')


class QwenReplay:
    def __init__(self, scorer, bank):
        from .qwen36_group_live import replay_accuracy

        self.replay, self.scorer, self.bank = replay_accuracy, scorer, bank

    def score(self, engine, row, steps):
        if len(engine.routes) != steps:
            raise ValueError('Unexpected Qwen decode grid for independent replay')
        return self.replay(engine, row, self.scorer, self.bank)

    def save(self, directory, end, _total, budget):
        from safetensors.numpy import save_file

        bank = self.bank
        occupied = len(bank.clock)
        directory.mkdir(parents=True, exist_ok=True)
        budget(bank.keys.nbytes + bank.delta.nbytes + (1 << 20))
        payload = directory / 'fine.safetensors'
        save_file(dict(keys=bank.keys[:, :occupied].contiguous().numpy(),
                       delta=bank.delta[:occupied].contiguous().numpy()), payload)
        atomic_json(directory / 'checkpoint.json', dict(position=end, sha256=sha_file(payload),
                    lru=[[rid, step, slot, bank.group[rid, step]] for (rid, step), slot in bank.clock.items()]))

    def restore(self, directory, end):
        from safetensors.torch import load_file

        manifest = read_json(directory / 'checkpoint.json')
        payload = directory / 'fine.safetensors'
        order = manifest['lru']
        bank = self.bank
        if (manifest['position'] != end or sha_file(payload) != manifest['sha256']
                or sorted(record[2] for record in order) != list(range(len(order)))
                or len(order) > bank.delta.shape[0] or len({(r, t) for r, t, _, _ in order}) != len(order)):
            raise ValueError('Qwen fine history differs from its checkpoint')
        tensors = load_file(str(payload), device='cpu')
        bank.keys[:, :len(order)].copy_(tensors['keys'])
        bank.delta[:len(order)].copy_(tensors['delta'])
        bank.clock.clear()
        bank.group.clear()
        for rid, step, slot, group in order:
            bank.clock[rid, step] = slot
            bank.group[rid, step] = group
