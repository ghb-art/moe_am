"""Sequential reference capture with the real LRU64 state sealed per block.

The caller owns the actual model, model guards and a native capture function.
This coordinator does not load a model, approve data, or launch GPU work.
Each request's real vectors are discarded after scoring, except for an
explicitly preselected audit subset, at most eight decode steps per request.
"""
from __future__ import annotations

from . import paper1600_accuracy, paper1600_checkpoint, paper1600_reference, paper1600_stream


def run(directory, rows, *, scope, history, fate_gate, engine, capture, audit_ids,
        binding, guard, budget, progress=lambda _: None):
    """Run and seal the accuracy reference for exactly one frozen stream.

    ``capture(row)`` must run the real native model and return native, trace,
    supplement, source_norm, generated_token_ids, stop_reason and the actual
    decode/route/residual/cache check counts. No other request's
    truth is ever supplied to the predictor.  ``engine`` is the real drained
    895-slot engine, whose physical residency is restored on restart.
    """
    rows = list(rows)
    expected = {'main': 1600, 'repeat80': 80, 'ablation16': 16}
    if scope not in expected or len(rows) != expected[scope]:
        raise ValueError('Scope and frozen request count differ')
    if fate_gate is None or engine is None or not all(callable(x) for x in (capture, guard, budget, progress)):
        raise ValueError('A real cache engine and explicit resource callbacks are required')
    ids = [r['id'] for r in rows]
    order_sha = paper1600_reference.order_sha256(ids)
    audit_ids = set(audit_ids)
    if not audit_ids <= set(ids) or len(audit_ids) > 16:
        raise ValueError('Invalid preselected audit subset')
    if not isinstance(binding, dict) or not binding:
        raise ValueError('A frozen scientific source/data binding is required')
    identity = dict(binding, reference_scope=scope, order_sha256=order_sha)

    def run_one(row, _index):
        guard()
        observed = capture(row)
        required = {'native', 'trace', 'supplement', 'source_norm', 'generated_token_ids',
                    'stop_reason', 'decode_steps', 'route_checks', 'residual_checks', 'cache_checks'}
        if not isinstance(observed, dict) or not required <= set(observed):
            raise ValueError('Native capture did not return its complete actual output')
        if observed.get('request_id', row['id']) != row['id']:
            raise ValueError('Native capture returned a different request')
        native, trace = observed['native'], observed['trace']
        steps = int(trace['a'].shape[0])
        if (observed['decode_steps'] != steps or observed['route_checks'] != steps * 26
                or observed['residual_checks'] != steps * 54
                or len(observed['cache_checks']) != steps + 1):
            raise ValueError('Native route/cache check coverage differs from the actual forward')
        result = paper1600_accuracy.evaluate(row, trace, observed['supplement'],
            observed['source_norm'], history, fate_gate,
            audit_steps=min(steps, 8) if row['id'] in audit_ids else 0, guard=guard)
        audit = None
        if row['id'] in audit_ids:
            n = min(steps, 8)
            audit = {key: native[key][:n].clone() for key in
                     ('a', 'ffn', 'router_residual', 'expert_ids', 'expert_weights',
                      'router_logits', 'input_token_ids')}
            audit.update(source_norm=observed['source_norm'][:n].clone(),
                         embedding=observed['supplement']['embedding'][:n].clone(),
                         z0=observed['supplement']['residual_z0'][:n].clone())
        proof = {key: observed[key] for key in
                 ('decode_steps', 'route_checks', 'residual_checks', 'cache_checks')}
        return dict(result=result, generated=observed['generated_token_ids'],
                    stop_reason=observed['stop_reason'], audit_tensors=audit,
                    capture_proof=proof)

    def write_result(folder, _index, row, value):
        paper1600_reference.save_request(folder / 'requests', row, value['generated'],
            value['stop_reason'], value['result'], scope=scope, order_sha=order_sha,
            audit_tensors=value['audit_tensors'], capture_proof=value['capture_proof'], reserve=budget)
        prefix = 'requests/' + paper1600_reference.request_stem(row['id']) + '/'
        files = ['metadata.json', 'local.pwc', 'fate.pwc']
        if value['audit_tensors'] is not None:
            files += ['audit.safetensors', 'audit_state_hashes.json']
        return [prefix + name for name in files]

    def save_checkpoint(folder, end):
        return paper1600_checkpoint.save(folder, history, engine, stream_position=end,
            stream_total=len(rows), random_state=None, budget=budget)

    def restore_checkpoint(folder, end):
        restored = paper1600_checkpoint.restore(folder, history, engine, observe=guard)
        if restored['stream_position'] != end:
            raise ValueError('Reference history checkpoint position differs')

    stream = paper1600_stream.run(directory, rows, arm='local', binding=identity,
        run_one=run_one, write_result=write_result, save_checkpoint=save_checkpoint,
        restore_checkpoint=restore_checkpoint, guard=guard, budget=budget, progress=progress)
    receipt = paper1600_reference.seal_stream(directory, rows, scope=scope,
        audit_ids=audit_ids, reserve=budget, binding=identity)
    return {'stream': stream, 'reference': receipt}
