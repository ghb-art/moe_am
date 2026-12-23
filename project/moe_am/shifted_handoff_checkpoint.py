"""Recover the ordinary expert slots and the eight-group fine history."""

from pathlib import Path

from paper80_v2.resident import _derive

from .common import atomic_json, read_json
from .paper1600_cache import WarmPersistentExpertSlots
from . import paper1600_checkpoint as checkpoint


def ordinary_restore(counts):
    counts = dict(sorted(counts.items()))
    return _derive(WarmPersistentExpertSlots.restore_checkpoint, (
        ("        if index < 64 and (key != (1, index) or generation != 1):\n"
         "            raise ValueError('Checkpoint resident prefix differs')\n", ''),
        ('enumerate(canonical[64:], start=64)', 'enumerate(canonical)'),
    ), SLOTS=sum(counts.values()), COUNTS=counts)


_save_fine = _derive(checkpoint.save, (
    ("flags=state.fine['flags'][:, order].transpose(1, 0))",
     "flags=state.fine['flags'][:, order].transpose(1, 0), "
     "fine_delta=state.fine_delta[:, order, :])"),
))

_restore_fine = _derive(checkpoint.restore, (
    ('        restored = history.state.restore(fine, loader)',
     '        delta = data["fine_delta"]\n'
     '        slots = fine["lru_slots"]\n'
     '        if delta.dtype != np.float32 or delta.shape != (history.state.fine_delta.shape[0], '
     'len(slots), history.state.experts):\n'
     '            raise ValueError("Projected fine-history payload differs")\n'
     '        restored = history.state.restore(fine, loader)\n'
     '        history.state.fine_delta[:, slots, :] = delta'),
))


def save(folder, engine, history, *, end, total, identity, budget):
    if history is not None:
        return _save_fine(folder, history, None, stream_position=end, stream_total=total,
                          random_state=None, budget=budget) | _save_expert(folder, engine, end, identity)
    return _save_expert(folder, engine, end, identity)


def _save_expert(folder, engine, end, identity):
    snapshot = engine.snapshot_metadata()
    if snapshot is None:
        raise ValueError('No drained expert-cache snapshot exists')
    folder = Path(folder)
    # The existing block coordinator binds checkpoint.json by SHA. Keep the
    # fine-bank manifest and expert snapshot in that one atomic receipt.
    target = folder/'checkpoint.json'
    record = read_json(target) if target.is_file() else {}
    atomic_json(target, dict(record, shifted_stream=identity, shifted_position=end,
                             shifted_expert=snapshot))
    return dict(expert_slots=len(snapshot['slots']), stream_position=end)


def restore(folder, engine, history, *, end, identity, refill, observe):
    manifest = read_json(Path(folder)/'checkpoint.json')
    if manifest['shifted_stream'] != identity or manifest['shifted_position'] != end:
        raise ValueError('Checkpoint belongs to another request stream or position')
    if history is not None:
        restored = _restore_fine(folder, history, None)
        if restored['stream_position'] != end:
            raise ValueError('Fine-history checkpoint position differs')
    return refill(engine, manifest['shifted_expert'], observe=observe)
