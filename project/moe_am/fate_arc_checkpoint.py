"""Restore a drained Fate cache from its ARC order and INT4 expert IDs."""

from .common import atomic_json, read_json


QUEUES = ('T1', 'T2', 'B1', 'B2')


def capture(layers):
    return [dict(max_size=arc.max_size, p=arc.p, resident=list(cache),
                 **{name: list(getattr(arc, name)) for name in QUEUES})
            for arc, cache in layers]


def restore(layers, saved, copy):
    restored = 0
    for index, ((arc, cache), state) in enumerate(zip(layers, saved, strict=True)):
        resident = state['resident']
        if (state['max_size'] != arc.max_size or len(set(resident)) != len(resident)
                or not set(resident).issubset(set(state['T1']) | set(state['T2']))):
            raise ValueError('The saved Fate ARC cache does not match the adapter layout')
        retained = {expert: cache[expert] for expert in resident if expert in cache}
        cache.clear()
        for expert in resident:
            if expert in retained:
                cache[expert] = retained[expert]
            else:
                cache[expert] = copy(index, expert)
                restored += 1
        arc.p = state['p']
        for name in QUEUES:
            setattr(arc, name, list(state[name]))
    return restored


def commit(path, receipt_path, receipt, layers):
    # The checkpoint includes the receipt so either side of the second rename is recoverable.
    atomic_json(path, dict(receipt=receipt, layers=capture(layers)))
    atomic_json(receipt_path, receipt)


def recover(folder, received, expected, binding):
    path = folder / 'arc_checkpoint.json'
    if not path.exists():
        if received:
            raise ValueError('Fate request receipts are missing their ARC checkpoint')
        return received, None
    saved = read_json(path)
    receipt = saved['receipt']
    index = receipt['index']
    if (not 0 <= index < len(expected) or received not in (index, index + 1)
            or receipt['binding'] != binding or receipt['id'] != expected[index]['id']
            or receipt['source_input_sha256'] != expected[index]['input_ids_sha256']):
        raise ValueError('The Fate request and ARC checkpoint positions differ')
    receipt_path = folder / 'requests' / f'{index:04d}.json'
    if received == index:
        atomic_json(receipt_path, receipt)
    elif read_json(receipt_path) != receipt:
        raise ValueError('The last Fate receipt changed after the ARC checkpoint')
    return index + 1, saved['layers']
