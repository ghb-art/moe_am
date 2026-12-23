"""Preserve a worker's first error while still attempting both cleanups."""


def close_resources(ctx, memory_guard, primary, *, close_slots):
    failures = []
    for label, action in (
        ('expert slots', lambda: close_slots(ctx) if ctx is not None else None),
        ('memory guard', lambda: memory_guard.stop() if memory_guard is not None else None),
    ):
        try:
            action()
        except BaseException as error:
            failures.append((label, error))
    if primary is not None:
        for label, error in failures:
            primary.add_note('Cleanup failed (' + label + '): ' + repr(error))
        return
    if failures:
        _, first = failures[0]
        for label, error in failures[1:]:
            first.add_note('Additional cleanup failed (' + label + '): ' + repr(error))
        raise first
