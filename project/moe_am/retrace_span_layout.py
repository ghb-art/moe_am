"""Static, contiguous decode groups for a dedicated DeepSeek ReTrace worker.

Each endpoint is an inclusive physical layer number. The next group takes
its real residual from that endpoint. The first source is dense layer 0.
Only the trajectory lookup and source hooks change with the partition.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from unittest.mock import patch

from . import deepseek_shifted_groups as shifted


@dataclass(frozen=True)
class SpanLayout(shifted.Layout):
    # Do not inherit Layout.caps: it moves the rank-six limit to new tails.
    physical_caps: tuple = (6,) * 26

    @property
    def caps(self):
        return self.physical_caps


def make_plan(ends, caps):
    """Construct the layout without touching the worker or its configuration."""
    ends, caps = tuple(ends), tuple(caps)
    if (not ends or ends[-1] != 26 or any(type(v) is not int for v in ends)
            or any(a >= b for a, b in zip((0,) + ends[:-1], ends))):
        raise ValueError('Expected increasing physical group endpoints ending at layer 26')
    if len(caps) != 26 or any(type(k) is not int or k not in (5, 6) for k in caps):
        raise ValueError('Expected one fixed Top-5 or Top-6 offer limit per physical layer')
    groups = tuple((start, tuple(range(start + 1, end + 1)))
                   for start, end in zip((0,) + ends[:-1], ends))
    return SpanLayout(groups, caps)


def _groups(plan):
    return [dict(source=source, targets=list(targets)) for source, targets in plan.groups]


def configure(cfg, ends):
    """Keep all per-layer admission rules and limits from the reference arm."""
    plan = make_plan(ends, cfg['caps'])
    return dict(cfg, groups=_groups(plan), caps=list(plan.caps))


@contextmanager
def installed(cfg):
    """Enter before run_engine and retain until its entire ExitStack drains."""
    from . import deepseek_oneahead_groups_80 as one

    plan = make_plan((g['targets'][-1] for g in cfg['groups']), cfg['caps'])
    if cfg['groups'] != _groups(plan):
        raise ValueError('Each span must use the layer immediately before its first target')
    readbacks = frozenset(source for source, _ in plan.groups if source)
    # run_engine enters one.installed(), builds per-plan buffers and hooks,
    # and installs the same readback layers in finemoe_residual_runtime.
    with patch.multiple(one, PLAN=plan, READBACK_LAYERS=readbacks):
        yield plan
