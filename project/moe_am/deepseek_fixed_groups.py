"""Approved eight-group DeepSeek layout for new residual-prediction runs."""

from contextlib import contextmanager
from unittest.mock import patch

from . import deepseek_shifted_groups as shifted


PLAN = shifted.Layout((
    (0, (1, 2, 3)), (2, (4, 5, 6)), (5, (7, 8, 9)), (8, (10, 11, 12)),
    (11, (13, 14, 15)), (14, (16, 17, 18)), (17, (19, 20, 21, 22)),
    (21, (23, 24, 25, 26)),
))
READBACK_LAYERS = frozenset(source for source, _ in PLAN.groups if source)


def configuration():
    return dict(groups=[dict(source=source, targets=list(targets)) for source, targets in PLAN.groups],
                caps=list(PLAN.caps))


@contextmanager
def installed():
    """Select the approved plan throughout a dedicated prediction worker."""
    from . import shifted_phase_runtime as phase, shifted_readback_first as readback

    with (patch.multiple(shifted, PLAN=PLAN, GROUPS=PLAN.groups),
          patch.object(readback, 'SOURCE_LAYERS', READBACK_LAYERS),
          patch.object(phase, 'input_consumer', phase.input_consumer.__wrapped__)):
        yield shifted


@contextmanager
def finemoe_layout():
    """Install before building the FineMoE predictor and keep through its drain."""
    from . import finemoe_residual_runtime as runtime

    with installed(), patch.object(runtime, 'SOURCE_LAYERS', READBACK_LAYERS):
        yield runtime.FineMoEResidual


if __name__ == '__main__':
    import json

    print(json.dumps(configuration(), indent=2))
