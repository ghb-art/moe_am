"""Optionally wake the grouped 6544 worker when dense0 supplies its first inputs."""
from contextlib import contextmanager
from dataclasses import dataclass
from queue import Queue
from types import SimpleNamespace
from unittest.mock import patch


@dataclass
class BeginReceipt:
    paired_tokens: int = 0
    queues: int = 0


class BeginQueue(Queue):
    """One existing FIFO plus a reference to the admitted, tensor-free begin packet.

    PacketActor holds its submission lock during every put. Its two individual
    admission charges remain intact. The installed 6544 PacketReceiver already
    consumes tuples in order and acknowledges the FIFO after the final member.
    """

    def __init__(self, receipt):
        super().__init__()
        self.begin = None
        self.receipt = receipt
        receipt.queues += 1

    def put_nowait(self, item):
        kind = getattr(item, 'kind', None)
        if kind == 'begin':
            if self.begin is not None or item.snapshot_bytes or item.branch_bytes:
                raise ValueError('Unexpected pending or nonempty token begin')
            self.begin = item
            return
        if kind == 'first1':
            begin = self.begin
            if begin is None or (begin.generation, begin.step) != (item.generation, item.step):
                raise ValueError('Dense0 inputs arrived without the matching token begin')
            self.begin = None
            super().put_nowait((begin, item))
            self.receipt.paired_tokens += 1
            return
        if self.begin is not None:
            if item is not None:
                raise ValueError('Another packet preceded the dense0 inputs')
            # An interrupted forward must still wake and join its worker. The
            # ordinary actor observes the unfinished token when it sees None.
            super().put_nowait(self.begin)
            self.begin = None
        super().put_nowait(item)


@contextmanager
def installed():
    """Enter around one warm or measured new6544 request (including its drain)."""
    from . import local_single_packet

    receipt = BeginReceipt()
    # Scope the constructor to the prediction actor's module. No change to
    # queue.Queue in the scheduler, torch, or any other process-wide consumer.
    with patch.object(local_single_packet, 'queue', SimpleNamespace(Queue=lambda: BeginQueue(receipt))):
        yield receipt
    if receipt.queues != 1:
        raise RuntimeError(f'Expected one grouped prediction queue, observed {receipt.queues}')
