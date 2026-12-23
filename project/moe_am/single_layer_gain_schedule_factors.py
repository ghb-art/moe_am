"""Isolate the extra copy drain, a blocked nearest layer, and victim protection."""

from contextlib import nullcontext
from unittest.mock import patch

from paper80_v2.resident import _derive

from . import prefetch_two_copy as both
from . import single_layer_gain_majority as majority
from . import single_layer_gain_policy as base
from .shifted_rank6_cost import rebind


_EXPIRY = ("row['gain_deadline_ns'] - (1 - probability) * COPY_NS",
           "expiry_ns(row['gain_deadline_ns'], probability)")


def process(edits, **functions):
    return _derive(base.LayerGain.process, (_EXPIRY, *edits), gain_ns=majority.gain_ns,
                   expiry_ns=majority.expiry_ns, **functions)


def submission(defer, edits=(), **extra):
    return _derive(both.submit_reserved, ((
        'or deadline_passed(self,ticket.key)):',
        'or deadline_passed(self,ticket.key) or defer(self,ticket.key)):',
    ), *edits), defer=defer, **extra)


class NoExtraDrain(majority.MajorityGain):
    run_queue = process(((
        '        tail = demand_tail(arbiter.cache)\n'
        '        if tail is not None:\n'
        "            self.counts['demand_completion_waits'] += 1\n"
        '            arbiter._wait_copy_completion(tail)\n'
        '            continue\n', ''),
    ))

    def process(self, arbiter):
        self.run_queue(arbiter)
        self.counts['physical_guard_seen'] = int(getattr(arbiter, '_gain_no_extra_guard_seen', False))


class ProtectSix(majority.MajorityGain):
    process = process((('protected=target.protected)', 'protected=target.protected[:6])'),))


def mark_block(cache, key, reason):
    # This marker belongs exclusively to the single speculative submitter.
    cache._gain_blocked = (key, reason)


marked_prefetch = _derive(both.prefetch, (
    ('key=_key(key);protected=', "self._gain_marked_prefetch_seen = True\n    key=_key(key);protected="),
    ('len(tokens)+pending>=CAPACITY', 'len(tokens)+pending>=both.CAPACITY'),
    ('deadline_passed(self,key)', 'both.deadline_passed(self,key)'),
    ('if not self._metadata_lock.acquire(blocking=False):return False',
     "if not self._metadata_lock.acquire(blocking=False):\n"
     "        mark_block(self, key, 'metadata_lock')\n"
     "        return False"),
    ("self.stats['prefetch_skipped']+=1;return False",
     "mark_block(self, key, 'no_slot')\n"
     "            self.stats['prefetch_skipped']+=1;return False"),
), mark_block=mark_block, both=both)


def consume_block(cache, key):
    blocked = getattr(cache, '_gain_blocked', None)
    if blocked is None:
        return None
    del cache._gain_blocked
    if blocked[0] != key:
        raise RuntimeError('Resource rejection refers to a different candidate')
    # The metadata/submission locks are shared with demand. Filter out an
    # active demand even if contention was the initial reason for rejection.
    with cache._metadata_lock:
        if cache._demand_waiters or not cache._batch_ready_locked():
            return None
    return None if base.demand_tail(cache) is not None else blocked[1]


def select_target(arbiter):
    head = arbiter.pending.head()
    pair = getattr(arbiter, '_gain_bypass', None)
    if pair is not None:
        blocked, other = pair
        if (head is blocked and head.key not in arbiter.closed_gates and
                not other.done and other.key not in arbiter.closed_gates):
            return other
        arbiter._gain_bypass = None
    return head


def can_submit(arbiter, key):
    if not arbiter.pending:
        return False
    head = arbiter.pending.head()
    if head.key == key:
        return True
    pair = getattr(arbiter, '_gain_bypass', None)
    return (pair is not None and pair[0] is head and head.key not in arbiter.closed_gates
            and pair[1].key == key and not pair[1].done and key not in arbiter.closed_gates)


def offer_bypass(arbiter, blocked):
    # Under the arbiter lock. Unchanged copy, demand and expiry guards are
    # applied again immediately before a physical submission.
    head = arbiter.pending.head()
    if blocked is not head or head.key in arbiter.closed_gates:
        arbiter._gain_bypass = None
        return False
    following = (target for key, target in arbiter.pending.heap
                 if key[0] == head.key[0] and key > head.key and not target.done
                 and key not in arbiter.closed_gates)
    other = min(following, key=lambda target: target.key, default=None)
    if other is None:
        return False
    arbiter._gain_bypass = head, other
    return True


defer_bypass = _derive(base.defer_at_submission, (
    ('    arbiter = cache.coordinator', '    arbiter = cache.coordinator\n    arbiter._gain_bypass_guard_seen = True'),
    ('arbiter.pending.head().key != (step, layer)', 'not can_submit(arbiter, (step, layer))'),

), can_submit=can_submit)


def make_bypass_submission():
    return submission(defer_bypass, ((
        '    if not acquired:\n',
        "    if not acquired:\n"
        "        mark_block(self, ticket.key, 'submission_lock')\n",
    ),), mark_block=mark_block)


class BypassBlocked(majority.MajorityGain):
    run_queue = process((
        ('    while True:\n',
         "    if not any(cls.__dict__.get('prefetch') is marked_prefetch for cls in type(arbiter.cache).__mro__):\n"
         "        raise RuntimeError('The actual cache method did not install rejection markers')\n"
         "    while True:\n"),
        ('target = arbiter.pending.head()', 'target = select_target(arbiter)'),
        ('if arbiter.stopping or arbiter.pending.head() is not target:',
         'if arbiter.stopping or not can_submit(arbiter, target.key):'),
        ('        started = arbiter.cache.prefetch(key, protected=target.protected)',
         "        bypass = getattr(arbiter, '_gain_bypass', None) is not None\n"
         "        if bypass:\n"
         "            self.counts['bypass_attempts'] += 1\n"
         '        started = arbiter.cache.prefetch(key, protected=target.protected)\n'
         '        block = None if started else consume_block(arbiter.cache, key)'),
        ('            arbiter._admitted = None\n',
         "            arbiter._admitted = None\n"
         "            if bypass:\n"
         "                arbiter._gain_bypass = None\n"
         "                if started:\n"
         "                    self.counts['bypass_starts'] += 1\n"
         "                    row.setdefault('bypass_experts', []).append(expert)\n"),
        ("                self.counts['admission_retries'] += 1\n",
         "                self.counts['admission_retries'] += 1\n"
         "                if block and not bypass and not arbiter.stopping:\n"
         "                    self.counts['rejected_' + block] += 1\n"
         "                    if offer_bypass(arbiter, target):\n"
         "                        self.counts['bypass_opportunities'] += 1\n"
         "                        continue\n"),
    ), select_target=select_target, can_submit=can_submit, consume_block=consume_block,
       offer_bypass=offer_bypass, marked_prefetch=marked_prefetch)

    def process(self, arbiter):
        self.run_queue(arbiter)
        self.counts['physical_prefetch_seen'] = int(getattr(arbiter.cache, '_gain_marked_prefetch_seen', False))
        self.counts['physical_guard_seen'] = int(getattr(arbiter, '_gain_bypass_guard_seen', False))


no_extra_submit = submission(_derive(base.defer_at_submission, (
    ('    arbiter = cache.coordinator', '    arbiter = cache.coordinator\n    arbiter._gain_no_extra_guard_seen = True'),
    ('            or demand_tail(cache) is not None\n', ''),
)))
bypass_submit = make_bypass_submission()

POLICIES = {
    'no_extra_drain': (NoExtraDrain, no_extra_submit),
    'protect6': (ProtectSix, base.submit_reserved),
    'bypass': (BypassBlocked, bypass_submit),
}


def measure_case(method, *args, **kwargs):
    if method == 'gain50':
        return majority.measure_case(*args, **kwargs)
    model, submit = POLICIES[method]
    measure = rebind(base.measure_case, LayerGain=model, submit_reserved=submit)
    scope = patch.object(both, 'prefetch', marked_prefetch) if method == 'bypass' else nullcontext()
    with scope:
        item = measure(*args, **kwargs)
    if item['decode_prefetch_copies']:
        for check in {'no_extra_drain': ('physical_guard_seen',),
                      'bypass': ('physical_guard_seen', 'physical_prefetch_seen')}.get(method, ()):
            if item['scheduling'].get(check) != 1:
                raise RuntimeError(f'Actual cache path did not exercise {method}/{check}')
    item['method'] = method
    return item
