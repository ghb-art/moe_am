"""Deterministic per-request sampling of already validated source rows."""
from __future__ import annotations

import hashlib
import random
from collections import Counter, defaultdict

CATEGORIES = ('chat', 'code', 'knowledge', 'math', 'planning', 'summary', 'translation', 'writing')


def _rng(seed, role, request_id):
    key = f'{seed}\0{role}\0{request_id}'.encode('utf-8')
    return random.Random(int.from_bytes(hashlib.sha256(key).digest(), 'big'))


def sample_rows(rows, valid_mask, *, seed=17, candidate_per_request=8,
                query_per_request=4, layers=26, minimum_per_class=25):
    """Return original indices, query weights and a fully auditable population.

    `valid_mask` is supplied by the owner after checking every layer/key/value.
    Candidate and query streams are independent, including on resume.
    """
    if type(seed) is not int or type(layers) is not int or layers < 1:
        raise ValueError('Invalid seed/layers')
    if any(type(x) is not int or x < 1 for x in (candidate_per_request, query_per_request)):
        raise ValueError('Sampling limits must be positive')
    if len(rows) != len(valid_mask):
        raise ValueError('A validity flag is required for every source row')
    requests = defaultdict(list); metadata = {}; seen = set()
    for i, row in enumerate(rows):
        rid, step, category, group = (row.get('request_id'), row.get('decode_step'),
                                      row.get('category'), row.get('document_group'))
        if (not isinstance(rid, str) or not rid or type(step) is not int or step < 0
                or category not in CATEGORIES or not isinstance(group, str) or not group):
            raise ValueError('Malformed source coordinate/category/group')
        coord = (rid, step)
        if coord in seen: raise ValueError('Duplicate source coordinate')
        seen.add(coord)
        if rid in metadata and metadata[rid] != (category, group):
            raise ValueError('Request category or group changed')
        metadata[rid] = (category, group)
        if bool(valid_mask[i]) and step >= 1:
            requests[rid].append((step, i))
    candidates, queries = [], []
    for rid in sorted(requests):
        positions = sorted(requests[rid]); n = len(positions)
        bins = min(candidate_per_request, n)
        rng = _rng(seed, 'candidate', rid)
        for b in range(bins):
            # Equal-sized contiguous bins, with the first n%bins one larger.
            lo = b * (n // bins) + min(b, n % bins)
            hi = lo + n // bins + int(b < n % bins)
            candidates.append(positions[rng.randrange(lo, hi)][1])
        query_rng = _rng(seed, 'query', rid)
        queries.extend(positions[j][1] for j in query_rng.sample(range(n), min(query_per_request, n)))
    candidates.sort(key=lambda i: (rows[i]['request_id'], rows[i]['decode_step']))
    queries.sort(key=lambda i: (rows[i]['request_id'], rows[i]['decode_step']))
    request_counts = Counter(metadata[rid][0] for rid in requests)
    candidate_counts = Counter(rows[i]['category'] for i in candidates)
    if set(request_counts) != set(CATEGORIES) or any(candidate_counts[c] < minimum_per_class for c in CATEGORIES):
        raise ValueError('Insufficient eligible requests/candidates for eight categories')
    per_request_queries = Counter(rows[i]['request_id'] for i in queries)
    weights = [1.0 / (8 * layers * request_counts[rows[i]['category']]
                      * per_request_queries[rows[i]['request_id']]) for i in queries]
    return {'candidate_indices':candidates, 'query_indices':queries, 'query_weights':weights,
            'candidate_counts':dict(candidate_counts), 'eligible_requests_by_category':dict(request_counts),
            'source_requests_seen':len(metadata), 'eligible_requests':len(requests),
            'source_requests_with_no_valid_rows':sorted(set(metadata)-set(requests)),
            'seed':seed, 'candidate_per_request':candidate_per_request,
            'query_per_request':query_per_request, 'layers':layers,
            'rng':'Python random.Random; SHA256(seed\\0role\\0request_id)',
            'eligibility':'source validity and decode_step>=1'}
