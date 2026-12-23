"""Compact, lossless routing observations for one completed request.

Only integers, fixed Top-6 IDs, matching coordinates, fallback/source labels,
and the original score are stored; large BF16 vectors belong to the separately
selected audit subset.  Decoding never invents a missing prediction.
"""
from __future__ import annotations

import json
import math
import struct
import zlib

MAGIC = b'PWCE1\0'
ROW = struct.Struct('<BB6s6siIIdHH')
NONE_U32 = (1 << 32) - 1
MAX_UNCOMPRESSED = 16 << 20


def _ids(value):
    if (not isinstance(value, (list, tuple)) or len(value) != 6 or
            any(type(x) is not int or not 0 <= x < 64 for x in value) or len(set(value)) != 6):
        raise ValueError('Expected six distinct expert IDs in 0..63')
    return bytes(value)


def _number(value):
    if value is None:
        return NONE_U32
    if type(value) is not int or not 0 <= value < NONE_U32:
        raise ValueError('Event counter exceeds its lossless encoding')
    return value


def pack(request_id, category, events):
    if not isinstance(request_id, str) or not request_id or not isinstance(category, str) or not category:
        raise ValueError('Missing request or category identity')
    if not isinstance(events, list) or len(events) > 64 * 26 or len(events) % 26:
        raise ValueError('Events must cover complete physical layers of at most 64 decode steps')
    coord_ids, coords = {}, []
    source_ids, sources = {None: 0}, [None]
    reason_ids, reasons = {None: 0}, [None]
    rows = bytearray()
    for i, e in enumerate(events):
        step, target = i // 26, i % 26 + 1
        if (e.get('request_id') != request_id or e.get('category') != category or
                e.get('decode_step') != step or e.get('target_layer') != target):
            raise ValueError('Event request, category, decode step or physical layer differs')
        coordinate = e.get('candidate')
        idx = -1
        if coordinate is not None:
            if not isinstance(coordinate, dict) or not isinstance(coordinate.get('request_id'), str) or \
                    type(coordinate.get('decode_step')) is not int or coordinate['decode_step'] < 0:
                raise ValueError('Invalid matched historical coordinate')
            # Preserve all coordinate metadata, including source trace SHA when
            # present. Deduplication keeps repeated coordinates compact.
            key = json.dumps(coordinate, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
            if key not in coord_ids:
                coord_ids[key] = len(coords); coords.append(coordinate)
            idx = coord_ids[key]
        def intern(value, table, values):
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError('Invalid event label')
            if value not in table:
                if len(values) >= 65536: raise ValueError('Too many event labels')
                table[value] = len(values); values.append(value)
            return table[value]
        source = intern(e.get('candidate_source'), source_ids, sources)
        reason = intern(e.get('fallback_reason'), reason_ids, reasons)
        score = e.get('score')
        if score is not None and (not isinstance(score, (int, float)) or not math.isfinite(score)):
            raise ValueError('Invalid matching score')
        rows.extend(ROW.pack(step, target, _ids(e.get('predicted_experts')),
            _ids(e.get('native_selected_experts')), idx, _number(e.get('candidate_publish_seq')),
            _number(e.get('legal_publish_cutoff')), float('nan') if score is None else score,
            source, reason))
    header = json.dumps(dict(request_id=request_id, category=category, count=len(events),
        coordinates=coords, sources=sources, reasons=reasons), ensure_ascii=False,
        sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    raw = struct.pack('<I', len(header)) + header + rows
    if len(raw) > MAX_UNCOMPRESSED:
        raise ValueError('Request observation exceeds bounded temporary memory')
    return MAGIC + zlib.compress(raw, level=6)


def unpack(blob):
    if not isinstance(blob, bytes) or not blob.startswith(MAGIC):
        raise ValueError('Invalid routing observation format')
    inflater = zlib.decompressobj()
    raw = inflater.decompress(blob[len(MAGIC):], MAX_UNCOMPRESSED + 1)
    if len(raw) > MAX_UNCOMPRESSED or not inflater.eof or inflater.unused_data:
        raise ValueError('Truncated, trailing or overlarge routing observation')
    if len(raw) < 4: raise ValueError('Missing observation header')
    n = struct.unpack_from('<I', raw)[0]
    if n > len(raw) - 4: raise ValueError('Truncated observation header')
    header = json.loads(raw[4:4 + n]); body = memoryview(raw)[4 + n:]
    count = header['count']
    if type(count) is not int or count < 0 or count > 64 * 26 or count % 26 or len(body) != count * ROW.size:
        raise ValueError('Invalid observation length')
    events = []
    for i in range(count):
        step, layer, pred, truth, idx, seq, cutoff, score, source, reason = ROW.unpack_from(body, i * ROW.size)
        if step != i // 26 or layer != i % 26 + 1 or idx < -1:
            raise ValueError('Invalid observation ordering or coordinate index')
        _ids(list(pred)); _ids(list(truth))
        if idx >= len(header['coordinates']) or source >= len(header['sources']) or reason >= len(header['reasons']):
            raise ValueError('Invalid observation dictionary index')
        if not math.isnan(score) and not math.isfinite(score): raise ValueError('Invalid stored score')
        overlap = len(set(pred) & set(truth))
        events.append(dict(request_id=header['request_id'], category=header['category'], decode_step=step,
            target_layer=layer, predicted_experts=list(pred), native_selected_experts=list(truth),
            candidate=None if idx == -1 else header['coordinates'][idx],
            candidate_source=header['sources'][source], fallback_reason=header['reasons'][reason],
            candidate_publish_seq=None if seq == NONE_U32 else seq,
            legal_publish_cutoff=None if cutoff == NONE_U32 else cutoff,
            score=None if math.isnan(score) else score, scope='first_decode' if step == 0 else 'main',
            recall_at_6=overlap / 6, exact_match=int(overlap == 6)))
    return header['request_id'], header['category'], events
