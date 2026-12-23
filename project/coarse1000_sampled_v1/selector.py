"""Bounded sampled greedy selection over fixed real-token query/key pools.

The caller owns source verification, GPU admission, budget and durable atomic
checkpoint publication. This module never loads a model or writes a bank.
"""
from __future__ import annotations

import hashlib
import random
from collections import Counter

import numpy as np

from .sampling import CATEGORIES


def _tuple_tree(value):
    return tuple(_tuple_tree(x) for x in value) if isinstance(value, (list, tuple)) else value


class SampledGreedy:
    def __init__(self, keys, rows, sample, *, device='cuda', guard=None,
                 query_block=256, candidate_block=64, batch_size=128, seed=17):
        import torch
        self.torch = torch
        if (set(keys) != {'a', 'm'} or type(query_block) is not int or query_block < 1
                or type(candidate_block) is not int or candidate_block < 1
                or type(batch_size) is not int or batch_size < 1):
            raise ValueError('Invalid key inventory or batch geometry')
        a, m = np.asarray(keys['a']), np.asarray(keys['m'])
        if a.dtype != np.float32 or m.dtype != np.float32 or a.ndim != 3 or a.shape != m.shape:
            raise ValueError('Expected FP32 keys [layer,source_row,expert]')
        self.layers, n, self.experts = a.shape
        if len(rows) != n or sample['layers'] != self.layers:
            raise ValueError('Source rows or physical layer count mismatch')
        self.rows = rows
        self.candidate_indices = list(map(int, sample['candidate_indices']))
        self.query_indices = list(map(int, sample['query_indices']))
        if (not self.candidate_indices or not self.query_indices or
                len(set(self.candidate_indices)) != len(self.candidate_indices) or
                len(set(self.query_indices)) != len(self.query_indices) or
                any(i < 0 or i >= n for i in self.candidate_indices + self.query_indices)):
            raise ValueError('Invalid sampled coordinates')
        coords = [(rows[i]['request_id'], rows[i]['decode_step']) for i in self.candidate_indices]
        if coords != sorted(coords): raise ValueError('Candidates must have canonical order')
        self.coords = coords
        self.categories = [rows[i]['category'] for i in self.candidate_indices]
        if set(self.categories) != set(CATEGORIES): raise ValueError('Eight categories required')
        self.guard = guard or (lambda: None)
        self.query_block, self.candidate_block, self.batch_size = query_block, candidate_block, batch_size
        self.device = torch.device(device)
        if self.device.type == 'cuda':
            if not torch.cuda.is_available(): raise RuntimeError('GPU requested but CUDA is unavailable')
            torch.backends.cuda.matmul.allow_tf32 = False
        self.guard()
        # Only sampled normalized keys live on the selected compute device.
        self.ca = torch.as_tensor(np.ascontiguousarray(a[:, self.candidate_indices]), device=self.device)
        self.cm = torch.as_tensor(np.ascontiguousarray(m[:, self.candidate_indices]), device=self.device)
        self.qa = torch.as_tensor(np.ascontiguousarray(a[:, self.query_indices]), device=self.device)
        self.qm = torch.as_tensor(np.ascontiguousarray(m[:, self.query_indices]), device=self.device)
        if any(not bool(torch.isfinite(x).all().item()) for x in (self.ca,self.cm,self.qa,self.qm)):
            raise ValueError('Nonfinite sampled key')
        weights = np.asarray(sample['query_weights'], np.float64)
        if weights.shape != (len(self.query_indices),) or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError('Invalid query weights')
        self.weights = torch.as_tensor(weights, dtype=torch.float64, device=self.device)
        self.best = torch.zeros((self.layers, len(self.query_indices)), dtype=torch.float32, device=self.device)
        # Common integer codes preserve exact source-string equality.
        requests = sorted({rows[i]['request_id'] for i in self.candidate_indices+self.query_indices})
        groups = sorted({rows[i]['document_group'] for i in self.candidate_indices+self.query_indices})
        request_code, group_code = ({x:i for i,x in enumerate(v)} for v in (requests,groups))
        def codes(indices, field, mapping):
            return torch.tensor([mapping[rows[i][field]] for i in indices], dtype=torch.int64, device=self.device)
        self.cr = codes(self.candidate_indices, 'request_id', request_code)
        self.cg = codes(self.candidate_indices, 'document_group', group_code)
        self.qr = codes(self.query_indices, 'request_id', request_code)
        self.qg = codes(self.query_indices, 'document_group', group_code)
        self.rng = random.Random(int.from_bytes(hashlib.sha256(f'{seed}\0selection'.encode()).digest(),'big'))
        self.active = np.ones(len(self.candidate_indices), bool)
        self.steps = []
        self.candidate_evaluations = 0
        self.zero_discarded = 0
        self.zero_batches = 0

    def _scores(self, qs, qe, indices):
        """Return transformed 26-layer similarities and original exclusions."""
        t = self.torch
        # Pad every candidate tile to a fixed width so its GEMM shape is stable.
        indices = list(indices); count = len(indices)
        if not count or count > self.candidate_block: raise ValueError('Invalid candidate tile')
        padded = indices + [indices[-1]] * (self.candidate_block - count)
        ids = t.as_tensor(padded, dtype=t.int64, device=self.device)
        sa = t.bmm(self.qa[:, qs:qe, :], self.ca.index_select(1, ids).transpose(1, 2))
        sm = t.bmm(self.qm[:, qs:qe, :], self.cm.index_select(1, ids).transpose(1, 2))
        score = (sa + sm) * 0.25 + 0.5
        legal = ((self.qr[qs:qe,None] != self.cr[ids][None,:]) &
                 (self.qg[qs:qe,None] != self.cg[ids][None,:]))
        return score[:,:,:count], legal[:,:count]

    def gains(self, candidates):
        t = self.torch
        candidates = list(map(int, candidates)); out = t.zeros(len(candidates), dtype=t.float64, device=self.device)
        self.candidate_evaluations += len(candidates)
        with t.inference_mode():
            for cs in range(0, len(candidates), self.candidate_block):
                block = candidates[cs:cs+self.candidate_block]
                for qs in range(0, len(self.query_indices), self.query_block):
                    self.guard(); qe = min(qs+self.query_block, len(self.query_indices))
                    score, legal = self._scores(qs, qe, block)
                    diff = (score - self.best[:,qs:qe,None]).clamp_min_(0)
                    diff *= legal.unsqueeze(0)
                    weighted = diff.to(t.float64) * self.weights[None,qs:qe,None]
                    out[cs:cs+len(block)] += weighted.sum(dim=(0,1))
            values = out.cpu().numpy()
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError('Invalid gain; no zero substitution')
        return values

    def apply(self, candidate):
        t = self.torch
        with t.inference_mode():
            for qs in range(0, len(self.query_indices), self.query_block):
                self.guard(); qe = min(qs+self.query_block,len(self.query_indices))
                score, legal = self._scores(qs,qe,[candidate])
                old = self.best[:,qs:qe]
                self.best[:,qs:qe] = t.where(legal[:,0].unsqueeze(0), t.maximum(old,score[:,:,0]), old)

    def snapshot(self):
        return {'schema':'sampled-greedy-state-v1','steps':list(self.steps),
                'active':self.active.tolist(),'rng_state':self.rng.getstate(),
                'best':self.best.detach().cpu().clone(),
                'candidate_evaluations':self.candidate_evaluations,
                'zero_discarded':self.zero_discarded,'zero_batches':self.zero_batches}

    def restore(self, state):
        t = self.torch
        if state.get('schema') != 'sampled-greedy-state-v1': raise ValueError('Wrong checkpoint schema')
        active = np.asarray(state['active'], bool); best = state['best']
        steps = list(state['steps'])
        if (active.shape != self.active.shape or not isinstance(best,t.Tensor) or
                best.dtype != t.float32 or tuple(best.shape) != tuple(self.best.shape)):
            raise ValueError('Checkpoint geometry changed')
        chosen = [x['candidate_local'] for x in steps]
        if (len(set(chosen)) != len(chosen) or any(type(i) is not int or i<0 or i>=len(active) or active[i] for i in chosen)
                or any(x['selection_rank'] != j or x['source_row'] != self.candidate_indices[x['candidate_local']]
                       or x['category'] != self.categories[x['candidate_local']]
                       or tuple(x['coordinate']) != self.coords[x['candidate_local']]
                       for j,x in enumerate(steps)) or not bool(t.isfinite(best).all().item())):
            raise ValueError('Checkpoint selections/best malformed')
        self.active = active.copy(); self.steps = steps; self.best.copy_(best.to(self.device))
        self.rng.setstate(_tuple_tree(state['rng_state']))
        self.candidate_evaluations = int(state['candidate_evaluations'])
        self.zero_discarded = int(state['zero_discarded']); self.zero_batches = int(state['zero_batches'])

    def run(self, *, capacity=1000, quota=25, checkpoint=None, resume=None, progress=None):
        if (type(capacity) is not int or not 1 <= capacity <= 1000 or type(quota) is not int
                or quota < 0 or quota*len(CATEGORIES) > capacity):
            raise ValueError('Invalid capacity or category quota')
        if resume is not None: self.restore(resume)
        counts = Counter(self.categories[i] for i in range(len(self.categories)))
        if any(counts[c] < quota for c in CATEGORIES): raise ValueError('Insufficient category candidates')
        selected_counts = Counter(step['category'] for step in self.steps)
        while len(self.steps) < min(capacity, len(self.active)):
            self.guard(); rank = len(self.steps)
            category = CATEGORIES[rank % len(CATEGORIES)] if rank < quota*len(CATEGORIES) else None
            eligible = [int(i) for i in np.flatnonzero(self.active)
                        if category is None or self.categories[i] == category]
            if not eligible:
                if category is not None: raise RuntimeError('Category quota cannot be satisfied')
                break
            chosen = sorted(self.rng.sample(eligible,min(self.batch_size,len(eligible))), key=self.coords.__getitem__)
            gain = self.gains(chosen)
            if category is None:
                zero_rows = [i for i,g in zip(chosen,gain) if g == 0]
                self.active[zero_rows] = False; self.zero_discarded += len(zero_rows)
                if len(zero_rows) == len(chosen):
                    self.zero_batches += 1
                    if checkpoint is not None: checkpoint(self.snapshot())
                    continue
            winner = min(range(len(chosen)), key=lambda i:(-float(gain[i]),self.coords[chosen[i]]))
            local = chosen[winner]; value = float(gain[winner])
            self.apply(local); self.active[local] = False
            category = self.categories[local]; selected_counts[category] += 1
            self.steps.append({'selection_rank':rank,'candidate_local':local,
                'source_row':self.candidate_indices[local],'coordinate':list(self.coords[local]),
                'category':category,'gain':value})
            if progress is not None:
                progress({'selected_count':len(self.steps),'candidate_evaluations':self.candidate_evaluations,
                          'zero_discarded':self.zero_discarded,'zero_batches':self.zero_batches})
            if checkpoint is not None and (len(self.steps) % 16 == 0 or len(self.steps) in (100,capacity)):
                checkpoint(self.snapshot())
        if checkpoint is not None: checkpoint(self.snapshot())
        return {'schema':'sampled-greedy-result-v1','selected_count':len(self.steps),
                'selected_indices':[x['source_row'] for x in self.steps], 'steps':list(self.steps),
                'selected_by_category':dict(selected_counts),'candidate_evaluations':self.candidate_evaluations,
                'zero_discarded':self.zero_discarded,'zero_batches':self.zero_batches,
                'capacity':capacity,'quota':quota,'batch_size':self.batch_size,
                'layers':self.layers,'objective':'sampled queries; equal category/request/layer weights',
                'precision':'FP32 pair scores, FP64 weighted gains; TF32 disabled on CUDA'}
