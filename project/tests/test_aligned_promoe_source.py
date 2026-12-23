"""Offline comparison with unmodified functions from the pinned public C++ source."""

from hashlib import sha256
from itertools import permutations
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest

from moe_am.aligned_promoe_runtime_cache import FetchScheduler, Slot, slot_counts
from moe_am.aligned_promoe_train import layer_mapping


HASHES = {
    'cache.cpp': '4424643b10e3a2c217885e6a239488cca1c0ac2aed81f0a2d7406ac7560491cb',
    'predictor.cpp': '3f4dcb24bd315c30dbb5f4df580695622ea2926f539b376cd494b769beb96426',
    'prefetcher.cpp': '202c1791a030f2a1d2604667a02521e4633456f456cc897b5b08b9d42bdbceae',
}

# Minimal declarations expose the fields used by the three CPU functions.
# No CUDA implementation, scheduler thread or TorchScript call is substituted.
DECLARATIONS = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iostream>
#include <queue>
#include <utility>
#include <vector>
#define CHECK(x) assert(x)
#define LOG_BLOCK(...)
#define TRACE_EVENT_GURAD(...)
constexpr int kMoeLayerLogits = 1;
struct ModuleMeta {
    int num_layer, limit_layer_0_window;
    int layer_predict_interval = 1, layer_predict_max_window = 3;
    bool layer_predict_replace_first_input_with_last_output = true;
    int predict_input_mode = kMoeLayerLogits, num_per_expert_param = 3;
};
struct ExpertHandler { int expert_idx, num_ready; };
struct Fixture {
    ExpertHandler items[5] = {{0,3}, {1,0}, {2,1}, {3,1}, {4,3}};
    ExpertHandler *get_source(int, int id) {return items + id;}
    bool is_in_cache(ExpertHandler *e) {return e->expert_idx != 1;}
};
struct FetchScheduleWorker {
    ModuleMeta *metas;
    Fixture *model_loader, *cache;
    struct {ExpertHandler *expert;} current_task;
    void reorder_experts(int, int64_t*, size_t);
};
"""
DRIVER = r"""
int main() {
    for (int n : {26,40}) {
        ModuleMeta meta{n,n == 26 ? 3 : 1};
        for (auto [start,end] : build_predict_layer_mapping(&meta))
            std::cout << start << " " << end << "\n";
        std::vector<int> ids, order{0,1};
        for (int i = 0; i < n; ++i) ids.push_back(i);
        bi_traverse(ids.data(), 2, n, order);
        for (auto i : order) std::cout << i << " ";
        std::cout << "\n";
    }
    ModuleMeta meta{26,3};
    Fixture f;
    FetchScheduleWorker worker{&meta,&f,&f,{f.items+3}};
    std::vector<int64_t> ids{0,1,2,3,4};
    do {
        auto reordered = ids;
        worker.reorder_experts(0, reordered.data(), reordered.size());
        for (auto i : reordered) std::cout << i << " ";
        std::cout << "\n";
    } while (std::next_permutation(ids.begin(), ids.end()));
}
"""


@unittest.skipUnless(os.environ.get('PROMOE_SOURCE') and shutil.which('g++'), 'Set PROMOE_SOURCE and provide g++')
class SourceComparison(unittest.TestCase):
    def test_mapping_remainders_and_stable_expert_order(self):
        program = DECLARATIONS
        for file, name in (('predictor.cpp', 'build_predict_layer_mapping'),
                           ('cache.cpp', 'bi_traverse'), ('prefetcher.cpp', 'FetchScheduleWorker::reorder_experts')):
            raw = (Path(os.environ['PROMOE_SOURCE'])/'src/cpp_worker'/file).read_bytes()
            self.assertEqual(sha256(raw).hexdigest(), HASHES[file])
            code = raw.decode()
            start = code.rindex('\n', 0, code.index(name+'('))
            program += code[start:code.index('\n}', start)+2]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/'compare'
            subprocess.run(['g++','-std=c++17','-x','c++','-','-o',str(path)], text=True,
                           input=program+DRIVER, check=True, timeout=25)
            rows = subprocess.check_output([str(path)], text=True, timeout=5).splitlines()
        rows = iter([int(s) for s in row.split()] for row in rows)
        for family,n in (('deepseek',26), ('qwen',40)):
            self.assertEqual(layer_mapping(n, family), {i:tuple(next(rows)) for i in range(n+1)})
            order = next(rows)
            for remainder in range(n):
                expected = [1 + int(i in order[:remainder]) for i in range(n)]
                self.assertEqual(slot_counts(n+remainder, n), expected)
        for order in permutations(range(5)):
            cache = FetchScheduler([5], None)
            cache.current = (0,3,2)
            for i,r in ((0,3),(2,1),(3,1),(4,3)):
                cache.lru[0][i] = Slot(i, ready=r)
            self.assertEqual(cache.demand(0,list(order)),next(rows))
        self.assertIsNone(next(rows,None))
