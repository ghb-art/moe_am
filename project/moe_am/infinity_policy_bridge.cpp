// Thin ABI for invoking MoE-Infinity's unmodified eviction_policy.cpp.
#include "prefetch/eviction_policy.h"
#include <algorithm>
#include <cstring>

static ExpertCacheKey key(int i) { return MakeExpertCacheKey(i / 64, i % 64); }
static int packed(ExpertCacheKey k) {
    return 64 * ExpertCacheKeyLayer(k) + static_cast<int>(static_cast<uint32_t>(k));
}
extern "C" EvictionPolicy* new_lru(int slots) {
    auto policy = CreateEvictionPolicy("lru", {});
    if (!policy || strcmp(policy->Name(), "lru") || slots <= 0) return nullptr;
    policy->SetCapacity(slots);
    return policy.release();
}
extern "C" void drop_lru(EvictionPolicy* p) { delete p; }
extern "C" void touch_lru(EvictionPolicy* p, int previous, int current) {
    bool resident = previous == current;
    p->OnAccess(key(current), resident);
    if (!resident) {
        if (previous >= 0) p->OnEvict(key(previous));
        p->OnAdmit(key(current), false);
    }
}
extern "C" int victim_lru(EvictionPolicy* p, int incoming, const int* excluded, int n) {
    auto v = p->SelectVictim(key(incoming), true, [&](ExpertCacheKey k) {
        return !n || std::find(excluded, excluded + n, packed(k)) == excluded + n;
    });
    return v ? packed(*v) : -1;
}
