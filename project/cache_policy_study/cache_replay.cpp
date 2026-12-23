// Synchronous demand-only metadata replay. The caller supplies the observed native routes.
// One native invocation can feed several independent policies from the same stream.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using u64 = std::uint64_t;
using byte = std::uint8_t;
constexpr int layers = 26, experts = 64, top_k = 6;
using Layout = std::array<int, layers>;
using Route = std::array<byte, top_k>;

enum class Policy { lru, lfu, recent, shared, blend, fitted };
struct Slot {
    int layer = -1;
    int expert = -1;
    u64 touched = 0;
    unsigned frequency = 0;
};
struct Counts {
    u64 events=0, hits=0, misses=0, all6_hits=0, evictions=0, shared_hits=0;
    u64 cross_layer_evictions=0, shared_occupancy_sum=0, max_occupied=0;
    // Units are operations on simulated metadata, not H2D time or GPU readiness.
    void write() const {
        const u64 values[] = {events,hits,misses,all6_hits,evictions,shared_hits,
                              cross_layer_evictions,shared_occupancy_sum,max_occupied};
        std::cout.write(reinterpret_cast<const char*>(values), sizeof(values));
    }
};

Layout parse_layout(const std::string& text) {
    Layout layout{};
    std::size_t start=0;
    int sum=0;
    for (int layer=0; layer<layers; ++layer) {
        const auto end = text.find(',', start);
        if ((end == text.npos) != (layer == layers-1)) throw std::runtime_error("expected 26 cache quotas");
        const auto field = text.substr(start,end-start);
        std::size_t used=0;
        const int value = std::stoi(field, &used);
        if (used != field.size() || value < top_k || value > experts) throw std::runtime_error("invalid quota");
        layout[layer] = value;
        sum += value;
        start = end == text.npos ? text.size() : end+1;
    }
    if (layout[0]!=experts || sum!=895) throw std::runtime_error("895 slots and resident first MoE layer required");
    return layout;
}

class Replay {
    Policy policy;
    int window, shared_start, shared_slots;
    Layout offsets{}, local_counts{}, occupied{}, shared_occupied{};
    std::vector<Slot> slots;
    std::array<std::array<int,experts>,layers> location;
    std::array<std::array<int,experts>,layers> recent_counts{};
    std::vector<Route> ring;
    std::array<int,layers> used{}, next{};
    u64 clock=0;

    void commit(int layer, const Route& group) {
        if (policy!=Policy::recent && policy!=Policy::blend) return;
        Route& last = ring[layer*window + next[layer]];
        if (used[layer] == window) {
            for (const auto e:last) --recent_counts[layer][e];
        } else {
            ++used[layer];
        }
        last = group;
        for (const auto e:group) ++recent_counts[layer][e];
        next[layer] = (next[layer]+1)%window;
    }

    double retention(const Slot& slot, const float* previous_prob) const {
        if (policy == Policy::lfu) return slot.frequency;
        if (policy == Policy::recent) return recent_counts[slot.layer][slot.expert];
        if (policy == Policy::blend) {
            // Multiply both 50:50 terms by the same constant: historical fraction of
            // top-6 accesses has denominator 6 * eligible window length; softmax sums to 1.
            const double old_probability = previous_prob ? previous_prob[slot.expert] : 0.;
            return recent_counts[slot.layer][slot.expert] + (top_k*used[slot.layer])*old_probability;
        }
        return 0.;
    }

    int victim(int layer, u64 demanded, const float* previous_prob) const {
        int best = -1;
        double best_score=0.;
        auto scan = [&](int start, int n) {
            for (int i=start; i<start+n; ++i) {
                const auto& slot = slots[i];
                if (slot.expert < 0) { best=i; return true; }
                if (slot.layer == layer && ((demanded >> slot.expert) & 1)) continue;
                const auto score = retention(slot, previous_prob);
                if (best < 0 || score<best_score || (score==best_score && slot.touched < slots[best].touched)) {
                    best = i;
                    best_score = score;
                }
            }
            return false;
        };
        if (!scan(offsets[layer], local_counts[layer]) && shared_slots) scan(shared_start,shared_slots);
        if (best<0) throw std::runtime_error("cannot satisfy simultaneous expert demand");
        return best;
    }

public:
    std::array<Counts,layers> counts{};
    u64 elapsed=0;
    explicit Replay(const std::string& name,int w,int borrowed,const Layout& standard,const Layout& fitted)
      :window(w) {
        if (name=="lru") policy=Policy::lru;
        else if (name=="lfu") policy=Policy::lfu;
        else if (name=="recent16") policy=Policy::recent;
        else if (name=="shared_lru2") policy=Policy::shared;
        else if (name=="recent16_prob") policy=Policy::blend;
        else if (name=="static_lru") policy=Policy::fitted;
        else throw std::runtime_error("unknown policy: "+name);
        const Layout& layout = policy==Policy::fitted ? fitted : standard;
        shared_slots = policy==Policy::shared ? borrowed*(layers-1) : 0;
        // Resident layer 1 is accounted separately and is never offered to replacement.
        int start=0;
        for (int l=1; l<layers; ++l) {
            offsets[l]=start;
            local_counts[l]=layout[l] - (policy==Policy::shared ? borrowed : 0);
            if (local_counts[l]<top_k) throw std::runtime_error("insufficient private layer guarantee");
            start+=local_counts[l];
        }
        shared_start=start;
        slots.resize(start+shared_slots);
        if (slots.size()+experts != 895) throw std::runtime_error("cache slot accounting mismatch");
        for (auto& m:location) m.fill(-1);
        if (policy==Policy::recent || policy==Policy::blend) ring.resize(layers*window);
    }

    void request(const std::vector<Route>& routes, const std::vector<float>& probs) {
        counts={};
        const auto before=std::chrono::steady_clock::now();
        for (std::size_t pos=0; pos<routes.size(); ++pos) {
            const auto layer=static_cast<int>(pos%layers);
            auto& out=counts[layer];
            ++out.events;
            if (layer==0) {
                out.hits+=top_k;
                ++out.all6_hits;
                out.max_occupied=experts;
                continue;
            }
            // Only same-request, previous-decode native probabilities are legal.
            const float* previous_prob=probs.empty() || pos<layers ? nullptr : probs.data()+(pos-layers)*experts;
            const Route& group=routes[pos];
            u64 protected_set=0;
            for (const auto e:group) protected_set |= (u64{1}<<e);
            int n_hits=0;
            for (const auto e:group) {
                ++clock;
                int id=location[layer][e];
                if (id>=0) {
                    ++n_hits;
                    out.shared_hits += id>=shared_start;
                } else {
                    id=victim(layer,protected_set,previous_prob);
                    auto& s=slots[id];
                    if (s.expert>=0) {
                        ++out.evictions;
                        out.cross_layer_evictions += s.layer != layer;
                        --occupied[s.layer];
                        if (id>=shared_start) --shared_occupied[s.layer];
                        location[s.layer][s.expert]=-1;
                    }
                    location[layer][e]=id;
                    s.layer=layer;
                    s.expert=e;
                    s.frequency=0;
                    ++occupied[layer];
                    if (id>=shared_start) ++shared_occupied[layer];
                }
                auto& s=slots[id];
                s.touched=clock;
                if (policy==Policy::lfu) ++s.frequency;
            }
            out.hits += n_hits;
            out.misses += top_k-n_hits;
            out.all6_hits += n_hits==top_k;
            out.shared_occupancy_sum += shared_occupied[layer];
            out.max_occupied = std::max(out.max_occupied,static_cast<u64>(occupied[layer]));
            commit(layer,group);
        }
        elapsed=std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now()-before).count();
    }
};

int main(int argc,char** argv) {
    try {
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        if (argc<5) throw std::runtime_error("usage: replay window shared_per_layer quotas methods...");
        const int window=std::stoi(argv[1]), borrowed=std::stoi(argv[2]);
        if (window<1 || window>512 || borrowed<0 || borrowed>10) throw std::runtime_error("invalid window/shared quota");
        Layout standard{};
        standard.fill(33); standard[0]=64;
        std::fill(standard.begin()+1,standard.begin()+7,34);
        const auto fitted=parse_layout(argv[3]);
        std::vector<Replay> methods;
        bool blend=false;
        for (int i=4;i<argc;++i) {
            methods.emplace_back(argv[i],window,borrowed,standard,fitted);
            blend |= std::string(argv[i])=="recent16_prob";
        }
        for (;;) {
            std::uint32_t d, with_prob;
            if (!std::cin.read(reinterpret_cast<char*>(&d),sizeof(d))) {
                if (std::cin.eof() && std::cin.gcount()==0) break;
                throw std::runtime_error("incomplete frame header");
            }
            std::cin.read(reinterpret_cast<char*>(&with_prob),sizeof(with_prob));
            if (!std::cin || d>64 || with_prob>1 || (blend && d>1 && !with_prob))
                throw std::runtime_error("invalid decode length or missing probability stream");
            std::vector<Route> routes(d*layers);
            if (!routes.empty()) std::cin.read(reinterpret_cast<char*>(routes.data()),routes.size()*sizeof(Route));
            std::vector<float> probs(with_prob ? d*layers*experts : 0);
            if (!probs.empty()) std::cin.read(reinterpret_cast<char*>(probs.data()),probs.size()*sizeof(float));
            if (!std::cin) throw std::runtime_error("truncated route or probability payload");
            for (auto& group:routes) {
                std::sort(group.begin(),group.end());  // matches production decode acquisition order
                if (group.back()>=experts || std::adjacent_find(group.begin(),group.end())!=group.end())
                    throw std::runtime_error("invalid native top-6 expert IDs");
            }
            for (std::size_t j=0; j<probs.size(); j+=experts) {
                double sum=0.;
                for (int e=0; e<experts; ++e) {
                    const auto p=probs[j+e];
                    if (!(p>=0.f && p<=1.f)) throw std::runtime_error("invalid full-gate probability");
                    sum+=p;
                }
                if (std::abs(sum-1.)>0.005) throw std::runtime_error("expect all 64 probabilities, summing to one");
            }
            for (auto& policy:methods) {
                policy.request(routes,probs);
                std::cout.write(reinterpret_cast<const char*>(&policy.elapsed),sizeof(policy.elapsed));
                for (const auto& out:policy.counts) out.write();
            }
            std::cout.flush();
            if (!std::cout) throw std::runtime_error("metadata replay output failed");
        }
    } catch (const std::exception& err) {
        std::cerr<<"cache replay: "<<err.what()<<'\n';
        return 1;
    }
}
