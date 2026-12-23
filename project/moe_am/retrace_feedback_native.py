"""Joint expected-wait selection in a private build of the measured cache."""

from pathlib import Path

from .common import atomic_json, read_json, sha_file
from .deepseek_grouped_13g import rebind
from .finemoe_residual_copies import install, replace_once


OFFER = """struct UtilityOffer {
    int layer;
    std::uint64_t ready_ns, protected_ids;
    double window_ns;
    std::array<float, 64> reuse;
    std::vector<std::pair<int, double>> candidates;
};

"""

CACHE = """std::tuple<int, double, std::uint64_t> ExpertCache::prefetch_joint(
        const std::vector<UtilityOffer>& offers, int iteration, double copy_ns) {
    if (demand_.load()) return {-1, 0., 0};
    DeviceGuard guard(cuda_, device_);
    std::lock_guard<std::mutex> lock(mutex_);
    if (demand_.load()) return {-1, 0., 0};
    if (pending_demand_ids_) {
        ++timing_counts_[0];
        return {-1, 0., 0};
    }
    if (timing_nodes_ & copy_tail) {
        if (transfer_tail_ && !cuda_.complete(transfer_tail_)) {
            ++timing_counts_[1];
            return {-1, 0., 0};
        }
        transfer_tail_ = nullptr;
    } else if (speculative_slot_ >= 0 && !cuda_.complete(slots_[speculative_slot_].ready)) {
        return {-1, 0., 0};
    }

    const auto now_ns = [] {
        timespec stamp{};
        if (clock_gettime(CLOCK_MONOTONIC, &stamp) != 0)
            throw std::runtime_error("cannot read the monotonic prefetch clock");
        return std::uint64_t(stamp.tv_sec) * 1000000000 + stamp.tv_nsec;
    };
    const auto net = [copy_ns](double probability, double remaining, double reload) {
        remaining = std::max(0., remaining);
        return probability * std::min(remaining, copy_ns) - reload * copy_ns
             - (1. - probability) * std::max(0., copy_ns - remaining);
    };
    const auto start = now_ns();
    int chosen = -1, destination = -1;
    double best = 0., chosen_probability = 0., chosen_reuse = 0.;
    std::uint64_t finish_by = 0, eligible = 0;
    const UtilityOffer* selected = nullptr;
    for (const auto& offer : offers) {
        const auto deadline = position(iteration, offer.layer);
        if (deadline_passed(deadline)) continue;
        const double window = offer.window_ns - (double(start) - double(offer.ready_ns));
        if (window <= 0) continue;
        const int first = std::min(offer.layer, 12) * 17 + std::max(0, offer.layer - 12) * 16;
        const int stop = first + (offer.layer < 12 ? 17 : 16);
        int victim = -1;
        std::pair<float, std::uint64_t> best_rank{};
        for (int i = first; i < stop; ++i) {
            auto& slot = slots_[i];
            if (slot.leased) continue;
            if (slot.expert < 0) {
                victim = i;
                best_rank = {0.f, 0};
                break;
            }
            const auto& resident = experts_[slot.expert];
            if (resident.layer != offer.layer) throw std::runtime_error("expert escaped its layer slots");
            const int id = slot.expert % 64;
            if (resident.protected_copy || (offer.protected_ids & (std::uint64_t{1} << id))) continue;
            const auto rank = std::make_pair(offer.reuse[id], slot.touched);
            if (victim >= 0 && rank >= best_rank) continue;
            if (!slot.ready_complete) slot.ready_complete = cuda_.complete(slot.ready);
            if (!slot.ready_complete || (slot.use_recorded && !cuda_.complete(slot.used))) continue;
            victim = i;
            best_rank = rank;
        }
        if (victim < 0) continue;
        for (const auto& entry : offer.candidates) {
            if (experts_[entry.first].slot >= 0) continue;
            ++eligible;
            const double gain = net(entry.second, window, best_rank.first);
            if (gain > best || (gain == best && gain > 0. && entry.first < chosen)) {
                best = gain;
                chosen = entry.first;
                destination = victim;
                finish_by = deadline;
                chosen_probability = entry.second;
                chosen_reuse = best_rank.first;
                selected = &offer;
            }
        }
    }
    if (chosen < 0 || demand_.load()) return {-1, 0., eligible};
    const double remaining = selected->window_ns - (double(now_ns()) - double(selected->ready_ns));
    const double gain = net(chosen_probability, remaining, chosen_reuse);
    if (gain <= 0.) return {-1, 0., eligible};
    const int slot = load_into(chosen, destination, true, true, finish_by);
    if (slot < 0) {
        if (slot == -2) ++timing_counts_[2];
        return {-1, 0., eligible};
    }
    speculative_slot_ = slot;
    protect(chosen);
    return {chosen, gain, eligible};
}

"""

BIND = """PyObject* prefetch_joint(PyObject*, PyObject* args) {
    return api([&]() -> PyObject* {
        PyObject *capsule, *payload;
        int iteration;
        double copy;
        if (!PyArg_ParseTuple(args, "OOid", &capsule, &payload, &iteration, &copy)) return nullptr;
        if (iteration < 0 || copy <= 0. || !std::isfinite(copy))
            throw std::invalid_argument("expected a real iteration and reference copy duration");
        auto& cache = *handle(capsule).cache;
        Sequence groups(payload);
        if (groups.size() > 26) throw std::invalid_argument("too many joint prefetch layers");
        std::vector<finemoe::UtilityOffer> offers;
        offers.reserve(groups.size());
        for (Py_ssize_t row = 0; row < groups.size(); ++row) {
            Sequence fields(groups[row]);
            if (fields.size() != 6) throw std::invalid_argument("invalid joint prefetch layer entry");
            finemoe::UtilityOffer offer{};
            offer.layer = index(fields[0], 26);
            offer.ready_ns = integer(fields[1]);
            offer.window_ns = PyFloat_AsDouble(fields[2]);
            if (PyErr_Occurred()) throw PythonError{};
            offer.protected_ids = integer(fields[3]);
            if (!std::isfinite(offer.window_ns) || offer.window_ns < 0.)
                throw std::invalid_argument("invalid prefetch window estimate");
            char* bytes = nullptr;
            Py_ssize_t length = 0;
            if (PyBytes_AsStringAndSize(fields[4], &bytes, &length) != 0) return nullptr;
            if (length != sizeof(offer.reuse)) throw std::invalid_argument("expected 64 reuse probabilities");
            std::memcpy(offer.reuse.data(), bytes, sizeof(offer.reuse));
            for (float probability : offer.reuse)
                if (!(probability >= 0. && probability <= 1.))
                    throw std::invalid_argument("invalid reuse probability");
            Sequence entries(fields[5]);
            if (entries.size() > 6) throw std::invalid_argument("expected a subset of the predicted Top-6");
            for (Py_ssize_t col = 0; col < entries.size(); ++col) {
                Sequence entry(entries[col]);
                if (entry.size() != 2) throw std::invalid_argument("expected an expert and a probability");
                const int expert = index(entry[0], cache.size());
                const double probability = PyFloat_AsDouble(entry[1]);
                if (PyErr_Occurred()) throw PythonError{};
                if (expert / 64 != offer.layer || !(probability >= 0. && probability <= 1.))
                    throw std::invalid_argument("invalid joint prefetch candidate");
                offer.candidates.emplace_back(expert, probability);
            }
            offers.push_back(std::move(offer));
        }
        std::tuple<int, double, std::uint64_t> result;
        { ReleaseGIL release; result = cache.prefetch_joint(offers, iteration, copy); }
        return Py_BuildValue("(idK)", std::get<0>(result), std::get<1>(result),
                             static_cast<unsigned long long>(std::get<2>(result)));
    });
}

"""


def instrument(name, source):
    if name == 'cache.h':
        edits = (
            ('#include <utility>', '#include <utility>\n#include <tuple>'),
            ('enum class PrefetchResult', OFFER + 'enum class PrefetchResult'),
            ('    void refresh(int slot);',
             '    int load_into(int expert, int slot, bool speculative, bool scored, std::uint64_t deadline);\n'
             '    void refresh(int slot);'),
            ('    std::uint64_t probability_evictions();',
             '    std::uint64_t probability_evictions();\n'
             '    std::tuple<int, double, std::uint64_t> prefetch_joint(\n'
             '        const std::vector<UtilityOffer>& offers, int iteration, double copy_ns);'),
        )
    elif name == 'cache.cpp':
        edits = (
            ('    if (victim < 0) return -1;\n    auto& slot = slots_[victim];',
             '    if (victim < 0) return -1;\n'
             '    return load_into(index, victim, speculative, probabilities != nullptr, deadline);\n}\n\n'
             'int ExpertCache::load_into(int index, int victim, bool speculative, bool scored, std::uint64_t deadline) {\n'
             '    auto& expert = experts_[index];\n    auto& slot = slots_[victim];'),
            ('if (speculative && probabilities) ++probability_evictions_;',
             'if (speculative && scored) ++probability_evictions_;'),
            ('void ExpertCache::expire_locked(', CACHE + 'void ExpertCache::expire_locked('),
        )
    elif name == 'bindings.cpp':
        edits = (
            ('#include <cstring>', '#include <cstring>\n#include <cmath>'),
            ('PyObject* set_timing_nodes(', BIND + 'PyObject* set_timing_nodes('),
            ('    {"prefetch_probability", prefetch_probability, METH_VARARGS, nullptr},',
             '    {"prefetch_probability", prefetch_probability, METH_VARARGS, nullptr},\n'
             '    {"prefetch_joint", prefetch_joint, METH_VARARGS, nullptr},'),
        )
    else:
        return source
    for before, after in edits:
        source = replace_once(source, before, after)
    return source


def build(reference, destination, receipt):
    from .cache_followup_queue import checked_outputs
    from .deepseek_token_cache_native import build as compile_cache

    formal = read_json(reference)['builds']['formal']
    base = Path(formal['manifest']).parent
    if sha_file(base / 'build.json') != formal['manifest_sha256']:
        raise ValueError('Measured native sources changed')
    checked_outputs(base, read_json(base/'build.json')['files'])
    # compile_cache loads one extension per process and verifies its Token API.
    compile_one = rebind(compile_cache, instrument=instrument,
                         install=lambda path: checked_extension(path, install))
    binary = compile_one(base, destination)
    manifest = binary.parent / 'build.json'
    atomic_json(receipt, dict(passed=True, path=str(binary), sha256=sha_file(binary),
                            manifest=str(manifest), manifest_sha256=sha_file(manifest)))


def checked_extension(path, loader):
    native = loader(path)
    if not callable(native.prefetch_joint):
        raise ValueError('Missing native joint prefetch interface')
    return native
