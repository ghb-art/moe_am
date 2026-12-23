// Rank the unused experts from the same softmax that produced the existing six.
std::vector<int64_t> remaining(const Tensor& probabilities, const Tensor& six, int count) {
    if (count < 0 || count > 2) throw std::invalid_argument("Invalid extra prefetch width");
    if (count == 0) return {};
    const auto* p = probabilities.const_data_ptr<float>();
    const auto* ids = six.const_data_ptr<int64_t>();
    std::array<bool, E> used{};
    for (int i = 0; i < 6; ++i) used[ids[i]] = true;
    std::vector<int64_t> extra;
    extra.reserve(count);
    for (int i = 0; i < count; ++i) {
        int best = -1;
        for (int j = 0; j < E; ++j) {
            if (!used[j] && (best < 0 || p[j] > p[best])) best = j;
        }
        extra.push_back(best);
        used[best] = true;
    }
    return extra;
}
