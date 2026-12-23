// Included after the existing expert implementation in the build translation unit.
#include <pybind11/stl.h>
#include <array>
#include <vector>

void expert_batch(const Tensor& hidden, const std::vector<Tensor>& gate_up,
                  const std::vector<Tensor>& down, const Tensor& weights,
                  const std::vector<int64_t>& positions, Tensor output,
                  const Tensor& token_index) {
    constexpr size_t count = 6;
    TORCH_CHECK(gate_up.size() == count && down.size() == count && positions.size() == count &&
                weights.dim() == 2 && weights.size(0) == 1 && weights.size(1) == count,
                "Expected one native Top-6 expert batch");
    std::array<bool, count> seen{};
    for (const auto position : positions) {
        TORCH_CHECK(position >= 0 && position < count && !seen[position],
                    "Expected the six distinct native weight positions");
        seen[position] = true;
    }
    for (size_t i = 0; i < count; ++i)
        expert(hidden, gate_up[i], down[i], weights.slice(1, positions[i], positions[i] + 1),
               output, token_index);
}
