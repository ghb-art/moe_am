#include <atomic>
#include <barrier>
#include <cassert>
#include <iostream>
#include <thread>

#include "model/expert_node_ownership.h"

void check_background_handoff(NodeExecState owner) {
  std::atomic<NodeExecState> state{NodeExecState::IDLE};
  std::atomic<int> pending_demand{0};
  std::atomic<bool> copied{false};
  std::barrier handoff(2);

  std::thread background([&] {
    {
      assert(TryClaimBackgroundNode(state, pending_demand, owner));
      ReleaseNodeClaim claim(&state);
      handoff.arrive_and_wait();
      handoff.arrive_and_wait();
      copied.store(true, std::memory_order_relaxed);
    }
    handoff.arrive_and_wait();
  });

  handoff.arrive_and_wait();
  const auto observed = TryClaimNode(state, NodeExecState::FETCHING);
  pending_demand.fetch_add(1, std::memory_order_acq_rel);
  handoff.arrive_and_wait();
  handoff.arrive_and_wait();
  assert(state.load() == NodeExecState::IDLE);
  assert(observed == owner && IsBackgroundNodeOwner(observed));
  assert(!TryClaimBackgroundNode(state, pending_demand,
                                 NodeExecState::PREFETCHING));
  {
    assert(TryClaimNode(state, NodeExecState::FETCHING) == NodeExecState::IDLE);
    ReleaseNodeClaim claim(&state);
    assert(pending_demand.fetch_sub(1) == 1);
    assert(copied.load(std::memory_order_relaxed));
    assert(!TryClaimBackgroundNode(state, pending_demand,
                                   NodeExecState::EVICTING));
  }
  assert(state.load() == NodeExecState::IDLE && pending_demand.load() == 0);
  background.join();
}

void check_concurrent_claims() {
  constexpr int rounds = 4096;
  std::atomic<NodeExecState> state{NodeExecState::IDLE};
  std::atomic<int> winners{0};
  std::barrier step(2);
  auto contend = [&](NodeExecState owner) {
    for (int round = 0; round < rounds; ++round) {
      step.arrive_and_wait();
      if (TryClaimNode(state, owner) == NodeExecState::IDLE) {
        winners.fetch_add(1, std::memory_order_relaxed);
      }
      step.arrive_and_wait();
      if (owner == NodeExecState::FETCHING) {
        assert(winners.exchange(0) == 1);
        state.store(NodeExecState::IDLE, std::memory_order_release);
      }
    }
  };
  std::thread prefetch(contend, NodeExecState::PREFETCHING);
  contend(NodeExecState::FETCHING);
  prefetch.join();
}

int main() {
  assert(!IsBackgroundNodeOwner(NodeExecState::FETCHING));
  assert(!IsBackgroundNodeOwner(NodeExecState::EXECUTING));
  check_background_handoff(NodeExecState::PREFETCHING);
  check_background_handoff(NodeExecState::EVICTING);
  check_concurrent_claims();
  std::cout << "Ownership handoff, demand priority and 4096 concurrent claims passed\n";
}
