// The generation-aware public API needs a terminal state for each admitted job.
// Keep it separate from the engine's untracked fetch/deduplication sweeps.
PrefetchAdmission ArcherTaskPool::AdmitPrefetchTasks(
    const std::vector<std::pair<NodePtr, std::int64_t>>& costed_nodes,
    std::uint32_t priority, std::uint64_t generation, std::int64_t layer_id,
    std::int64_t max_inflight_bytes) {
  PrefetchAdmission admission;
  std::lock_guard<std::mutex> lock(unified_mutex_);
  for (const auto& [node, bytes] : costed_nodes) {
    if (!node || !node->is_sparse || bytes <= 0) continue;
    if (node->resident_on_gpu.load(std::memory_order_acquire)) continue;
    if (scheduled_bytes_ + bytes > max_inflight_bytes) {
      admission.rejected_bytes += bytes;
      continue;
    }
    auto task = std::make_shared<Task>();
    task->node = node;
    task->priority = priority;
    task->phase = ExpertPhase::DECODE;
    task->dst_device = node->default_device;
    task->generation = generation;
    task->layer_id = layer_id;
    task->scheduled_bytes = bytes;
    task->enqueue_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    scheduled_prefetch_.push_back(task);
    scheduled_bytes_ += bytes;
    admission.accepted_tensor_ids.push_back(static_cast<std::uint32_t>(node->id));
    admission.accepted_bytes += bytes;
  }
  admission.inflight_bytes = scheduled_bytes_;
  return admission;
}

void ArcherTaskPool::FinishScheduledLocked(const TaskPtr& task,
                                            const char* outcome,
                                            std::int64_t transfer_ns,
                                            std::int64_t bytes) {
  scheduled_bytes_ -= task->scheduled_bytes;
  PrefetchSample sample;
  sample.generation = task->generation;
  sample.layer_id = task->layer_id;
  sample.tensor_id = static_cast<std::uint32_t>(task->node->id);
  sample.bytes = bytes;
  sample.queue_wait_ns = task->start_ns ? task->start_ns - task->enqueue_ns : 0;
  sample.transfer_ns = transfer_ns;
  sample.source_device = task->src_device.str();
  sample.outcome = outcome;
  prefetch_samples_.push_back(std::move(sample));
}

void ArcherTaskPool::RunScheduled(const TaskPtr& task) {
  auto ns = [] {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  };
  task->start_ns = ns();
  auto& node = task->node;
  const char* outcome = "busy";
  std::int64_t bytes = 0, transfer_ns = 0;
  // A demanded copy of the same node will wait on this state when the
  // prefetch has claimed it. Keep the claim through the residency commit.
  node->is_prefetching.store(true, std::memory_order_release);
  auto expected = NodeExecState::IDLE;
  bool claimed = node->exec_state.compare_exchange_strong(
      expected, NodeExecState::FETCHING, std::memory_order_acq_rel);
  if (claimed) {
    ResidencyTicket ticket;
    try {
      task->src_device = node->device;
      if (node->resident_on_gpu.load(std::memory_order_acquire)) {
        outcome = "resident";
      } else {
        auto& manager = *kExpertResidencyManager;
        ticket = manager.BeginAdmission(
            node, task->dst_device.index(), task->phase,
            manager.AdmissionFor(task->phase), AdmissionSource::PREFETCH);
        outcome = "admission_rejected";
        if (ticket.valid && !ticket.transient &&
            ticket.outcome != AdmissionOutcome::ALREADY_RESIDENT &&
            (!ticket.reserved_victim || manager.EvictReserved(ticket))) {
          auto stream = TORCH_STREAM_H2D_VIEW(task->dst_device.index()).stream();
          auto begin = ns();
          // Without a returned transfer event, SetDevice waits for the copy
          // before publishing the CUDA device. Samples count completed bytes.
          node->SetDevice(task->dst_device, false, stream);
          transfer_ns = ns() - begin;
          bytes = task->scheduled_bytes;
          if (!manager.CommitAdmission(ticket)) {
            throw std::runtime_error("6544 prefetch admission commit failed");
          }
          ticket = {};
          outcome = "copied";
        }
      }
      if (ticket.valid && ticket.id) kExpertResidencyManager->AbortAdmission(ticket);
    } catch (...) {
      if (ticket.valid && ticket.id) kExpertResidencyManager->AbortAdmission(ticket);
      outcome = "error";
    }
    node->exec_state.store(NodeExecState::IDLE, std::memory_order_release);
  }
  node->is_prefetching.store(false, std::memory_order_release);
  std::lock_guard<std::mutex> lock(unified_mutex_);
  FinishScheduledLocked(task, outcome, transfer_ns, bytes);
}

void ArcherTaskPool::CancelAllScheduledLocked() {
  for (const auto& task : scheduled_prefetch_)
    FinishScheduledLocked(task, "canceled", 0, 0);
  scheduled_prefetch_.clear();
}

std::int64_t ArcherTaskPool::CancelQueuedPrefetch(
    std::uint64_t generation, std::int64_t layer_id,
    const std::unordered_set<std::uint32_t>& keep_tensor_ids) {
  std::lock_guard<std::mutex> lock(unified_mutex_);
  std::int64_t canceled = 0;
  auto it = std::remove_if(scheduled_prefetch_.begin(), scheduled_prefetch_.end(),
      [&](const TaskPtr& task) {
        if (task->generation != generation || task->layer_id != layer_id ||
            keep_tensor_ids.count(static_cast<std::uint32_t>(task->node->id))) {
          return false;
        }
        canceled += task->scheduled_bytes;
        FinishScheduledLocked(task, "canceled", 0, 0);
        return true;
      });
  scheduled_prefetch_.erase(it, scheduled_prefetch_.end());
  return canceled;
}

std::vector<PrefetchSample> ArcherTaskPool::DrainPrefetchSamples() {
  std::lock_guard<std::mutex> lock(unified_mutex_);
  std::vector<PrefetchSample> drained;
  drained.swap(prefetch_samples_);
  return drained;
}

std::int64_t ArcherTaskPool::GetInflightPrefetchBytes() {
  std::lock_guard<std::mutex> lock(unified_mutex_);
  return scheduled_bytes_;
}

void ArcherTaskPool::SetScheduledDemandActive(bool active) {
  std::lock_guard<std::mutex> lock(unified_mutex_);
  scheduled_demand_active_ = active;
}
