"""Stage the minimum compatibility changes on top of the uploaded DALI source."""
from pathlib import Path
import sys

root = Path(sys.argv[1])

def replace(name, before, after):
    path = root / name
    source = path.read_text()
    if source.count(before) != 1:
        raise ValueError(f"Unexpected {name} source near {before[:72]!r}")
    path.write_text(source.replace(before, after, 1))

replace("ktransformers/local_chat.py", "from datasets import load_dataset\n", "")
replace("ktransformers/dali/linear_cpugpu.py", """        self.weight = marlin_q_w # modeling_xxx.py may use linear.weight
        self.marlin_q_w = marlin_q_w.pin_memory()
        self.marlin_s = marlin_s.pin_memory()
        self.g_idx = g_idx.pin_memory()
        self.sort_indices = sort_indices.pin_memory()""", """        self.marlin_q_w = marlin_q_w.cpu().pin_memory()
        self.marlin_s = marlin_s.cpu().pin_memory()
        self.weight = self.marlin_q_w
        self.g_idx = g_idx.cuda()
        self.sort_indices = sort_indices.cuda()""")
replace("ktransformers/dali/util/prefetch_tool.py", "        self.current_layer = 0\n        self.use_prefetch", "        self.current_layer = 0\n        self.pending_prefetch = {}\n        self.use_prefetch")
replace("ktransformers/dali/util/prefetch_tool.py", """                with torch.cuda.stream(self.prefetch_stream):
                    for expert_index in predict_heavy_expert:
                        # print(f"layer index{self.current_layer + 2} and expert index {expert_index}")
                        self.model.model.layers[self.current_layer + 2].mlp.experts.generate_experts.gate_projs[expert_index].prefetch_data()
                        self.model.model.layers[self.current_layer + 2].mlp.experts.generate_experts.up_projs[expert_index].prefetch_data()
                        self.model.model.layers[self.current_layer + 2].mlp.experts.generate_experts.down_projs[expert_index].prefetch_data()
            elif isinstance(self.model, MixtralForCausalLM)""", """                bank = self.model.model.layers[self.current_layer + 2].mlp.experts.generate_experts
                submitted = []
                with torch.cuda.stream(self.prefetch_stream):
                    for expert_index in predict_heavy_expert.tolist():
                        if bank.gate_projs[expert_index].is_cache:
                            continue
                        for projection in (bank.gate_projs, bank.up_projs, bank.down_projs):
                            projection[expert_index].prefetch_data()
                        submitted.append(expert_index)
                    if submitted:
                        event = self.prefetch_stream.record_event()
                        self.pending_prefetch[self.current_layer + 1] = (event, submitted)
            elif isinstance(self.model, MixtralForCausalLM)""")
replace("ktransformers/dali/util/prefetch_tool.py", "    def update_current_layer(self,):",
"""    def take_current_prefetch(self, bank):
        entry = self.pending_prefetch.pop(self.current_layer, None)
        if entry is None:
            return ()
        event, expert_ids = entry
        stream = torch.cuda.current_stream()
        stream.wait_event(event)
        projections = tuple(bank_projection[expert_id] for expert_id in expert_ids
                            for bank_projection in (bank.gate_projs, bank.up_projs, bank.down_projs))
        for projection in projections:
            projection.marlin_q_w_gpu.record_stream(stream)
            projection.marlin_s_gpu.record_stream(stream)
        return projections

    def update_current_layer(self,):""")
replace("ktransformers/dali/expert_cpugpu.py", """        with torch.cuda.stream(gpu_stream):
            # sequence_on_cpu, sequence_on_gpu, expert_id_cpu_split, expert_id_gpu_split  = self.split_data_acording_time(hidden_states_cpu, selected_experts_cpu, routing_weights_cpu)
            sequence_on_cpu, sequence_on_gpu, expert_id_cpu, expert_id_gpu = plan_solver.fast_greedy_assignment(selected_experts_cpu)
            # print(f"plan: {expert_id_cpu=}, {expert_id_gpu=}")
            # print(f"split: {expert_id_cpu_split=}, {expert_id_gpu_split=}")

            selected_experts_for_cpu = selected_experts_cpu.clone()
            # routing_weights_cpu = routing_weights_cpu.to(org_dtype)
            selected_experts_cpu[sequence_on_cpu] = 2048
            final_hidden_states = torch.zeros(
                (batch_sequence_length, hidden_dim), dtype=hidden_states_cpu.dtype, device=hidden_states_cpu.device
            )""", """        sequence_on_cpu, sequence_on_gpu, _, _ = plan_solver.solve_wrapper(
            selected_experts_cpu, cache_manager.exp_on_gpu, cache_manager.layer_id
        )
        selected_experts_for_cpu = selected_experts_cpu.clone()
        selected_experts_cpu[sequence_on_cpu] = 2048
        final_hidden_states = torch.zeros_like(hidden_states_cpu)""")
replace("ktransformers/dali/expert_cpugpu.py", """        exe_list = []
        for expert_idx in range(self.expert_num):""", """        current_prefetch = prefetcher.take_current_prefetch(self)
        exe_list = []
        for expert_idx in range(self.expert_num):""")
replace("ktransformers/dali/expert_cpugpu.py", """        prefetcher.update_current_layer()
        cache_manager.update_layer_token()""", """        for projection in current_prefetch:
            projection.prefetch_reset()
        prefetcher.update_current_layer()
        cache_manager.update_layer_token()""")

replace("ktransformers/dali/util/cache_tool.py", "                    self.reset_score()", """                    self.gpu_exp_score[self.layer_id].zero_()
                    self.cpu_exp_score[self.layer_id].zero_()""")
replace("ktransformers/dali/expert_cpugpu.py", "        sequence_on_cpu, sequence_on_gpu, _, _ = plan_solver.solve_wrapper(",
        "        sequence_on_cpu, sequence_on_gpu, _, gpu_expert_ids = plan_solver.solve_wrapper(")
replace("ktransformers/dali/expert_cpugpu.py", """        # timers('moe_cpu').start(torch.cuda.synchronize)
        if(sequence_on_cpu.sum()!=0):""", """        run_cpu = sequence_on_cpu.any().item()
        if run_cpu:""")
replace("ktransformers/dali/expert_cpugpu.py", """        for expert_idx in range(self.expert_num):
            if not (selected_experts_cpu == expert_idx).any():
                # self.gate_projs[expert_idx].prefetch_reset()
                # self.up_projs[expert_idx].prefetch_reset()
                # self.down_projs[expert_idx].prefetch_reset()
                continue
            top_x, idx = torch.where(selected_experts_cpu == expert_idx)
            current_state = hidden_states_cpu[None, top_x].reshape(-1, hidden_dim)
            partial_w = routing_weights_cpu[top_x, idx, None]
            exe_list.append((expert_idx, top_x, idx, current_state, partial_w))""", """        for expert_idx in gpu_expert_ids.tolist():
            top_x, idx = torch.where(selected_experts_cpu == expert_idx)
            current_state = hidden_states_cpu[None, top_x].reshape(-1, hidden_dim)
            partial_w = routing_weights_cpu[top_x, idx, None]
            exe_list.append((expert_idx, top_x, idx, current_state, partial_w))""")
replace("ktransformers/dali/expert_cpugpu.py", """        if(sequence_on_cpu.sum()!=0):
            final_hidden_states += final_hidden_states_cpu
        for projection in current_prefetch:""", """        if run_cpu:
            final_hidden_states += final_hidden_states_cpu
        for projection in current_prefetch:""")

replace("ktransformers/optimize/optimize_rules/DeepSeek-V2-Chat-Marlin.yaml", '''    class: ktransformers.operators.attention.KDeepseekV2Attention # optimized MLA implementation
    kwargs:
      generate_device: "cuda"
      prefill_device: "cuda"
''', '''    class: ktransformers.operators.attention.KDeepseekV2Attention # optimized MLA implementation
    kwargs:
      generate_device: "cuda"
      prefill_device: "cuda"
      absorb_for_prefill: True
''')

replace("ktransformers/operators/attention.py",
        "compressed_kv_with_k_pe [:, :, :, :self.kv_lora_rank].view(",
        "compressed_kv_with_k_pe[..., :self.kv_lora_rank].view(")
replace("ktransformers/operators/attention.py",
        "compressed_kv_with_k_pe [:, :, :, self.kv_lora_rank:].view(",
        "compressed_kv_with_k_pe[..., self.kv_lora_rank:].view(")

replace("ktransformers/dali/expert_cpugpu.py",
        "        self.cpu_infer.sync_with_cuda_stream(torch.cuda.current_stream(self.out_device).cuda_stream)\n        current_prefetch",
        "        current_prefetch")
replace("ktransformers/ktransformers_ext/operators/llamafile/moe.cpp",
        "    int stride = QK_K;\n",
        "    int stride = std::gcd(QK_K, std::gcd(config_.intermediate_size, config_.hidden_size));\n")
path = root / "ktransformers/ktransformers_ext/operators/llamafile/moe.cpp"
path.write_text("#include <numeric>\n" + path.read_text())

replace("ktransformers/ktransformers_ext/operators/llamafile/moe.cpp",
        "        uint64_t expert_id = expert_ids[expert_idx];\n        int ith = task_id % nth;",
        "        uint64_t expert_id = expert_ids[expert_idx];\n"
        "        if (expert_id >= static_cast<uint64_t>(config_.expert_num)) return;\n"
        "        int ith = task_id % nth;")
replace("ktransformers/ktransformers_ext/operators/llamafile/moe.cpp",
        "            uint64_t expert_id = expert_ids[expert_idx];\n\n            #ifdef USE_NUMA",
        "            uint64_t expert_id = expert_ids[expert_idx];\n"
        "            if (expert_id >= static_cast<uint64_t>(config_.expert_num)) continue;\n\n"
        "            #ifdef USE_NUMA")
replace("ktransformers/ktransformers_ext/operators/llamafile/moe.cpp",
        "        for (int i = 0; i < k; i++) {\n            from_float(s_intermediate_fp32_",
        "        for (int i = 0; i < k; i++) {\n"
        "            if (expert_ids[i] >= static_cast<uint64_t>(config_.expert_num)) continue;\n"
        "            from_float(s_intermediate_fp32_")
source = path.read_text()
assert source.count('expert_ids[i * k + j]<=1024') == 3
path.write_text(source.replace('expert_ids[i * k + j]<=1024',
                              'expert_ids[i * k + j] < static_cast<uint64_t>(config_.expert_num)'))
