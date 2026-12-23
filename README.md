# MoE 推理实验

在 **DeepSeek-V2-Lite** 和 **Qwen3.6-35B-A3B** 上对比五种专家卸载方法。D1 为 80 题，D2 为 400 题。每轮覆盖两个模型、五种方法，合计 4,800 次请求执行。D1 是 D2 的子集。D3 的 1,600 题仅提供输入定义。

[实验摘要](RESULTS.md) · [D1 报告](results/wc_only_v2/reports/d1/report.md) · [D2 报告](results/wc_only_v1/reports/d2/report.md) · [D1 逐题记录](results/wc_only_v2/reports/d1/per_request.csv) · [D2 逐题记录](results/wc_only_v1/reports/d2/per_request.csv) · [数据集](dataset/) · [上游依赖](dependencies/)

## 结果与代码

表中为每条请求等权平均的解码耗时，单位为 ms/token，越低越快。同轮同模型下的最低值以粗体标记。所有方法均为 batch 1，至多输出 65 个 token。DeepSeek 和 Qwen 的整卡显存预算分别为 13 GB 和 24 GB。

| 方法与运行入口 | D1 DeepSeek | D1 Qwen | D2 DeepSeek | D2 Qwen | 相关实现 |
|---|---:|---:|---:|---:|---|
| [FineMoE](project/moe_am/wc_finemoe.py) | 77.994 | **43.964** | 66.593 | **54.117** | [专家库](project/moe_am/wc_finemoe_assets.py) · [调度](project/moe_am/wc_finemoe_policy.py) |
| [ProMoE](project/moe_am/wc_promoe.py) | 75.840 | 100.773 | 81.805 | 96.430 | [预测器训练](project/moe_am/wc_promoe_train.py) |
| [DALI](project/moe_am/wc_dali.py) | **59.299** | 78.711 | **65.926** | 89.273 | [原生组件](project/moe_am/wc_dali_native.py) · [编译](project/moe_am/wc_dali_build.py) |
| [FATE](project/moe_am/aligned_fate.py) | 113.372 | 220.337 | 110.956 | 236.558 | [推理引擎](project/moe_am/aligned_fate_engine.py) |
| [Mixtral Offloading](project/moe_am/aligned_mixtral.py) | 118.989 | 217.674 | 106.589 | 197.410 | [运行时](project/moe_am/aligned_mixtral_runtime.py) |

量化精度、实际输出长度、实现版本和模型适配各有差异，表中差距无法单独归因于预取策略。实验只测量推理时延，未评估回答质量。

[输入选择](project/moe_am/wc_data.py) · [队列](project/moe_am/wc_queue.py) · [任务入口](project/moe_am/wc_run.py) · [计时](project/moe_am/wc_timing.py) · [汇总](project/moe_am/wc_report.py) · [测试](project/tests/)

输入恢复与核验方法见[数据集说明](dataset/README.md)。两套基础权重及 GGUF 不随库分发。校准文件正在分批上传，待合并至主分支后可运行完整性检查。
