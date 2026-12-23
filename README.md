# MoE 推理实验

在 **DeepSeek-V2-Lite** 和 **Qwen3.6-35B-A3B** 上对比五种专家卸载方法。D1 为 80 题，D2 为 400 题。每轮覆盖两个模型、五种方法，合计 4,800 次请求执行。D1 是 D2 的子集。D3 的 1,600 题仅提供输入定义。

[实验摘要](RESULTS.md) · [D1 报告](results/wc_only_v2/reports/d1/report.md) · [D2 报告](results/wc_only_v1/reports/d2/report.md) · [逐题记录和校准结果](results/) · [数据集](dataset/) · [上游依赖](dependencies/)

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

## 快速核验

完整检出主分支后，在仓库根目录用 Python 3.11 或更高版本执行以下命令，无需 GPU、模型权重或原始对话。

```bash
python3 -B verify.py
```

脚本核对[公开文件清单](SHA256SUMS)、28 份资源记录和两轮源码版本，再按逐题指标复算 20 组汇总与 160 行分类统计。

## 公开范围

- [结果目录](results/)包含两轮逐题指标、类别统计、配置和显存采样。ProMoE 的小型预测器和 DALI 的校准残差是本次实验训练与校准的产物。FineMoE 的逐词检索向量能还原输入，公开版提供路由统计与本地建库步骤。
- [数据工具](dataset/)提供 D1、D2、D3、历史集和校准集的顺序、分布及精确恢复脚本。使用者需自行取得指定版本的 WildChat 数据。原始对话、请求标识、逐词向量和生成序列不随仓库分发。
- [模型清单](models.json)固定两套模型的官方版本及 SHA-256。仓库不含基础模型权重或转换后的 GGUF。第三方组件使用[固定版本与校验清单](dependencies/)，请遵循各来源的许可。
- [运行与版本说明](REPRODUCING.md)列出了公开版修改、环境依赖、旧版实现差异与复核步骤。核查报告不需要 GPU。重新推理需要配置本地容器、资源监测和原生依赖。
