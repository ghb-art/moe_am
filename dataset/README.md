# WildChat 输入与复核

[order.csv](order.csv) 给出五个子集的题目顺序及八类分布。各列的行号从 **0** 开始，空白表示这道题不在该子集。逐题报告中的 `index` 与相应的 `d1_index` 或 `d2_index` 对应。两轮测试共享同一套输入定义。

| 输入 | 总数 | 各类数量 | 平均输入长度 | 范围 |
|---|---:|---|---:|---:|
| D1 | 80 | 各 10 | 82.88 | 1–410 |
| D2 | 400 | 各 50 | 74.20 | 1–480 |
| D3 | 1,600 | 各 200 | 69.52 | 1–496 |
| 历史建库与训练 | 64 | 各 8 | 56.92 | 17–192 |
| 校准 | 50 | 知识、数学各 7，其他各 6 | 33.60 | 4–201 |

长度单位为 DeepSeek-V2-Lite 分词器的 token 数，包含特殊符号。输入取英语对话中第一条用户消息，保留原文，未截断。八类依次为知识、数学、编程、写作、摘要、翻译、规划及聊天。D1 是 D2 的子集，D2 是 D3 的子集，三者的共同题目相对顺序相同。D2 在 D1 之外按各类的固定哈希排名再选 40 题。历史建库、校准及 D3 彼此独立，共有 1,714 个去重分组。D3 在这次发布中仅提供输入定义。

## 不下载数据也能核对

在仓库根目录使用 Python 3.11 或更高版本运行下列命令。第一条核对索引、顺序、嵌套关系和类别数，第二条列出需要自行取得的分片。两条命令只使用标准库。

```bash
python3 -B dataset/restore.py
python3 -B dataset/restore.py --list-shards
```

[manifest.json](manifest.json) 保留原实验五个文件的 SHA-256、题目顺序摘要和数据版本。[matching.json](matching.json) 保存分片清单、匹配用的哈希和去重分组，未包含用户文本、token 序列、原始对话哈希或轮次编号。每个匹配值由分片相对路径、分片内行号和首条用户消息的 UTF-8 JSON 共同计算。取得相同来源的人可以据此匹配原记录。部分分组需要其他成员来重建历史去重标识，因此共需匹配 1,843 条来源记录。

## 从本地原始数据恢复

1. 按数据来源的访问和使用条件，自行取得 [WildChat-4.8M 的指定版本](https://huggingface.co/datasets/yuntian-deng/WildChat-4.8M/tree/264a684493dd7740541fa23a5310580a86b6f609)。保留原始 `data/train-*.parquet` 目录结构。所需的 72 个分片共 11,938,108,906 字节。重新分片或重新编码的副本无法通过原文件校验。
2. 单独取得 [DeepSeek-V2-Lite 的 tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite/blob/604d5664dddd88a0433dbae533b7fe9472482de0/tokenizer.json)。恢复输入无需模型权重或 GPU。
3. 准备 `pyarrow` 和 `tokenizers`。本地验证使用 Python 3.12、`pyarrow==22.0.0` 和 `tokenizers==0.23.2`。以下命令在仓库根目录执行，假定数据和分词器已放在仓库外。脚本全程离线。

```bash
python3 -B dataset/restore.py \
  --source ../WildChat-4.8M \
  --tokenizer ../DeepSeek-V2-Lite/tokenizer.json \
  --output ../private/wc_only_v1/inputs
python3 -B dataset/restore.py --verify ../private/wc_only_v1/inputs
```

输出目录须为新目录。脚本先核对分片和分词器的 SHA-256，随后按固定分组重建分类依据、去重信息、文本和分词结果。只有 `d1.jsonl`、`d2.jsonl`、`d3.jsonl`、`history.jsonl`、`calibration.jsonl` 与 `manifest.json` 全部通过原始校验才写入目标目录。已准备好这六份文件时可直接运行 `--verify`，无需第三方包。恢复文件含原始对话内容与来源元数据，请在本地私有目录使用。

发布前，使用保留的候选记录和原始行序构造了只含必要行的 Parquet 测试文件，重新生成的六份文件与实验原件逐字节一致。测试未重新下载和扫描全部官方分片。完整分片的大小和校验值来自该版本的原始数据清单。
