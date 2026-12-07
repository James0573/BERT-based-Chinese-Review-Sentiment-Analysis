# 中文电商评论情感分析与直播监测

用中文 BERT 对评论做正负面二分类。离线训练产出包含权重、分词器、清洗规则和判定阈值的模型目录。在线示例加载同一目录，批量预测评论，再按直播间统计最近一分钟的负面占比。

[训练入口](network/trainer.py) · [模型结构](network/net.py) · [阈值与评估](network/metrics.py) · [在线链路](online/README.md)

## 两条链路

```mermaid
flowchart TD
  subgraph train[离线训练]
    A[已划分的评论数据] --> B[文本归一化与动态 Padding]
    B --> C[BERT 编码与 CLS 分类]
    C --> D[验证集选阈值与早停]
    D --> E[最佳模型目录]
    E --> F[独立测试集评估]
  end
  subgraph live[本地评论回放]
    G[按时间排列的评论事件] --> H[按场次和事件 ID 去重]
    H --> I[FastAPI 批量预测]
    I --> J[按房间计算滑动窗口负面占比]
  end
  E --> I
  J -. 人工复核后可加入下一轮训练 .-> A
```

公开仓库包含训练、评估、命令行预测、FastAPI 接口和本地回放。真实直播平台接入、消息队列、Redis、MySQL 与告警设计见[在线链路说明](online/README.md)。

## 快速开始

在仓库根目录使用 Python 3.10+。首次运行会下载 [bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese)，已有权重可传 `--model /path/to/bert`。设备自动选择 CUDA、Apple MPS 或 CPU，也可用 `--device cpu` 指定。

```bash
python -m pip install -r requirements.txt
python -m network.trainer --strategy partial --last-n 2 --out runs/default
python -m network.validation runs/default/best
python test_command.py runs/default/best --text "刚收到就坏了，联系客服也没人回复"
```

省略 `--text` 进入交互模式。每次训练使用新的 `--out`，避免覆盖已有结果。原来的 `python network/trainer.py` 等脚本入口也可使用。

## 数据与标签

仓库自带 [ChnSentiCorp](https://huggingface.co/datasets/lansinuote/ChnSentiCorp) 的 Arrow 文件。代码自动查找三个划分，标签沿用 **0 为负面，1 为正面**。所有负面 Precision、Recall、F1 都以类别 0 为目标。

| 划分 | 负面 | 正面 | 合计 |
|---|---:|---:|---:|
| 训练 | 4,801 | 4,799 | 9,600 |
| 验证 | 607 | 593 | 1,200 |
| 测试 | 608 | 592 | 1,200 |

自定义数据可放在 `local_data/`，分别命名为 `train.csv`、`validation.csv`、`test.csv`。训练与评估都传入 `--data local_data`。示例格式如下。

```csv
text,label,session_id
收到货就坏了,0,live_001
包装很好,1,live_001
```

- 直播语料建议按场次或时间划分。提供可选的 `session_id` 时，训练入口会拒绝训练集与验证集场次重叠，并统计规范化文本重复情况。测试集由使用者单独隔离。
- 当前分类头只有两类。若业务需要将中性询问归入非负面类别，请先统一标注口径并补充相应样本。公开评论集上的表现不能直接推断直播效果。
- [预处理](network/dataset_process.py)保留否定词，压缩连续重复的汉字和情绪标点，映射部分 Emoji 和缩写。可传 `--lexicon words.json` 替换词典，例如 `{"yyds":"永远的神"}`，或用 `--raw` 做原文对照。

## 训练与对照实验

取最后一层的 `[CLS]` 向量，经 Dropout 和线性层输出两个 logits。BERT-base 的分类头含 1,538 个参数。训练使用交叉熵、AdamW、梯度裁剪和验证集早停。

| 策略 | 主干更新范围 | 适合观察的问题 |
|---|---|---|
| frozen | 冻结整个 BERT，只训练分类头 | 预训练表示能否直接区分情感 |
| partial | 解冻末尾 N 个 Encoder 层 | 更新高层表示能带来多少收益 |
| full | 更新 Embedding 及全部 Encoder 层 | 增加可训练参数是否改善泛化 |

分类头默认学习率为 `1e-4`，最后一层 Encoder 为 `2e-5`，向低层逐层乘以 `0.9`。偏置及 LayerNorm 参数免权重衰减。默认连续两轮验证表现没有改善时停止。

```bash
python -m network.trainer --strategy frozen --out runs/frozen
python -m network.trainer --strategy partial --last-n 2 --out runs/last2
python -m network.trainer --strategy full --out runs/full
python -m network.compare runs/frozen runs/last2 runs/full
```

对比时保持数据划分、预处理、随机种子和选模标准一致。最后一条命令从每次训练的验证记录生成 Markdown 表格。固定阈值 0.5 的结果可在各轮日志中查看。

### 负面样本较少时

公开训练集接近平衡，默认使用等权损失和随机打乱。以下命令适合在自己的不均衡数据上做单因素对照，数值是可调参数。

```bash
python -m network.trainer --data local_data --min-precision 0.85 --out runs/base
python -m network.trainer --data local_data --min-precision 0.85 --negative-weight 2 --out runs/weighted
python -m network.trainer --data local_data --min-precision 0.85 --oversample 2 --out runs/sampled
python -m network.compare runs/base runs/weighted runs/sampled
```

- `--negative-weight` 调整负面样本在交叉熵中的权重。
- `--oversample` 调整训练时负面样本的相对抽样概率。开启后使用有放回抽样，每轮总抽样数保持不变。
- 默认在验证集上选择 Macro-F1 最高的阈值。传入 `--min-precision` 后，优先在达到负面精确率要求的候选中最大化召回率。若所有轮次均未达标，回退到最高 Macro-F1，并记录 `constraint_met=false`。验证集达标不保证测试集达标。

## 模型产物与独立测试

| 文件 | 内容 |
|---|---|
| `config.json` | 超参数、标签分布、可训练参数量、跨集合文本重叠数 |
| `history.jsonl` | 每轮损失、验证指标、选定阈值和固定阈值对照 |
| `best/` | BERT、分类头、Tokenizer 及推理配置 |
| `best/sentiment.json` | 最佳轮次、标签映射、清洗词典、长度限制、负面判定阈值 |

确定模型后再运行独立测试。测试入口沿用保存的阈值。混淆矩阵按真实标签分行、预测标签分列，顺序均为负面、正面。误判明细包含评论文本，建议存放在本地实验目录。

```bash
python -m network.tester runs/default/best --output runs/default/test.json --errors runs/default/errors.jsonl
python -m unittest discover -s tests -v
```

旧版仅包含 `fc.weight` 和 `fc.bias` 的可信权重可继续加载，需提供当时的 BERT 主干。

```bash
python test_command.py /path/to/2BertModel.pt --legacy-backbone /path/to/bert
```

## 在线示例

```bash
python -m pip install -r online/requirements.txt
MODEL_DIR=runs/default/best python -m uvicorn online.api:app --host 127.0.0.1 --port 8000
```

另开终端运行 `python -m online.replay online/example.jsonl`。输出每条有效事件的预测和当前房间窗口统计。接口文档位于 [本地 Swagger](http://127.0.0.1:8000/docs)。
