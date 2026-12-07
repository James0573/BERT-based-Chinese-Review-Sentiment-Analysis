"""训练入口。每次实验使用独立目录，训练过程中不读取测试集。"""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "network"

import argparse
from collections import Counter
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from transformers import BertTokenizer, set_seed

from .dataset_process import DEFAULT_DATA, Cleaner, MyDataset, collator, overlap
from .inference import save_bundle, write_json
from .metrics import evaluate, rank, select_threshold
from .net import Model, choose_device
from .validation import collect


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument("--data", default=str(DEFAULT_DATA), help="Arrow 或 CSV 目录")
    p.add_argument(
        "--model", default="google-bert/bert-base-chinese", help="模型名或本地目录"
    )
    p.add_argument("--out", default="runs/default", help="新的实验目录")
    p.add_argument(
        "--strategy",
        choices=["frozen", "partial", "full"],
        default="partial",
        help="训练策略",
    )
    p.add_argument("--last-n", type=int, default=2, help="partial 解冻最后几层")
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-length", type=int, default=128)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--encoder-lr", type=float, default=2e-5)
    p.add_argument(
        "--layer-decay", type=float, default=0.9, help="每向低层移动一层的学习率乘数"
    )
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument(
        "--negative-weight", type=float, default=1.0, help="负面类交叉熵权重"
    )
    p.add_argument(
        "--oversample", type=float, default=1.0, help="负面样本相对抽样权重，1 表示关闭"
    )
    p.add_argument(
        "--min-precision", type=float, help="在验证集负面精确率约束下最大化召回"
    )
    p.add_argument("--lexicon", help="自定义 JSON 词典，替换内置词典")
    p.add_argument("--raw", action="store_true", help="关闭文本归一化，用于对照实验")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    if min(a.epochs, a.patience, a.batch_size) < 1 or a.max_length < 2:
        p.error("epochs、patience、batch-size 必须为正，max-length 至少为 2")
    if min(a.head_lr, a.encoder_lr, a.negative_weight) <= 0 or a.oversample < 1:
        p.error("学习率、负面损失权重必须为正，oversample 至少为 1")
    if not 0 < a.layer_decay <= 1 or a.weight_decay < 0:
        p.error("layer-decay 应在 (0,1] 内，weight-decay 不得为负")
    if a.min_precision is not None and not 0 <= a.min_precision <= 1:
        p.error("min-precision 必须在 [0,1] 内")
    return a


def train_epoch(model, batches, device, optimizer, loss_fn):
    model.train()
    total_loss = total_weight = 0.0
    for inputs, labels in batches:
        labels = labels.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(**inputs.to(device))
        loss = loss_fn(logits, labels)
        if not torch.isfinite(loss):
            raise FloatingPointError("训练损失非有限值，请检查学习率与数据")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        weight = loss_fn.weight[labels].sum().item()
        total_loss += loss.item() * weight
        total_weight += weight
    return total_loss / total_weight


def main():
    a = arguments()
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f"{out} 已存在，请指定新的 --out 目录以保留历史结果")
    set_seed(a.seed)
    device = choose_device(a.device)
    cleaner = Cleaner.from_file(a.lexicon, enabled=not a.raw)
    train = MyDataset("train", a.data, cleaner)
    valid = MyDataset("validation", a.data, cleaner)
    counts = [Counter(label for _, label in split.rows) for split in (train, valid)]
    if any(set(c) != {0, 1} for c in counts):
        raise ValueError("训练集与验证集都需要包含两类样本")
    duplicates = overlap(train, valid)
    if duplicates:
        print(f"注意：验证集中有 {duplicates} 条规范化文本也出现在训练集。请核查划分。")

    tokenizer = BertTokenizer.from_pretrained(a.model)
    model = Model(a.model)
    if a.max_length > model.bert.config.max_position_embeddings:
        raise ValueError("max-length 超过模型位置编码长度")
    model.configure(a.strategy, a.last_n)
    model.to(device)
    groups = model.optimizer_groups(
        a.head_lr, a.encoder_lr, a.layer_decay, a.weight_decay
    )
    optimizer = torch.optim.AdamW(groups)
    loss_fn = torch.nn.CrossEntropyLoss(
        weight=torch.tensor([a.negative_weight, 1.0], device=device)
    )
    sampler = None
    if a.oversample > 1:
        weights = [a.oversample if label == 0 else 1.0 for _, label in train.rows]
        sampler = WeightedRandomSampler(
            weights, num_samples=len(train), replacement=True
        )
    options = dict(
        batch_size=a.batch_size, collate_fn=collator(tokenizer, a.max_length)
    )
    batches = DataLoader(train, shuffle=sampler is None, sampler=sampler, **options)
    validation = DataLoader(valid, shuffle=False, **options)
    info = dict(
        device=str(device),
        train_counts=counts[0],
        validation_counts=counts[1],
        overlapping_validation_rows=duplicates,
        trainable_parameters=sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
    )
    out.mkdir(parents=True)
    write_json(out / "config.json", dict(arguments=vars(a), **info))
    print(info)
    best, best_epoch = None, 0
    for epoch in range(1, a.epochs + 1):
        loss = train_epoch(model, batches, device, optimizer, loss_fn)
        labels, scores = collect(model, validation, device)
        metrics = select_threshold(labels, scores, a.min_precision)
        row = dict(
            epoch=epoch,
            train_loss=loss,
            validation=metrics,
            at_half=evaluate(labels, scores, 0.5),
        )
        with (out / "history.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(row, allow_nan=False), file=log)
        print(json.dumps(row))
        score = rank(metrics, a.min_precision)
        if best is None or score > rank(best, a.min_precision):
            save_bundle(
                out / "best", model, tokenizer, cleaner, a.max_length, metrics, epoch
            )
            best, best_epoch = metrics, epoch
        elif epoch - best_epoch >= a.patience:
            print(f"验证集连续 {a.patience} 轮未改善，提前停止")
            break
    if best.get("constraint_met") is False:
        print("警告：验证集没有满足精确率约束的候选，已回退至最高 Macro-F1。")
    print(f"最佳轮次 {best_epoch}，推理包位于 {out / 'best'}")


if __name__ == "__main__":
    main()
