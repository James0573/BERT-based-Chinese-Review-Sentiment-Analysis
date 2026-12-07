"""在固定阈值下独立评估验证集。训练阶段只用验证集选模型与阈值。"""

if not __package__:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    __package__ = "network"

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .dataset_process import DEFAULT_DATA, NEGATIVE, MyDataset, collator
from .inference import Predictor, write_json
from .metrics import evaluate


@torch.inference_mode()
def collect(model, loader, device):
    model.eval()
    labels, scores = [], []
    for inputs, target in loader:
        logits = model(**inputs.to(device))
        labels.extend(target.tolist())
        scores.extend(logits.softmax(-1)[:, NEGATIVE].cpu().tolist())
    return labels, scores


def main(split="validation"):
    parser = argparse.ArgumentParser(description=f"使用保存的阈值评估 {split}")
    parser.add_argument(
        "model", type=Path, nargs="?", default=Path("runs/default/best")
    )
    parser.add_argument("--legacy-backbone")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--errors", type=Path, help="可选，导出误判文本至本地 JSONL")
    args = parser.parse_args()
    predictor = Predictor(args.model, args.device, args.legacy_backbone)
    data = MyDataset(split, args.data, predictor.cleaner)
    loader = DataLoader(
        data,
        batch_size=args.batch_size,
        collate_fn=collator(predictor.tokenizer, predictor.max_length),
    )
    labels, scores = collect(predictor.model, loader, predictor.device)
    metrics = dict(
        split=split,
        samples=len(labels),
        **evaluate(labels, scores, predictor.threshold),
    )
    print(json.dumps(metrics, indent=2))
    if args.output:
        write_json(args.output, metrics)
    if args.errors:
        with args.errors.open("x", encoding="utf-8") as f:
            for (text, label), score in zip(data.rows, scores, strict=True):
                pred = int(score < predictor.threshold)
                if pred != label:
                    row = dict(
                        text=text, label=label, prediction=pred, negative_score=score
                    )
                    print(json.dumps(row, ensure_ascii=False), file=f)


if __name__ == "__main__":
    main()
