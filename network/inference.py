"""保存和加载完整推理包，也支持读取早期仅含 fc 权重的 .pt 文件。"""

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import BertTokenizer

from .dataset_process import Cleaner, LABELS, NEGATIVE, encode
from .net import Model, choose_device


def write_json(path, obj):
    Path(path).write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def save_bundle(path, model, tokenizer, cleaner, max_length, metrics, epoch):
    path = Path(path)
    model.bert.save_pretrained(path)
    tokenizer.save_pretrained(path)
    save_file(model.fc.state_dict(), str(path / "classifier.safetensors"))
    write_json(
        path / "sentiment.json",
        dict(
            labels=LABELS,
            max_length=max_length,
            normalize=cleaner.enabled,
            words=cleaner.words,
            threshold=metrics["threshold"],
            best_epoch=epoch,
            validation=metrics,
        ),
    )


class Predictor:
    def __init__(self, path, device="auto", legacy_backbone=None):
        path = Path(path)
        self.device = choose_device(device)
        if path.is_file():
            if not legacy_backbone:
                raise ValueError(
                    "旧版 .pt 仅含分类头，请用 --legacy-backbone 指定原始 BERT"
                )
            self.model = Model(legacy_backbone)
            state = torch.load(path, map_location="cpu", weights_only=True)
            if set(state) != {"fc.weight", "fc.bias"}:
                raise ValueError("旧版权重应只包含 fc.weight 和 fc.bias")
            self.model.fc.load_state_dict(
                {k.removeprefix("fc."): v for k, v in state.items()}
            )
            self.tokenizer = BertTokenizer.from_pretrained(legacy_backbone)
            self.cleaner = Cleaner(enabled=False)
            self.threshold, self.max_length = 0.5, 350
        else:
            meta = json.loads((path / "sentiment.json").read_text(encoding="utf-8"))
            if meta["labels"] != LABELS:
                raise ValueError("模型的标签顺序不匹配")
            self.model = Model(path)
            self.model.fc.load_state_dict(
                load_file(str(path / "classifier.safetensors"))
            )
            self.tokenizer = BertTokenizer.from_pretrained(path, local_files_only=True)
            self.cleaner = Cleaner(meta["words"], meta["normalize"])
            self.threshold, self.max_length = meta["threshold"], meta["max_length"]
        self.model.to(self.device).eval()

    @torch.inference_mode()
    def predict(self, texts):
        if not texts:
            return []
        cleaned = [self.cleaner(t) for t in texts]
        inputs = encode(self.tokenizer, cleaned, self.max_length).to(self.device)
        scores = self.model(**inputs).softmax(-1)[:, NEGATIVE].tolist()
        return [
            dict(label=LABELS[int(s < self.threshold)], negative_score=s)
            for s in scores
        ]
