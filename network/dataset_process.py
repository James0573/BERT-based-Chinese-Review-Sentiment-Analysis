"""训练、评估和服务共用文本规则。支持已有 Arrow 划分及自定义 CSV。"""

import csv
import json
from pathlib import Path
import re
import unicodedata

import torch
from torch.utils.data import Dataset

DEFAULT_DATA = Path(__file__).resolve().parents[1] / "dataset"
NEGATIVE = 0
LABELS = ["negative", "positive"]
DEFAULT_WORDS = {
    "yyds": "永远的神",
    "👍": "点赞",
    "😡": "愤怒",
    "😅": "尴尬笑",
    "🙃": "倒脸",
}


class Cleaner:
    def __init__(self, words=None, enabled=True):
        self.words = DEFAULT_WORDS.copy() if words is None else words
        self.enabled = enabled
        if not isinstance(self.words, dict) or not all(
            isinstance(k, str) and k and isinstance(v, str)
            for k, v in self.words.items()
        ):
            raise ValueError("词典应为非空词到替换文本的 JSON 映射")
        # 长词优先，英文缩写按词匹配，避免改写商品型号中的子串。
        keys = sorted(self.words, key=len, reverse=True)
        patterns = [
            r"(?<![a-zA-Z0-9])" + re.escape(k) + r"(?![a-zA-Z0-9])"
            if k.isascii() and k.isalnum()
            else re.escape(k)
            for k in keys
        ]
        self.lookup = {k.lower(): v for k, v in self.words.items()}
        self.pattern = (
            re.compile("|".join(patterns), re.I | re.ASCII) if patterns else None
        )

    def __call__(self, text):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("评论必须是非空文本")
        if not self.enabled:
            return text.strip()
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"\s+", " ", text).strip()
        # 保留否定词、数值和部分语气强度，避免将 1000 或型号压缩。
        text = re.sub(r"([\u4e00-\u9fff!?])\1{2,}", r"\1\1", text)
        if self.pattern:
            text = self.pattern.sub(lambda m: self.lookup[m[0].lower()], text)
        if not text.strip():
            raise ValueError("归一化结果为空，请检查词典")
        return text

    @classmethod
    def from_file(cls, path, enabled=True):
        words = json.loads(Path(path).read_text(encoding="utf-8")) if path else None
        return cls(words, enabled)


def read_split(root, split):
    root = Path(root)
    path = root / f"{split}.csv"
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as f:
            yield from csv.DictReader(f)
        return
    candidates = list(root.rglob(f"chn_senti_corp-{split}.arrow"))
    if len(candidates) != 1:
        raise ValueError(f"请提供 {path} 或指定只含一份 {split} Arrow 数据的目录")
    from datasets import Dataset as ArrowDataset

    yield from ArrowDataset.from_file(str(candidates[0]))


class MyDataset(Dataset):
    def __init__(self, split, root=DEFAULT_DATA, cleaner=None):
        normalize = cleaner or Cleaner()
        self.rows = []
        self.rooms = set()
        for i, row in enumerate(read_split(root, split), 1):
            if str(row.get("label")) not in ("0", "1"):
                raise ValueError(f"{split} 第 {i} 条标签必须是 0 或 1")
            self.rows.append((normalize(row.get("text")), int(row["label"])))
            if row.get("session_id"):
                self.rooms.add(str(row["session_id"]))
        if not self.rows:
            raise ValueError(f"{split} 为空")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


def overlap(train, validation):
    shared = train.rooms & validation.rooms
    if shared:
        raise ValueError(
            f"训练集与验证集有 {len(shared)} 个重复直播场次，请按 session_id 重新划分"
        )
    known = {text for text, _ in train.rows}
    return sum(text in known for text, _ in validation.rows)


def encode(tokenizer, texts, max_length):
    return tokenizer(
        list(texts),
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )


def collator(tokenizer, max_length):
    def collate(rows):
        texts, labels = zip(*rows)
        return encode(tokenizer, texts, max_length), torch.tensor(
            labels, dtype=torch.long
        )

    return collate
