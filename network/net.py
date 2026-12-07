"""BERT 最后一层 CLS 表示 + 二分类头。"""

import torch
from torch import nn
from transformers import BertModel


def choose_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class Model(nn.Module):
    def __init__(self, backbone="google-bert/bert-base-chinese", dropout=0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(backbone, add_pooling_layer=False)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(self.bert.config.hidden_size, 2)

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        output = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        return self.fc(self.dropout(output.last_hidden_state[:, 0]))

    def configure(self, strategy, last_n):
        layers = self.bert.encoder.layer
        self.bert.requires_grad_(strategy == "full")
        if strategy == "partial":
            if not 1 <= last_n <= len(layers):
                raise ValueError(f"--last-n 需要在 1 到 {len(layers)} 之间")
            for layer in layers[-last_n:]:
                layer.requires_grad_(True)
        elif strategy not in {"frozen", "full"}:
            raise ValueError(f"未知训练策略 {strategy}")
        self.fc.requires_grad_(True)

    def train(self, mode=True):
        super().train(mode)
        # 冻结模块使用固定特征，避免 train() 重新打开其 dropout。
        if mode:
            for module in [self.bert.embeddings, *self.bert.encoder.layer]:
                if not any(p.requires_grad for p in module.parameters()):
                    module.eval()
        return self

    def optimizer_groups(self, head_lr, encoder_lr, layer_decay, weight_decay):
        layers = self.bert.encoder.layer
        blocks = [(self.fc, head_lr)]
        blocks.extend(
            (layer, encoder_lr * layer_decay**depth)
            for depth, layer in enumerate(reversed(layers))
        )
        blocks.append((self.bert.embeddings, encoder_lr * layer_decay ** len(layers)))
        groups = []
        for block, lr in blocks:
            # 偏置及 LayerNorm 的一维参数不施加权重衰减。
            for decay in (True, False):
                params = [
                    p
                    for p in block.parameters()
                    if p.requires_grad and (p.ndim > 1) == decay
                ]
                if params:
                    groups.append(
                        dict(
                            params=params,
                            lr=lr,
                            weight_decay=weight_decay if decay else 0.0,
                        )
                    )
        return groups
