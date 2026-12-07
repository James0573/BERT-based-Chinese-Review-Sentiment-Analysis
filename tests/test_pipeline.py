import json
import unittest
import torch
from transformers import BertConfig, BertModel
from tempfile import TemporaryDirectory

from network.dataset_process import Cleaner
from network.metrics import evaluate, select_threshold
from network.net import Model
from online.replay import replay

#举例
class PipelineTests(unittest.TestCase):
    def test_cleaner(self):
        clean = Cleaner()
        self.assertEqual(
            clean("不贵贵贵！！！ 1000 YYDS 😡"), "不贵贵!! 1000 永远的神 愤怒"
        )
        self.assertEqual(clean("Xyyds2"), "Xyyds2")

    def test_negative_is_zero_and_ties_stay_together(self):
        labels = [0, 0, 1, 1]
        scores = [0.9, 0.6, 0.6, 0.1]
        self.assertEqual(evaluate(labels, scores, 0.6)["confusion"], [[2, 0], [1, 1]])
        chosen = select_threshold(labels, scores, 0.85)
        self.assertEqual(chosen["threshold"], 0.9)
        self.assertEqual(chosen["negative_recall"], 0.5)
        self.assertFalse(select_threshold([0, 1], [0.2, 0.8], 0.9)["constraint_met"])

    def test_modes(self):
        with TemporaryDirectory() as folder:
            BertModel(
                BertConfig(
                    hidden_size=12,
                    num_hidden_layers=2,
                    num_attention_heads=2,
                    intermediate_size=16,
                    vocab_size=12,
                ),
                add_pooling_layer=False,
            ).save_pretrained(folder)
            model = Model(folder)
            for mode, active in [("frozen", 0), ("partial", 1), ("full", 2)]:
                model.configure(mode, 1)
                model.train()
                model.zero_grad(set_to_none=True)
                model(
                    torch.tensor([[1, 2]]), torch.ones(1, 2, dtype=torch.long)
                ).sum().backward()
                self.assertEqual(
                    sum(
                        next(layer.parameters()).grad is not None
                        for layer in model.bert.encoder.layer
                    ),
                    active,
                )
                grouped = [
                    id(p)
                    for group in model.optimizer_groups(1e-4, 2e-5, 0.9, 0.01)
                    for p in group["params"]
                ]
                self.assertCountEqual(
                    grouped, [id(p) for p in model.parameters() if p.requires_grad]
                )

    def test_events(self):
        events = [("A", 1, 0), ("A", 1, 1), ("A", 2, 2), ("B", 1, 2), ("A", 3, 60)]
        lines = [
            json.dumps(dict(room_id=r, comment_id=i, timestamp=t, text="重复评论"))
            for r, i, t in events
        ]
        results = list(
            replay(lines, lambda texts: [{"label": "negative"} for t in texts], size=2)
        )
        self.assertEqual([r["window_count"] for r in results], [1, 2, 1, 2])


if __name__ == "__main__":
    unittest.main()
