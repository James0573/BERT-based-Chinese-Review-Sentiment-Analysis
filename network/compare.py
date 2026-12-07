"""从各实验的实际验证记录生成 Markdown 对照表。"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print("|实验|最佳轮次|可训练参数|阈值|Accuracy|负面 P|负面 R|Macro-F1|精确率约束|")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for path in args.runs:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        best = json.loads((path / "best/sentiment.json").read_text(encoding="utf-8"))
        metrics = best["validation"]
        goal = config["arguments"]["min_precision"]
        status = (
            "未设置"
            if goal is None
            else f"{goal:g} " + ("达标" if metrics["constraint_met"] else "未达标")
        )
        columns = [
            "threshold",
            "accuracy",
            "negative_precision",
            "negative_recall",
            "macro_f1",
        ]
        values = "|".join(f"{metrics[k]:.4f}" for k in columns)
        print(
            f"|{path.name}|{best['best_epoch']}|{config['trainable_parameters']:,}|{values}|{status}|"
        )


if __name__ == "__main__":
    main()
