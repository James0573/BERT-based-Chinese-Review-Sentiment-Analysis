"""命令行单条或交互式情感预测。"""

import argparse
import json
from network.inference import Predictor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", default="runs/default/best")
    parser.add_argument("--text")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--legacy-backbone", help="旧版 .pt 对应的 BERT 模型目录或名称")
    args = parser.parse_args()
    predictor = Predictor(args.model, args.device, args.legacy_backbone)
    while True:
        try:
            text = (
                args.text
                if args.text is not None
                else input("请输入评论（q 退出）：").strip()
            )
        except EOFError:
            break
        if args.text is None and text.lower() == "q":
            break
        if text.strip():
            print(json.dumps(predictor.predict([text])[0], ensure_ascii=False))
        if args.text is not None:
            break


if __name__ == "__main__":
    main()
