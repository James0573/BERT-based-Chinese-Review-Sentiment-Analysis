"""按事件时间回放有限 JSONL 文件，调用 /predict 并输出每个直播间的滑窗统计。"""

import argparse
from collections import defaultdict, deque
import json
import math
from pathlib import Path
from urllib.request import Request, urlopen


def batches(lines, size):
    seen = set()
    batch = []
    previous = -math.inf
    for number, line in enumerate(lines, 1):
        event = json.loads(line)
        key = (event["room_id"], event["comment_id"])
        if key in seen:
            continue
        timestamp = float(event["timestamp"])
        if not math.isfinite(timestamp) or timestamp < previous:
            raise ValueError(f"第 {number} 行时间戳无效或乱序，请按秒升序排列")
        previous = timestamp
        event["timestamp"] = timestamp
        seen.add(key)
        batch.append(event)
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def replay(lines, predict, size=32, seconds=60):
    windows, negative = defaultdict(deque), defaultdict(int)
    for batch in batches(lines, size):
        predictions = predict([e["text"] for e in batch])
        for event, result in zip(batch, predictions, strict=True):
            room, now = event["room_id"], event["timestamp"]
            window = windows[room]
            while window and window[0][0] <= now - seconds:
                negative[room] -= window.popleft()[1]
            flag = int(result["label"] == "negative")
            window.append((now, flag))
            negative[room] += flag
            yield dict(
                room_id=room,
                comment_id=event["comment_id"],
                timestamp=now,
                **result,
                window_count=len(window),
                window_negative=negative[room],
                negative_ratio=negative[room] / len(window),
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("events", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    args = parser.parse_args()

    def request_batch(texts):
        req = Request(
            args.url,
            data=json.dumps({"texts": texts}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(req, timeout=60) as response:
            return json.load(response)["predictions"]

    with args.events.open(encoding="utf-8") as f:
        for row in replay(f, request_batch):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
