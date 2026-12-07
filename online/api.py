"""启动时加载一次模型，每个请求接收一批评论。"""

from contextlib import asynccontextmanager
import os
from threading import Lock

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field, StringConstraints
from typing import Annotated

from network.inference import Predictor

Text = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
]


class Batch(BaseModel):
    texts: list[Text] = Field(min_length=1, max_length=64)


@asynccontextmanager
async def lifespan(app):
    app.state.predictor = Predictor(
        os.getenv("MODEL_DIR", "runs/default/best"), os.getenv("DEVICE", "auto")
    )
    app.state.lock = Lock()
    yield


app = FastAPI(title="中文评论批量推理", lifespan=lifespan)


@app.post("/predict")
def predict(batch: Batch, request: Request):
    predictor = request.app.state.predictor
    try:
        # 同一请求中的重复文本只推理一次，按原顺序返回每条评论的结果。
        unique = list(dict.fromkeys(batch.texts))
        with request.app.state.lock:
            results = predictor.predict(unique)
        by_text = dict(zip(unique, results, strict=True))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "threshold": predictor.threshold,
        "predictions": [by_text[t] for t in batch.texts],
    }
