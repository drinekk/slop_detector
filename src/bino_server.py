import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from binoculars import BinocularsDetector

BINO_OBSERVER = os.getenv("BINO_OBSERVER", "Qwen/Qwen2.5-1.5B")
BINO_PERFORMER = os.getenv("BINO_PERFORMER", "Qwen/Qwen2.5-1.5B-Instruct")
BINO_LOAD_IN_4BIT = os.getenv("BINO_LOAD_IN_4BIT", "1") == "1"
BINO_MAX_LENGTH = int(os.getenv("BINO_MAX_LENGTH", "256"))
BINO_THRESHOLD = float(os.getenv("BINO_THRESHOLD", "0.972"))

detector = BinocularsDetector(
    observer_name=BINO_OBSERVER,
    performer_name=BINO_PERFORMER,
    max_length=BINO_MAX_LENGTH,
    threshold=BINO_THRESHOLD,
    load_in_4bit=BINO_LOAD_IN_4BIT,
)


@asynccontextmanager
async def lifespan(_app):
    detector._ensure_loaded()
    yield


app = FastAPI(title="SLOP.DETECT Binoculars GPU Server", lifespan=lifespan)


class ScoreRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    return {
        "status": "ok",
        "observer": BINO_OBSERVER,
        "performer": BINO_PERFORMER,
        "load_in_4bit": BINO_LOAD_IN_4BIT,
        "max_length": BINO_MAX_LENGTH,
        "device": detector._device,
    }


@app.post("/score")
def score_endpoint(payload: ScoreRequest):
    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Empty text")
    return detector.score(text)
