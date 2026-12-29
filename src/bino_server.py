import os
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

QLORA_ADAPTER_DIR = os.getenv("QLORA_ADAPTER_DIR", "").strip()
QLORA_BASE_MODEL = os.getenv("QLORA_BASE_MODEL", "Qwen/Qwen2.5-3B")
QLORA_MAX_LENGTH = int(os.getenv("QLORA_MAX_LENGTH", "384"))
QLORA_THRESHOLD = float(os.getenv("QLORA_THRESHOLD", "0.5"))

BINO_OBSERVER = os.getenv("BINO_OBSERVER", "Qwen/Qwen2.5-1.5B")
BINO_PERFORMER = os.getenv("BINO_PERFORMER", "Qwen/Qwen2.5-1.5B-Instruct")
BINO_LOAD_IN_4BIT = os.getenv("BINO_LOAD_IN_4BIT", "1") == "1"
BINO_MAX_LENGTH = int(os.getenv("BINO_MAX_LENGTH", "256"))
BINO_THRESHOLD = float(os.getenv("BINO_THRESHOLD", "0.972"))

USE_QLORA = bool(QLORA_ADAPTER_DIR) and (Path(QLORA_ADAPTER_DIR) / "adapter_config.json").exists()

if USE_QLORA:
    from qlora_detector import QLoRADetector

    BACKEND = "qlora"
    detector = QLoRADetector(
        base_model=QLORA_BASE_MODEL,
        adapter_dir=QLORA_ADAPTER_DIR,
        max_length=QLORA_MAX_LENGTH,
        threshold=QLORA_THRESHOLD,
        load_in_4bit=BINO_LOAD_IN_4BIT,
    )
else:
    from binoculars import BinocularsDetector

    BACKEND = "binoculars"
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


app = FastAPI(title="SLOP.DETECT Deep GPU Server", lifespan=lifespan)


class ScoreRequest(BaseModel):
    text: str


@app.get("/health")
def health():
    if USE_QLORA:
        return {
            "status": "ok",
            "backend": BACKEND,
            "model": QLORA_BASE_MODEL,
            "adapter_dir": QLORA_ADAPTER_DIR,
            "load_in_4bit": BINO_LOAD_IN_4BIT,
            "max_length": QLORA_MAX_LENGTH,
            "device": detector._device,
        }
    return {
        "status": "ok",
        "backend": BACKEND,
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
