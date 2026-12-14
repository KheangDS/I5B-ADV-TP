import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from app.tts_engine import ModelSpec, SparkTTSEngine


def load_model_specs() -> list[ModelSpec]:
    raw_json = os.getenv("MODELS_JSON", "").strip()
    if raw_json:
        items = json.loads(raw_json)
        return [
            ModelSpec(
                id=str(item["id"]),
                label=str(item.get("label", item["id"])),
                repo_id=str(item["repo_id"]),
                default_speaker=str(item.get("default_speaker", "")),
                description=str(item.get("description", "")),
            )
            for item in items
        ]

    # Backward-compatible single-model env fallback
    repo_id = (
        os.getenv("LLM_MODEL_ID")
        or os.getenv("LLM_MODEL_DIR")
        or "InnocentKheang/spark-tts-khmer"
    )
    return [
        ModelSpec(
            id="default",
            label="Spark-TTS Khmer",
            repo_id=repo_id,
            default_speaker=os.getenv("DEFAULT_SPEAKER", "").strip(),
            description="Fine-tuned Spark-TTS Khmer model",
        )
    ]


MODEL_SPECS = load_model_specs()
DEFAULT_MODEL_ID = os.getenv("DEFAULT_MODEL_ID", MODEL_SPECS[0].id).strip()
DEVICE = os.getenv("DEVICE", "auto")

engine = SparkTTSEngine(
    models=MODEL_SPECS,
    default_model_id=DEFAULT_MODEL_ID,
    device=DEVICE,
)
startup_error: Optional[str] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global startup_error
    try:
        engine.load_startup()
        startup_error = None
    except Exception as exc:
        startup_error = str(exc)
        print(f"[Spark-TTS] Startup warning/error: {startup_error}")
    yield


app = FastAPI(title="Spark-TTS Khmer", version="2.0.0", lifespan=lifespan)
STATIC_DIR = Path(__file__).parent / "static"


class TTSRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000)
    model_id: Optional[str] = Field(default=None, max_length=64)
    speaker: Optional[str] = Field(default=None, max_length=64)
    auto_segment: bool = Field(default=True)
    temperature: float = Field(default=0.55, ge=0.1, le=1.5)
    top_k: int = Field(default=40, ge=1, le=200)
    top_p: float = Field(default=0.90, ge=0.1, le=1.0)
    min_p: float = Field(default=0.05, ge=0.0, le=0.5)
    repetition_penalty: float = Field(default=1.08, ge=1.0, le=1.5)
    max_new_audio_tokens: int = Field(default=2048, ge=128, le=4096)


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health")
def health():
    return {
        "status": "ok" if engine.is_ready else "error",
        "device": str(engine.device),
        "default_model_id": engine.default_model_id,
        "active_model_id": engine.active_model_id,
        "models": engine.list_models(),
        "error": startup_error,
    }


@app.get("/api/models")
def list_models():
    return {
        "default_model_id": engine.default_model_id,
        "active_model_id": engine.active_model_id,
        "models": engine.list_models(),
    }


@app.post("/api/tts")
def synthesize_speech(req: TTSRequest):
    if not engine.is_ready:
        raise HTTPException(
            status_code=503,
            detail=startup_error or "TTS codec is not loaded.",
        )

    try:
        wav_bytes, meta = engine.synthesize(
            text=req.text,
            model_id=req.model_id,
            speaker=req.speaker,
            auto_segment=req.auto_segment,
            temperature=req.temperature,
            top_k=req.top_k,
            top_p=req.top_p,
            min_p=req.min_p,
            repetition_penalty=req.repetition_penalty,
            max_new_audio_tokens=req.max_new_audio_tokens,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return Response(
        content=wav_bytes,
        media_type="audio/wav",
        headers={
            "X-Model-Id": meta["model_id"],
            "X-Model-Label": quote(meta["model_label"], safe=""),
            "X-Audio-Duration": str(meta["duration_sec"]),
            "X-Generation-Time": str(meta["generation_sec"]),
            "X-Attempts": str(meta["attempts"]),
            "X-Sample-Rate": str(meta["sample_rate"]),
            "X-Segmented-Text": quote(meta["segmented_text"], safe=""),
        },
    )
