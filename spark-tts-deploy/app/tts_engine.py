import gc
import io
import re
import threading
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import torch
from huggingface_hub import snapshot_download
from khmernltk import word_tokenize
from omegaconf import OmegaConf
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

from sparktts.models.bicodec import BiCodec


BICODEC_HF_REPO = "unsloth/Spark-TTS-0.5B"
EXPECTED_GLOBAL_TOKENS = 32
KHMER_RE = re.compile(r"[\u1780-\u17FF]")
KHMER_SPACE_RE = re.compile(r"(?<=[\u1780-\u17FF])\s+(?=[\u1780-\u17FF])")


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    repo_id: str
    default_speaker: str = ""
    description: str = ""


class WindowedRepetitionPenalty(LogitsProcessor):
    """Applies repetition penalty only over the last `window` generated tokens."""

    def __init__(self, penalty: float = 1.08, window: int = 64):
        self.penalty = float(penalty)
        self.window = int(window)

    @torch.no_grad()
    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        if self.penalty == 1.0 or self.window <= 0:
            return scores
        recent = input_ids[:, -self.window :].clamp(max=scores.shape[-1] - 1)
        logits = scores.gather(1, recent)
        logits = torch.where(logits < 0, logits * self.penalty, logits / self.penalty)
        scores.scatter_(1, recent, logits)
        return scores


def segment_khmer_text(text: str) -> str:
    """Normalize Khmer Unicode and insert consistent word spaces via khmer-nltk."""
    normalized = (
        unicodedata.normalize("NFC", text)
        .replace("\u200b", "")
        .replace("\ufeff", "")
        .strip()
    )
    if not normalized or not KHMER_RE.search(normalized):
        return normalized
    compact = KHMER_SPACE_RE.sub("", normalized)
    tokens = [w.strip() for w in word_tokenize(compact, return_tokens=True) if w.strip()]
    return " ".join(tokens)


class SparkTTSEngine:
    """Multi-model Spark-TTS inference engine with shared BiCodec and lazy LLM swapping."""

    def __init__(
        self,
        models: list[ModelSpec],
        default_model_id: str,
        device: str = "auto",
    ) -> None:
        if not models:
            raise ValueError("At least one model must be configured.")

        self.models: dict[str, ModelSpec] = {m.id: m for m in models}
        self.default_model_id = (
            default_model_id if default_model_id in self.models else models[0].id
        )
        self.device = (
            torch.device("cuda" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else torch.device(device)
        )
        self._lock = threading.Lock()

        self.bicodec = None
        self.sample_rate = 16000
        self.active_model_id: Optional[str] = None
        self.tokenizer = None
        self.model = None

    def load_startup(self) -> None:
        """Load shared khmer-nltk, BiCodec, and the default LLM."""
        segment_khmer_text("សួស្តី")

        bicodec_root = Path(
            snapshot_download(
                repo_id=BICODEC_HF_REPO,
                allow_patterns=["config.yaml", "BiCodec/*"],
            )
        )
        cfg_path = bicodec_root / "config.yaml"
        if cfg_path.exists():
            cfg = OmegaConf.load(str(cfg_path))
            self.sample_rate = int(cfg.get("sample_rate", 16000))

        self.bicodec = (
            BiCodec.load_from_checkpoint(str(bicodec_root / "BiCodec"))
            .to(self.device)
            .eval()
        )
        self._ensure_llm_locked(self.default_model_id)

    def _unload_llm_locked(self) -> None:
        self.active_model_id = None
        if self.model is not None:
            del self.model
            self.model = None
        if self.tokenizer is not None:
            del self.tokenizer
            self.tokenizer = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _ensure_llm_locked(self, model_id: str) -> ModelSpec:
        if model_id not in self.models:
            raise ValueError(f"Unknown model_id '{model_id}'. Available: {list(self.models.keys())}")

        spec = self.models[model_id]
        if self.active_model_id == model_id and self.model is not None:
            return spec

        self._unload_llm_locked()
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(spec.repo_id)
            self.model = (
                AutoModelForCausalLM.from_pretrained(
                    spec.repo_id,
                    torch_dtype=torch.float32,
                )
                .to(self.device)
                .eval()
            )
            self.active_model_id = model_id
            return spec
        except Exception as exc:
            self._unload_llm_locked()
            raise RuntimeError(
                f"Failed to load model '{spec.label}' ({spec.repo_id}): {exc}"
            ) from exc

    @property
    def is_ready(self) -> bool:
        return self.bicodec is not None

    def list_models(self) -> list[dict]:
        return [
            {
                "id": m.id,
                "label": m.label,
                "repo_id": m.repo_id,
                "default_speaker": m.default_speaker,
                "description": m.description,
                "active": m.id == self.active_model_id,
            }
            for m in self.models.values()
        ]

    @torch.inference_mode()
    def synthesize(
        self,
        text: str,
        model_id: Optional[str] = None,
        speaker: Optional[str] = None,
        auto_segment: bool = True,
        temperature: float = 0.55,
        top_k: int = 40,
        top_p: float = 0.90,
        min_p: float = 0.05,
        repetition_penalty: float = 1.08,
        max_new_audio_tokens: int = 2048,
        max_generation_attempts: int = 5,
    ) -> tuple[bytes, dict]:
        if not self.is_ready:
            raise RuntimeError("BiCodec is not loaded.")

        clean_text = (
            segment_khmer_text(text)
            if auto_segment
            else unicodedata.normalize("NFC", text).strip()
        )
        if not clean_text:
            raise ValueError("Input text cannot be empty.")

        target_id = model_id or self.default_model_id
        t0 = time.perf_counter()

        with self._lock:
            spec = self._ensure_llm_locked(target_id)
            effective_speaker = (
                speaker.strip()
                if speaker is not None
                else spec.default_speaker.strip()
            )
            content_text = (
                f"{effective_speaker}: {clean_text}" if effective_speaker else clean_text
            )
            prompt = f"<|task_tts|><|start_content|>{content_text}<|end_content|><|start_global_token|>"

            model_inputs = self.tokenizer([prompt], return_tensors="pt").to(self.device)
            logits_processors = (
                LogitsProcessorList([WindowedRepetitionPenalty(repetition_penalty, window=64)])
                if repetition_penalty > 1.0
                else None
            )

            last_global_count = 0
            for attempt in range(1, max_generation_attempts + 1):
                gen_kwargs = dict(
                    max_new_tokens=max_new_audio_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_k=top_k,
                    top_p=top_p,
                    eos_token_id=self.tokenizer.eos_token_id,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                if min_p > 0.0:
                    gen_kwargs["min_p"] = min_p
                if logits_processors is not None:
                    gen_kwargs["logits_processor"] = logits_processors

                generated_ids = self.model.generate(**model_inputs, **gen_kwargs)
                trimmed_ids = generated_ids[:, model_inputs.input_ids.shape[1] :]
                decoded = self.tokenizer.batch_decode(
                    trimmed_ids, skip_special_tokens=False
                )[0]

                semantic_matches = re.findall(r"<\|bicodec_semantic_(\d+)\|>", decoded)
                global_matches = re.findall(r"<\|bicodec_global_(\d+)\|>", decoded)
                last_global_count = len(global_matches)

                if not semantic_matches or last_global_count != EXPECTED_GLOBAL_TOKENS:
                    continue

                pred_semantic_ids = (
                    torch.tensor([int(t) for t in semantic_matches], dtype=torch.long)
                    .unsqueeze(0)
                    .to(self.device)
                )
                pred_global_ids = (
                    torch.tensor([int(t) for t in global_matches], dtype=torch.long)
                    .unsqueeze(0)
                    .unsqueeze(1)
                    .to(self.device)
                )

                try:
                    wav_rec = self.bicodec.detokenize(pred_semantic_ids, pred_global_ids)
                except RuntimeError as err:
                    if "mat1 and mat2 shapes cannot be multiplied" not in str(err):
                        raise
                    continue

                wav_np = wav_rec.detach().squeeze().cpu().numpy().astype(np.float32)
                buf = io.BytesIO()
                sf.write(buf, wav_np, self.sample_rate, format="WAV")
                elapsed = time.perf_counter() - t0
                duration = len(wav_np) / float(self.sample_rate)

                meta = {
                    "model_id": spec.id,
                    "model_label": spec.label,
                    "sample_rate": self.sample_rate,
                    "duration_sec": round(duration, 2),
                    "generation_sec": round(elapsed, 2),
                    "attempts": attempt,
                    "semantic_tokens": len(semantic_matches),
                    "segmented_text": content_text,
                }
                return buf.getvalue(), meta

        raise RuntimeError(
            f"Model '{spec.label}' did not generate {EXPECTED_GLOBAL_TOKENS} global tokens in "
            f"{max_generation_attempts} attempts (last count: {last_global_count})."
        )
