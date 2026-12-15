"""Lazy local inference for the pinned multilingual E5 Small candidate."""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass
from typing import Any, Callable, Sequence

from atlas_rag.core.config import Settings, get_settings
from atlas_rag.normalization.text import NORMALIZATION_VERSION, normalize_text

EMBEDDING_DIMENSION = 384
MODEL_PIPELINE_VERSION = "atlas-e5-prefix-masked-mean-l2-v1"
_MAX_BATCH_SIZE = 32


class EmbeddingEngineError(RuntimeError):
    """An actionable local embedding runtime or output validation failure."""


class EmbeddingModelLoadError(EmbeddingEngineError):
    """The configured model/revision could not be loaded from cache or Hugging Face."""


class EmbeddingDeviceError(EmbeddingEngineError):
    """The configured inference device is unavailable or cannot safely run the model."""


@dataclass(frozen=True)
class LoadedEmbeddingModel:
    tokenizer: Any
    model: Any
    torch: Any
    device: str
    artifact_revision: str | None = None


def select_embedding_device(requested: str, cuda_available: bool) -> str:
    """Resolve auto/CPU/CUDA without silently ignoring an explicit CUDA request."""
    if requested == "auto":
        return "cuda" if cuda_available else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested == "cuda":
        if not cuda_available:
            raise EmbeddingDeviceError("CUDA was requested, but this PyTorch runtime cannot access a CUDA device.")
        return "cuda"
    raise EmbeddingDeviceError("Embedding device must be one of: auto, cpu, cuda.")


def _is_cuda_oom(error: BaseException, torch: Any) -> bool:
    oom_type = getattr(getattr(torch, "cuda", None), "OutOfMemoryError", ())
    return (isinstance(oom_type, type) and isinstance(error, oom_type)) or "out of memory" in str(error).lower()


def _load_components(settings: Settings, device_override: str | None = None) -> LoadedEmbeddingModel:
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
    except ImportError as error:
        raise EmbeddingModelLoadError(
            "Local embeddings require the pinned torch and transformers dependencies in the project .venv."
        ) from error

    requested = settings.embedding_device
    try:
        device = device_override or select_embedding_device(requested, torch.cuda.is_available())
    except EmbeddingDeviceError:
        raise

    try:
        tokenizer = AutoTokenizer.from_pretrained(
            settings.embedding_model_id,
            revision=settings.embedding_model_revision,
            local_files_only=settings.embedding_local_files_only,
            trust_remote_code=False,
        )
        model = AutoModel.from_pretrained(
            settings.embedding_model_id,
            revision=settings.embedding_model_revision,
            local_files_only=settings.embedding_local_files_only,
            trust_remote_code=False,
            use_safetensors=True,
        )
        hidden_size = getattr(getattr(model, "config", None), "hidden_size", None)
        if hidden_size != EMBEDDING_DIMENSION:
            raise EmbeddingModelLoadError(
                f"Configured model returned hidden size {hidden_size}; ATLAS requires {EMBEDDING_DIMENSION}."
            )
        loaded_revision = getattr(getattr(model, "config", None), "_commit_hash", None)
        if loaded_revision and loaded_revision != settings.embedding_model_revision:
            raise EmbeddingModelLoadError(
                f"Loaded model revision {loaded_revision} differs from configured revision "
                f"{settings.embedding_model_revision}."
            )
        model.eval()
        try:
            model.to(device)
        except Exception as error:
            if requested != "auto" or device != "cuda" or not _is_cuda_oom(error, torch):
                raise
            # The model was loaded once on CPU. If CUDA placement exceeds available VRAM,
            # retain that same instance on CPU and release any partial CUDA allocations.
            torch.cuda.empty_cache()
            model.to("cpu")
            device = "cpu"
        return LoadedEmbeddingModel(
            tokenizer=tokenizer,
            model=model,
            torch=torch,
            device=device,
            artifact_revision=loaded_revision or settings.embedding_model_revision,
        )
    except EmbeddingModelLoadError:
        raise
    except Exception as error:
        raise EmbeddingModelLoadError(
            f"Could not load {settings.embedding_model_id}@{settings.embedding_model_revision}. "
            "Check Hugging Face cache/network access and available memory; no substitute model is used."
        ) from error


class LocalEmbeddingEngine:
    """Thread-safe, lazily loaded E5 encoder with deterministic prefixes and L2 normalization."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        loader: Callable[[Settings, str | None], LoadedEmbeddingModel] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._loader = loader or _load_components
        self._runtime: LoadedEmbeddingModel | None = None
        self._lock = threading.RLock()

    @property
    def model_id(self) -> str:
        return self.settings.embedding_model_id

    @property
    def artifact_revision(self) -> str:
        return self.settings.embedding_model_revision

    @property
    def model_revision(self) -> str:
        """Combine immutable weights and the deterministic vectorization configuration."""
        return (
            f"{self.artifact_revision}:{MODEL_PIPELINE_VERSION}:"
            f"{NORMALIZATION_VERSION}:s{self.settings.embedding_max_sequence_length}"
        )

    @property
    def device(self) -> str | None:
        return self._runtime.device if self._runtime else None

    @property
    def metadata(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "artifact_revision": self.artifact_revision,
            "loaded_artifact_revision": self._runtime.artifact_revision if self._runtime else None,
            "model_revision": self.model_revision,
            "dimension": EMBEDDING_DIMENSION,
            "normalized": True,
            "device": self.device or self.settings.embedding_device,
            "pooling": "attention_mask_mean",
            "normalization": "l2",
            "text_normalization_version": NORMALIZATION_VERSION,
            "passage_prefix": "passage: ",
            "query_prefix": "query: ",
            "max_sequence_length": self.settings.embedding_max_sequence_length,
            "batch_size": self.settings.embedding_batch_size,
        }

    def _components(self) -> LoadedEmbeddingModel:
        if self._runtime is None:
            self._runtime = self._loader(self.settings, None)
        return self._runtime

    def _fallback_to_cpu(self, runtime: LoadedEmbeddingModel, error: BaseException) -> None:
        if self.settings.embedding_device != "auto" or runtime.device != "cuda" or not _is_cuda_oom(error, runtime.torch):
            raise EmbeddingEngineError(
                f"Embedding inference failed on {runtime.device}: {error}"
            ) from error
        try:
            runtime.model.to("cpu")
            runtime.torch.cuda.empty_cache()
            self._runtime = LoadedEmbeddingModel(
                tokenizer=runtime.tokenizer,
                model=runtime.model,
                torch=runtime.torch,
                device="cpu",
                artifact_revision=runtime.artifact_revision,
            )
        except Exception as fallback_error:
            raise EmbeddingEngineError(
                "CUDA ran out of memory and the model could not be moved safely to CPU."
            ) from fallback_error

    def _encode_batch(self, texts: Sequence[str], prefix: str, runtime: LoadedEmbeddingModel) -> list[list[float]]:
        inputs = runtime.tokenizer(
            [prefix + text for text in texts],
            padding=True,
            truncation=True,
            max_length=self.settings.embedding_max_sequence_length,
            return_tensors="pt",
        )
        device_inputs = {key: value.to(runtime.device) for key, value in inputs.items()}
        with runtime.torch.inference_mode():
            output = runtime.model(**device_inputs)
            hidden = output.last_hidden_state
            mask = device_inputs["attention_mask"].unsqueeze(-1).expand(hidden.size()).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vectors = runtime.torch.nn.functional.normalize(pooled, p=2, dim=1)

        result = vectors.detach().to("cpu").tolist()
        for vector in result:
            if len(vector) != EMBEDDING_DIMENSION:
                raise EmbeddingEngineError(
                    f"Model emitted dimension {len(vector)}; expected {EMBEDDING_DIMENSION}."
                )
            if any(not math.isfinite(value) for value in vector):
                raise EmbeddingEngineError("Model emitted a non-finite embedding value.")
            norm = math.sqrt(sum(value * value for value in vector))
            if not math.isclose(norm, 1.0, rel_tol=1e-4, abs_tol=1e-4):
                raise EmbeddingEngineError(f"L2-normalized vector norm was {norm:.7f}, expected 1.0.")
        return result

    def _encode(self, texts: Sequence[str], prefix: str, batch_size: int | None) -> list[list[float]]:
        if not texts:
            return []
        normalized = [normalize_text(text) if isinstance(text, str) else "" for text in texts]
        if any(not text for text in normalized):
            raise ValueError("Embedding inputs must be non-empty text; whitespace-only items are not embedded.")
        size = batch_size if batch_size is not None else self.settings.embedding_batch_size
        if not 1 <= size <= _MAX_BATCH_SIZE:
            raise ValueError(f"Embedding batch_size must be between 1 and {_MAX_BATCH_SIZE}.")

        result: list[list[float]] = []
        with self._lock:
            for offset in range(0, len(normalized), size):
                batch = normalized[offset : offset + size]
                runtime = self._components()
                try:
                    vectors = self._encode_batch(batch, prefix, runtime)
                except Exception as error:
                    if runtime.device != "cuda" or not _is_cuda_oom(error, runtime.torch):
                        raise
                    self._fallback_to_cpu(runtime, error)
                    assert self._runtime is not None
                    vectors = self._encode_batch(batch, prefix, self._runtime)
                result.extend(vectors)
        if len(result) != len(texts):
            raise EmbeddingEngineError("Embedding output count did not match the input count.")
        return result

    def embed_passages(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[list[float]]:
        """Embed source evidence with the required E5 passage prefix."""
        return self._encode(texts, "passage: ", batch_size)

    def embed_queries(self, texts: Sequence[str], *, batch_size: int | None = None) -> list[list[float]]:
        """Embed future search queries with the required E5 query prefix."""
        return self._encode(texts, "query: ", batch_size)
