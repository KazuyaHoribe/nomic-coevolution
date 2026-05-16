"""Direct hidden-state capture for local causal language models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass
class CaptureResult:
    """Serializable capture payload for one prompt replay example."""

    prompt_hash: str
    generated_text: str
    token_count: int
    hidden_size: int
    num_layers: int
    top_tokens: list[dict[str, Any]]
    segment_token_spans: dict[str, list[int]]
    segment_char_spans: dict[str, list[int]]
    last_token_by_layer: np.ndarray
    segment_means: dict[str, np.ndarray]

    def save(self, output_path: Path) -> None:
        """Persist arrays and metadata into a single compressed npz file."""
        payload: dict[str, Any] = {
            "prompt_hash": self.prompt_hash,
            "generated_text": self.generated_text,
            "token_count": self.token_count,
            "hidden_size": self.hidden_size,
            "num_layers": self.num_layers,
            "top_tokens_json": np.array(_json_dumps(self.top_tokens)),
            "segment_token_spans_json": np.array(_json_dumps(self.segment_token_spans)),
            "segment_char_spans_json": np.array(_json_dumps(self.segment_char_spans)),
            "last_token_by_layer": self.last_token_by_layer,
        }
        for name, arr in self.segment_means.items():
            payload[f"segment_mean::{name}"] = arr
        np.savez_compressed(output_path, **payload)


def _json_dumps(value: Any) -> str:
    import json

    return json.dumps(value, ensure_ascii=False)


class HFActivationCapturer:
    """Capture pooled hidden states and next-token logits via Transformers."""

    def __init__(
        self,
        model_id: str,
        *,
        device: str = "auto",
        torch_dtype: str = "auto",
        trust_remote_code: bool = False,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.torch_dtype = torch_dtype
        self.trust_remote_code = trust_remote_code
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None

    def _lazy_load(self) -> None:
        if (
            self._model is not None
            and self._tokenizer is not None
            and self._torch is not None
        ):
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch

        tokenizer = AutoTokenizer.from_pretrained(
            self.model_id,
            trust_remote_code=self.trust_remote_code,
        )
        model_kwargs: dict[str, Any] = {"trust_remote_code": self.trust_remote_code}
        if self.device == "auto":
            model_kwargs["device_map"] = "auto"
        dtype = _resolve_torch_dtype(torch, self.torch_dtype)
        if dtype is not None:
            model_kwargs["torch_dtype"] = dtype

        model = AutoModelForCausalLM.from_pretrained(self.model_id, **model_kwargs)
        model.eval()

        if self.device != "auto":
            model.to(self.device)

        self._tokenizer = tokenizer
        self._model = model

    def capture(
        self,
        prompt: str,
        *,
        segment_char_spans: dict[str, tuple[int, int]] | None = None,
        max_new_tokens: int = 48,
        top_k: int = 8,
    ) -> CaptureResult:
        """Run one prompt through the model and return pooled activations."""
        self._lazy_load()
        assert self._torch is not None
        assert self._tokenizer is not None
        assert self._model is not None

        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model

        encoded = tokenizer(
            prompt,
            return_tensors="pt",
            return_offsets_mapping=True,
            add_special_tokens=True,
        )
        offset_mapping = encoded.pop("offset_mapping")[0].tolist()
        encoded = {k: v.to(model.device) for k, v in encoded.items()}

        with torch.no_grad():
            outputs = model(**encoded, output_hidden_states=True, use_cache=False)

        hidden_states = outputs.hidden_states
        if hidden_states is None:
            raise RuntimeError("Model did not return hidden states.")

        per_layer = [
            hs[0, -1, :].detach().float().cpu().numpy() for hs in hidden_states
        ]
        last_token_by_layer = np.stack(per_layer, axis=0)
        next_token_logits = outputs.logits[0, -1, :]

        token_spans: dict[str, tuple[int, int]] = {}
        segment_means: dict[str, np.ndarray] = {}
        for name, char_span in (segment_char_spans or {}).items():
            token_span = _char_span_to_token_span(offset_mapping, char_span)
            if token_span is None:
                continue
            token_spans[name] = token_span
            start, end = token_span
            pooled_layers = [
                hs[0, start:end, :].mean(dim=0).detach().float().cpu().numpy()
                for hs in hidden_states
            ]
            segment_means[name] = np.stack(pooled_layers, axis=0)

        generated_text = ""
        if max_new_tokens > 0:
            generation_kwargs = {
                "max_new_tokens": max_new_tokens,
                "do_sample": False,
                "pad_token_id": tokenizer.eos_token_id,
            }
            with torch.no_grad():
                generated = model.generate(**encoded, **generation_kwargs)
            prompt_len = encoded["input_ids"].shape[1]
            generated_text = tokenizer.decode(
                generated[0][prompt_len:],
                skip_special_tokens=True,
            )

        values, indices = torch.topk(
            next_token_logits, k=min(top_k, next_token_logits.shape[0])
        )
        top_tokens = []
        for score, token_id in zip(values.tolist(), indices.tolist(), strict=True):
            top_tokens.append(
                {
                    "token_id": int(token_id),
                    "token_str": tokenizer.decode([token_id]),
                    "logit": float(score),
                }
            )

        from hashlib import sha256

        return CaptureResult(
            prompt_hash=sha256(prompt.encode("utf-8")).hexdigest()[:16],
            generated_text=generated_text,
            token_count=int(encoded["input_ids"].shape[1]),
            hidden_size=int(last_token_by_layer.shape[-1]),
            num_layers=int(last_token_by_layer.shape[0]),
            top_tokens=top_tokens,
            segment_token_spans={
                name: [start, end] for name, (start, end) in token_spans.items()
            },
            segment_char_spans={
                name: [start, end]
                for name, (start, end) in (segment_char_spans or {}).items()
                if name in token_spans
            },
            last_token_by_layer=last_token_by_layer,
            segment_means=segment_means,
        )


def _resolve_torch_dtype(torch: Any, torch_dtype: str) -> Any | None:
    """Map CLI dtype strings to torch dtypes."""
    if torch_dtype == "auto":
        return None
    if torch_dtype == "float16":
        return torch.float16
    if torch_dtype == "bfloat16":
        return torch.bfloat16
    if torch_dtype == "float32":
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {torch_dtype}")


def _char_span_to_token_span(
    offsets: list[list[int]],
    char_span: tuple[int, int],
) -> tuple[int, int] | None:
    """Map a character span onto the inclusive token range covering it."""
    start_char, end_char = char_span
    token_start: int | None = None
    token_end: int | None = None

    for idx, (tok_start, tok_end) in enumerate(offsets):
        if tok_end <= start_char or tok_start >= end_char:
            continue
        if token_start is None:
            token_start = idx
        token_end = idx + 1

    if token_start is None or token_end is None or token_start >= token_end:
        return None
    return token_start, token_end
