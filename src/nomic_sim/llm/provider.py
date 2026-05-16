"""Multi-provider unified LLM interface for Nomic simulation."""

from __future__ import annotations

import os
import socket
from dataclasses import dataclass
from typing import Literal

Provider = Literal["google", "openai", "anthropic", "ollama", "azure", "hf"]

# Models that do not support temperature parameter
_NO_TEMPERATURE_MODELS = frozenset({"o1", "o1-mini", "o3", "o3-mini"})


@dataclass
class LLMConfig:
    provider: Provider
    model_name: str
    agent_index: int = 0
    temperature: float = 0.7
    max_tokens: int = 2048
    ollama_host: str = "http://localhost:11434"


def _is_no_temperature_model(model_name: str) -> bool:
    """Return True if the model does not accept a temperature parameter."""
    lower = model_name.lower()
    return any(m in lower for m in _NO_TEMPERATURE_MODELS)


def _call_google(config: LLMConfig, prompt: str) -> str:
    import google.generativeai as genai

    api_key = os.environ.get("GOOGLE_API_KEY", "")
    if not api_key:
        raise ValueError("GOOGLE_API_KEY is not set in environment.")

    genai.configure(api_key=api_key)
    model = genai.GenerativeModel(config.model_name)
    generation_config = {
        "temperature": config.temperature,
        "max_output_tokens": config.max_tokens,
    }
    response = model.generate_content(prompt, generation_config=generation_config)
    if not response.candidates:
        raise ValueError("Google LLM returned no candidates.")
    part = response.candidates[0].content.parts[0]
    return part.text


def _call_azure(config: LLMConfig, prompt: str) -> str:
    from openai import AzureOpenAI

    api_key = os.environ.get("AZURE_API_KEY", "")
    if not api_key:
        raise ValueError("AZURE_API_KEY is not set in environment.")

    endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "")
    if not endpoint:
        raise ValueError("AZURE_OPENAI_ENDPOINT is not set in environment.")

    client = AzureOpenAI(
        api_key=api_key,
        azure_endpoint=endpoint,
        api_version="2024-05-01-preview",  # Often used for Azure OpenAI
    )

    kwargs: dict = {
        "model": config.model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": config.max_tokens,
    }
    if not _is_no_temperature_model(config.model_name):
        kwargs["temperature"] = config.temperature

    completion = client.chat.completions.create(**kwargs)
    return completion.choices[0].message.content or ""


def _call_openai(config: LLMConfig, prompt: str) -> str:
    import openai

    api_key = os.environ.get("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError("OPENAI_API_KEY is not set in environment.")

    client = openai.OpenAI(api_key=api_key)
    kwargs: dict = {
        "model": config.model_name,
        "messages": [{"role": "user", "content": prompt}],
        "max_completion_tokens": config.max_tokens,
    }
    if not _is_no_temperature_model(config.model_name):
        kwargs["temperature"] = config.temperature

    completion = client.chat.completions.create(**kwargs)
    return completion.choices[0].message.content or ""


def _call_anthropic(config: LLMConfig, prompt: str) -> str:
    import anthropic

    api_key = os.environ.get("ANTHROPIC_API_KEY", "")
    if not api_key:
        raise ValueError("ANTHROPIC_API_KEY is not set in environment.")

    client = anthropic.Anthropic(api_key=api_key)
    response = client.messages.create(
        model=config.model_name,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=config.max_tokens,
        temperature=config.temperature,
    )
    return response.content[0].text


def _test_ollama_connection(host: str, port: int, timeout: float = 2.0) -> bool:
    """Test TCP connectivity to Ollama server."""
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.settimeout(timeout)
        s.connect((host, port))
        s.close()
        return True
    except socket.error:
        return False


def _call_ollama(config: LLMConfig, prompt: str) -> str:
    import requests

    url = f"{config.ollama_host}/api/chat"

    # Parse host/port for connection test
    stripped = config.ollama_host.replace("http://", "").replace("https://", "")
    parts = stripped.split(":")
    host_part = parts[0] if parts[0] != "localhost" else "127.0.0.1"
    port_part = int(parts[1]) if len(parts) > 1 else 11434

    if not _test_ollama_connection(host_part, port_part):
        raise ConnectionError(
            f"Cannot connect to Ollama at {config.ollama_host}. Is the server running?"
        )

    payload = {
        "model": config.model_name,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "think": False,
        "options": {
            "temperature": config.temperature,
            "num_predict": config.max_tokens,
        },
    }

    response = requests.post(url, json=payload, timeout=900)
    response.raise_for_status()
    data = response.json()
    if "message" in data and "content" in data["message"]:
        return data["message"]["content"]
    raise ValueError(f"Unexpected Ollama response format: {list(data.keys())}")


# Global cache for HF model/tokenizer (load once, reuse across calls)
_hf_model = None
_hf_tokenizer = None
_hf_model_id = None


def _call_hf(config: LLMConfig, prompt: str) -> str:
    global _hf_model, _hf_tokenizer, _hf_model_id

    model_id = config.model_name

    if _hf_model is None or _hf_model_id != model_id:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _hf_tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        _hf_model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        _hf_model.eval()
        _hf_model_id = model_id

    messages = [{"role": "user", "content": prompt}]
    text = _hf_tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _hf_tokenizer(text, return_tensors="pt").to(_hf_model.device)

    import torch

    with torch.no_grad():
        outputs = _hf_model.generate(
            **inputs,
            max_new_tokens=config.max_tokens,
            temperature=config.temperature if config.temperature > 0 else 1.0,
            do_sample=config.temperature > 0,
            top_p=0.9,
        )
    generated = outputs[0][inputs["input_ids"].shape[1] :]
    return _hf_tokenizer.decode(generated, skip_special_tokens=True)


def call_llm(config: LLMConfig, prompt: str) -> str:
    """Call LLM and return response text. Raises on failure.

    Args:
        config: Provider configuration including model, temperature, etc.
        prompt: The user prompt to send.

    Returns:
        Response text from the LLM.

    Raises:
        ValueError: If API key is missing or response is malformed.
        ConnectionError: If Ollama server is unreachable.
    """
    if config.provider == "google":
        return _call_google(config, prompt)
    elif config.provider == "openai":
        return _call_openai(config, prompt)
    elif config.provider == "anthropic":
        return _call_anthropic(config, prompt)
    elif config.provider == "ollama":
        return _call_ollama(config, prompt)
    elif config.provider == "azure":
        return _call_azure(config, prompt)
    elif config.provider == "hf":
        return _call_hf(config, prompt)
    else:
        raise ValueError(f"Unknown provider: {config.provider!r}")
