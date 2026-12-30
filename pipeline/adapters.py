"""Pluggable LLM verifier adapters with strict per-row provenance.

Both Gemini and Ollama adapters return the exact same normalized dictionary:
  - label           : int (0 or 1)
  - codebook_rule   : str (1A..1C, 0A..0E)
  - prob_positive   : float (0.0..1.0)
  - rationale       : str
  - model           : str
  - provider        : str ("gemini" | "ollama")
  - prompt_sha256   : str
  - codebook_sha256 : str
  - temperature     : float
  - think           : bool | None
  - timestamp_utc   : str
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import requests

from ai_modeling.score_gemini_eval import _build_system_prompt, _call_gemini, _load_dotenv
from pipeline.common import sha256_file, utc_now_iso

ALLOWED_RULES = {"1A", "1B", "1C", "0A", "0B", "0C", "0D", "0E"}

OLLAMA_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "label": {"type": "integer", "enum": [0, 1]},
        "codebook_rule": {"type": "string", "enum": sorted(ALLOWED_RULES)},
        "prob_positive": {"type": "number"},
        "rationale": {"type": "string"},
    },
    "required": ["label", "codebook_rule", "prob_positive", "rationale"],
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def normalize_rule(raw_rule: str, label: int) -> str:
    rule = str(raw_rule or "").strip().upper()
    if rule in ALLOWED_RULES:
        return rule
    return "1A" if label == 1 else "0A"


class BaseVerifierAdapter(ABC):
    provider: str

    def __init__(self, *, model: str, codebook_path: Path, temperature: float = 0.0):
        self.model = model
        self.codebook_path = Path(codebook_path)
        self.temperature = float(temperature)
        self.system_prompt = _build_system_prompt(self.codebook_path)
        self.prompt_sha256 = sha256_text(self.system_prompt)
        self.codebook_sha256 = sha256_file(self.codebook_path)

    @abstractmethod
    def score_paragraph(self, *, text: str, language: str) -> dict[str, Any]:
        """Classify a single paragraph and return normalized result dict."""

    def wrap_result(
        self,
        *,
        label: int,
        codebook_rule: str,
        prob_positive: float,
        rationale: str,
        think: bool | None = None,
    ) -> dict[str, Any]:
        lbl = int(label)
        return {
            "label": lbl,
            "codebook_rule": normalize_rule(codebook_rule, lbl),
            "prob_positive": round(max(0.0, min(1.0, float(prob_positive))), 4),
            "rationale": str(rationale or "").strip(),
            "model": self.model,
            "provider": self.provider,
            "prompt_sha256": self.prompt_sha256,
            "codebook_sha256": self.codebook_sha256,
            "temperature": self.temperature,
            "think": think,
            "timestamp_utc": utc_now_iso(),
        }


class GeminiAdapter(BaseVerifierAdapter):
    provider = "gemini"

    def __init__(
        self,
        *,
        model: str | None = None,
        codebook_path: Path = Path("codebook_v1.0.md"),
        temperature: float = 0.0,
        api_key: str | None = None,
    ):
        _load_dotenv()
        resolved_model = model or os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
        super().__init__(model=resolved_model, codebook_path=codebook_path, temperature=temperature)
        self.api_key = (api_key or os.environ.get("GEMINI_API_KEY", "")).strip()
        if not self.api_key or self.api_key == "your_gemini_api_key_here":
            raise RuntimeError("GEMINI_API_KEY is missing in .env")

    def score_paragraph(self, *, text: str, language: str) -> dict[str, Any]:
        res = _call_gemini(
            api_key=self.api_key,
            model=self.model,
            system_prompt=self.system_prompt,
            paragraph_text=text,
            language=language,
        )
        return self.wrap_result(
            label=int(res["label"]),
            codebook_rule=str(res.get("codebook_rule", "")),
            prob_positive=float(res.get("prob_positive", res["label"])),
            rationale=str(res.get("rationale", "")),
            think=None,
        )


class OllamaAdapter(BaseVerifierAdapter):
    provider = "ollama"

    def __init__(
        self,
        *,
        model: str = "gemma4:e4b",
        codebook_path: Path = Path("codebook_v1.0.md"),
        temperature: float = 0.0,
        host: str = "http://127.0.0.1:11434",
        num_ctx: int = 4096,
        think: bool = False,
        timeout: int = 120,
    ):
        super().__init__(model=model, codebook_path=codebook_path, temperature=temperature)
        self.host = host.rstrip("/")
        self.num_ctx = int(num_ctx)
        self.think = bool(think)
        self.timeout = int(timeout)

    def score_paragraph(self, *, text: str, language: str) -> dict[str, Any]:
        payload = {
            "model": self.model,
            "stream": False,
            "think": self.think,
            "format": OLLAMA_SCHEMA,
            "options": {"temperature": self.temperature, "num_ctx": self.num_ctx},
            "messages": [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Language: {language}\nParagraph:\n{text}"},
            ],
        }
        resp = requests.post(f"{self.host}/api/chat", json=payload, timeout=self.timeout)
        resp.raise_for_status()
        content = resp.json()["message"]["content"].strip()
        content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.IGNORECASE)
        content = re.sub(r"\s*```$", "", content)
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", content, flags=re.DOTALL)
            if not m:
                raise
            parsed = json.loads(m.group(0))
        return self.wrap_result(
            label=int(parsed["label"]),
            codebook_rule=str(parsed.get("codebook_rule", "")),
            prob_positive=float(parsed.get("prob_positive", parsed["label"])),
            rationale=str(parsed.get("rationale", "")),
            think=self.think,
        )


def build_adapter(vcfg: dict[str, Any], codebook_path: Path) -> BaseVerifierAdapter:
    provider = str(vcfg["provider"]).lower()
    if provider == "gemini":
        return GeminiAdapter(
            model=vcfg.get("model"),
            codebook_path=codebook_path,
            temperature=float(vcfg.get("temperature", 0.0)),
        )
    if provider == "ollama":
        return OllamaAdapter(
            model=str(vcfg.get("model", "gemma4:e4b")),
            codebook_path=codebook_path,
            temperature=float(vcfg.get("temperature", 0.0)),
            host=str(vcfg.get("ollama_host", "http://127.0.0.1:11434")),
            num_ctx=int(vcfg.get("num_ctx", 4096)),
            think=bool(vcfg.get("think", False)),
            timeout=int(vcfg.get("timeout", 120)),
        )
    raise ValueError(f"Unsupported verifier provider: {provider}")
