from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Prompt:
    id: str
    category: str
    text: str
    reference_text: str | None = None
    notes: str = ""
    source: str = ""
    source_url: str = ""


@dataclass(frozen=True)
class VoiceSettings:
    voice: str
    speed: float = 1.0
    model: str = "default"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class SynthesisArtifact:
    data: bytes
    extension: str
    mime_type: str


@dataclass
class EvaluationRecord:
    run_id: str
    prompt_id: str
    category: str
    expected_text: str
    model_id: str
    model_label: str
    settings: dict[str, Any]
    audio_path: str | None
    asr_transcript: str | None
    wer: float | None
    latency_seconds: float | None
    audio_duration_seconds: float | None
    real_time_factor: float | None
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvaluationRecord":
        return cls(**data)

    def resolved_audio_path(self, project_root: Path) -> Path | None:
        return project_root / self.audio_path if self.audio_path else None
