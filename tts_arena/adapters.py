from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path

from tts_arena.schemas import SynthesisArtifact, VoiceSettings


class TTSAdapter(ABC):
    """Local synthesis contract used by the benchmark runner."""

    id: str
    label: str

    @property
    @abstractmethod
    def configured(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def synthesize(self, text: str, settings: VoiceSettings) -> SynthesisArtifact:
        raise NotImplementedError


class MacOSVoiceAdapter(TTSAdapter):
    """Uses the built-in macOS voice engine—no provider account or API key."""

    def __init__(self, adapter_id: str, label: str, default_voice: str):
        self.id, self.label, self.default_voice = adapter_id, label, default_voice

    @property
    def configured(self) -> bool:
        return platform.system() == "Darwin" and shutil.which("say") is not None and shutil.which("afconvert") is not None

    def synthesize(self, text: str, settings: VoiceSettings) -> SynthesisArtifact:
        if not self.configured:
            raise RuntimeError("macOS `say` and `afconvert` are required for local synthesis.")
        voice = settings.voice or self.default_voice
        rate = str(round(190 * settings.speed))
        with tempfile.TemporaryDirectory() as temp_dir:
            aiff_path = Path(temp_dir) / "speech.aiff"
            wav_path = Path(temp_dir) / "speech.wav"
            subprocess.run(["say", "-v", voice, "-r", rate, "-o", str(aiff_path), text], check=True, capture_output=True)
            subprocess.run(["afconvert", "-f", "WAVE", "-d", "LEI16@44100", str(aiff_path), str(wav_path)], check=True, capture_output=True)
            return SynthesisArtifact(wav_path.read_bytes(), "wav", "audio/wav")


def available_adapters() -> dict[str, TTSAdapter]:
    adapters: list[TTSAdapter] = [
        MacOSVoiceAdapter("macos_samantha", "System Voice — Samantha", "Samantha"),
        MacOSVoiceAdapter("macos_moira", "System Voice — Moira", "Moira"),
    ]
    return {adapter.id: adapter for adapter in adapters}


class ASRAdapter(ABC):
    @property
    @abstractmethod
    def configured(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def transcribe(self, audio_path: Path) -> str:
        raise NotImplementedError


class LocalWhisperASR(ASRAdapter):
    """Runs Whisper locally through CTranslate2; the model is downloaded once."""

    model_name = "base.en"

    def __init__(self) -> None:
        self._model = None

    @property
    def configured(self) -> bool:
        return importlib.util.find_spec("faster_whisper") is not None

    def transcribe(self, audio_path: Path) -> str:
        if not self.configured:
            raise RuntimeError("Install faster-whisper with `pip install -r requirements.txt` to enable local ASR.")
        if self._model is None:
            from faster_whisper import WhisperModel

            self._model = WhisperModel(self.model_name, device="cpu", compute_type="int8")
        segments, _ = self._model.transcribe(str(audio_path), beam_size=5, vad_filter=True)
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        if not transcript:
            raise RuntimeError("Local Whisper returned an empty transcription.")
        return transcript


class UnavailableASR(ASRAdapter):
    @property
    def configured(self) -> bool:
        return False

    def transcribe(self, audio_path: Path) -> str:
        raise RuntimeError("Local ASR is unavailable. Install dependencies with `pip install -r requirements.txt`.")


def default_asr() -> ASRAdapter:
    candidate = LocalWhisperASR()
    return candidate if candidate.configured else UnavailableASR()
