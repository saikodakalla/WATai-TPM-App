from __future__ import annotations

import re
import subprocess
import wave
from pathlib import Path


def normalize_text(text: str) -> list[str]:
    """Normalize only presentation differences before measuring word errors."""
    cleaned = re.sub(r"[^\w\s']", " ", text.lower())
    return [word for word in cleaned.split() if word]


def word_error_rate(reference: str, hypothesis: str) -> float:
    """Levenshtein WER: substitutions + insertions + deletions / reference words."""
    ref, hyp = normalize_text(reference), normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    previous = list(range(len(hyp) + 1))
    for i, ref_word in enumerate(ref, start=1):
        current = [i]
        for j, hyp_word in enumerate(hyp, start=1):
            current.append(min(
                previous[j] + 1,
                current[j - 1] + 1,
                previous[j - 1] + (ref_word != hyp_word),
            ))
        previous = current
    return previous[-1] / len(ref)


def audio_duration_seconds(path: Path) -> float | None:
    """Read WAV directly, then use Mutagen or ffprobe for compressed formats."""
    try:
        with wave.open(str(path), "rb") as audio:
            return audio.getnframes() / float(audio.getframerate())
    except (wave.Error, EOFError):
        pass

    try:
        from mutagen import File as MutagenFile

        audio = MutagenFile(path)
        if audio and audio.info:
            return float(audio.info.length)
    except Exception:
        pass

    try:
        completed = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
            capture_output=True,
            text=True,
            check=True,
        )
        return float(completed.stdout.strip())
    except (FileNotFoundError, ValueError, subprocess.CalledProcessError):
        return None
