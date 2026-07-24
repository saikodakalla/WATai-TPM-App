from __future__ import annotations

import time
from pathlib import Path

from tts_arena.adapters import ASRAdapter, TTSAdapter
from tts_arena.metrics import audio_duration_seconds, word_error_rate
from tts_arena.schemas import EvaluationRecord, Prompt, VoiceSettings
from tts_arena.storage import RunStore


def evaluate_run(
    store: RunStore,
    prompts: list[Prompt],
    model_settings: list[tuple[TTSAdapter, VoiceSettings]],
    asr: ASRAdapter,
) -> tuple[str, list[EvaluationRecord]]:
    run_id, run_dir = store.create_run({
        "prompt_count": len(prompts),
        "models": [{"id": adapter.id, "label": adapter.label, "settings": settings.to_dict()} for adapter, settings in model_settings],
        "asr_enabled": asr.configured,
    })
    records: list[EvaluationRecord] = []
    for prompt in prompts:
        for adapter, settings in model_settings:
            started = time.perf_counter()
            try:
                artifact = adapter.synthesize(prompt.text, settings)
                latency = time.perf_counter() - started
                safe_id = "".join(char if char.isalnum() or char in "-_" else "_" for char in adapter.id)
                relative_path = Path("runs") / run_id / "audio" / f"{prompt.id}__{safe_id}.{artifact.extension}"
                absolute_path = store.root / relative_path
                absolute_path.write_bytes(artifact.data)
                duration = audio_duration_seconds(absolute_path)
                transcript, wer = None, None
                if asr.configured:
                    transcript = asr.transcribe(absolute_path)
                    wer = word_error_rate(prompt.reference_text or prompt.text, transcript)
                records.append(EvaluationRecord(
                    run_id, prompt.id, prompt.category, prompt.reference_text or prompt.text, adapter.id, adapter.label,
                    settings.to_dict(), str(relative_path), transcript, wer, latency, duration,
                    latency / duration if duration and duration > 0 else None,
                ))
            except Exception as error:
                records.append(EvaluationRecord(
                    run_id, prompt.id, prompt.category, prompt.reference_text or prompt.text, adapter.id, adapter.label,
                    settings.to_dict(), None, None, None, None, None, None, str(error),
                ))
    store.write_records(run_dir, records)
    return run_id, records
