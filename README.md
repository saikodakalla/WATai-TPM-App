# TTS Model Evaluation Arena

This is a small, reproducible Streamlit arena for comparing two text-to-speech systems on the exact same prompts. It does more than emit one overall score: it keeps each audio artifact and explains failures by category, then turns the evidence into a use-case recommendation.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app runs locally on macOS with the built-in `say` voices: **System Voice — Samantha** and **System Voice — Moira**. It uses local `faster-whisper` ASR to create transcripts and calculate WER. The first benchmark downloads the `base.en` Whisper model once; subsequent runs use the local cached model. No API key or provider account is required.

## What the MVP evaluates

| Signal | Meaning | Why it matters |
| --- | --- | --- |
| WER | Word edits between the expected prompt and an ASR transcription | Finds intelligibility failures that a listener may miss in a quick demo. |
| Generation latency | Wall-clock time spent synthesizing a prompt | Critical for conversational products. |
| Real-time factor | Synthesis time ÷ generated audio duration | Normalizes speed across prompt length; lower than 1 means synthesis is faster than playback. |

The starter dataset imports four text-and-reference rows from the MIT-licensed [Trelis Tricky TTS benchmark](https://huggingface.co/datasets/Trelis/tricky-tts-public): symbol expansion, abbreviation reading, proper nouns, and prosody/punctuation. These are high-leverage normalization and prosody cases where TTS systems can differ even when ordinary sentences sound similar. The imported source and retrieval details are in [datasets/sources.md](datasets/sources.md).

## Architecture

```text
datasets/prompts.json
        |
        v
TTSAdapter implementations ──> audio artifacts ──> ASRAdapter ──> WER + latency + RTF
        |                              |                 |               |
        +------------------------------+-----------------+---------------+
                                       runs/<run-id>/
                                             |
                                             v
                                    Streamlit comparison arena
```

### Engineering choices and trade-offs

- **Adapter interfaces, not vendor-specific benchmark code.** `TTSAdapter` and `ASRAdapter` isolate the runner from the voice and recognition engines, so adding a provider or a local model does not alter storage, metrics, or the UI. The trade-off is a deliberately small lowest-common-denominator configuration surface.
- **macOS system voices as the baseline.** They make synthesis local, free, and reliable on the target Mac. They are a benchmark baseline, not a claim about production TTS quality.
- **Local Whisper ASR for WER.** `faster-whisper` transcribes every generated WAV locally, so WER reflects actual audio without sending it to an external service. The trade-off is the one-time model download and slower CPU inference compared with a hosted API.
- **Filesystem run artifacts.** Every run stores `metadata.json`, `results.json`, and per-prompt audio under `runs/`. This is transparent, portable, and easy to audit in a class project. A database/object store becomes appropriate once runs are shared or large.
- **Separate signals instead of an opaque overall score.** The recommendation applies stated weights for voice assistants, audiobooks, or balanced deployments. Users can inspect the underlying scatter plot and category breakdown, instead of accepting a hidden composite metric.
- **Two adapters now, broader provider coverage later.** The shared interface is intentionally small so the full project can add providers such as Deepgram, Cartesia, and local/open-source models without changing the runner or arena. A ready-to-read line for the project video is in [docs/demo-video-script.md](docs/demo-video-script.md).

## Add a TTS provider

Implement `TTSAdapter` in `tts_arena/adapters.py`:

```python
class MyProvider(TTSAdapter):
    id = "my_provider"
    label = "My Provider"

    @property
    def configured(self) -> bool: ...

    def synthesize(self, text: str, settings: VoiceSettings) -> SynthesisArtifact: ...
```

Return raw audio bytes, its file extension, and MIME type. Register the adapter in `available_adapters()`. The runner will save it, time it, obtain duration, transcribe it when ASR is configured, and surface it in the arena without any further plumbing.

## Intentionally outside this MVP

SpeechLMScore, MOS studies, streaming time-to-first-audio, distributed runs, a much larger dataset, and composite reward/optimization loops are deliberately postponed. The goal here is a credible decision-support benchmark, not a premature evaluation platform.
