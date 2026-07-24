# Prompt sources

The starter arena imports the four English text rows and their normalized spoken references from [Trelis/tricky-tts-public](https://huggingface.co/datasets/Trelis/tricky-tts-public), retrieved on 2026-07-23. The dataset is MIT licensed and is designed specifically for difficult TTS evaluation cases.

Its categories cover symbol expansion, abbreviation reading, proper nouns, and prosody/punctuation. The source dataset also documents a round-trip ASR evaluation methodology; this arena keeps that same basic TTS → ASR → WER pattern while exposing latency and real-time factor.
