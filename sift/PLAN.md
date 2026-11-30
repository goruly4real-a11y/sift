# Plan
## Done in scaffold v0.2
Topical folders + tag sub-categories, camera roll, image labels, library UI + viewer + file ops, Echo avatar chat.
## Next
1. Real transcription (whisper.cpp tiny / Moonshine) behind `Transcriber` -> reels & voice notes sorted by speech.
2. Vision captions (SmolVLM2-500M / Gemma 3n via MediaPipe) when OCR+labels are weak.
3. Model downloader + device-RAM-based model picker (no adb).
4. Smarter re-organizing: nightly "merge similar folders" pass; user corrections become few-shot examples.
5. Avatar voice (on-device TTS + speech input), memory of past chats, richer questions ("what did I save last week?").
6. Documents/PDFs. Rename the app (change Config.ROOT, label, package).
## Risks
OEM battery killers; double storage when mirroring camera roll; Gemma license; scaffold untested.
