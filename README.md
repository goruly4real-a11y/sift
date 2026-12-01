# Sift (working title) — on-device AI media library for Android

Open in Android Studio, sync Gradle, run on a real device (Android 10+).

## Models
Open the **Setup** tab and tap **Download AI models** (~670 MB, one time, resumable): chat/sorting LLM (Qwen2.5-0.5B),
search embedder, and Whisper speech model. Nothing is bundled in the APK. Prefer your own LLM? "Import AI model" accepts any MediaPipe `.task` file.

## What it does
- Tags are rich: platform (instagram), account/profile/post, @handles, salient words, file-name hints.
- Pictures saved seconds apart that look alike (slideshow steps) become one **set**: one stacked tile, opens in order, searchable by shared tags.
- Scans photos (incl. camera roll), videos, audio. OCR + on-device image labels + video keyframes -> local LLM.
- Folders are TOPICS the LLM invents and reuses (Recipes, Inspiration Quotes, Coding Tips…). Generic names are banned.
- Sub-categories are TAGS (dinner, snack…) — filter chips, no nested folders. Tags also work across all folders.
- In-app library: folder grid, tag filters, search, viewer (zoom image / video / audio), move, rename, edit tags,
  remove (originals are never deleted), rename/merge folders.
- Echo, the avatar: a particle orb you chat with; answers come from your library (retrieval + local LLM) with tappable items.
- Optional mirror into real folders: <Pictures|Movies|Music>/Sift/<Folder> (toggle in Setup).
- Background sorting: 5-item chunks, only when charging + idle + enough free RAM. Model freed afterwards.

Status: v0.3 — speech transcription added (sherpa-onnx whisper tiny.en). Built by GitHub Actions.
