# Sift (working title) — on-device AI media library for Android

Open in Android Studio, sync Gradle, run on a real device (Android 10+).

## Models (not bundled — they're large)
1. **LLM** (without it, items go to "Unsorted" and the avatar can't chat): download a small MediaPipe `.task` LLM
   (Gemma 3 1B int4, or a ~0.5B Qwen int4 from the `litert-community` org on Hugging Face), then
   Setup tab → "Import AI model" and pick the downloaded file (no adb needed).
2. **Embedder** (optional; hashed fallback otherwise): put a MediaPipe text-embedder `.tflite` at
   `app/src/main/assets/embedder.tflite`. If you add it later, clear app data so old vectors are rebuilt.

## What it does
- Scans photos (incl. camera roll), videos, audio. OCR + on-device image labels + video keyframes -> local LLM.
- Folders are TOPICS the LLM invents and reuses (Recipes, Inspiration Quotes, Coding Tips…). Generic names are banned.
- Sub-categories are TAGS (dinner, snack…) — filter chips, no nested folders. Tags also work across all folders.
- In-app library: folder grid, tag filters, search, viewer (zoom image / video / audio), move, rename, edit tags,
  remove (originals are never deleted), rename/merge folders.
- Echo, the avatar: a particle orb you chat with; answers come from your library (retrieval + local LLM) with tappable items.
- Optional mirror into real folders: <Pictures|Movies|Music>/Sift/<Folder> (toggle in Setup).
- Background sorting: 5-item chunks, only when charging + idle + enough free RAM. Model freed afterwards.

Status: written, NOT yet compiled or tested on a device.
