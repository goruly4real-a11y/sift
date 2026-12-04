package app.sift.ai

import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import app.sift.Config
import app.sift.Guard
import app.sift.extract.Extractors
import kotlinx.coroutines.*
import kotlinx.coroutines.channels.BufferOverflow
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import org.json.JSONObject
import org.nehuatl.llamacpp.LlamaHelper
import java.io.File
import java.io.FileOutputStream

data class VisionResult(val folder: String, val caption: String, val tags: List<String>)

/** Which vision model files are used. Both are plain llama.cpp GGUF (language model + vision projector). */
object VisionStore {
    class Spec(val model: String, val proj: String, val modelUrl: String, val projUrl: String, val label: String)
    val QWEN = Spec("vision-qwen3vl.gguf", "vision-qwen3vl-mmproj.gguf",
        "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/Qwen3VL-2B-Instruct-Q4_K_M.gguf",
        "https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct-GGUF/resolve/main/mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf", "Qwen3-VL 2B")
    val SMOL = Spec("vision-smolvlm.gguf", "vision-smolvlm-mmproj.gguf",
        "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf",
        "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-500M-Instruct-f16.gguf", "SmolVLM 500M")

    fun spec(c: Context) = if (Config.visionChoice(c) == "smol") SMOL else QWEN
    private fun dir(c: Context) = c.getExternalFilesDir(null)
    fun modelFile(c: Context) = File(dir(c), spec(c).model)
    fun projFile(c: Context) = File(dir(c), spec(c).proj)
    fun ready(c: Context) = modelFile(c).exists() && projFile(c).exists()
    fun allFiles(c: Context) = listOf(QWEN, SMOL).flatMap { listOf(File(dir(c), it.model), File(dir(c), it.proj)) }
}

/** Looks at the picture itself with an on-device vision-language model (llama.cpp via Kotlin-LlamaCpp). */
object Vision {
    @Volatile var lastError: String = ""
    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private val flow = MutableSharedFlow<LlamaHelper.LLMEvent>(extraBufferCapacity = 256, onBufferOverflow = BufferOverflow.DROP_OLDEST)
    private var helper: LlamaHelper? = null
    private val lock = Mutex()

    fun available(ctx: Context) = Config.vision(ctx) && VisionStore.ready(ctx) && Guard.enabled(ctx, "vision")

    private suspend fun ensureLoaded(ctx: Context): LlamaHelper {
        helper?.let { return it }
        val h = LlamaHelper(ctx.contentResolver, scope, flow)
        val loaded = CompletableDeferred<Unit>()
        h.load(
            path = Uri.fromFile(VisionStore.modelFile(ctx)).toString(),
            contextLength = 2048,
            mmprojPath = Uri.fromFile(VisionStore.projFile(ctx)).toString()
        ) { _ -> loaded.complete(Unit) }
        withTimeout(240_000) { loaded.await() }
        helper = h
        return h
    }

    private fun prompt(subject: String, folders: Collection<String>, extra: String) = """
You are cataloguing the files on a phone. $subject Reply with ONLY one JSON object:
{"folder":"...","caption":"...","tags":["..."]}
- folder: the main SUBJECT or ACTIVITY, as a 1-3 word Title Case topic (examples: Selfies, Pets, Recipes, Football, Coding, Chats, Travel, Fashion, Memes, Cars, School Notes, Music, Voice Notes, Reports).
- Never use a brand, company, app, carrier, country or a person's name as the folder. Never use "Photos", "Images", "Videos", "Files" or "Screenshots".
- If it is a screenshot, the folder is what the screenshot is ABOUT, not the app it comes from.
- caption: one sentence saying what it is or shows.
- tags: 5 to 8 lowercase words (objects, scene, activity, mood, subject; add the app name if it is a screenshot).
Existing folders: ${if (folders.isEmpty()) "none yet" else folders.joinToString(", ")} (reuse one ONLY if it clearly fits).
$extra
""".trimIndent()

    private fun saveJpeg(ctx: Context, bmp: Bitmap): File {
        val longest = maxOf(bmp.width, bmp.height).toFloat()
        val k = if (longest > 448f) 448f / longest else 1f
        val scaled = if (k < 1f) Bitmap.createScaledBitmap(bmp, (bmp.width * k).toInt().coerceAtLeast(1), (bmp.height * k).toInt().coerceAtLeast(1), true) else bmp
        val f = File(ctx.cacheDir, "vision.jpg")
        FileOutputStream(f).use { scaled.compress(Bitmap.CompressFormat.JPEG, 85, it) }
        if (scaled !== bmp) scaled.recycle()
        return f
    }

    private fun hint(t: String) = t.replace('"', ' ').replace('\n', ' ')

    suspend fun describeImage(ctx: Context, uri: Uri, ocrHint: String, folders: Collection<String>, classifier: Classifier) =
        ask(ctx, Extractors.decodeScaled(ctx, uri, 448), "Look at the picture.",
            "Text read from the image (may be small or unimportant): \"${hint(ocrHint)}\"", folders, classifier)

    suspend fun describeFrame(ctx: Context, bmp: Bitmap?, subject: String, extra: String, folders: Collection<String>, classifier: Classifier) =
        if (bmp == null) null else ask(ctx, bmp, subject, hint(extra), folders, classifier)

    suspend fun describeText(ctx: Context, kind: String, text: String, folders: Collection<String>, classifier: Classifier) =
        ask(ctx, null, "Read the text below, which comes from $kind.", "Text: \"${hint(text)}\"", folders, classifier)

    private suspend fun ask(ctx: Context, bmp: Bitmap?, subject: String, extra: String, folders: Collection<String>, classifier: Classifier): VisionResult? =
        lock.withLock {
            try {
                Guard.run(ctx, "vision") {
                    val img = bmp?.let { saveJpeg(ctx, it) }
                    bmp?.recycle()
                    val h = ensureLoaded(ctx)
                    val result = CompletableDeferred<String>()
                    val sb = StringBuilder()
                    val job = scope.launch {
                        flow.collect { ev ->
                            when (ev) {
                                is LlamaHelper.LLMEvent.Ongoing -> { sb.append(ev.word); if (sb.contains('}')) result.complete(sb.toString()) }
                                is LlamaHelper.LLMEvent.Done -> result.complete(sb.toString())
                                is LlamaHelper.LLMEvent.Error -> { lastError = "engine error: $ev"; result.complete(sb.toString()) }
                                else -> {}
                            }
                        }
                    }
                    val p = prompt(subject, folders, extra)
                    if (img != null) h.predict(p, imagePath = Uri.fromFile(img).toString()) else h.predict(p)
                    val raw = try { withTimeout(240_000) { result.await() } } catch (_: TimeoutCancellationException) { lastError = "timed out"; "" }
                    job.cancel()
                    try { h.stopPrediction() } catch (_: Exception) {}
                    val a = raw.indexOf('{'); val b = raw.lastIndexOf('}')
                    if (a < 0 || b < a) { if (lastError.isBlank()) lastError = "no JSON in answer: ${raw.take(100)}"; return@run null }
                    val j = JSONObject(raw.substring(a, b + 1))
                    val folder = classifier.normalize(j.optString("folder"), folders)
                    val tags = j.optJSONArray("tags")?.let { arr -> List(arr.length()) { arr.getString(it) } } ?: emptyList()
                    lastError = ""
                    VisionResult(folder, j.optString("caption").ifBlank { folder }, Classifier.cleanTags(tags, folder))
                }
            } catch (e: Exception) {
                lastError = "${e::class.java.simpleName}: ${e.message?.take(120)}"; null
            }
        }

    fun close() {
        try { helper?.abort(); helper?.release() } catch (_: Exception) {}
        helper = null
    }
}
