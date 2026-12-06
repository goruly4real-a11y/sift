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
import org.nehuatl.llamacpp.LlamaHelper
import java.io.File
import java.io.FileOutputStream

data class VisionResult(val folder: String, val caption: String, val tags: List<String>)

/** Vision models: SmolVLM (llama.cpp GGUF = language model + vision projector). Small enough for 4 GB phones. */
object VisionStore {
    class Spec(val model: String, val proj: String, val modelUrl: String, val projUrl: String, val label: String)
    val SMOL500 = Spec("vision-smolvlm.gguf", "vision-smolvlm-mmproj.gguf",
        "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf",
        "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-500M-Instruct-f16.gguf", "SmolVLM 500M")
    val SMOL256 = Spec("vision-smolvlm256.gguf", "vision-smolvlm256-mmproj.gguf",
        "https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/SmolVLM-256M-Instruct-Q8_0.gguf",
        "https://huggingface.co/ggml-org/SmolVLM-256M-Instruct-GGUF/resolve/main/mmproj-SmolVLM-256M-Instruct-Q8_0.gguf", "SmolVLM 256M")
    private val LEGACY = listOf("vision-qwen3vl.gguf", "vision-qwen3vl-mmproj.gguf")   // Qwen was removed (too big for 4 GB phones)

    fun spec(c: Context) = if (Config.visionChoice(c) == "smol256") SMOL256 else SMOL500
    private fun dir(c: Context) = c.getExternalFilesDir(null)
    fun modelFile(c: Context) = File(dir(c), spec(c).model)
    fun projFile(c: Context) = File(dir(c), spec(c).proj)
    fun ready(c: Context) = modelFile(c).exists() && projFile(c).exists()
    fun allFiles(c: Context) = (listOf(SMOL500, SMOL256).flatMap { listOf(it.model, it.proj) } + LEGACY).map { File(dir(c), it) }

    /** Frees the space of every vision model that is not the selected one (and any leftover Qwen files). */
    fun deleteUnused(c: Context): Long {
        val keep = setOf(spec(c).model, spec(c).proj)
        var bytes = 0L
        allFiles(c).filter { it.name !in keep }.flatMap { listOf(it, File(it.path + ".part")) }.forEach { if (it.exists()) { bytes += it.length(); it.delete() } }
        return bytes / 1_000_000
    }
}

/** Looks at the picture itself with an on-device vision-language model (llama.cpp via Kotlin-LlamaCpp). */
object Vision {
    @Volatile var lastError: String = ""
    private val scope = CoroutineScope(Dispatchers.IO + SupervisorJob())
    private val flow = MutableSharedFlow<LlamaHelper.LLMEvent>(extraBufferCapacity = 256, onBufferOverflow = BufferOverflow.DROP_OLDEST)
    private var helper: LlamaHelper? = null
    private val lock = Mutex()
    @Volatile private var pausedUntil = 0L      // circuit breaker: stop hammering a model that produces nothing

    /** One line telling the user exactly why vision is or isn't being used. */
    fun status(ctx: Context): String = when {
        !Config.vision(ctx) -> "OFF (switch is off)"
        !VisionStore.ready(ctx) -> "waiting: model not downloaded yet"
        !Guard.enabled(ctx, "vision") -> "SWITCHED OFF after a crash: tap Re-enable AI"
        System.currentTimeMillis() < pausedUntil -> "paused for a while because it produced nothing: $lastError"
        lastError.isNotBlank() -> "ready, but the last picture failed: $lastError"
        else -> "ready ✓ (loads on the first picture)"
    }

    fun available(ctx: Context) = Config.vision(ctx) && VisionStore.ready(ctx) && Guard.enabled(ctx, "vision")
    fun reset() { pausedUntil = 0; lastError = "" }

    private suspend fun ensureLoaded(ctx: Context): LlamaHelper {
        helper?.let { return it }
        val h = LlamaHelper(ctx.contentResolver, scope, flow)
        val loaded = CompletableDeferred<Unit>()
        h.load(
            path = Uri.fromFile(VisionStore.modelFile(ctx)).toString(),
            contextLength = 2048,
            mmprojPath = Uri.fromFile(VisionStore.projFile(ctx)).toString()
        ) { _ -> loaded.complete(Unit) }
        try { withTimeout(120_000) { loaded.await() } } catch (e: Exception) {
            pausedUntil = System.currentTimeMillis() + 600_000
            lastError = "model failed to load: ${e::class.java.simpleName} ${e.message?.take(80) ?: ""}"; throw e
        }
        helper = h
        return h
    }

    /** Short, fixed-format prompt: tiny models follow "Topic:/Caption:/Tags:" lines far better than JSON. */
    private fun prompt(subject: String, folders: Collection<String>, extra: String) = """
$subject
Answer in exactly this format and nothing else:
Topic: <1-3 word topic of the main subject or activity, e.g. Selfies, Pets, Food, Football, Chat, Travel, Memes, Cars, Study, Music>
Caption: <one sentence about what it is or shows>
Tags: <5-8 lowercase words separated by commas>
Never use a brand, app, company or a person's name as the topic. For a screenshot, the topic is what it is ABOUT, not the app.
${if (folders.isEmpty()) "" else "Topics already used (reuse one only if it clearly fits): ${folders.joinToString(", ")}"}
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

    /** Stop as soon as the three lines are there (or it starts rambling). */
    private fun enough(s: String): Boolean {
        val t = s.indexOf("Tags:")
        return (t >= 0 && (s.length - t > 44 || s.substring(t).contains('\n') && s.length - t > 12)) || s.length > 420
    }

    private suspend fun generate(h: LlamaHelper, text: String, img: File?): String? {
        val done = CompletableDeferred<Unit>()
        val sb = StringBuilder()
        val job = scope.launch {
            flow.collect { ev ->
                when (ev) {
                    is LlamaHelper.LLMEvent.Ongoing -> { sb.append(ev.word); if (enough(sb.toString())) done.complete(Unit) }
                    is LlamaHelper.LLMEvent.Done -> done.complete(Unit)
                    is LlamaHelper.LLMEvent.Error -> { lastError = "engine error: $ev"; done.complete(Unit) }
                    else -> {}
                }
            }
        }
        val start = System.currentTimeMillis()
        if (img != null) h.predict(text, imagePath = Uri.fromFile(img).toString()) else h.predict(text)
        while (!done.isCompleted) {
            delay(300)
            val waited = System.currentTimeMillis() - start
            if (sb.isEmpty() && waited > 60_000) break      // nothing at all after a minute: this prompt style isn't working
            if (waited > 150_000) break
        }
        job.cancel()
        try { h.stopPrediction() } catch (_: Exception) {}
        val out = sb.toString()
        if (out.isBlank()) { if (lastError.isBlank()) lastError = "no output after ${(System.currentTimeMillis() - start) / 1000}s"; return null }
        return out
    }

    private fun parse(raw: String, classifier: Classifier, folders: Collection<String>): VisionResult? {
        fun field(name: String) = Regex("(?im)^\\s*$name\\s*:\\s*(.+)$").find(raw)?.groupValues?.get(1)?.trim() ?: ""
        val topic = field("Topic").trim('<', '>', ' ', '.'); val caption = field("Caption"); val tags = field("Tags")
        if (topic.isBlank() && caption.isBlank()) {
            // plain-words answer: keep it as the description, let the rules pick the folder
            return if (raw.isBlank()) null else VisionResult("", raw.trim().take(240), emptyList())
        }
        val folder = if (topic.isBlank()) "" else classifier.normalize(topic, folders)
        val tagList = tags.split(',').map { it.trim() }.filter { it.isNotBlank() }
        return VisionResult(folder, caption.ifBlank { topic }, Classifier.cleanTags(tagList, folder))
    }

    private suspend fun ask(ctx: Context, bmp: Bitmap?, subject: String, extra: String, folders: Collection<String>, classifier: Classifier): VisionResult? =
        lock.withLock {
            if (System.currentTimeMillis() < pausedUntil) return@withLock null
            try {
                Guard.run(ctx, "vision") {
                    val img = bmp?.let { saveJpeg(ctx, it) }
                    bmp?.recycle()
                    val h = ensureLoaded(ctx)
                    val p = prompt(subject, folders, extra)
                    val sp = ctx.getSharedPreferences("vision", Context.MODE_PRIVATE)
                    // How the library wants the image marker / chat template is not documented: try the styles once, remember the one that works.
                    val order = if (img == null) listOf(0) else (listOf(sp.getInt("variant", 0)) + listOf(0, 1, 2)).distinct()
                    var raw: String? = null
                    for (v in order) {
                        val text = when (v) {
                            0 -> p
                            1 -> "<__media__>\n$p"
                            else -> "<|im_start|>User:<__media__>$p<end_of_utterance>\nAssistant:"
                        }
                        raw = generate(h, text, img)
                        if (raw != null) { if (img != null) sp.edit().putInt("variant", v).apply(); break }
                        delay(500)
                    }
                    if (raw == null) {
                        pausedUntil = System.currentTimeMillis() + 1_800_000     // nothing worked: pause 30 min instead of wasting minutes per picture
                        return@run null
                    }
                    val res = parse(raw, classifier, folders)
                    if (res == null) { lastError = "unreadable answer: ${raw.take(80)}"; return@run null }
                    lastError = ""
                    res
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
