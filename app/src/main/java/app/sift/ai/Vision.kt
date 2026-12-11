package app.sift.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.net.Uri
import app.sift.Config
import app.sift.Guard
import app.sift.extract.Extractors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.DataInputStream
import java.io.DataOutputStream
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt

data class VisionResult(val folder: String, val caption: String, val tags: List<String>, val also: List<String> = emptyList(), val embedding: FloatArray? = null)

/** Files of the visual AI (CLIP ViT-B/32, 8-bit): ~155 MB in total. */
object VisionStore {
    private const val BASE = "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main"
    const val VISION_URL = "$BASE/onnx/vision_model_quantized.onnx"
    const val TEXT_URL = "$BASE/onnx/text_model_quantized.onnx"
    const val TOKENIZER_URL = "$BASE/tokenizer.json"
    private val OLD = listOf("vision-qwen3vl.gguf", "vision-qwen3vl-mmproj.gguf", "vision-smolvlm.gguf", "vision-smolvlm-mmproj.gguf",
        "vision-smolvlm256.gguf", "vision-smolvlm256-mmproj.gguf")   // earlier experiments that never worked on this phone
    private fun dir(c: Context) = c.getExternalFilesDir(null)
    fun vision(c: Context) = File(dir(c), "clip-vision.onnx")
    fun text(c: Context) = File(dir(c), "clip-text.onnx")
    fun tokenizer(c: Context) = File(dir(c), "clip-tokenizer.json")
    fun labelCache(c: Context) = File(dir(c), "clip-labels.bin")
    fun ready(c: Context) = vision(c).exists() && text(c).exists() && tokenizer(c).exists()
    fun allFiles(c: Context) = listOf(vision(c), text(c), tokenizer(c), labelCache(c)) + OLD.map { File(dir(c), it) }

    /** Removes the old llama.cpp vision models (frees up to ~1.5 GB). */
    fun deleteUnused(c: Context): Long {
        var bytes = 0L
        OLD.flatMap { listOf(File(dir(c), it), File(dir(c), "$it.part")) }.forEach { if (it.exists()) { bytes += it.length(); it.delete() } }
        return bytes / 1_000_000
    }
}

/**
 * Looks at the picture itself. CLIP compares the photo with ~100 written descriptions in one pass (~0.2 s),
 * so it recognizes a selfie, a gorilla or a plate of rice even when there is no text at all.
 * The same image vector is stored so you can later SEARCH photos by describing them.
 */
object Vision {
    @Volatile var lastError: String = ""
    @Volatile private var firstError: String = ""      // the FIRST failure is the informative one (later ones are just echoes)
    @Volatile private var initFailed = false           // native library / class could not start: stop retrying for every picture
    private var nativeLoaded = false
    private val lock = Any()
    private var refs = 0
    private var env: OrtEnvironment? = null
    private var visionSession: OrtSession? = null
    private var textSession: OrtSession? = null
    private var tokenizer: ClipTokenizer? = null
    private var labelVecs: Array<FloatArray>? = null

    fun status(ctx: Context): String = when {
        !Config.vision(ctx) -> "OFF (switch is off)"
        !VisionStore.ready(ctx) -> "waiting: model not downloaded yet"
        !Guard.enabled(ctx, "clip") -> "SWITCHED OFF after a crash: tap Re-enable AI"
        lastError.isNotBlank() -> "ready, but: $lastError"
        else -> "ready ✓ (loads on the first picture)"
    }

    fun available(ctx: Context) = Config.vision(ctx) && VisionStore.ready(ctx) && Guard.enabled(ctx, "clip")
    fun reset() { lastError = ""; firstError = ""; initFailed = false }

    private fun describe(e: Throwable): String {
        var s = "${e::class.java.simpleName}: ${e.message?.take(140)}"
        var c = e.cause; var n = 0
        while (c != null && n < 2) { s += " <- ${c::class.java.simpleName}: ${c.message?.take(140)}"; c = c.cause; n++ }
        return s
    }

    private fun fail(e: Throwable): Nothing? {
        val msg = describe(e)
        if (firstError.isBlank()) firstError = msg
        lastError = firstError
        if (e is LinkageError || e.cause is LinkageError || e is ExceptionInInitializerError) initFailed = true
        return null
    }

    /** Load the native libraries ourselves first, so a failure gives the real reason (not just NoClassDefFoundError). */
    private fun loadNative() {
        if (nativeLoaded) return
        try { System.loadLibrary("onnxruntime") } catch (e: Throwable) { throw IllegalStateException("cannot load libonnxruntime.so: ${e.message}", e) }
        try { System.loadLibrary("onnxruntime4j_jni") } catch (e: Throwable) { throw IllegalStateException("cannot load libonnxruntime4j_jni.so: ${e.message}", e) }
        nativeLoaded = true
    }

    /** Keep the models in memory while someone is using them. */
    fun acquire() = synchronized(lock) { refs++ }
    fun release() = synchronized(lock) { refs = max(0, refs - 1); if (refs == 0) closeSessions() }
    fun close() = synchronized(lock) { if (refs == 0) closeSessions() }

    private fun closeSessions() {
        try { visionSession?.close() } catch (_: Exception) {}
        try { textSession?.close() } catch (_: Exception) {}
        visionSession = null; textSession = null; tokenizer = null; labelVecs = null
    }

    private fun ensure(ctx: Context) = synchronized(lock) {
        if (visionSession != null && textSession != null && tokenizer != null && labelVecs != null) return@synchronized
        loadNative()
        val e = env ?: OrtEnvironment.getEnvironment().also { env = it }
        if (visionSession == null) visionSession = e.createSession(VisionStore.vision(ctx).absolutePath, OrtSession.SessionOptions().apply { setIntraOpNumThreads(3) })
        if (textSession == null) textSession = e.createSession(VisionStore.text(ctx).absolutePath, OrtSession.SessionOptions().apply { setIntraOpNumThreads(3) })
        if (tokenizer == null) tokenizer = ClipTokenizer(VisionStore.tokenizer(ctx).readText())
        if (labelVecs == null) labelVecs = loadOrBuildLabels(ctx)
    }

    private fun normalize(v: FloatArray): FloatArray {
        var s = 0.0; for (x in v) s += x * x
        val n = sqrt(s).toFloat().coerceAtLeast(1e-6f)
        return FloatArray(v.size) { v[it] / n }
    }
    private fun dot(a: FloatArray, b: FloatArray): Float { var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s }

    /** First 2-D float output that looks like an embedding (512 numbers per row). */
    @Suppress("UNCHECKED_CAST")
    private fun embeds(res: OrtSession.Result): Array<FloatArray>? {
        for (entry in res) {
            val v = entry.value.value
            if (v is Array<*> && v.isNotEmpty() && v[0] is FloatArray && (v[0] as FloatArray).size == 512) return v as Array<FloatArray>
        }
        return null
    }

    private fun encodeTexts(prompts: List<String>): Array<FloatArray> {
        val e = env!!; val ts = textSession!!; val tk = tokenizer!!
        val out = ArrayList<FloatArray>()
        for (chunk in prompts.chunked(24)) {
            val ids = chunk.map { tk.encode(it) }
            val len = ids.maxOf { it.size }
            val flat = LongArray(chunk.size * len); val mask = LongArray(chunk.size * len)
            ids.forEachIndexed { r, a -> a.forEachIndexed { c, id -> flat[r * len + c] = id.toLong(); mask[r * len + c] = 1L } }
            val shape = longArrayOf(chunk.size.toLong(), len.toLong())
            val tensors = HashMap<String, OnnxTensor>()
            for (name in ts.inputNames) {
                when {
                    name.contains("input_ids") -> tensors[name] = OnnxTensor.createTensor(e, LongBuffer.wrap(flat), shape)
                    name.contains("attention") -> tensors[name] = OnnxTensor.createTensor(e, LongBuffer.wrap(mask), shape)
                }
            }
            try {
                ts.run(tensors).use { res ->
                    val m = embeds(res) ?: throw IllegalStateException("text model gave no 512-d embedding")
                    m.forEach { out.add(normalize(it)) }
                }
            } finally { tensors.values.forEach { it.close() } }
        }
        return out.toTypedArray()
    }

    /** Text vectors of all labels are computed once and cached on disk. */
    private fun loadOrBuildLabels(ctx: Context): Array<FloatArray> {
        val f = VisionStore.labelCache(ctx); val n = ClipLabels.all.size
        try {
            if (f.exists() && f.length() == 8L + n * 512L * 4L) {
                DataInputStream(f.inputStream().buffered()).use { d ->
                    if (d.readInt() == ClipLabels.VERSION && d.readInt() == n) return Array(n) { FloatArray(512) { d.readFloat() } }
                }
            }
        } catch (_: Exception) {}
        val vecs = encodeTexts(ClipLabels.all.map { it.prompt })
        try {
            DataOutputStream(f.outputStream().buffered()).use { d ->
                d.writeInt(ClipLabels.VERSION); d.writeInt(n); vecs.forEach { v -> v.forEach { x -> d.writeFloat(x) } }
            }
        } catch (_: Exception) {}
        return vecs
    }

    private fun pixels(bmp: Bitmap): FloatArray {
        val ar = bmp.width.toFloat() / bmp.height
        // normal photos: centre crop (like CLIP was trained). Tall/wide screenshots: squash the WHOLE picture so nothing is cut off.
        val sq = if (ar in 0.75f..1.34f) {
            val s = minOf(bmp.width, bmp.height)
            Bitmap.createBitmap(bmp, (bmp.width - s) / 2, (bmp.height - s) / 2, s, s)
        } else bmp
        val scaled = Bitmap.createScaledBitmap(sq, 224, 224, true)
        val px = IntArray(224 * 224); scaled.getPixels(px, 0, 224, 0, 0, 224, 224)
        val mean = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f); val std = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)
        val out = FloatArray(3 * 224 * 224); val plane = 224 * 224
        for (i in px.indices) {
            val p = px[i]
            out[i] = (((p shr 16) and 255) / 255f - mean[0]) / std[0]
            out[plane + i] = (((p shr 8) and 255) / 255f - mean[1]) / std[1]
            out[2 * plane + i] = ((p and 255) / 255f - mean[2]) / std[2]
        }
        if (scaled !== sq) scaled.recycle()
        if (sq !== bmp) sq.recycle()
        return out
    }

    private fun encodeImage(bmp: Bitmap): FloatArray? {
        val e = env!!; val vs = visionSession!!
        val name = vs.inputNames.firstOrNull { it.contains("pixel") } ?: vs.inputNames.first()
        val t = OnnxTensor.createTensor(e, FloatBuffer.wrap(pixels(bmp)), longArrayOf(1, 3, 224, 224))
        try {
            val res = vs.run(mapOf(name to t))
            try { return embeds(res)?.get(0)?.let { normalize(it) } } finally { res.close() }
        } finally { t.close() }
    }

    /** Recognize one picture. Never throws; returns null if the visual AI is unavailable or fails. */
    suspend fun classifyBitmap(ctx: Context, bmp: Bitmap?): VisionResult? = withContext(Dispatchers.Default) {
        if (bmp == null || initFailed) return@withContext null
        try {
            Guard.run(ctx, "clip") {
                ensure(ctx)
                val emb = encodeImage(bmp) ?: return@run null
                val labels = labelVecs!!
                val logits = FloatArray(labels.size) { dot(emb, labels[it]) * 100f }
                val top = logits.max()
                val ex = FloatArray(logits.size) { exp(logits[it] - top) }
                val sum = ex.sum()
                val p = FloatArray(ex.size) { ex[it] / sum }
                val mass = HashMap<String, Float>()
                p.forEachIndexed { i, x -> val f = ClipLabels.all[i].folder; mass[f] = (mass[f] ?: 0f) + x }
                val ranked = mass.entries.sortedByDescending { it.value }
                val best = ranked.first()
                val order = p.indices.sortedByDescending { p[it] }
                val topLabels = order.take(3).map { ClipLabels.all[it] }
                val tags = topLabels.flatMap { it.tags }.distinct().take(8)
                val caption = "Looks like: " + topLabels.take(2).joinToString(", ") { it.tags.first() }
                lastError = ""
                if (best.key.isBlank() || best.value < 0.30f) VisionResult("", caption, tags, emptyList(), emb)
                else VisionResult(best.key, caption, tags,
                    ranked.drop(1).filter { it.key.isNotBlank() && it.value >= 0.20f }.take(1).map { it.key }, emb)
            }
        } catch (e: Throwable) {
            fail(e)
        }
    }

    suspend fun classifyUri(ctx: Context, uri: Uri): VisionResult? {
        val bmp = Extractors.decodeScaled(ctx, uri, 448) ?: return null
        return try { classifyBitmap(ctx, bmp) } finally { bmp.recycle() }
    }

    /** One tap from Setup: runs every step on its own and reports exactly which one fails. */
    suspend fun selfTest(ctx: Context): String = withContext(Dispatchers.Default) {
        val sb = StringBuilder()
        fun step(name: String, block: () -> String) {
            try { sb.appendLine("✓ $name: ${block()}") }
            catch (e: Throwable) { sb.appendLine("✗ $name: ${describe(e)}") }
        }
        initFailed = false
        step("files") { "picture model ${VisionStore.vision(ctx).length() / 1_000_000} MB, text model ${VisionStore.text(ctx).length() / 1_000_000} MB, vocabulary ${VisionStore.tokenizer(ctx).length() / 1000} KB" }
        Guard.run(ctx, "clip") {
            step("load libonnxruntime.so + JNI") { loadNative(); "ok" }
            step("ONNX Runtime start") { OrtEnvironment.getEnvironment().version }
            step("open models + descriptions") { ensure(ctx); "ok, ${ClipLabels.all.size} descriptions ready" }
            step("tokenizer") { tokenizer!!.encode("a photo of a dog").take(8).toString() }
            step("text encoder") { "vector of ${encodeTexts(listOf("a dog")).first().size} numbers" }
            step("picture encoder") {
                val b = Bitmap.createBitmap(224, 224, Bitmap.Config.ARGB_8888); b.eraseColor(Color.GRAY)
                val v = encodeImage(b); b.recycle(); "vector of ${v?.size} numbers"
            }
        }
        sb.toString()
    }

    /** For search: turn "a gorilla" into a vector comparable with stored picture vectors. */
    fun embedText(ctx: Context, query: String): FloatArray? = if (initFailed) null else try {
        Guard.run(ctx, "clip") { ensure(ctx); encodeTexts(listOf(query)).firstOrNull() }
    } catch (e: Throwable) { fail(e) }
}
