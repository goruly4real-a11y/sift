package app.sift.ai

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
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
import java.nio.ByteBuffer
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.sqrt

data class VisionResult(
    val folder: String, val caption: String, val tags: List<String>, val also: List<String> = emptyList(),
    val embedding: FloatArray? = null, val masses: Map<String, Float> = emptyMap(),
    val vocabFull: FloatArray? = null, val vocabCenter: FloatArray? = null, val facts: List<String> = emptyList(),
    val conf: Float = 0f, val alts: List<Pair<String, Float>> = emptyList()
)

/** One CLIP-style model: where to get it and how its pictures must be prepared. */
class ClipSpec(val id: Int, val prefix: String, val base: String, val size: Int, val mean: FloatArray, val std: FloatArray, val label: String) {
    val visionUrl get() = "$base/onnx/vision_model_quantized.onnx"
    val textUrl get() = "$base/onnx/text_model_quantized.onnx"
    val tokenizerUrl get() = "$base/tokenizer.json"
}

object VisionStore {
    /** OpenAI CLIP ViT-B/32 (8-bit), ~63% ImageNet zero-shot. The first visual model of the app. */
    val STANDARD = ClipSpec(1, "clip", "https://huggingface.co/Xenova/clip-vit-base-patch32/resolve/main", 224,
        floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f), floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f), "CLIP B/32")
    /** Apple MobileCLIP-S2 (8-bit), ~74% ImageNet zero-shot with a smaller picture model. Pictures are fed as plain 0..1 values. */
    val BETTER = ClipSpec(2, "mclip", "https://huggingface.co/Xenova/mobileclip_s2/resolve/main", 256,
        floatArrayOf(0f, 0f, 0f), floatArrayOf(1f, 1f, 1f), "MobileCLIP-S2")

    private val OLD = listOf("vision-qwen3vl.gguf", "vision-qwen3vl-mmproj.gguf", "vision-smolvlm.gguf", "vision-smolvlm-mmproj.gguf",
        "vision-smolvlm256.gguf", "vision-smolvlm256-mmproj.gguf")   // earlier experiments that never worked on this phone
    private fun dir(c: Context) = c.getExternalFilesDir(null)

    fun wanted(c: Context) = if (Config.clipModel(c) == "clip32") STANDARD else BETTER
    private fun other(s: ClipSpec) = if (s === STANDARD) BETTER else STANDARD

    fun vision(c: Context, s: ClipSpec = spec(c)) = File(dir(c), "${s.prefix}-vision.onnx")
    fun text(c: Context, s: ClipSpec = spec(c)) = File(dir(c), "${s.prefix}-text.onnx")
    fun tokenizer(c: Context, s: ClipSpec = spec(c)) = File(dir(c), "${s.prefix}-tokenizer.json")
    fun labelCache(c: Context, s: ClipSpec = spec(c)) = File(dir(c), "${s.prefix}-labels.bin")
    fun vocabCache(c: Context, s: ClipSpec = spec(c)) = File(dir(c), "${s.prefix}-vocab.bin")
    fun statsFile(c: Context, s: ClipSpec = spec(c)) = File(dir(c), "${s.prefix}-vstats.bin")

    private fun has(c: Context, s: ClipSpec) = vision(c, s).exists() && text(c, s).exists() && tokenizer(c, s).exists()
    fun wantedReady(c: Context) = has(c, wanted(c))

    /** The model actually used: the one you picked, or the other one if that is the only one installed. */
    fun spec(c: Context): ClipSpec { val w = wanted(c); return if (has(c, w)) w else if (has(c, other(w))) other(w) else w }
    fun ready(c: Context) = has(c, spec(c))

    fun allFiles(c: Context) = listOf(STANDARD, BETTER).flatMap { listOf(vision(c, it), text(c, it), tokenizer(c, it), labelCache(c, it), vocabCache(c, it), statsFile(c, it)) } +
        OLD.map { File(dir(c), it) }

    /** Frees old experiment files, and the model you are not using once the one you picked is installed. */
    fun deleteUnused(c: Context): Long {
        val victims = ArrayList<File>(OLD.flatMap { listOf(File(dir(c), it), File(dir(c), "$it.part")) })
        if (wantedReady(c)) { val o = other(wanted(c)); victims += listOf(vision(c, o), text(c, o), tokenizer(c, o), labelCache(c, o), vocabCache(c, o), statsFile(c, o)) }
        var bytes = 0L
        victims.forEach { if (it.exists()) { bytes += it.length(); it.delete() } }
        return bytes / 1_000_000
    }
}

/**
 * Looks at the picture itself. CLIP compares the photo with ~100 written descriptions in one pass (~0.2 s),
 * so it recognizes a selfie, a gorilla or a plate of rice even when there is no text at all.
 * Every picture's vector is stored (search by description) and your hand-made corrections refine future decisions.
 */
object Vision {
    @Volatile var lastError: String = ""
    @Volatile private var firstError: String = ""
    @Volatile private var initFailed = false
    private var nativeLoaded = false
    private val lock = Any()
    private var refs = 0
    private var env: OrtEnvironment? = null
    private var visionSession: OrtSession? = null
    private var textSession: OrtSession? = null
    private var tokenizer: ClipTokenizer? = null
    private var labelVecs: Array<FloatArray>? = null
    private var loadedSpec: ClipSpec? = null
    private var vocab: Array<FloatArray>? = null
    @Volatile var vocabStatus: String = ""
    private var appCtx: Context? = null
    private var vMean: FloatArray? = null
    private var vM2: FloatArray? = null
    private var vCount = 0
    private var vDirty = 0
    private var vSpec: ClipSpec? = null

    fun status(ctx: Context): String {
        val sp = VisionStore.spec(ctx)
        val note = if (!VisionStore.wantedReady(ctx) && VisionStore.ready(ctx)) " (using ${sp.label}; tap Download AI models to get ${VisionStore.wanted(ctx).label})" else ""
        return when {
            !Config.vision(ctx) -> "OFF (switch is off)"
            !VisionStore.ready(ctx) -> "waiting: model not downloaded yet"
            !Guard.enabled(ctx, "clip") -> "SWITCHED OFF after a crash: tap Re-enable AI"
            lastError.isNotBlank() -> "ready, but: $lastError"
            else -> "ready ✓ ${sp.label}$note" + (if (vocabStatus.isNotBlank()) "\n$vocabStatus" else if (!vocabReady(ctx)) "\n(tag vocabulary not built yet: it builds once, in the background)" else "")
        }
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

    private fun loadNative() {
        if (nativeLoaded) return
        try { System.loadLibrary("onnxruntime") } catch (e: Throwable) { throw IllegalStateException("cannot load libonnxruntime.so: ${e.message}", e) }
        try { System.loadLibrary("onnxruntime4j_jni") } catch (e: Throwable) { throw IllegalStateException("cannot load libonnxruntime4j_jni.so: ${e.message}", e) }
        nativeLoaded = true
    }

    fun acquire() = synchronized(lock) { refs++ }
    fun release() = synchronized(lock) { refs = max(0, refs - 1); if (refs == 0) closeSessions() }
    fun close() = synchronized(lock) { if (refs == 0) closeSessions() }

    private fun closeSessions() {
        try { visionSession?.close() } catch (_: Exception) {}
        try { textSession?.close() } catch (_: Exception) {}
        saveStats()
        visionSession = null; textSession = null; tokenizer = null; labelVecs = null; loadedSpec = null; vocab = null
    }

    private fun ensure(ctx: Context) = synchronized(lock) {
        val spec = VisionStore.spec(ctx)
        if (loadedSpec != null && loadedSpec !== spec) closeSessions()      // you switched models
        if (visionSession != null && textSession != null && tokenizer != null && labelVecs != null) return@synchronized
        loadNative()
        val e = env ?: OrtEnvironment.getEnvironment().also { env = it }
        if (visionSession == null) visionSession = e.createSession(VisionStore.vision(ctx, spec).absolutePath, OrtSession.SessionOptions().apply { setIntraOpNumThreads(3) })
        if (textSession == null) textSession = e.createSession(VisionStore.text(ctx, spec).absolutePath, OrtSession.SessionOptions().apply { setIntraOpNumThreads(3) })
        if (tokenizer == null) tokenizer = ClipTokenizer(VisionStore.tokenizer(ctx, spec).readText())
        loadedSpec = spec
        if (labelVecs == null) labelVecs = loadOrBuildLabels(ctx, spec)
        appCtx = ctx.applicationContext
        if (vocab == null) vocab = readVocab(spec)
        loadStats(spec)
    }

    // ---------- vectors stored in the database carry the model id, so vectors of different models are never compared
    fun pack(ctx: Context, v: FloatArray): ByteArray {
        val b = ByteBuffer.allocate(4 + v.size * 4)
        b.putInt(VisionStore.spec(ctx).id); v.forEach { b.putFloat(it) }
        return b.array()
    }

    fun unpack(ctx: Context, bytes: ByteArray): FloatArray? {
        val id: Int; val off: Int
        if (bytes.size == 2048) { id = 1; off = 0 }                       // older vectors: plain floats, made by the first model
        else if (bytes.size == 2052) { id = ByteBuffer.wrap(bytes).getInt(); off = 4 }
        else return null
        if (id != VisionStore.spec(ctx).id) return null
        val b = ByteBuffer.wrap(bytes, off, bytes.size - off)
        return FloatArray(512) { b.getFloat() }
    }

    private fun normalize(v: FloatArray): FloatArray {
        var s = 0.0; for (x in v) s += x * x
        val n = sqrt(s).toFloat().coerceAtLeast(1e-6f)
        return FloatArray(v.size) { v[it] / n }
    }
    private fun dot(a: FloatArray, b: FloatArray): Float { var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s }

    @Suppress("UNCHECKED_CAST")
    private fun embeds(res: OrtSession.Result): Array<FloatArray>? {
        for (entry in res) {
            val v = entry.value.value
            if (v is Array<*> && v.isNotEmpty() && v[0] is FloatArray && (v[0] as FloatArray).size == 512) return v as Array<FloatArray>
        }
        return null
    }

    /** Some exports need every text padded to a fixed length (e.g. 77); others accept any length. */
    private fun textFixedLen(ts: OrtSession): Int? = try {
        val nm = ts.inputNames.firstOrNull { it.contains("input_ids") }
        val shape = nm?.let { (ts.inputInfo[it]?.info as? TensorInfo)?.shape }
        if (shape != null && shape.size >= 2 && shape[1] > 0) shape[1].toInt() else null
    } catch (_: Exception) { null }

    private fun encodeTexts(prompts: List<String>): Array<FloatArray> {
        val e = env!!; val ts = textSession!!; val tk = tokenizer!!
        val fixed = textFixedLen(ts)
        val out = ArrayList<FloatArray>()
        for (chunk in prompts.chunked(16)) {
            val ids = chunk.map { tk.encode(it, fixed ?: 77) }
            val len = fixed ?: ids.maxOf { it.size }
            val flat = LongArray(chunk.size * len); val mask = LongArray(chunk.size * len)
            ids.forEachIndexed { r, a -> a.forEachIndexed { c, id -> if (c < len) { flat[r * len + c] = id.toLong(); mask[r * len + c] = 1L } } }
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
                    val m = embeds(res) ?: throw IllegalStateException("text model gave no 512-number embedding")
                    m.forEach { out.add(normalize(it)) }
                }
            } finally { tensors.values.forEach { it.close() } }
        }
        return out.toTypedArray()
    }

    private fun loadOrBuildLabels(ctx: Context, spec: ClipSpec): Array<FloatArray> {
        val f = VisionStore.labelCache(ctx, spec); val n = ClipLabels.all.size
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

    private fun pixels(b: Bitmap, spec: ClipSpec): FloatArray {
        val n = spec.size
        val scaled = Bitmap.createScaledBitmap(b, n, n, true)
        val px = IntArray(n * n); scaled.getPixels(px, 0, n, 0, 0, n, n)
        val out = FloatArray(3 * n * n); val plane = n * n
        for (i in px.indices) {
            val p = px[i]
            out[i] = (((p shr 16) and 255) / 255f - spec.mean[0]) / spec.std[0]
            out[plane + i] = (((p shr 8) and 255) / 255f - spec.mean[1]) / spec.std[1]
            out[2 * plane + i] = ((p and 255) / 255f - spec.mean[2]) / spec.std[2]
        }
        if (scaled !== b) scaled.recycle()
        return out
    }

    /** Tall/wide screenshots are looked at twice (the WHOLE picture, and the centre) and the two vectors are averaged. */
    private fun encodeImage(bmp: Bitmap): FloatArray? {
        val spec = loadedSpec!!; val e = env!!; val vs = visionSession!!
        val name = vs.inputNames.firstOrNull { it.contains("pixel") } ?: vs.inputNames.first()
        val ar = bmp.width.toFloat() / bmp.height
        val s = minOf(bmp.width, bmp.height)
        val crop = Bitmap.createBitmap(bmp, (bmp.width - s) / 2, (bmp.height - s) / 2, s, s)
        val views = if (ar in 0.75f..1.34f) listOf(crop) else listOf(bmp, crop)
        val sum = FloatArray(512); var n = 0
        try {
            for (v in views) {
                val t = OnnxTensor.createTensor(e, FloatBuffer.wrap(pixels(v, spec)), longArrayOf(1, 3, spec.size.toLong(), spec.size.toLong()))
                try {
                    val res = vs.run(mapOf(name to t))
                    try { embeds(res)?.get(0)?.let { x -> val nx = normalize(x); for (i in 0 until 512) sum[i] += nx[i]; n++ } } finally { res.close() }
                } finally { t.close() }
            }
        } finally { if (crop !== bmp) crop.recycle() }
        return if (n == 0) null else normalize(sum)
    }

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
                // the same picture scored against ~600 everyday concepts: once as a whole, once looking only at the middle
                val voc = vocab
                var vFull: FloatArray? = null; var vCenter: FloatArray? = null
                if (voc != null) {
                    vFull = FloatArray(voc.size) { dot(emb, voc[it]) * 100f }
                    encodeCenter(bmp)?.let { ce -> vCenter = FloatArray(voc.size) { dot(ce, voc[it]) * 100f } }
                }
                val fx = facts(bmp)
                val alts = ranked.drop(1).filter { it.key.isNotBlank() }.take(3).map { it.key to it.value }
                if (best.key.isBlank() || best.value < 0.30f) VisionResult("", caption, tags, emptyList(), emb, mass, vFull, vCenter, fx, best.value, alts)
                else VisionResult(best.key, caption, tags,
                    ranked.drop(1).filter { it.key.isNotBlank() && it.value >= 0.20f }.take(1).map { it.key }, emb, mass, vFull, vCenter, fx, best.value, alts)
            }
        } catch (e: Throwable) { fail(e) }
    }

    suspend fun classifyUri(ctx: Context, uri: Uri): VisionResult? {
        val bmp = Extractors.decodeScaled(ctx, uri, 512) ?: return null
        return try { classifyBitmap(ctx, bmp) } finally { bmp.recycle() }
    }

    /**
     * Learn from you: pictures you filed by hand are remembered (their vectors + the folder you chose).
     * A new picture that looks very much like some of them is pulled towards those folders (a training-free "cache model").
     */
    fun refine(r: VisionResult, lessons: List<Pair<String, FloatArray>>): VisionResult {
        val emb = r.embedding ?: return r
        if (lessons.isEmpty()) return r
        val sims = lessons.map { cosine(emb, it.second) }
        val knn = HashMap<String, Float>()
        sims.indices.sortedByDescending { sims[it] }.take(7).forEach { i ->
            val s = sims[i]
            if (s >= 0.78f) knn[lessons[i].first] = (knn[lessons[i].first] ?: 0f) + (s - 0.78f) / 0.22f
        }
        if (knn.isEmpty()) return r
        val best = knn.maxByOrNull { it.value }!!
        fun score(f: String) = (r.masses[f] ?: 0f) + 1.5f * (knn[f] ?: 0f)
        if (best.key != r.folder && score(best.key) > (if (r.folder.isBlank()) 0f else score(r.folder)))
            return r.copy(folder = best.key, also = listOfNotNull(r.folder.takeIf { it.isNotBlank() }),
                conf = minOf(1f, 0.5f + 0.3f * best.value),                      // your earlier choices disagree with the model: medium confidence
                alts = (listOfNotNull(r.folder.takeIf { it.isNotBlank() }?.let { it to r.conf }) + r.alts).take(3))
        val agree = knn[r.folder] ?: 0f                                            // your earlier choices agree: more confident
        return if (agree > 0f) r.copy(conf = minOf(1f, r.conf + 0.25f * agree)) else r
    }

    /** One tap from Setup: runs every step on its own and reports exactly which one fails. */
    suspend fun selfTest(ctx: Context): String = withContext(Dispatchers.Default) {
        val sb = StringBuilder()
        fun step(name: String, block: () -> String) {
            try { sb.appendLine("✓ $name: ${block()}") }
            catch (e: Throwable) { sb.appendLine("✗ $name: ${describe(e)}") }
        }
        initFailed = false
        val sp = VisionStore.spec(ctx)
        step("model") { "${sp.label}, picture ${VisionStore.vision(ctx).length() / 1_000_000} MB, text ${VisionStore.text(ctx).length() / 1_000_000} MB, vocabulary ${VisionStore.tokenizer(ctx).length() / 1000} KB" }
        Guard.run(ctx, "clip") {
            step("load libonnxruntime.so + JNI") { loadNative(); "ok" }
            step("ONNX Runtime start") { OrtEnvironment.getEnvironment().version }
            step("open models + descriptions") { ensure(ctx); "ok, ${ClipLabels.all.size} descriptions ready" }
            step("tokenizer") { tokenizer!!.encode("a photo of a dog").take(8).toString() }
            step("text encoder") { "vector of ${encodeTexts(listOf("a dog")).first().size} numbers" }
            step("tag vocabulary") { if (vocabReady(ctx)) "ready, ${ClipVocab.size} concepts" else "not built yet (builds once in the background)" }
            step("picture encoder") {
                val b = Bitmap.createBitmap(224, 224, Bitmap.Config.ARGB_8888); b.eraseColor(Color.GRAY)
                val v = encodeImage(b); b.recycle(); "vector of ${v?.size} numbers"
            }
        }
        sb.toString()
    }

    fun vocabReady(ctx: Context): Boolean = VisionStore.vocabCache(ctx).let { it.exists() && it.length() == 8L + ClipVocab.size * 512L * 4L }

    private fun readVocab(spec: ClipSpec): Array<FloatArray>? {
        val ctx = appCtx ?: return null
        val f = VisionStore.vocabCache(ctx, spec); val n = ClipVocab.size
        return try {
            if (f.exists() && f.length() == 8L + n * 512L * 4L) DataInputStream(f.inputStream().buffered()).use { d ->
                if (d.readInt() == ClipVocab.VERSION && d.readInt() == n) Array(n) { FloatArray(512) { d.readFloat() } } else null
            } else null
        } catch (_: Exception) { null }
    }

    /** One time: turns every vocabulary word into a vector (minutes on a phone), then it is cached. */
    suspend fun buildVocab(ctx: Context, onStatus: (String) -> Unit): Boolean = withContext(Dispatchers.Default) {
        if (initFailed) return@withContext false
        try {
            Guard.run(ctx, "clip") {
                ensure(ctx)
                if (vocab != null) return@run true
                val prompts = ClipVocab.entries.map { it.prompt }
                val out = ArrayList<FloatArray>()
                for ((i, chunk) in prompts.chunked(16).withIndex()) {
                    out += encodeTexts(chunk).toList()
                    val msg = "Learning the visual vocabulary (one time)… ${minOf((i + 1) * 16, prompts.size)} / ${prompts.size}"
                    vocabStatus = msg; onStatus(msg)
                }
                try {
                    DataOutputStream(VisionStore.vocabCache(ctx).outputStream().buffered()).use { d ->
                        d.writeInt(ClipVocab.VERSION); d.writeInt(out.size); out.forEach { v -> v.forEach { x -> d.writeFloat(x) } }
                    }
                } catch (_: Exception) {}
                vocab = out.toTypedArray(); vocabStatus = ""
                true
            }
        } catch (e: Throwable) { vocabStatus = ""; fail(e); false }
    }

    // ---- how unusual is each concept for THIS picture compared with your whole library (running mean / variance)
    private fun loadStats(spec: ClipSpec) {
        val ctx = appCtx ?: return
        if (vSpec === spec && vMean != null) return
        vSpec = spec; vMean = null; vM2 = null; vCount = 0
        val f = VisionStore.statsFile(ctx, spec); val n = ClipVocab.size
        try {
            if (f.exists() && f.length() == 4L + 2L * n * 4L) DataInputStream(f.inputStream().buffered()).use { d ->
                val c = d.readInt(); val m = FloatArray(n) { d.readFloat() }; val s2 = FloatArray(n) { d.readFloat() }
                vCount = c; vMean = m; vM2 = s2
            }
        } catch (_: Exception) {}
    }

    private fun saveStats() {
        val ctx = appCtx ?: return; val sp = vSpec ?: return; val m = vMean ?: return; val s2 = vM2 ?: return
        try {
            DataOutputStream(VisionStore.statsFile(ctx, sp).outputStream().buffered()).use { d ->
                d.writeInt(vCount); m.forEach { d.writeFloat(it) }; s2.forEach { d.writeFloat(it) }
            }
        } catch (_: Exception) {}
        vDirty = 0
    }

    fun distinctiveness(x: FloatArray): FloatArray? {
        val m = vMean; val s2 = vM2
        if (m == null || s2 == null || vCount < 30 || m.size != x.size) return null
        return FloatArray(x.size) { i -> (x[i] - m[i]) / sqrt(s2[i] / (vCount - 1) + 1e-3f) }
    }

    fun record(x: FloatArray) = synchronized(lock) {
        if (vMean == null || vMean!!.size != x.size) { vMean = FloatArray(x.size); vM2 = FloatArray(x.size); vCount = 0 }
        val m = vMean!!; val s2 = vM2!!
        vCount++
        for (i in x.indices) { val d = x[i] - m[i]; m[i] += d / vCount; s2[i] += d * (x[i] - m[i]) }
        vDirty++
        if (vDirty >= 25) saveStats()
    }

    private fun encodeOne(b: Bitmap): FloatArray? {
        val spec = loadedSpec!!; val e = env!!; val vs = visionSession!!
        val name = vs.inputNames.firstOrNull { it.contains("pixel") } ?: vs.inputNames.first()
        val t = OnnxTensor.createTensor(e, FloatBuffer.wrap(pixels(b, spec)), longArrayOf(1, 3, spec.size.toLong(), spec.size.toLong()))
        try {
            val res = vs.run(mapOf(name to t))
            try { return embeds(res)?.get(0)?.let { normalize(it) } } finally { res.close() }
        } finally { t.close() }
    }

    /** The middle 60% of the picture: what the photographer was pointing at. */
    private fun encodeCenter(bmp: Bitmap): FloatArray? {
        val s = (minOf(bmp.width, bmp.height) * 0.6f).toInt().coerceAtLeast(16)
        val c = Bitmap.createBitmap(bmp, (bmp.width - s) / 2, (bmp.height - s) / 2, s, s)
        return try { encodeOne(c) } finally { if (c !== bmp) c.recycle() }
    }

    /** Dominant colours, lightness and shape of the picture. */
    private fun facts(bmp: Bitmap): List<String> {
        val sm = Bitmap.createScaledBitmap(bmp, 24, 24, true)
        val px = IntArray(576); sm.getPixels(px, 0, 24, 0, 0, 24, 24); if (sm !== bmp) sm.recycle()
        val counts = HashMap<String, Int>(); var lum = 0.0
        val hsv = FloatArray(3)
        for (p in px) {
            val r = (p shr 16) and 255; val g = (p shr 8) and 255; val b = p and 255
            lum += 0.299 * r + 0.587 * g + 0.114 * b
            Color.RGBToHSV(r, g, b, hsv)
            val name = when {
                hsv[2] < 0.15f -> "black"
                hsv[1] < 0.12f -> if (hsv[2] > 0.85f) "white" else "gray"
                hsv[0] < 15f || hsv[0] >= 345f -> "red"
                hsv[0] < 40f -> if (hsv[2] < 0.55f) "brown" else "orange"
                hsv[0] < 70f -> "yellow"
                hsv[0] < 165f -> "green"
                hsv[0] < 200f -> "teal"
                hsv[0] < 260f -> "blue"
                hsv[0] < 290f -> "purple"
                else -> "pink"
            }
            counts[name] = (counts[name] ?: 0) + 1
        }
        val out = ArrayList<String>()
        counts.entries.sortedByDescending { it.value }.filter { it.value >= 58 }.take(3).forEach { out += "${it.key} tones"; out += it.key }
        val avg = lum / px.size
        out += if (avg < 70) "dark image" else if (avg > 185) "bright image" else "balanced lighting"
        val ar = bmp.width.toFloat() / bmp.height
        out += if (ar < 0.7f) "tall format" else if (ar > 1.4f) "wide format" else "square-ish format"
        return out
    }

    private var labelMem: Array<FloatArray>? = null
    private var labelMemSpec = 0

    private fun cachedLabelVecs(ctx: Context): Array<FloatArray>? {
        val spec = VisionStore.spec(ctx)
        labelMem?.let { if (labelMemSpec == spec.id) return it }
        val f = VisionStore.labelCache(ctx, spec); val n = ClipLabels.all.size
        val loaded: Array<FloatArray>? = try {
            if (f.exists() && f.length() == 8L + n * 512L * 4L) DataInputStream(f.inputStream().buffered()).use { d ->
                if (d.readInt() == ClipLabels.VERSION && d.readInt() == n) Array(n) { FloatArray(512) { d.readFloat() } } else null
            } else null
        } catch (_: Exception) { null }
        if (loaded != null) { labelMem = loaded; labelMemSpec = spec.id }
        return loaded
    }

    /** Folder probabilities of the plain visual AI, computed from a stored picture fingerprint. */
    fun zeroShotMasses(ctx: Context, emb: FloatArray): Map<String, Float>? {
        val labels = cachedLabelVecs(ctx) ?: return null
        val logits = FloatArray(labels.size) { dot(emb, labels[it]) * 100f }
        val top = logits.max()
        val ex = FloatArray(logits.size) { exp(logits[it] - top) }
        val sum = ex.sum()
        val mass = HashMap<String, Float>()
        for (i in ex.indices) { val f = ClipLabels.all[i].folder; if (f.isNotBlank()) mass[f] = (mass[f] ?: 0f) + ex[i] / sum }
        return mass
    }

    fun cachedVocab(ctx: Context): Array<FloatArray>? = synchronized(lock) {
        appCtx = ctx.applicationContext
        val spec = VisionStore.spec(ctx)
        loadStats(spec)
        vocab ?: readVocab(spec)
    }

    fun embedText(ctx: Context, query: String): FloatArray? = if (initFailed) null else try {
        Guard.run(ctx, "clip") { ensure(ctx); encodeTexts(listOf(query)).firstOrNull() }
    } catch (e: Throwable) { fail(e) }
}
