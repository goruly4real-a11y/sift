package app.sift.ai

import android.content.Context
import app.sift.Config
import app.sift.extract.SherpaTranscriber
import app.sift.extract.SpeechModel
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import java.io.File
import java.io.FileOutputStream
import java.io.IOException
import java.net.HttpURLConnection
import java.net.URL

/** Resumable downloader: if the connection drops, tap again and it continues where it stopped. */
object Downloader {
    suspend fun fetch(url: String, dest: File, label: String, onStatus: (String) -> Unit): Boolean = withContext(Dispatchers.IO) {
        try {
            dest.parentFile?.mkdirs()
            val part = File(dest.path + ".part")
            repeat(3) {
                val have = if (part.exists()) part.length() else 0L
                val c = URL(url).openConnection() as HttpURLConnection
                c.connectTimeout = 20_000; c.readTimeout = 30_000; c.instanceFollowRedirects = true
                if (have > 0) c.setRequestProperty("Range", "bytes=$have-")
                val code = c.responseCode
                if (code == 416) { c.disconnect(); return@withContext part.renameTo(dest) }   // already complete
                if (code != 200 && code != 206) { c.disconnect(); return@withContext false }
                val append = code == 206
                var done = if (append) have else 0L
                val total = done + c.contentLengthLong
                try {
                    FileOutputStream(part, append).use { out ->
                        c.inputStream.use { inp ->
                            val buf = ByteArray(1 shl 16); var last = 0L
                            while (true) {
                                ensureActive()
                                val n = inp.read(buf); if (n < 0) break
                                out.write(buf, 0, n); done += n
                                if (done - last > 3_000_000) { last = done; onStatus("$label… ${done / 1_000_000} / ${total / 1_000_000} MB") }
                            }
                        }
                    }
                    c.disconnect()
                    return@withContext part.renameTo(dest)
                } catch (_: IOException) { c.disconnect() }   // retry, resuming from the partial file
            }
            false
        } catch (_: Exception) { false }
    }
}

/** Everything the app needs, downloaded once from inside the app (onboarding will call downloadAll later). */
object Models {
    const val LLM_URL = "https://huggingface.co/litert-community/Qwen2.5-0.5B-Instruct/resolve/main/Qwen2.5-0.5B-Instruct_multi-prefill-seq_q8_ekv1280.task"
    const val EMBEDDER_URL = "https://storage.googleapis.com/mediapipe-models/text_embedder/universal_sentence_encoder/float32/latest/universal_sentence_encoder.tflite"

    fun embedderReady(ctx: Context) = ModelStore.embedderFile(ctx).exists()

    private fun mb(f: File) = if (f.exists()) f.length() / 1_000_000 else 0L
    private fun dirMb(d: File) = if (d.exists()) d.walkTopDown().filter { it.isFile }.sumOf { it.length() } / 1_000_000 else 0L
    fun sizesLabel(ctx: Context) = "AI ${mb(ModelStore.llmFile(ctx))} MB · search ${mb(ModelStore.embedderFile(ctx))} MB · speech ${dirMb(SpeechModel.dir(ctx))} MB · vision ${VisionStore.allFiles(ctx).sumOf { mb(it) }} MB"

    /** Deletes every downloaded model (and half-finished downloads). Your library is untouched. Returns MB freed. */
    suspend fun deleteAll(ctx: Context): Long = withContext(Dispatchers.IO) {
        LlmHub.unload(); SherpaTranscriber.release(); Vision.close()
        var bytes = 0L
        val llm = ModelStore.llmFile(ctx); val emb = ModelStore.embedderFile(ctx)
        listOf(llm, File(llm.path + ".part"), emb, File(emb.path + ".part")).forEach { if (it.exists()) { bytes += it.length(); it.delete() } }
        VisionStore.allFiles(ctx).flatMap { listOf(it, File(it.path + ".part")) }.forEach { if (it.exists()) { bytes += it.length(); it.delete() } }
        val asr = SpeechModel.dir(ctx)
        if (asr.exists()) { bytes += asr.walkTopDown().filter { it.isFile }.sumOf { it.length() }; asr.deleteRecursively() }
        bytes / 1_000_000
    }

    suspend fun downloadAll(ctx: Context, onStatus: (String) -> Unit): Boolean {
        var ok = true
        if (!embedderReady(ctx)) ok = ok && Downloader.fetch(EMBEDDER_URL, ModelStore.embedderFile(ctx), "Search model", onStatus)
        if (ok && !ModelStore.llmReady(ctx)) ok = Downloader.fetch(LLM_URL, ModelStore.llmFile(ctx), "AI model", onStatus)
        if (ok && !SpeechModel.ready(ctx)) ok = SpeechModel.download(ctx, onStatus)
        if (ok && Config.vision(ctx) && !VisionStore.wantedReady(ctx)) {
            val sp = VisionStore.wanted(ctx)
            ok = Downloader.fetch(sp.tokenizerUrl, VisionStore.tokenizer(ctx, sp), "Visual AI: vocabulary", onStatus) &&
                Downloader.fetch(sp.textUrl, VisionStore.text(ctx, sp), "Visual AI: text model (${sp.label})", onStatus) &&
                Downloader.fetch(sp.visionUrl, VisionStore.vision(ctx, sp), "Visual AI: picture model (${sp.label})", onStatus)
        }
        if (ok && Config.vision(ctx) && VisionStore.ready(ctx) && !Vision.vocabReady(ctx)) Vision.buildVocab(ctx, onStatus)
        return ok
    }
}
