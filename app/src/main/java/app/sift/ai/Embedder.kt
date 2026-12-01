package app.sift.ai

import android.content.Context
import app.sift.Guard
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.text.textembedder.TextEmbedder
import java.io.FileInputStream
import java.nio.channels.FileChannel
import kotlin.math.sqrt

/** Uses the downloaded embedder model if present and healthy, else a hashed bag-of-words fallback. */
class Embedder(private val ctx: Context) {
    private val mp: TextEmbedder? =
        if (!Guard.enabled(ctx, "embedder")) null
        else Guard.run(ctx, "embedder") {
            try {
                val f = ModelStore.embedderFile(ctx)
                val base = if (f.exists()) {
                    val ch = FileInputStream(f).channel
                    BaseOptions.builder().setModelAssetBuffer(ch.map(FileChannel.MapMode.READ_ONLY, 0, ch.size())).build()
                } else BaseOptions.builder().setModelAssetPath("embedder.tflite").build()
                TextEmbedder.createFromOptions(ctx, TextEmbedder.TextEmbedderOptions.builder().setBaseOptions(base).build())
            } catch (_: Exception) { null }
        }

    val isReal: Boolean get() = mp != null

    fun embed(text: String): FloatArray {
        val v = mp?.let { m ->
            Guard.run(ctx, "embedder") {
                try { m.embed(text).embeddingResult().embeddings().firstOrNull()?.floatEmbedding() } catch (_: Exception) { null }
            }
        } ?: hashed(text)
        return normalize(v)
    }

    private fun hashed(text: String): FloatArray {
        val v = FloatArray(256)
        Regex("[a-z0-9]+").findAll(text.lowercase()).forEach { v[(it.value.hashCode() and 0x7fffffff) % 256] += 1f }
        return v
    }
    private fun normalize(v: FloatArray): FloatArray {
        val n = sqrt(v.sumOf { (it * it).toDouble() }).toFloat().coerceAtLeast(1e-6f)
        return FloatArray(v.size) { v[it] / n }
    }
    fun close() { try { mp?.close() } catch (_: Exception) {} }
}

fun cosine(a: FloatArray, b: FloatArray): Float {
    if (a.size != b.size) return 0f
    var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s
}
