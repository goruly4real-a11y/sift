package app.sift.ai

import android.content.Context
import com.google.mediapipe.tasks.core.BaseOptions
import com.google.mediapipe.tasks.text.textembedder.TextEmbedder
import kotlin.math.sqrt

/** Uses assets/embedder.tflite if present (MediaPipe text embedder), else a hashed bag-of-words fallback. */
class Embedder(ctx: Context) {
    private val mp: TextEmbedder? = try {
        TextEmbedder.createFromOptions(ctx, TextEmbedder.TextEmbedderOptions.builder()
            .setBaseOptions(BaseOptions.builder().setModelAssetPath("embedder.tflite").build()).build())
    } catch (_: Exception) { null }

    fun embed(text: String): FloatArray {
        val v = mp?.embed(text)?.embeddingResult()?.embeddings()?.firstOrNull()?.floatEmbedding() ?: hashed(text)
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
    fun close() { mp?.close() }
}

fun cosine(a: FloatArray, b: FloatArray): Float {
    if (a.size != b.size) return 0f
    var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s
}
