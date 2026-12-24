package app.sift.ai

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln

/**
 * Trains on the pictures you filed by hand. It starts from the zero-shot guess (so with no answers it changes nothing)
 * and learns a correction on top of the picture fingerprint, per folder. Training takes about a second on a phone.
 */
object Learner {
    private const val S = 8f          // fingerprints are unit length, so scale them up to make learning fast
    private const val MIN_LESSONS = 6

    class Model(val classes: List<String>, val index: Map<String, Int>, val w: Array<FloatArray>, val b: FloatArray)

    private fun dot(a: FloatArray, b: FloatArray): Float { var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s }

    private fun prior(classes: List<String>, zs: Map<String, Float>) = FloatArray(classes.size) { c -> ln((zs[classes[c]] ?: 0.02f) + 1e-4f) }

    private fun softmax(z: FloatArray): FloatArray {
        val m = z.max(); val e = FloatArray(z.size) { exp(z[it] - m) }; val s = e.sum()
        return FloatArray(z.size) { e[it] / s }
    }

    fun train(lessons: List<Pair<String, FloatArray>>, zs: (FloatArray) -> Map<String, Float>): Model? {
        if (lessons.size < MIN_LESSONS) return null
        val classes = (ClipLabels.all.map { it.folder }.filter { it.isNotBlank() } + lessons.map { it.first }).distinct()
        val index = classes.withIndex().associate { it.value to it.index }
        val c = classes.size; val d = 512
        val w = Array(c) { FloatArray(d) }; val b = FloatArray(c)
        val priors = lessons.map { prior(classes, zs(it.second)) }
        val rnd = java.util.Random(7)
        val order = lessons.indices.toMutableList()
        val lr = 0.05f
        repeat(60) {
            order.shuffle(rnd)
            for (i in order) {
                val x = lessons[i].second
                val logits = FloatArray(c) { k -> priors[i][k] + S * dot(w[k], x) + b[k] }
                val p = softmax(logits)
                val y = index[lessons[i].first] ?: continue
                for (k in 0 until c) {
                    val g = p[k] - (if (k == y) 1f else 0f)
                    if (abs(g) < 1e-4f) continue
                    val step = lr * g * S
                    val wk = w[k]
                    for (j in 0 until d) wk[j] -= step * x[j] + lr * 0.001f * wk[j]
                    b[k] -= lr * 0.2f * g
                }
            }
        }
        return Model(classes, index, w, b)
    }

    /** All folders with their probability, best first. */
    fun predict(m: Model, x: FloatArray, zs: Map<String, Float>): List<Pair<String, Float>> {
        val pr = prior(m.classes, zs)
        val p = softmax(FloatArray(m.classes.size) { k -> pr[k] + S * dot(m.w[k], x) + m.b[k] })
        return m.classes.indices.sortedByDescending { p[it] }.map { m.classes[it] to p[it] }
    }

    fun apply(m: Model, r: VisionResult): VisionResult {
        val x = r.embedding ?: return r
        val probs = predict(m, x, r.masses)
        val top = probs.first()
        val folder = if (top.second >= 0.35f) top.first else r.folder
        return r.copy(folder = folder, conf = top.second, alts = probs.filter { it.first != folder }.take(3).filter { it.second > 0.03f })
    }
}
