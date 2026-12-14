package app.sift.ai

import android.content.Context
import app.sift.data.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** Finds items from a description. Combines what the text says (summary, tags, OCR) with what the PICTURE looks like (CLIP). */
class Searcher(private val ctx: Context) {
    private val dao = AppDb.get(ctx).dao()
    private val embedder = Embedder(ctx)
    private val visual = Vision.available(ctx)

    init { if (visual) Vision.acquire() }

    suspend fun search(query: String, k: Int = 5): List<MediaItem> = withContext(Dispatchers.Default) {
        val q = embedder.embed(query)
        val qv = if (visual) Vision.embedText(ctx, query) else null
        val words = query.lowercase().split(Regex("\\W+")).filter { it.length > 2 }
        val items = dao.all().filter { it.embedding != null || it.visual != null }
        if (items.isEmpty()) return@withContext emptyList<MediaItem>()
        val text = items.map { it.embedding?.let { e -> cosine(q, e.toFloats()) } ?: 0f }
        val pic = items.map { if (qv != null) it.visual?.let { v -> Vision.unpack(ctx, v)?.let { u -> cosine(qv, u) } } else null }
        fun z(xs: List<Float>): (Float) -> Float {
            val m = xs.average().toFloat(); val sd = Math.sqrt(xs.map { (it - m) * (it - m) }.average()).toFloat().coerceAtLeast(1e-4f)
            return { (it - m) / sd }
        }
        val zt = z(text); val zp = z(pic.filterNotNull().ifEmpty { listOf(0f) })
        items.indices.map { i ->
            val item = items[i]
            val hay = "${item.folder} ${item.summary} ${item.tags} ${item.extractedText} ${item.name}".lowercase()
            val score = zt(text[i]) * 0.7f + (pic[i]?.let { zp(it) * 1.0f } ?: 0f) +
                words.count { hay.contains(it) } * 0.3f + words.count { item.tags.contains(it) } * 0.5f
            item to score
        }.sortedByDescending { it.second }.take(k).map { it.first }
    }

    fun close() { embedder.close(); if (visual) Vision.release() }
}
