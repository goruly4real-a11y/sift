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
        // which dictionary tags match the words of the query (exact word or contained in a longer tag)
        val matchIds = HashSet<Int>()
        if (words.isNotEmpty()) dao.allTags().forEach { t -> if (words.any { w -> t.tag == w || t.tag.contains(w) }) matchIds.add(t.id) }
        items.indices.map { i ->
            val item = items[i]
            val hay = "${item.folder} ${item.summary} ${item.tags} ${item.extractedText} ${item.name}".lowercase()
            var tagScore = 0f
            val blob = item.tagBlob
            if (blob != null && matchIds.isNotEmpty()) TagCodec.decode(blob)?.let { (vis, hid) ->
                for (g in vis.indices) {
                    val gw = 1f - g * 0.08f
                    vis[g].forEach { id -> if (id in matchIds) tagScore += 0.5f * gw }
                    hid[g].forEach { id -> if (id in matchIds) tagScore += 0.18f * gw }
                }
            }
            val score = minOf(tagScore, 3f) + zt(text[i]) * 0.7f + (pic[i]?.let { zp(it) * 1.0f } ?: 0f) +
                words.count { hay.contains(it) } * 0.3f + words.count { item.tags.contains(it) } * 0.5f
            item to score
        }.sortedByDescending { it.second }.take(k).map { it.first }
    }

    fun close() { embedder.close(); if (visual) Vision.release() }
}
