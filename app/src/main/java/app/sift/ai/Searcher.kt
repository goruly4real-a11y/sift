package app.sift.ai

import android.content.Context
import app.sift.data.*

class Searcher(ctx: Context) {
    private val dao = AppDb.get(ctx).dao()
    private val embedder = Embedder(ctx)

    suspend fun search(query: String, k: Int = 5): List<MediaItem> {
        val q = embedder.embed(query)
        val words = query.lowercase().split(Regex("\\W+")).filter { it.length > 2 }
        return dao.all().filter { it.embedding != null }.map { item ->
            val hay = "${item.folder} ${item.summary} ${item.tags} ${item.extractedText} ${item.name}".lowercase()
            item to (cosine(q, item.embedding!!.toFloats()) + words.count { hay.contains(it) } * 0.03f + words.count { item.tags.contains(it) } * 0.05f)
        }.sortedByDescending { it.second }.take(k).map { it.first }
    }
    fun close() = embedder.close()
}
