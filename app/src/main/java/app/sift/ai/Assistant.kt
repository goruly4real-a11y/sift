package app.sift.ai

import android.content.Context
import app.sift.Config
import app.sift.data.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

data class Answer(val text: String, val itemIds: List<Long>)

/** The avatar's brain: retrieve relevant items + library stats, let the local LLM answer and cite items as [n]. */
class Assistant(private val ctx: Context) {
    private val dao = AppDb.get(ctx).dao()
    private val searcher = Searcher(ctx)

    suspend fun ask(q: String, history: List<Pair<Boolean, String>>): Answer = withContext(Dispatchers.Default) {
        val hits = searcher.search(q, 6).toMutableList()
        val folders = dao.folders()
        val ql = q.lowercase()
        folders.filter { ql.contains(it.folder.lowercase().removeSuffix("s")) }.forEach { f ->
            dao.idsIn(f.folder).take(4).forEach { id -> if (hits.none { it.id == id }) dao.get(id)?.let { hits += it } }
        }
        val items = hits.take(6)
        val setSize = dao.rows().filter { it.seriesId != null }.groupingBy { it.seriesId!! }.eachCount()
        if (!ModelStore.llmReady(ctx) || !app.sift.Guard.enabled(ctx, "llm")) return@withContext Answer(
            if (items.isEmpty()) "Your library is empty — run Organize first." else if (!ModelStore.llmReady(ctx))
                "My AI model isn't installed yet, but these are the closest matches:" else
                "My AI model crashed on this phone and was switched off (see Setup → Diagnostics). Closest matches meanwhile:",
            items.take(4).map { it.id })

        val name = Config.ASSISTANT
        val stats = "${dao.count()} items. Folders: " + folders.take(12).joinToString(", ") { "${it.folder} (${it.n})" }
        val list = items.mapIndexed { i, m ->
            "[${i + 1}] ${m.type} | ${m.folder}${if (m.links.isNotBlank()) " (also in ${m.links})" else ""} | tags: ${m.tags} | ${m.name} | ${m.summary}" + (m.seriesId?.let { " | set: ${m.seriesTitle} (${setSize[it] ?: 1} images)" } ?: "") + " | text: ${m.extractedText.take(100).replace('\n', ' ')}"
        }.joinToString("\n")
        val chat = history.takeLast(2).joinToString("\n") { (u, t) -> (if (u) "User: " else "$name: ") + t.take(200) }
        val prompt = """
You are $name, a friendly AI avatar living on the user's phone. Answer using ONLY the library info below. Max 3 short sentences. When you mention an item, add its number like [2]. If nothing matches, say you couldn't find it.
LIBRARY: $stats
ITEMS:
${list.ifBlank { "(no matches)" }}
CHAT:
$chat
User: $q
$name:
""".trimIndent()
        val raw = try { LlmHub.generate(ctx, prompt) } catch (e: Exception) { "I couldn't run my model: ${e.message}" }
        val cited = Regex("\\[(\\d+)]").findAll(raw).mapNotNull { it.groupValues[1].toIntOrNull() }
            .mapNotNull { items.getOrNull(it - 1)?.id }.distinct().toList()
        Answer(raw.replace(Regex("\\s*\\[\\d+]"), "").trim(), cited)
    }

    fun close() = searcher.close()
}
