package app.sift.ai

import android.content.Context
import app.sift.data.AppDb
import app.sift.data.ItemOps
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

class RelearnResult(val lessons: Int, val moved: Int, val confident: Int, val tagged: Int)

/** Trains on your answers, then re-sorts every picture you have NOT confirmed. Needs no image reading, so it takes seconds. Works offline. */
object Relearn {
    private val TEXT_RULE_FOLDERS = setOf("Documents & IDs", "Code & Terminal", "Receipts & Payments")   // decided by words on screen, not by looks

    suspend fun run(ctx: Context): RelearnResult = withContext(Dispatchers.Default) {
        val dao = AppDb.get(ctx).dao()
        val lessons = dao.lessons().mapNotNull { l -> Vision.unpack(ctx, l.visual)?.let { l.folder to it } }
        val model = Learner.train(lessons) { x -> Vision.zeroShotMasses(ctx, x) ?: emptyMap() }
        var moved = 0; var confident = 0
        if (model != null) for (row in dao.visualRows()) {
            if (row.folder in TEXT_RULE_FOLDERS) continue
            val x = Vision.unpack(ctx, row.visual) ?: continue
            val probs = Learner.predict(model, x, Vision.zeroShotMasses(ctx, x) ?: emptyMap())
            val top = probs.first()
            val folder = if (top.second >= 0.35f) top.first else row.folder
            if (folder != row.folder) { ItemOps.move(ctx, row.id, folder); moved++ }
            val alts = probs.filter { it.first != folder }.take(3).filter { it.second > 0.03f }
                .joinToString("|") { "${it.first}:${Math.round(it.second * 100) / 100.0}" }
            dao.updateGuess(row.id, top.second.coerceIn(0f, 1f), alts)
            if (top.second >= 0.7f) confident++
        }
        val tagged = try { TagUpgrade.run(ctx) } catch (_: Exception) { 0 }
        RelearnResult(lessons.size, moved, confident, tagged)
    }
}

/** Gives older pictures their extended tags from what is already stored (picture fingerprint + text), without reading the image again. */
object TagUpgrade {
    private fun dot(a: FloatArray, b: FloatArray): Float { var s = 0f; for (i in a.indices) s += a[i] * b[i]; return s }

    suspend fun run(ctx: Context): Int = withContext(Dispatchers.Default) {
        val voc = Vision.cachedVocab(ctx) ?: return@withContext 0
        val dao = AppDb.get(ctx).dao()
        val dict = TagDict(dao); dict.load()
        var n = 0
        while (true) {
            val batch = dao.untagged(300)
            if (batch.isEmpty()) break
            for (item in batch) {
                val x = item.visual?.let { Vision.unpack(ctx, it) }
                if (x == null) { dao.setTagBlob(item.id, ByteArray(0)); continue }       // nothing to compute from: mark as done
                val full = FloatArray(voc.size) { i -> dot(x, voc[i]) * 100f }
                val input = TagInput(folder = item.folder, clipTags = item.tags.split(',').filter { it.isNotBlank() }, vocabFull = full, vocabCenter = null,
                    distinct = Vision.distinctiveness(full), ocrBlocks = emptyList(), rawText = item.extractedText, mlLabels = emptyList(), facts = emptyList(),
                    name = item.name, path = "", ts = item.takenAt, width = 0, height = 0, type = item.type, privateDoc = item.folder == "Documents & IDs")
                val (vis, hid) = TagEngine.build(input)
                val blob = TagCodec.encode(dict.ids(vis), dict.ids(hid))
                dict.flush()
                dao.setTagBlob(item.id, blob)
                n++
            }
        }
        n
    }
}
