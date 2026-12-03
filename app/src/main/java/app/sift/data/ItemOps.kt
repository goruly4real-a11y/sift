package app.sift.data

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.provider.MediaStore
import app.sift.Config
import app.sift.ai.Classifier
import app.sift.ai.Embedder
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

/** The app's own file management. Originals are never touched; only the organized copy + DB change. */
object ItemOps {
    private fun dao(c: Context) = AppDb.get(c).dao()

    suspend fun move(ctx: Context, id: Long, newFolder: String) {
        val clean = Classifier.cleanFolder(newFolder).ifBlank { return }
        val item = dao(ctx).get(id) ?: return
        item.outputUri?.let {
            try {
                ctx.contentResolver.update(Uri.parse(it), ContentValues().apply {
                    put(MediaStore.MediaColumns.RELATIVE_PATH, "${Config.rootDir(item.type)}/${Config.ROOT}/$clean")
                }, null, null)
            } catch (_: Exception) {}
        }
        val keep = item.links.split(',').filter { it.isNotBlank() && it != clean }.joinToString(",")
        if (keep != item.links) dao(ctx).updateLinks(id, keep)
        dao(ctx).updateFolder(id, clean)
    }

    /** Show the same item in another folder too. Still ONE file; the second folder is just a reference. */
    suspend fun addLink(ctx: Context, id: Long, folder: String) {
        val clean = Classifier.cleanFolder(folder).ifBlank { return }
        val item = dao(ctx).get(id) ?: return
        if (clean == item.folder) return
        dao(ctx).updateLinks(id, (item.links.split(',').filter { it.isNotBlank() } + clean).distinct().joinToString(","))
    }

    suspend fun removeLink(ctx: Context, id: Long, folder: String) {
        val item = dao(ctx).get(id) ?: return
        dao(ctx).updateLinks(id, item.links.split(',').filter { it.isNotBlank() && it != folder }.joinToString(","))
    }

    suspend fun rename(ctx: Context, id: Long, name: String) {
        val item = dao(ctx).get(id) ?: return
        if (name.isBlank()) return
        item.outputUri?.let {
            try { ctx.contentResolver.update(Uri.parse(it), ContentValues().apply { put(MediaStore.MediaColumns.DISPLAY_NAME, name) }, null, null) } catch (_: Exception) {}
        }
        dao(ctx).rename(id, name)
    }

    suspend fun setTags(ctx: Context, id: Long, tags: List<String>) =
        dao(ctx).updateTags(id, Classifier.cleanTags(tags, "").joinToString(","))

    /** Removes from the library and deletes the organized copy. The original file is left alone. */
    suspend fun delete(ctx: Context, id: Long) {
        val item = dao(ctx).get(id) ?: return
        item.outputUri?.let { try { ctx.contentResolver.delete(Uri.parse(it), null, null) } catch (_: Exception) {} }
        dao(ctx).softDelete(id)
    }

    suspend fun moveSeries(ctx: Context, seriesId: Long, newFolder: String) { dao(ctx).idsInSeries(seriesId).forEach { move(ctx, it, newFolder) } }

    /** Renaming into an existing folder name merges the two. */
    suspend fun renameFolder(ctx: Context, old: String, new: String) {
        dao(ctx).idsIn(old).forEach { move(ctx, it, new) }
        dao(ctx).rows().filter { old in it.linkList() }.forEach { r ->
            dao(ctx).updateLinks(r.id, (r.linkList().filter { it != old } + new).filter { it != r.folder }.distinct().joinToString(","))
        }
    }

    /** Forget videos/audio (and their organized copies) so the next Organize run re-analyzes them, e.g. after adding speech. */
    suspend fun reanalyze(ctx: Context): Int {
        val d = dao(ctx); val items = d.byTypes(listOf("image", "video", "audio"))
        items.forEach { it.outputUri?.let { u -> try { ctx.contentResolver.delete(Uri.parse(u), null, null) } catch (_: Exception) {} }; d.hardDelete(it.id) }
        return items.size
    }

    /** Rebuild every search vector, e.g. right after the real embedding model is downloaded. */
    suspend fun reembedAll(ctx: Context): Int = withContext(Dispatchers.Default) {
        val e = Embedder(ctx); val d = dao(ctx); var n = 0
        d.all().forEach { m ->
            d.updateEmbedding(m.id, e.embed("${m.folder}. ${m.summary}. ${m.tags.replace(",", " ")}. ${m.extractedText}".take(1500)).toBlob()); n++
        }
        e.close(); n
    }
}
