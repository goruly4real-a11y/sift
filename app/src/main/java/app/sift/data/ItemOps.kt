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

    /** A move made by YOU: also teaches the app (nearest-neighbour memory of your choices). */
    suspend fun userMove(ctx: Context, id: Long, folder: String) { move(ctx, id, folder); dao(ctx).markReviewed(id); learn(ctx, id, Classifier.cleanFolder(folder)) }
    suspend fun userAddLink(ctx: Context, id: Long, folder: String) { addLink(ctx, id, folder); dao(ctx).markReviewed(id); learn(ctx, id, Classifier.cleanFolder(folder)) }
    /** "Yes, that folder is right": marks it reviewed and teaches the app this picture belongs there. */
    suspend fun confirm(ctx: Context, id: Long) {
        val item = dao(ctx).get(id) ?: return
        dao(ctx).markReviewed(id); learn(ctx, id, item.folder)
    }
    suspend fun saveForLater(ctx: Context, id: Long) = dao(ctx).markLater(id)
    suspend fun bringBackSaved(ctx: Context) = dao(ctx).clearLater()
    suspend fun userMoveSeries(ctx: Context, seriesId: Long, folder: String) { dao(ctx).idsInSeries(seriesId).forEach { userMove(ctx, it, folder) } }

    private suspend fun learn(ctx: Context, id: Long, folder: String) {
        if (folder.isBlank()) return
        val v = dao(ctx).get(id)?.visual ?: return
        dao(ctx).insertLesson(Lesson(folder = folder, visual = v))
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

    /**
     * Deletes every copy Sift ever put into the gallery (Pictures/Sift, Movies/Sift, Music/Sift, Documents/Sift).
     * Your ORIGINAL photos are never touched. The library keeps working from the originals.
     */
    suspend fun removeMirroredCopies(ctx: Context): Int = withContext(Dispatchers.IO) {
        val cr = ctx.contentResolver
        var n = 0
        val targets = listOf(
            MediaStore.Images.Media.EXTERNAL_CONTENT_URI to "Pictures",
            MediaStore.Video.Media.EXTERNAL_CONTENT_URI to "Movies",
            MediaStore.Audio.Media.EXTERNAL_CONTENT_URI to "Music",
            MediaStore.Files.getContentUri("external") to "Documents")
        for ((uri, root) in targets) {
            try { n += cr.delete(uri, "${MediaStore.MediaColumns.RELATIVE_PATH} LIKE ?", arrayOf("$root/${Config.ROOT}/%")) } catch (_: Exception) {}
        }
        dao(ctx).rows().forEach { r ->        // copies recorded in the library, in case the path search was refused
            r.outputUri?.let { try { n += cr.delete(Uri.parse(it), null, null) } catch (_: Exception) {} }
        }
        dao(ctx).clearOutputUris()
        n
    }
}
