package app.sift.data

import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.provider.MediaStore
import app.sift.Config
import app.sift.ai.Classifier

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
        dao(ctx).updateFolder(id, clean)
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

    /** Renaming into an existing folder name merges the two. */
    suspend fun renameFolder(ctx: Context, old: String, new: String) {
        dao(ctx).idsIn(old).forEach { move(ctx, it, new) }
    }
}
