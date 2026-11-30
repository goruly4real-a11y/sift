package app.sift.work

import android.app.ActivityManager
import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.net.Uri
import android.provider.MediaStore
import app.sift.Config
import app.sift.ai.*
import app.sift.data.*
import app.sift.extract.Extractors
import app.sift.extract.SherpaTranscriber
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

object MemoryGuard {
    fun ok(ctx: Context): Boolean {
        val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        return !mi.lowMemory && mi.availMem > 1_200L * 1024 * 1024
    }
}

private data class Candidate(val uri: Uri, val type: String, val name: String, val mime: String)

class Pipeline(private val ctx: Context) {
    private val dao = AppDb.get(ctx).dao()

    /** Process up to [limit] new items. Returns how many were done. */
    suspend fun runBatch(limit: Int, ignoreMemoryGuard: Boolean = false): Int = withContext(Dispatchers.Default) {
        val ready = ModelStore.llmReady(ctx) && app.sift.Guard.enabled(ctx, "llm")
        if (ready) LlmHub.acquire()
        val embedder = Embedder(ctx)
        Extractors.transcriber = SherpaTranscriber
        val classifier = Classifier(if (ready) { p -> LlmHub.generate(ctx, p) } else null)
        // folder -> tag -> count, kept up to date within the batch so the model sees folders created a moment ago
        val tagMap = mutableMapOf<String, MutableMap<String, Int>>()
        dao.rows().forEach { r -> val m = tagMap.getOrPut(r.folder) { mutableMapOf() }; r.tagList().forEach { t -> m[t] = (m[t] ?: 0) + 1 } }
        var done = 0
        try {
            for (c in scan(limit)) {
                if (!ignoreMemoryGuard && !MemoryGuard.ok(ctx)) break
                val text = when (c.type) {
                    "image" -> Extractors.image(ctx, c.uri)
                    "video" -> Extractors.video(ctx, c.uri)
                    else -> Extractors.audio(ctx, c.uri)
                }
                val view = tagMap.entries.sortedByDescending { it.value.values.sum() }
                    .associate { e -> e.key to e.value.entries.sortedByDescending { it.value }.map { it.key } }
                val v = classifier.classify(c.type, c.name, text, view)
                val vec = embedder.embed("${v.folder}. ${v.summary}. ${v.tags.joinToString(" ")}. $text".take(1500))
                val out = if (Config.mirror(ctx)) copyInto(c, v.folder) else null
                dao.insert(MediaItem(sourceUri = c.uri.toString(), type = c.type, name = c.name, folder = v.folder,
                    summary = v.summary, tags = v.tags.joinToString(","), extractedText = text.take(2000),
                    outputUri = out?.toString(), embedding = vec.toBlob()))
                val m = tagMap.getOrPut(v.folder) { mutableMapOf() }; v.tags.forEach { t -> m[t] = (m[t] ?: 0) + 1 }
                done++
            }
        } finally { if (ready) LlmHub.release(); embedder.close(); SherpaTranscriber.release() }
        done
    }

    private suspend fun scan(limit: Int): List<Candidate> {
        val found = mutableListOf<Candidate>()
        val includeCamera = Config.camera(ctx)
        val bases = listOf("image" to MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            "video" to MediaStore.Video.Media.EXTERNAL_CONTENT_URI, "audio" to MediaStore.Audio.Media.EXTERNAL_CONTENT_URI)
        for ((type, base) in bases) {
            val proj = arrayOf(MediaStore.MediaColumns._ID, MediaStore.MediaColumns.DISPLAY_NAME,
                MediaStore.MediaColumns.MIME_TYPE, MediaStore.MediaColumns.RELATIVE_PATH)
            ctx.contentResolver.query(base, proj, null, null, "${MediaStore.MediaColumns.DATE_ADDED} DESC")?.use { c ->
                while (c.moveToNext() && found.size < limit) {
                    val path = c.getString(3) ?: ""
                    if (path.contains("/${Config.ROOT}/")) continue          // our own organized copies
                    if (!includeCamera && path.startsWith("DCIM/Camera")) continue
                    val uri = ContentUris.withAppendedId(base, c.getLong(0))
                    if (dao.exists(uri.toString()) > 0) continue
                    found += Candidate(uri, type, c.getString(1) ?: "item", c.getString(2) ?: "application/octet-stream")
                }
            }
            if (found.size >= limit) break
        }
        return found
    }

    /** Copy (not move) into <Pictures|Movies|Music>/<ROOT>/<Folder>, so the originals and other apps' paths stay valid. */
    private fun copyInto(c: Candidate, folder: String): Uri? {
        val collection = when (c.type) {
            "image" -> MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            "video" -> MediaStore.Video.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
            else -> MediaStore.Audio.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
        }
        val values = ContentValues().apply {
            put(MediaStore.MediaColumns.DISPLAY_NAME, c.name)
            put(MediaStore.MediaColumns.MIME_TYPE, c.mime)
            put(MediaStore.MediaColumns.RELATIVE_PATH, "${Config.rootDir(c.type)}/${Config.ROOT}/$folder")
            put(MediaStore.MediaColumns.IS_PENDING, 1)
        }
        return try {
            val dest = ctx.contentResolver.insert(collection, values) ?: return null
            ctx.contentResolver.openInputStream(c.uri)?.use { i -> ctx.contentResolver.openOutputStream(dest)?.use { o -> i.copyTo(o) } }
            ctx.contentResolver.update(dest, ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }, null, null)
            dest
        } catch (_: Exception) { null }
    }
}
