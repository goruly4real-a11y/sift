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
import kotlin.math.abs

object MemoryGuard {
    fun ok(ctx: Context, minMb: Int = 600): Boolean {
        val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        return !mi.lowMemory && mi.availMem > minMb * 1024L * 1024
    }
}

private data class Candidate(val uri: Uri, val type: String, val name: String, val mime: String, val ts: Long, val path: String)

class Pipeline(private val ctx: Context) {
    private val dao = AppDb.get(ctx).dao()

    /** Process up to [limit] new items. Returns how many were done. */
    suspend fun runBatch(limit: Int, ignoreMemoryGuard: Boolean = false): Int = withContext(Dispatchers.Default) {
        val ready = ModelStore.llmReady(ctx) && app.sift.Guard.enabled(ctx, "llm")
        if (ready) LlmHub.acquire()
        val embedder = Embedder(ctx)
        Extractors.transcriber = SherpaTranscriber
        val router = Router(embedder)
        val classifier = Classifier(if (ready) { p -> LlmHub.generate(ctx, p) } else null)
        val tagMap = mutableMapOf<String, MutableMap<String, Int>>()
        dao.rows().forEach { r -> val m = tagMap.getOrPut(r.folder) { mutableMapOf() }; r.tagList().forEach { t -> m[t] = (m[t] ?: 0) + 1 } }
        var done = 0
        try {
            for (c in scan(limit)) {
                if (!MemoryGuard.ok(ctx, if (ignoreMemoryGuard) 300 else 600)) break
                val text = when (c.type) {
                    "image" -> Extractors.image(ctx, c.uri)
                    "video" -> Extractors.video(ctx, c.uri)
                    else -> Extractors.audio(ctx, c.uri)
                }
                val ev = Evidence.parse(text)
                val view = tagMap.entries.sortedByDescending { it.value.values.sum() }
                    .associate { e -> e.key to e.value.entries.sortedByDescending { it.value }.map { it.key } }

                // 1) decide the folder: rules -> meaning match -> small LLM (text-rich items only, validated)
                var v = router.route(c.type, text, c.name)
                    ?: if (ev.body.length >= 40) classifier.classify(c.type, c.name, text, view)
                        .let { r -> if (router.supported(r, text)) r else r.copy(folder = "Unsorted") }
                    else Verdict("Unsorted", ev.body.ifBlank { c.name }.take(90), Classifier.cleanTags(ev.labels.take(3), ""))

                // 2) tags that fit THIS kind of content (terminal -> tools/commands, social -> platform/handles, ID -> none of its details)
                v = v.copy(tags = Tagger.forItem(v.folder, ev, c.name, v.tags))
                val vec = embedder.embed("${v.folder}. ${v.summary}. ${v.tags.joinToString(" ")}. $text".take(1500))

                // 3) sets: screenshots saved seconds apart that look alike (e.g. slideshow steps) stay together
                val m = if (c.type == "image" && !c.path.startsWith("DCIM/Camera")) matchSeries(c, v, vec) else emptyList()
                var seriesId: Long? = null; var seriesTitle: String? = null
                if (m.isNotEmpty()) {
                    m.map { it.folder }.filter { it != "Unsorted" }.groupingBy { it }.eachCount().maxByOrNull { it.value }?.key
                        ?.let { v = v.copy(folder = it) }
                    val sids = m.mapNotNull { it.seriesId }.distinct()
                    seriesId = sids.minOrNull() ?: m.minOf { it.id }
                    seriesTitle = m.firstNotNullOfOrNull { it.seriesTitle } ?: v.tags.take(3).joinToString(" · ").ifBlank { v.folder }
                    val common = m.flatMap { it.tags.split(',') }.filter { it.isNotBlank() }.groupingBy { it }.eachCount()
                        .entries.sortedByDescending { it.value }.take(3).map { it.key }
                    v = v.copy(tags = Classifier.cleanTags(v.tags + common + "set", v.folder))
                    sids.filter { it != seriesId }.forEach { dao.mergeSeries(it, seriesId) }
                }

                val out = if (Config.mirror(ctx) && v.folder != "Documents & IDs") copyInto(c, v.folder) else null   // IDs never leave the app
                val newId = dao.insert(MediaItem(sourceUri = c.uri.toString(), type = c.type, name = c.name, folder = v.folder,
                    summary = v.summary, tags = v.tags.joinToString(","), extractedText = if (v.folder == "Documents & IDs") "" else text.take(2000),
                    outputUri = out?.toString(), embedding = vec.toBlob(), takenAt = c.ts, seriesId = seriesId, seriesTitle = seriesTitle))
                if (seriesId != null && newId > 0) m.forEach { n ->
                    dao.setSeries(n.id, seriesId, seriesTitle)
                    if (n.folder != v.folder) ItemOps.move(ctx, n.id, v.folder)
                }
                val tm = tagMap.getOrPut(v.folder) { mutableMapOf() }; v.tags.forEach { t -> tm[t] = (tm[t] ?: 0) + 1 }
                done++
            }
        } finally { if (ready) LlmHub.release(); embedder.close(); SherpaTranscriber.release() }
        done
    }

    /** Neighbours saved within seconds that look alike (or share the folder). */
    private suspend fun matchSeries(c: Candidate, v: Verdict, vec: FloatArray): List<MediaItem> =
        if (c.ts <= 0) emptyList() else dao.near(c.type, c.ts - 90_000, c.ts + 90_000).filter { n ->
            val dt = abs(n.takenAt - c.ts) / 1000
            val s = n.embedding?.let { cosine(vec, it.toFloats()) } ?: 0f
            (dt <= 30 && (s >= 0.25f || n.folder == v.folder)) || (dt <= 90 && s >= 0.4f)
        }

    private suspend fun scan(limit: Int): List<Candidate> {
        val found = mutableListOf<Candidate>()
        val includeCamera = Config.camera(ctx)
        val bases = listOf("image" to MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            "video" to MediaStore.Video.Media.EXTERNAL_CONTENT_URI, "audio" to MediaStore.Audio.Media.EXTERNAL_CONTENT_URI)
        for ((type, base) in bases) {
            val proj = arrayOf(MediaStore.MediaColumns._ID, MediaStore.MediaColumns.DISPLAY_NAME, MediaStore.MediaColumns.MIME_TYPE,
                MediaStore.MediaColumns.RELATIVE_PATH, MediaStore.MediaColumns.DATE_TAKEN, MediaStore.MediaColumns.DATE_ADDED)
            ctx.contentResolver.query(base, proj, null, null, "${MediaStore.MediaColumns.DATE_ADDED} DESC")?.use { c ->
                while (c.moveToNext() && found.size < limit) {
                    val path = c.getString(3) ?: ""
                    if (path.contains("/${Config.ROOT}/")) continue
                    if (!includeCamera && path.startsWith("DCIM/Camera")) continue
                    val uri = ContentUris.withAppendedId(base, c.getLong(0))
                    if (dao.exists(uri.toString()) > 0) continue
                    val ts = c.getLong(4).takeIf { it > 0 } ?: (c.getLong(5) * 1000)
                    found += Candidate(uri, type, c.getString(1) ?: "item", c.getString(2) ?: "application/octet-stream", ts, path)
                }
            }
            if (found.size >= limit) break
        }
        return found
    }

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
