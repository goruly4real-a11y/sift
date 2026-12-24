package app.sift.work

import android.app.ActivityManager
import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.MediaStore
import app.sift.Config
import app.sift.ai.*
import app.sift.data.*
import app.sift.extract.Docs
import app.sift.extract.Rich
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

/** Keep ONE instance for a whole run: the search model and topic vectors are loaded once, not per batch. Call close() when finished. */
class Pipeline(private val ctx: Context) {
    private val dao = AppDb.get(ctx).dao()
    private var embedder: Embedder? = null
    private var router: Router? = null
    /** "done" = nothing left to do, "memory" = stopped because the phone is low on RAM. */
    var lastStop: String = "done"

    fun close() { embedder?.close(); embedder = null; router = null; SherpaTranscriber.release(); Vision.close() }

    suspend fun runBatch(limit: Int, lenient: Boolean = false): Int = withContext(Dispatchers.Default) {
        lastStop = "done"
        val useVision = Vision.available(ctx)
        val ready = ModelStore.llmReady(ctx) && app.sift.Guard.enabled(ctx, "llm")
        if (useVision) Vision.acquire()
        if (ready) LlmHub.acquire()
        val emb = embedder ?: Embedder(ctx).also { embedder = it }
        val rt = router ?: Router(emb).also { router = it }
        Extractors.transcriber = SherpaTranscriber
        val classifier = Classifier(if (ready) { p -> LlmHub.generate(ctx, p) } else null)
        val tagMap = mutableMapOf<String, MutableMap<String, Int>>()
        dao.rows().forEach { r -> val m = tagMap.getOrPut(r.folder) { mutableMapOf() }; r.tagList().forEach { t -> m[t] = (m[t] ?: 0) + 1 } }
        // what you taught it by filing pictures by hand (kept across Re-sort)
        val lessons: List<Pair<String, FloatArray>> =
            if (useVision) dao.lessons().mapNotNull { l -> Vision.unpack(ctx, l.visual)?.let { l.folder to it } } else emptyList()
        val dict = TagDict(dao); dict.load()
        val learned = if (useVision) Learner.train(lessons) { x -> Vision.zeroShotMasses(ctx, x) ?: emptyMap() } else null   // trained on your answers
        if (useVision && !Vision.vocabReady(ctx)) Vision.buildVocab(ctx) { }      // one time, slow on the first run
        var done = 0
        try {
            for (c in scan(limit)) {
                if (!MemoryGuard.ok(ctx, if (lenient) 150 else 600)) { lastStop = "memory"; break }
                val t0 = System.nanoTime()

                // ---- 1) read the item: text, labels, a frame or page to look at
                var text = ""; var transcript = ""; var frame: Bitmap? = null; var rich: Rich? = null
                when (c.type) {
                    "image" -> { val r = Extractors.imageRich(ctx, c.uri); rich = r; text = r.text }
                    "video" -> { text = Extractors.video(ctx, c.uri); if (useVision) frame = Extractors.videoFrame(ctx, c.uri) }
                    "audio" -> { transcript = Extractors.audio(ctx, c.uri); text = (Extractors.audioMeta(ctx, c.uri) + "\n" + transcript).trim() }
                    else -> { val d = Docs.read(ctx, c.uri, c.name, c.mime); frame = d.page; text = if (d.page != null) Extractors.ocrOf(d.page) else d.text }
                }
                val t1 = System.nanoTime()
                val ev = Evidence.parse(text)
                val view = tagMap.entries.sortedByDescending { it.value.values.sum() }
                    .associate { e -> e.key to e.value.entries.sortedByDescending { it.value }.map { it.key } }
                val folders = view.keys.take(8)
                val ext = Docs.ext(c.name)

                // ---- 2) decide the folder. The visual AI looks at every picture (and a frame of every video).
                val rawClip: VisionResult? = if (useVision) when (c.type) {
                    "image" -> Vision.classifyUri(ctx, c.uri)
                    "video" -> Vision.classifyBitmap(ctx, frame)
                    else -> null
                } else null
                val clip = rawClip?.let { if (learned != null) Learner.apply(learned, it) else Vision.refine(it, lessons) }
                if (useVision && (c.type == "image" || c.type == "video")) { if (clip != null) RunStats.visionOk++ else RunStats.visionFail++ }
                val strongText = ev.body.length >= 40          // real words on screen: the text rules + meaning match are very accurate
                var decided: Verdict? = when {
                    c.type == "doc" && ext in setOf("apk", "xapk") -> Verdict("Apps & Installers", c.name, listOf("apk", "installer"))
                    c.type == "doc" && ext in setOf("zip", "rar", "7z", "tar", "gz") -> Verdict("Archives", c.name, listOf("archive", ext))
                    c.type == "doc" && ext == "epub" -> Verdict("Books & Reading", c.name, listOf("book", "epub"))
                    c.type == "audio" && transcript.length < 20 -> Verdict("Music & Songs", text.ifBlank { c.name }.replace('\n', ' ').take(90), emptyList())
                    else -> rt.route(c.type, text, c.name, textOnly = useVision && !strongText)    // no text: only ID / code / payment rules
                }
                if (decided == null && clip != null && clip.folder.isNotBlank()) decided = Verdict(clip.folder, clip.caption, clip.tags, clip.also, clip.conf, clip.alts)
                if (decided == null) decided = rt.route(c.type, text, c.name)                  // fallback: rules + meaning match
                frame?.recycle()
                val llmText = ev.body.take(350) + if (ev.labels.isNotEmpty()) "\n[Visual] " + ev.labels.joinToString(", ") else ""
                var v: Verdict = decided
                    ?: if (ev.body.length >= 40 && ready) classifier.classify(c.type, c.name, llmText, view)
                        .let { r -> if (rt.supported(r, text)) r.copy(conf = 0.55f) else r.copy(folder = "Unsorted", conf = 0f) }
                    else Verdict("Unsorted", ev.body.ifBlank { c.name }.take(90), Classifier.cleanTags(ev.labels.take(3), ""), emptyList(), 0f)

                if (v.alts.isEmpty() && clip != null) v = v.copy(alts = clip.alts)          // runner-up folders for the review screen
                // ---- 3) tags that fit THIS kind of content
                v = v.copy(tags = Tagger.forItem(v.folder, ev, c.name, v.tags))
                val vec = emb.embed("${v.folder}. ${v.summary}. ${v.tags.joinToString(" ")}. $text".take(1500))

                // ---- 4) sets: screenshots saved seconds apart that look alike (slideshow steps) stay together
                val m = if (c.type == "image" && !c.path.startsWith("DCIM/Camera")) matchSeries(c, v, vec) else emptyList()
                var seriesId: Long? = null; var seriesTitle: String? = null
                if (m.isNotEmpty()) {
                    if (v.folder == "Unsorted") m.map { it.folder }.filter { it != "Unsorted" }.groupingBy { it }.eachCount().maxByOrNull { it.value }?.key
                        ?.let { v = v.copy(folder = it, conf = 0.6f) }
                    val sids = m.mapNotNull { it.seriesId }.distinct()
                    seriesId = sids.minOrNull() ?: m.minOf { it.id }
                    seriesTitle = m.firstNotNullOfOrNull { it.seriesTitle } ?: v.tags.take(3).joinToString(" · ").ifBlank { v.folder }
                    val common = m.flatMap { it.tags.split(',') }.filter { it.isNotBlank() }.groupingBy { it }.eachCount()
                        .entries.sortedByDescending { it.value }.take(3).map { it.key }
                    v = v.copy(tags = Classifier.cleanTags(v.tags + common + "set", v.folder))
                    sids.filter { it != seriesId }.forEach { dao.mergeSeries(it, seriesId) }
                }
                val links = v.also.filter { it != v.folder && it != "Unsorted" }.distinct()
                val t2 = System.nanoTime()

                // ---- up to 150 tags (100 visible + 50 hidden) in 9 groups, packed into a few hundred bytes
                val tagBlob: ByteArray? = try {
                    val full = clip?.vocabFull
                    val input = TagInput(folder = v.folder, clipTags = clip?.tags ?: emptyList(), vocabFull = full, vocabCenter = clip?.vocabCenter,
                        distinct = full?.let { Vision.distinctiveness(it) }, ocrBlocks = rich?.blocks ?: emptyList(), rawText = ev.body,
                        mlLabels = rich?.labels ?: ev.labels.map { it to 0.6f }, facts = clip?.facts ?: emptyList(), name = c.name, path = c.path,
                        ts = c.ts, width = rich?.w ?: 0, height = rich?.h ?: 0, type = c.type, privateDoc = v.folder == "Documents & IDs")
                    val (vis, hid) = TagEngine.build(input)
                    if (full != null) Vision.record(full)
                    val blob = TagCodec.encode(dict.ids(vis), dict.ids(hid))
                    dict.flush()
                    blob
                } catch (_: Exception) { null }

                val out = if (Config.mirror(ctx) && v.folder != "Documents & IDs") copyInto(c, v.folder) else null   // IDs never leave the app
                val newId = dao.insert(MediaItem(sourceUri = c.uri.toString(), type = c.type, name = c.name, folder = v.folder,
                    summary = v.summary, tags = v.tags.joinToString(","),
                    extractedText = if (v.folder == "Documents & IDs") "" else text.take(2000),
                    outputUri = out?.toString(), embedding = vec.toBlob(), visual = clip?.embedding?.let { Vision.pack(ctx, it) }, tagBlob = tagBlob, confidence = v.conf.coerceIn(0f, 1f),
                    alts = v.alts.joinToString("|") { "${it.first}:${(Math.round(it.second * 100) / 100.0)}" }, takenAt = c.ts, seriesId = seriesId, seriesTitle = seriesTitle,
                    links = links.joinToString(",")))
                if (seriesId != null && newId > 0) m.forEach { n ->
                    dao.setSeries(n.id, seriesId, seriesTitle)
                    if (n.folder == "Unsorted" && v.folder != "Unsorted") ItemOps.move(ctx, n.id, v.folder)
                }
                val tm = tagMap.getOrPut(v.folder) { mutableMapOf() }; v.tags.forEach { t -> tm[t] = (tm[t] ?: 0) + 1 }
                val t3 = System.nanoTime()
                RunStats.add(ctx, (t1 - t0) / 1_000_000, (t2 - t1) / 1_000_000, (t3 - t2) / 1_000_000)
                done++
            }
        } finally { if (ready) LlmHub.release(); if (useVision) Vision.release() }
        done
    }

    private suspend fun matchSeries(c: Candidate, v: Verdict, vec: FloatArray): List<MediaItem> =
        if (c.ts <= 0) emptyList() else dao.near(c.type, c.ts - 90_000, c.ts + 90_000).filter { n ->
            val dt = abs(n.takenAt - c.ts) / 1000
            val s = n.embedding?.let { cosine(vec, it.toFloats()) } ?: 0f
            (dt <= 30 && (s >= 0.25f || n.folder == v.folder)) || (dt <= 90 && s >= 0.4f)
        }

    private suspend fun scan(limit: Int): List<Candidate> {
        val found = mutableListOf<Candidate>()
        val includeCamera = Config.camera(ctx)
        val known = dao.allSourceUris().toHashSet()          // one query instead of one per file
        val bases = mutableListOf("image" to MediaStore.Images.Media.EXTERNAL_CONTENT_URI,
            "video" to MediaStore.Video.Media.EXTERNAL_CONTENT_URI, "audio" to MediaStore.Audio.Media.EXTERNAL_CONTENT_URI)
        val docsAllowed = Build.VERSION.SDK_INT >= 30 && Environment.isExternalStorageManager()
        if (docsAllowed) bases += "doc" to MediaStore.Files.getContentUri("external")
        for ((type, base) in bases) {
            val proj = arrayOf(MediaStore.MediaColumns._ID, MediaStore.MediaColumns.DISPLAY_NAME, MediaStore.MediaColumns.MIME_TYPE,
                MediaStore.MediaColumns.RELATIVE_PATH, MediaStore.MediaColumns.DATE_TAKEN, MediaStore.MediaColumns.DATE_ADDED)
            val sel = if (type == "doc") "${MediaStore.MediaColumns.MIME_TYPE} IN (${Docs.MIMES.joinToString(",") { "?" }})" else null
            val args = if (type == "doc") Docs.MIMES.toTypedArray() else null
            ctx.contentResolver.query(base, proj, sel, args, "${MediaStore.MediaColumns.DATE_ADDED} DESC")?.use { c ->
                while (c.moveToNext() && found.size < limit) {
                    val path = c.getString(3) ?: ""
                    if (path.contains("/${Config.ROOT}/")) continue
                    if (!includeCamera && path.startsWith("DCIM/Camera")) continue
                    val uri = ContentUris.withAppendedId(base, c.getLong(0))
                    if (uri.toString() in known) continue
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
            "doc" -> MediaStore.Files.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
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
