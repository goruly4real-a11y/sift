package app.sift.extract

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.media.MediaMetadataRetriever
import android.net.Uri
import com.google.mlkit.vision.common.InputImage
import com.google.mlkit.vision.label.ImageLabeling
import com.google.mlkit.vision.label.defaults.ImageLabelerOptions
import com.google.mlkit.vision.text.TextRecognition
import com.google.mlkit.vision.text.latin.TextRecognizerOptions
import kotlinx.coroutines.tasks.await

/** Everything read from a picture: text, labels with confidence, text blocks with their share of the picture, and size. */
data class Rich(val text: String, val labels: List<Pair<String, Float>>, val blocks: List<Pair<String, Float>>, val w: Int, val h: Int)

/** Swap for whisper.cpp / Moonshine later. Until then videos/audio rely on OCR, labels and filename. */
interface Transcriber { suspend fun transcribe(ctx: Context, uri: Uri): String }
object NoopTranscriber : Transcriber { override suspend fun transcribe(ctx: Context, uri: Uri) = "" }

object Extractors {
    var transcriber: Transcriber = NoopTranscriber
    private val ocr by lazy { TextRecognition.getClient(TextRecognizerOptions.DEFAULT_OPTIONS) }
    private val labeler by lazy { ImageLabeling.getClient(ImageLabelerOptions.Builder().setConfidenceThreshold(0.65f).build()) }

    /** Drops the status bar / nav bar strips (carrier name, clock, battery) and puts the biggest text first. */
    private suspend fun ocr(bmp: Bitmap): String {
        val res = ocr.process(InputImage.fromBitmap(bmp, 0)).await()
        val h = bmp.height.toFloat().coerceAtLeast(1f)
        return res.textBlocks
            .filter { b -> val r = b.boundingBox; r == null || (r.centerY() / h) in 0.06f..0.95f }
            .sortedByDescending { b -> b.boundingBox?.let { it.width() * it.height() } ?: 0 }
            .joinToString("\n") { it.text }.trim()
    }
    private suspend fun labels(bmp: Bitmap): String =
        labeler.process(InputImage.fromBitmap(bmp, 0)).await().take(6).joinToString(", ") { it.text.lowercase() }

    private fun merge(text: String, labels: String) = buildString {
        if (text.isNotBlank()) append(text)
        if (labels.isNotBlank()) append("\n[Visual] ").append(labels)
    }.trim()

    /** Decode downscaled so a 12MP photo never lands in RAM at full size. */
    fun decodeScaled(ctx: Context, uri: Uri, max: Int = 1024): Bitmap? {
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        ctx.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) }
        var sample = 1
        while (bounds.outWidth / sample > max * 2 || bounds.outHeight / sample > max * 2) sample *= 2
        val opts = BitmapFactory.Options().apply { inSampleSize = sample }
        return ctx.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, opts) }
    }

    /** OCR for text + on-device labels for what's in the picture (works for camera-roll photos with no text). */
    suspend fun image(ctx: Context, uri: Uri): String = imageRich(ctx, uri).text

    suspend fun imageRich(ctx: Context, uri: Uri): Rich {
        val bmp = decodeScaled(ctx, uri) ?: return Rich("", emptyList(), emptyList(), 0, 0)
        val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        try { ctx.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, bounds) } } catch (_: Exception) {}
        return try {
            val res = ocr.process(InputImage.fromBitmap(bmp, 0)).await()
            val h = bmp.height.toFloat().coerceAtLeast(1f)
            val total = (bmp.width.toFloat() * bmp.height).coerceAtLeast(1f)
            val kept = res.textBlocks.filter { b -> val r = b.boundingBox; r == null || (r.centerY() / h) in 0.06f..0.95f }
                .sortedByDescending { b -> b.boundingBox?.let { it.width() * it.height() } ?: 0 }
            val body = kept.joinToString("\n") { it.text }.trim()
            val blocks = kept.map { b -> b.text to ((b.boundingBox?.let { it.width() * it.height() } ?: 0) / total) }
            val labs = labeler.process(InputImage.fromBitmap(bmp, 0)).await().take(8).map { it.text.lowercase() to it.confidence }
            Rich(merge(body, labs.take(6).joinToString(", ") { it.first }), labs, blocks, bounds.outWidth, bounds.outHeight)
        } finally { bmp.recycle() }
    }

    suspend fun video(ctx: Context, uri: Uri): String {
        val out = StringBuilder()
        val r = MediaMetadataRetriever()
        try {
            r.setDataSource(ctx, uri)
            val durMs = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            for ((i, p) in listOf(0.15, 0.5, 0.85).withIndex()) {
                val frame = r.getFrameAtTime((durMs * p * 1000).toLong(), MediaMetadataRetriever.OPTION_CLOSEST_SYNC) ?: continue
                val small = Bitmap.createScaledBitmap(frame, 512, (512f * frame.height / frame.width).toInt().coerceAtLeast(1), true)
                frame.recycle()
                val t = ocr(small)
                val l = if (i == 1) labels(small) else ""   // label only the middle frame
                small.recycle()
                if (t.isNotBlank()) out.append("[On-screen text] ").append(t).append('\n')
                if (l.isNotBlank()) out.append("[Visual] ").append(l).append('\n')
            }
        } catch (_: Exception) {} finally { r.release() }
        val tr = transcriber.transcribe(ctx, uri)
        if (tr.isNotBlank()) out.append("[Transcript] ").append(tr)
        return out.toString().trim()
    }

    suspend fun audio(ctx: Context, uri: Uri): String = transcriber.transcribe(ctx, uri)

    suspend fun ocrOf(bmp: Bitmap): String = try { ocr(bmp) } catch (_: Exception) { "" }

    /** The middle frame of a video, for the vision model. */
    fun videoFrame(ctx: Context, uri: Uri): Bitmap? {
        val r = MediaMetadataRetriever()
        return try {
            r.setDataSource(ctx, uri)
            val durMs = r.extractMetadata(MediaMetadataRetriever.METADATA_KEY_DURATION)?.toLongOrNull() ?: 0L
            r.getFrameAtTime(durMs * 500, MediaMetadataRetriever.OPTION_CLOSEST_SYNC)
        } catch (_: Exception) { null } finally { r.release() }
    }

    /** Title / artist / album / genre embedded in an audio file. */
    fun audioMeta(ctx: Context, uri: Uri): String {
        val r = MediaMetadataRetriever()
        return try {
            r.setDataSource(ctx, uri)
            listOf(MediaMetadataRetriever.METADATA_KEY_TITLE, MediaMetadataRetriever.METADATA_KEY_ARTIST,
                MediaMetadataRetriever.METADATA_KEY_ALBUM, MediaMetadataRetriever.METADATA_KEY_GENRE)
                .mapNotNull { r.extractMetadata(it) }.joinToString(" ")
        } catch (_: Exception) { "" } finally { r.release() }
    }
}
