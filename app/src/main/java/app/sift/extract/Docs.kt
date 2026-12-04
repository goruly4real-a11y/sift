package app.sift.extract

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.pdf.PdfRenderer
import android.net.Uri
import java.util.zip.ZipInputStream

data class DocInfo(val text: String, val page: Bitmap?)

object Docs {
    val MIMES = listOf(
        "application/pdf", "text/plain", "text/markdown", "text/csv", "application/msword", "application/vnd.ms-powerpoint", "application/vnd.ms-excel",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/vnd.openxmlformats-officedocument.presentationml.presentation",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        "application/vnd.android.package-archive", "application/zip", "application/x-zip-compressed", "application/epub+zip"
    )

    fun ext(name: String) = name.substringAfterLast('.', "").lowercase()

    fun read(ctx: Context, uri: Uri, name: String, mime: String): DocInfo = try {
        val e = ext(name)
        when {
            mime == "application/pdf" || e == "pdf" -> pdf(ctx, uri)
            mime.startsWith("text/") || e in setOf("txt", "md", "csv", "log", "json") -> DocInfo(readText(ctx, uri, 2500), null)
            e in setOf("docx", "pptx", "xlsx") -> DocInfo(office(ctx, uri, e), null)
            else -> DocInfo("", null)
        }
    } catch (_: Exception) { DocInfo("", null) }

    private fun readText(ctx: Context, uri: Uri, max: Int): String =
        ctx.contentResolver.openInputStream(uri)?.use { ins ->
            val buf = ByteArray(max); val n = ins.read(buf)
            if (n > 0) String(buf, 0, n, Charsets.UTF_8) else ""
        }?.replace(Regex("\\s+"), " ")?.trim() ?: ""

    /** Renders page 1 so the vision model can look at it (and OCR can read it). */
    private fun pdf(ctx: Context, uri: Uri): DocInfo {
        val pfd = ctx.contentResolver.openFileDescriptor(uri, "r") ?: return DocInfo("", null)
        pfd.use {
            val r = PdfRenderer(it)
            r.use { renderer ->
                if (renderer.pageCount == 0) return DocInfo("", null)
                renderer.openPage(0).use { page ->
                    val w = 640
                    val h = (w * page.height.toFloat() / page.width).toInt().coerceAtLeast(1)
                    val bmp = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
                    bmp.eraseColor(Color.WHITE)
                    page.render(bmp, null, null, PdfRenderer.Page.RENDER_MODE_FOR_DISPLAY)
                    return DocInfo("", bmp)
                }
            }
        }
    }

    private fun office(ctx: Context, uri: Uri, e: String): String {
        val wanted = when (e) { "docx" -> listOf("word/document.xml"); "pptx" -> (1..3).map { "ppt/slides/slide$it.xml" }; else -> listOf("xl/sharedStrings.xml") }
        val sb = StringBuilder()
        ctx.contentResolver.openInputStream(uri)?.use { ins ->
            ZipInputStream(ins).use { z ->
                var entry = z.nextEntry
                while (entry != null && sb.length < 2500) {
                    if (entry.name in wanted) sb.append(z.readBytes().toString(Charsets.UTF_8).replace(Regex("<[^>]+>"), " ")).append(' ')
                    entry = z.nextEntry
                }
            }
        }
        return sb.toString().replace(Regex("\\s+"), " ").trim().take(2500)
    }
}
