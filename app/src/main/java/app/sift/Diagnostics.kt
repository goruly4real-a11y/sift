package app.sift

import android.app.ActivityManager
import android.app.ApplicationExitInfo
import android.content.Context
import android.os.Build
import app.sift.ai.ModelStore
import app.sift.extract.SpeechModel
import java.util.Date

object Diagnostics {
    private fun reason(r: Int) = when (r) {
        ApplicationExitInfo.REASON_CRASH -> "CRASH (Java exception)"
        ApplicationExitInfo.REASON_CRASH_NATIVE -> "NATIVE CRASH"
        ApplicationExitInfo.REASON_LOW_MEMORY -> "KILLED: LOW MEMORY"
        ApplicationExitInfo.REASON_SIGNALED -> "KILLED BY SIGNAL"
        ApplicationExitInfo.REASON_ANR -> "ANR (frozen)"
        ApplicationExitInfo.REASON_EXCESSIVE_RESOURCE_USAGE -> "EXCESSIVE RESOURCE USE"
        ApplicationExitInfo.REASON_USER_REQUESTED -> "user closed it"
        ApplicationExitInfo.REASON_EXIT_SELF -> "exited itself"
        else -> "other($r)"
    }

    fun report(ctx: Context): String = buildString {
        val am = ctx.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo().also { am.getMemoryInfo(it) }
        appendLine("Device: ${Build.MANUFACTURER} ${Build.MODEL}, Android ${Build.VERSION.RELEASE}")
        appendLine("RAM: ${mi.totalMem / 1_000_000} MB total, ${mi.availMem / 1_000_000} MB free")
        appendLine("LLM file: ${if (ModelStore.llmFile(ctx).exists()) ModelStore.llmFile(ctx).length() / 1_000_000 else 0} MB")
        appendLine("Embedder file: ${if (ModelStore.embedderFile(ctx).exists()) ModelStore.embedderFile(ctx).length() / 1_000_000 else 0} MB")
        appendLine("Speech model ready: ${SpeechModel.ready(ctx)}")
        appendLine("Vision: on=${Config.vision(ctx)} (${Config.visionChoice(ctx)}), files ready=${app.sift.ai.VisionStore.ready(ctx)}, last error: ${app.sift.ai.Vision.lastError.ifBlank { "none" }}")
        appendLine("Switched off after a crash: ${Guard.offList(ctx).ifEmpty { listOf("nothing") }.joinToString()}")
        Guard.trace(ctx)?.let { appendLine("\nLast Java error:\n$it") }
        if (Build.VERSION.SDK_INT >= 30) {
            appendLine("\nRecent app exits (newest first):")
            am.getHistoricalProcessExitReasons(ctx.packageName, 0, 5).forEach {
                appendLine("• ${reason(it.reason)} | ${it.description ?: "-"} | rss ${it.rss / 1_000_000} MB | ${Date(it.timestamp)}")
            }
        }
    }
}
