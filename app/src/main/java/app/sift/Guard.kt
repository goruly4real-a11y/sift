package app.sift

import android.content.Context
import android.util.Log

/**
 * Before touching native AI code we write "in flight: <component>". If the app dies (native crash, out-of-memory kill),
 * the next launch sees the leftover marker and switches that component off, so the app stays usable and tells you what broke.
 */
object Guard {
    val COMPONENTS = listOf("embedder", "llm", "speech", "vision")
    private var launched = false
    private fun sp(c: Context) = c.getSharedPreferences("guard", Context.MODE_PRIVATE)

    fun enter(c: Context, comp: String) { sp(c).edit().putString("inflight", comp).commit() }
    fun exit(c: Context) { sp(c).edit().remove("inflight").commit() }

    inline fun <T> run(c: Context, comp: String, block: () -> T): T {
        enter(c, comp)
        try { return block() } finally { exit(c) }
    }

    fun enabled(c: Context, comp: String) = !sp(c).getBoolean("off_$comp", false)
    fun offList(c: Context) = COMPONENTS.filter { !enabled(c, it) }
    fun trace(c: Context): String? = sp(c).getString("trace", null)

    fun reenable(c: Context) {
        val e = sp(c).edit(); COMPONENTS.forEach { e.remove("off_$it") }; e.remove("trace").remove("inflight").commit()
    }

    /** Once per process start. */
    @Synchronized fun onLaunch(c: Context) {
        if (launched) return
        launched = true
        val left = sp(c).getString("inflight", null)
        if (left != null) sp(c).edit().putBoolean("off_$left", true).remove("inflight").commit()
    }

    fun installCrashHandler(c: Context) {
        val prev = Thread.getDefaultUncaughtExceptionHandler()
        Thread.setDefaultUncaughtExceptionHandler { t, e ->
            try { sp(c).edit().putString("trace", Log.getStackTraceString(e).take(2500)).commit() } catch (_: Exception) {}
            prev?.uncaughtException(t, e)
        }
    }
}
