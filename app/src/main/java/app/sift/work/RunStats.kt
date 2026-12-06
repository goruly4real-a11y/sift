package app.sift.work

import android.content.Context

/** Timing of the last "Organize now" run, so slowness can be diagnosed from the phone (shown in Setup). */
object RunStats {
    @Volatile var active = false
    private var startedAt = 0L
    private var items = 0
    private var readMs = 0L; private var decideMs = 0L; private var saveMs = 0L
    @Volatile var memoryWaits = 0
    @Volatile var visionOk = 0
    @Volatile var visionFail = 0
    private fun sp(c: Context) = c.getSharedPreferences("runstats", Context.MODE_PRIVATE)

    @Synchronized fun reset() { active = true; startedAt = System.currentTimeMillis(); items = 0; readMs = 0; decideMs = 0; saveMs = 0; memoryWaits = 0; visionOk = 0; visionFail = 0 }
    @Synchronized fun add(ctx: Context, read: Long, decide: Long, save: Long) {
        if (!active) return
        items++; readMs += read; decideMs += decide; saveMs += save; persist(ctx, "still running")
    }
    @Synchronized fun finish(ctx: Context, reason: String) { if (active) persist(ctx, reason); active = false }

    private fun persist(ctx: Context, state: String) {
        val secs = (System.currentTimeMillis() - startedAt) / 1000
        val n = items.coerceAtLeast(1)
        fun s(ms: Long) = "%.1f".format(ms / 1000.0 / n)
        sp(ctx).edit().putString("summary",
            "$items items in ${secs / 60}m ${secs % 60}s (avg ${secs / n}s each: reading ${s(readMs)}s, deciding ${s(decideMs)}s, saving ${s(saveMs)}s). " +
            "Memory pauses: $memoryWaits. Vision looked at $visionOk, fell back to rules for $visionFail. Status: $state.").commit()
    }
    fun summary(ctx: Context): String = sp(ctx).getString("summary", "no run yet") ?: "no run yet"
}
