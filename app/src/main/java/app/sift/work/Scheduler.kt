package app.sift.work

import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.Notification
import android.content.Context
import android.content.pm.ServiceInfo
import androidx.work.*
import app.sift.Guard
import app.sift.ai.LlmHub
import app.sift.ai.ModelStore
import java.util.concurrent.TimeUnit

/** Automatic organizing: small chunks, only while charging + idle. */
class OrganizeWorker(ctx: Context, p: WorkerParameters) : CoroutineWorker(ctx, p) {
    override suspend fun doWork(): Result {
        Guard.onLaunch(applicationContext)
        if (!MemoryGuard.ok(applicationContext)) return Result.retry()
        val n = Pipeline(applicationContext).runBatch(limit = 5)
        if (n > 0) Scheduler.enqueueNext(applicationContext)
        return Result.success()
    }
}

/** "Organize now": runs to completion as a foreground service, so leaving the tab or closing the app doesn't stop it. */
class OrganizeNowWorker(ctx: Context, p: WorkerParameters) : CoroutineWorker(ctx, p) {
    private fun info(done: Int): ForegroundInfo {
        val nm = applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(NotificationChannel("organize", "Organizing media", NotificationManager.IMPORTANCE_LOW))
        val n: Notification = Notification.Builder(applicationContext, "organize")
            .setSmallIcon(android.R.drawable.stat_notify_sync)
            .setContentTitle("Organizing your media")
            .setContentText("$done items done")
            .setOngoing(true).build()
        return ForegroundInfo(1, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
    }

    override suspend fun doWork(): Result {
        Guard.onLaunch(applicationContext)
        var total = 0
        try { setForeground(info(0)) } catch (_: Exception) {}
        val useLlm = ModelStore.llmReady(applicationContext) && Guard.enabled(applicationContext, "llm")
        if (useLlm) LlmHub.acquire()          // keep the model loaded between batches
        try {
            while (!isStopped) {
                val n = Pipeline(applicationContext).runBatch(5, ignoreMemoryGuard = true)
                if (n == 0) break
                total += n
                setProgress(workDataOf("done" to total))
                try { setForeground(info(total)) } catch (_: Exception) {}
            }
        } finally { if (useLlm) LlmHub.release() }
        return Result.success(workDataOf("done" to total))
    }
}

object Scheduler {
    const val MANUAL = "sift-manual"
    private val idle = Constraints.Builder().setRequiresCharging(true).setRequiresDeviceIdle(true).build()

    fun schedulePeriodic(ctx: Context) {
        val req = PeriodicWorkRequestBuilder<OrganizeWorker>(6, TimeUnit.HOURS).setConstraints(idle).build()
        WorkManager.getInstance(ctx).enqueueUniquePeriodicWork("sift-periodic", ExistingPeriodicWorkPolicy.KEEP, req)
    }
    fun enqueueNext(ctx: Context) {
        val req = OneTimeWorkRequestBuilder<OrganizeWorker>().setConstraints(idle).build()
        WorkManager.getInstance(ctx).enqueueUniqueWork("sift-chain", ExistingWorkPolicy.APPEND_OR_REPLACE, req)
    }
    fun startManual(ctx: Context) {
        WorkManager.getInstance(ctx).enqueueUniqueWork(MANUAL, ExistingWorkPolicy.KEEP, OneTimeWorkRequestBuilder<OrganizeNowWorker>().build())
    }
    fun stopManual(ctx: Context) { WorkManager.getInstance(ctx).cancelUniqueWork(MANUAL) }
}
