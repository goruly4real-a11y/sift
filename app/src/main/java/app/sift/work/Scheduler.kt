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
import app.sift.ai.Models
import app.sift.ai.Vision
import app.sift.data.ItemOps
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.coroutineScope
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import java.util.concurrent.TimeUnit

/** Automatic organizing: small chunks, only while charging + idle. */
class OrganizeWorker(ctx: Context, p: WorkerParameters) : CoroutineWorker(ctx, p) {
    override suspend fun doWork(): Result {
        Guard.onLaunch(applicationContext)
        if (!MemoryGuard.ok(applicationContext)) return Result.retry()
        val p = Pipeline(applicationContext)
        val n = try { p.runBatch(limit = 5) } finally { p.close() }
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
        RunStats.reset()
        try { setForeground(info(0)) } catch (_: Exception) {}
        val useLlm = ModelStore.llmReady(applicationContext) && Guard.enabled(applicationContext, "llm")
        if (useLlm) LlmHub.acquire()          // keep the model loaded for the whole run
        val useVision = Vision.available(applicationContext)
        if (useVision) Vision.acquire()
        val pipeline = Pipeline(applicationContext)
        var reason = "everything is sorted"
        var waits = 0
        try {
            while (!isStopped) {
                val n = pipeline.runBatch(10, lenient = true)
                if (n > 0) {
                    total += n; waits = 0
                    setProgress(workDataOf("done" to total))
                    try { setForeground(info(total)) } catch (_: Exception) {}
                    continue
                }
                if (pipeline.lastStop == "memory" && waits < 24) {      // phone is short on RAM: wait, don't quit
                    waits++; RunStats.memoryWaits++; delay(15_000); continue
                }
                if (pipeline.lastStop == "memory") reason = "phone kept running low on memory"
                break
            }
            if (isStopped) reason = "stopped by you"
        } finally {
            pipeline.close(); if (useLlm) LlmHub.release(); if (useVision) Vision.release(); RunStats.finish(applicationContext, reason)
        }
        return Result.success(workDataOf("done" to total))
    }
}

/** Model downloads run as a foreground job: they survive leaving the tab/app, show progress in the notification,
 *  resume after a dropped connection, and restart on their own when the network returns. */
class DownloadWorker(ctx: Context, p: WorkerParameters) : CoroutineWorker(ctx, p) {
    private fun info(msg: String): ForegroundInfo {
        val nm = applicationContext.getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(NotificationChannel("downloads", "Model downloads", NotificationManager.IMPORTANCE_LOW))
        val n: Notification = Notification.Builder(applicationContext, "downloads")
            .setSmallIcon(android.R.drawable.stat_sys_download)
            .setContentTitle("Downloading AI models")
            .setContentText(msg).setOngoing(true).build()
        return ForegroundInfo(2, n, ServiceInfo.FOREGROUND_SERVICE_TYPE_DATA_SYNC)
    }

    override suspend fun doWork(): Result = coroutineScope {
        val hadEmb = Models.embedderReady(applicationContext)
        try { setForeground(info("Starting…")) } catch (_: Exception) {}
        val ch = Channel<String>(Channel.CONFLATED)
        val reporter = launch {
            for (m in ch) { setProgress(workDataOf("msg" to m)); try { setForeground(info(m)) } catch (_: Exception) {} }
        }
        val ok = Models.downloadAll(applicationContext) { ch.trySend(it) }
        ch.close(); reporter.join()
        if (!ok) return@coroutineScope if (runAttemptCount >= 8) Result.failure() else Result.retry()
        if (!hadEmb) { setProgress(workDataOf("msg" to "Updating search index…")); ItemOps.reembedAll(applicationContext) }
        Result.success()
    }
}

object Scheduler {
    const val DOWNLOAD = "sift-download"
    fun startDownload(ctx: Context) {
        val req = OneTimeWorkRequestBuilder<DownloadWorker>()
            .setConstraints(Constraints.Builder().setRequiredNetworkType(NetworkType.CONNECTED).build())
            .setBackoffCriteria(BackoffPolicy.LINEAR, 15, TimeUnit.SECONDS).build()
        WorkManager.getInstance(ctx).enqueueUniqueWork(DOWNLOAD, ExistingWorkPolicy.KEEP, req)
    }
    fun stopDownload(ctx: Context) { WorkManager.getInstance(ctx).cancelUniqueWork(DOWNLOAD) }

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
