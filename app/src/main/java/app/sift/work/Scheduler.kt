package app.sift.work

import android.content.Context
import androidx.work.*
import java.util.concurrent.TimeUnit

class OrganizeWorker(ctx: Context, p: WorkerParameters) : CoroutineWorker(ctx, p) {
    override suspend fun doWork(): Result {
        app.sift.Guard.onLaunch(applicationContext)
        if (!MemoryGuard.ok(applicationContext)) return Result.retry()
        val n = Pipeline(applicationContext).runBatch(limit = 5)
        if (n > 0) Scheduler.enqueueNext(applicationContext)   // small resumable chunks
        return Result.success()
    }
}

object Scheduler {
    private val idle = Constraints.Builder().setRequiresCharging(true).setRequiresDeviceIdle(true).build()

    /** Periodic background organizing: only when charging AND device idle. */
    fun schedulePeriodic(ctx: Context) {
        val req = PeriodicWorkRequestBuilder<OrganizeWorker>(6, TimeUnit.HOURS).setConstraints(idle).build()
        WorkManager.getInstance(ctx).enqueueUniquePeriodicWork("sift-periodic", ExistingPeriodicWorkPolicy.KEEP, req)
    }
    fun enqueueNext(ctx: Context) {
        val req = OneTimeWorkRequestBuilder<OrganizeWorker>().setConstraints(idle).build()
        WorkManager.getInstance(ctx).enqueueUniqueWork("sift-chain", ExistingWorkPolicy.APPEND_OR_REPLACE, req)
    }
}
