package app.sift.ai

import android.content.Context
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import java.io.File

object ModelStore {
    /** adb push model.task /sdcard/Android/data/app.sift/files/llm.task */
    fun llmFile(ctx: Context) = File(ctx.getExternalFilesDir(null), "llm.task")
    fun llmReady(ctx: Context) = llmFile(ctx).exists()
    fun embedderFile(ctx: Context) = File(ctx.getExternalFilesDir(null), "embedder.tflite")
}

/** One shared on-device model for the sorter and the chat avatar. Loaded lazily, freed when the last user releases it. */
object LlmHub {
    private val refLock = Any()
    private val engineLock = Any()
    private var refs = 0
    private var engine: LlmInference? = null

    fun acquire() = synchronized(refLock) { refs++ }

    fun release() {
        val zero = synchronized(refLock) { refs = (refs - 1).coerceAtLeast(0); refs == 0 }
        if (zero) Thread {   // don't block the UI thread while a generation finishes
            synchronized(engineLock) { if (synchronized(refLock) { refs == 0 }) { engine?.close(); engine = null } }
        }.start()
    }

    fun generate(ctx: Context, prompt: String): String = synchronized(engineLock) {
        val e = engine ?: LlmInference.createFromOptions(
            ctx.applicationContext,
            LlmInference.LlmInferenceOptions.builder()
                .setModelPath(ModelStore.llmFile(ctx).absolutePath)
                .setMaxTokens(1024)
                .build()
        ).also { engine = it }
        e.generateResponse(prompt)
    }
}
