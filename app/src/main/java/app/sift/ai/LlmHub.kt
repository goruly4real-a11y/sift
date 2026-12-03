package app.sift.ai

import android.content.Context
import app.sift.Guard
import com.google.mediapipe.tasks.genai.llminference.LlmInference
import java.io.File

object ModelStore {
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
        if (zero) Thread {
            synchronized(engineLock) { if (synchronized(refLock) { refs == 0 }) { try { engine?.close() } catch (_: Exception) {}; engine = null } }
        }.start()
    }

    /** Free the model right now (used before deleting its file). */
    fun unload() = synchronized(engineLock) { try { engine?.close() } catch (_: Exception) {}; engine = null }

    /** Qwen2.5 instruct format (the default downloaded model). */
    private fun wrap(p: String) = "<|im_start|>system\nYou are a precise assistant.<|im_end|>\n<|im_start|>user\n$p<|im_end|>\n<|im_start|>assistant\n"

    fun generate(ctx: Context, prompt: String): String = synchronized(engineLock) {
        if (!Guard.enabled(ctx, "llm")) throw IllegalStateException("AI model is switched off after a crash (Setup → Diagnostics)")
        Guard.run(ctx, "llm") {
            val e = engine ?: LlmInference.createFromOptions(
                ctx.applicationContext,
                LlmInference.LlmInferenceOptions.builder()
                    .setModelPath(ModelStore.llmFile(ctx).absolutePath)
                    .setMaxTokens(1280)       // matches the model's 1280-token context; prompt + answer must fit
                    .build()
            ).also { engine = it }
            e.generateResponse(wrap(prompt)).replace("<|im_end|>", "").trim()
        }
    }
}
