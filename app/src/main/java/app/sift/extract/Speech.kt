package app.sift.extract

import android.content.Context
import android.media.MediaCodec
import android.media.MediaExtractor
import android.media.MediaFormat
import android.net.Uri
import com.k2fsa.sherpa.onnx.*
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import org.apache.commons.compress.archivers.tar.TarArchiveInputStream
import org.apache.commons.compress.compressors.bzip2.BZip2CompressorInputStream
import java.io.*
import java.net.HttpURLConnection
import java.net.URL
import java.nio.ByteOrder
import kotlin.math.min

/** Decodes any audio track (mp3/aac/m4a/mp4/opus…) to mono 16 kHz float PCM using the phone's own codecs. */
object AudioDecoder {
    private class FloatBuf { var a = FloatArray(1 shl 16); var n = 0
        fun add(v: Float) { if (n == a.size) a = a.copyOf(n * 2); a[n++] = v } }

    fun decode16k(ctx: Context, uri: Uri, maxSec: Int = 90): FloatArray? {
        val ex = MediaExtractor()
        var codec: MediaCodec? = null
        try {
            ex.setDataSource(ctx, uri, null)
            var track = -1; var fmt: MediaFormat? = null
            for (i in 0 until ex.trackCount) {
                val f = ex.getTrackFormat(i)
                if (f.getString(MediaFormat.KEY_MIME)?.startsWith("audio/") == true) { track = i; fmt = f; break }
            }
            if (track < 0 || fmt == null) return null
            ex.selectTrack(track)
            codec = MediaCodec.createDecoderByType(fmt.getString(MediaFormat.KEY_MIME)!!)
            codec.configure(fmt, null, null, 0); codec.start()
            var rate = fmt.getInteger(MediaFormat.KEY_SAMPLE_RATE)
            var ch = fmt.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
            val mono = FloatBuf(); val info = MediaCodec.BufferInfo()
            var eosIn = false; var eosOut = false
            while (!eosOut && mono.n < rate * maxSec) {
                if (!eosIn) {
                    val ii = codec.dequeueInputBuffer(10_000)
                    if (ii >= 0) {
                        val buf = codec.getInputBuffer(ii)!!
                        val n = ex.readSampleData(buf, 0)
                        if (n < 0) { codec.queueInputBuffer(ii, 0, 0, 0, MediaCodec.BUFFER_FLAG_END_OF_STREAM); eosIn = true }
                        else { codec.queueInputBuffer(ii, 0, n, ex.sampleTime, 0); ex.advance() }
                    }
                }
                val oi = codec.dequeueOutputBuffer(info, 10_000)
                if (oi >= 0) {
                    val ob = codec.getOutputBuffer(oi)!!
                    ob.position(info.offset); ob.limit(info.offset + info.size)
                    val sb = ob.order(ByteOrder.nativeOrder()).asShortBuffer()
                    val frames = sb.remaining() / ch
                    for (f in 0 until frames) { var s = 0f; for (c in 0 until ch) s += sb.get() / 32768f; mono.add(s / ch) }
                    codec.releaseOutputBuffer(oi, false)
                    if (info.flags and MediaCodec.BUFFER_FLAG_END_OF_STREAM != 0) eosOut = true
                } else if (oi == MediaCodec.INFO_OUTPUT_FORMAT_CHANGED) {
                    val nf = codec.outputFormat
                    rate = nf.getInteger(MediaFormat.KEY_SAMPLE_RATE); ch = nf.getInteger(MediaFormat.KEY_CHANNEL_COUNT)
                }
            }
            if (mono.n == 0) return null
            if (rate == 16000) return mono.a.copyOf(mono.n)
            val outN = (mono.n.toLong() * 16000 / rate).toInt()          // linear resample
            return FloatArray(outN) { i ->
                val pos = i.toDouble() * rate / 16000; val i0 = pos.toInt().coerceAtMost(mono.n - 1)
                val i1 = (i0 + 1).coerceAtMost(mono.n - 1); val fr = (pos - i0).toFloat()
                mono.a[i0] * (1 - fr) + mono.a[i1] * fr
            }
        } catch (_: Exception) { return null }
        finally { try { codec?.stop(); codec?.release() } catch (_: Exception) {}; ex.release() }
    }
}

/** Whisper tiny.en (int8) via sherpa-onnx. ~110 MB download, stored in the app's private folder. */
object SpeechModel {
    private const val URL_ARCHIVE = "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2"
    fun dir(ctx: Context) = File(ctx.getExternalFilesDir(null), "asr")
    fun ready(ctx: Context) = listOf("encoder.onnx", "decoder.onnx", "tokens.txt").all { File(dir(ctx), it).exists() }

    /** Works for the downloaded stream and for a user-picked .tar.bz2 file. */
    fun installFromStream(ctx: Context, input: InputStream): Boolean = try {
        val d = dir(ctx).also { it.mkdirs() }
        TarArchiveInputStream(BZip2CompressorInputStream(BufferedInputStream(input, 1 shl 16))).use { tar ->
            while (true) {
                val e = tar.nextEntry ?: break
                if (e.isDirectory) continue
                val n = e.name.substringAfterLast('/')
                val target = when {
                    n.contains("encoder") && n.endsWith(".onnx") -> "encoder.onnx"
                    n.contains("decoder") && n.endsWith(".onnx") -> "decoder.onnx"
                    n.endsWith("tokens.txt") -> "tokens.txt"
                    else -> null
                } ?: continue
                val dest = File(d, target)
                if (dest.exists() && !n.contains("int8")) continue      // prefer the small int8 files
                val tmp = File(d, "$target.part")
                tmp.outputStream().use { o -> tar.copyTo(o) }
                dest.delete(); tmp.renameTo(dest)
            }
        }
        ready(ctx)
    } catch (_: Exception) { false }

    suspend fun download(ctx: Context, onStatus: (String) -> Unit): Boolean = withContext(Dispatchers.IO) {
        try {
            val c = URL(URL_ARCHIVE).openConnection() as HttpURLConnection
            c.connectTimeout = 20_000; c.readTimeout = 30_000; c.instanceFollowRedirects = true
            val total = c.contentLengthLong
            var read = 0L; var lastShown = 0L
            val counting = object : FilterInputStream(c.inputStream) {
                override fun read(b: ByteArray, off: Int, len: Int): Int {
                    val n = super.read(b, off, len)
                    if (n > 0) { read += n; if (read - lastShown > 2_000_000) { lastShown = read
                        onStatus("Downloading speech model… ${read / 1_000_000} MB" + if (total > 0) " / ${total / 1_000_000} MB" else "") } }
                    return n
                }
            }
            onStatus("Downloading speech model…")
            val ok = installFromStream(ctx, counting)
            c.disconnect(); ok
        } catch (_: Exception) { false }
    }
}

object SherpaTranscriber : Transcriber {
    private var rec: OfflineRecognizer? = null

    @Synchronized private fun get(ctx: Context): OfflineRecognizer? {
        rec?.let { return it }
        if (!SpeechModel.ready(ctx)) return null
        val d = SpeechModel.dir(ctx)
        val config = OfflineRecognizerConfig(
            featConfig = FeatureConfig(sampleRate = 16000, featureDim = 80),
            modelConfig = OfflineModelConfig(
                whisper = OfflineWhisperModelConfig(
                    encoder = File(d, "encoder.onnx").absolutePath,
                    decoder = File(d, "decoder.onnx").absolutePath,
                    language = "en", task = "transcribe"),
                tokens = File(d, "tokens.txt").absolutePath,
                numThreads = 2))
        return OfflineRecognizer(config = config).also { rec = it }
    }

    /** Whisper handles 30 s windows, so long audio is cut up. Capped at 90 s to protect battery. */
    override suspend fun transcribe(ctx: Context, uri: Uri): String = withContext(Dispatchers.Default) {
        if (!SpeechModel.ready(ctx) || !app.sift.Guard.enabled(ctx, "speech")) return@withContext ""
        app.sift.Guard.run(ctx, "speech") {
            val pcm = AudioDecoder.decode16k(ctx, uri, 90)
            val r = if (pcm != null && pcm.size >= 16000) get(ctx) else null
            if (pcm == null || r == null) "" else {
                val sb = StringBuilder(); var off = 0
                try {
                    while (off < pcm.size) {
                        val end = min(off + 30 * 16000, pcm.size)
                        val st = r.createStream()
                        st.acceptWaveform(pcm.copyOfRange(off, end), 16000)
                        r.decode(st); sb.append(r.getResult(st).text.trim()).append(' ')
                        st.release(); off = end
                    }
                } catch (_: Exception) {}
                sb.toString().trim()
            }
        }
    }

    /** Free the model's RAM after each batch. */
    @Synchronized fun release() { rec?.release(); rec = null }
}
