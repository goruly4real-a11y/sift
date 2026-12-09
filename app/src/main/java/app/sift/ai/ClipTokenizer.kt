package app.sift.ai

import org.json.JSONArray
import org.json.JSONObject
import java.util.regex.Pattern

/** Byte-level BPE exactly like OpenAI CLIP. Built from the Hugging Face tokenizer.json (vocab + merges). */
class ClipTokenizer(json: String) {
    private val vocab = HashMap<String, Int>()
    private val ranks = HashMap<String, Int>()
    private val byteEnc = HashMap<Int, String>()
    private val cache = HashMap<String, List<String>>()
    private val pat = Pattern.compile(
        "<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+", Pattern.CASE_INSENSITIVE)
    val sot: Int
    val eot: Int

    init {
        val model = JSONObject(json).getJSONObject("model")
        val v = model.getJSONObject("vocab")
        val keys = v.keys()
        while (keys.hasNext()) { val k = keys.next(); vocab[k] = v.getInt(k) }
        val merges = model.getJSONArray("merges")
        for (i in 0 until merges.length()) {
            val e = merges.get(i)
            val key = if (e is JSONArray) e.getString(0) + " " + e.getString(1) else e.toString()
            ranks[key] = i
        }
        sot = vocab["<|startoftext|>"] ?: 49406
        eot = vocab["<|endoftext|>"] ?: 49407
        // bytes_to_unicode()
        val bs = ArrayList<Int>()
        for (c in '!'.code..'~'.code) bs.add(c)
        for (c in 0xA1..0xAC) bs.add(c)
        for (c in 0xAE..0xFF) bs.add(c)
        val cs = ArrayList<Int>(bs)
        var n = 0
        for (b in 0 until 256) if (b !in bs) { bs.add(b); cs.add(256 + n); n++ }
        for (i in bs.indices) byteEnc[bs[i]] = cs[i].toChar().toString()
    }

    private fun bpe(token: String): List<String> {
        cache[token]?.let { return it }
        var word: List<String> = ArrayList<String>().also { w ->
            for (i in 0 until token.length - 1) w.add(token[i].toString())
            w.add(token.last().toString() + "</w>")
        }
        while (word.size > 1) {
            var bestRank = Int.MAX_VALUE; var first = ""; var second = ""; var found = false
            for (i in 0 until word.size - 1) {
                val r = ranks[word[i] + " " + word[i + 1]]
                if (r != null && r < bestRank) { bestRank = r; first = word[i]; second = word[i + 1]; found = true }
            }
            if (!found) break
            val nw = ArrayList<String>()
            var i = 0
            while (i < word.size) {
                if (i < word.size - 1 && word[i] == first && word[i + 1] == second) { nw.add(first + second); i += 2 }
                else { nw.add(word[i]); i++ }
            }
            word = nw
        }
        cache[token] = word
        return word
    }

    /** Token ids including start/end tokens, at most [maxLen] long (no padding). */
    fun encode(text: String, maxLen: Int = 77): IntArray {
        val clean = text.replace(Regex("\\s+"), " ").trim().lowercase()
        val ids = ArrayList<Int>()
        ids.add(sot)
        val m = pat.matcher(clean)
        while (m.find() && ids.size < maxLen - 1) {
            val sb = StringBuilder()
            for (b in m.group().toByteArray(Charsets.UTF_8)) sb.append(byteEnc[b.toInt() and 255])
            if (sb.isEmpty()) continue
            for (piece in bpe(sb.toString())) vocab[piece]?.let { if (ids.size < maxLen - 1) ids.add(it) }
        }
        ids.add(eot)
        return ids.toIntArray()
    }
}
