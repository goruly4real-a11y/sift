package app.sift.ai

import app.sift.data.MediaDao
import app.sift.data.TagEntry
import java.io.ByteArrayOutputStream
import java.util.Calendar
import java.util.Locale

/** The nine ways a tag can be derived, in order of importance, with how many each may contribute. */
object TagGroups {
    val NAMES = listOf("General view", "Center focus", "Repeated text", "Text on screen", "Special & unique text",
        "Unique visual features", "Unique visuals", "Purpose", "Other")
    val VIS = intArrayOf(24, 20, 14, 12, 10, 8, 6, 3, 3)    // = 100 visible
    val HID = intArrayOf(12, 10, 6, 6, 5, 4, 3, 2, 2)       // = 50 hidden
    const val TOTAL_VIS = 100
    const val TOTAL_HID = 50
}

class TagInput(
    val folder: String,
    val clipTags: List<String>,
    val vocabFull: FloatArray?, val vocabCenter: FloatArray?, val distinct: FloatArray?,
    val ocrBlocks: List<Pair<String, Float>>, val rawText: String,
    val mlLabels: List<Pair<String, Float>>, val facts: List<String>,
    val name: String, val path: String, val ts: Long, val width: Int, val height: Int, val type: String,
    val privateDoc: Boolean
)

object TagEngine {
    private val STOP = ("this that with from have your what when where will would about there their they them then than also just like more most " +
        "some such into over only other being been were which while after before again very much many make made know need want " +
        "followers following posts post likes reply share comment comments message messages send view home search edit story stories " +
        "reels profile settings notifications update download open close save back next done cancel okay yes the and for are you not but all can " +
        "has had was its our out too how why who get got one two see use using now new").split(" ").toSet()

    private val SYN = mapOf(
        "dog" to listOf("puppy", "canine"), "cat" to listOf("kitten", "feline"), "car" to listOf("vehicle", "automobile"),
        "selfie" to listOf("self portrait"), "food" to listOf("meal", "dish"), "smartphone" to listOf("phone", "mobile"),
        "cash" to listOf("money", "finance"), "football match" to listOf("soccer"), "a chat conversation" to listOf("messages", "conversation"),
        "beach" to listOf("seaside", "coast"), "sunset" to listOf("dusk", "evening sky"), "laptop" to listOf("computer", "notebook computer"),
        "wedding" to listOf("marriage", "ceremony"), "rice" to listOf("grain", "staple food"), "cake" to listOf("pastry", "baked goods"),
        "baby" to listOf("infant", "newborn"), "gorilla" to listOf("ape", "primate"), "monkey" to listOf("primate"),
        "mountain" to listOf("peak", "highland"), "river" to listOf("stream", "waterway"), "church service" to listOf("worship", "sermon"),
        "terminal commands" to listOf("command line", "shell"), "code editor" to listOf("programming", "source code"),
        "bank transfer receipt" to listOf("payment proof", "transaction"), "money" to listOf("cash", "finance"),
        "friends" to listOf("buddies", "group"), "family" to listOf("relatives", "household"), "kitchen" to listOf("cooking area"),
        "airport" to listOf("flight", "terminal building"), "hospital" to listOf("clinic", "healthcare"), "market" to listOf("bazaar", "trading place")
    )

    private val PURPOSE = mapOf(
        "Recipes & Food" to listOf("recipe idea", "cook later", "meal inspiration"),
        "Receipts & Payments" to listOf("proof of payment", "expense record"),
        "Code & Terminal" to listOf("coding reference", "command to remember", "debugging"),
        "Memes & Funny" to listOf("funny", "share with friends"),
        "People & Selfies" to listOf("personal memory", "people"),
        "Inspiration Quotes" to listOf("motivation", "reread later"),
        "Study & Notes" to listOf("study material", "revision"),
        "Documents & IDs" to listOf("official document", "keep safe"),
        "Design & UI" to listOf("design inspiration", "ui reference"),
        "Social Media" to listOf("social post", "profile reference"),
        "Chats & Messages" to listOf("conversation record", "proof of chat"),
        "Travel & Places" to listOf("travel memory", "place to visit"),
        "Animals & Pets" to listOf("pet memory", "wildlife"),
        "Nature & Scenery" to listOf("scenery", "wallpaper idea"),
        "Fashion & Style" to listOf("style inspiration", "outfit idea"),
        "Greetings & Holidays" to listOf("greeting", "celebration"),
        "Money & Business" to listOf("business idea", "finance reference"),
        "News & Articles" to listOf("read later", "news"),
        "Games & Anime" to listOf("gaming", "entertainment"),
        "Shopping & Products" to listOf("buy later", "product reference"),
        "Music & Songs" to listOf("listen again", "music")
    )

    private val SPECIALS = listOf(
        Regex("(?<![\\p{L}\\p{N}])@[\\p{L}\\p{N}_.]{3,}"),
        Regex("#[\\p{L}][\\p{L}\\p{N}_]{2,}"),
        Regex("[\\w.+-]+@[\\w-]+\\.[\\w.]+"),
        Regex("\\b[a-z0-9-]+\\.(?:com|ng|org|net|io|co|app|me|tv|ai)\\b", RegexOption.IGNORE_CASE),
        Regex("[₦\\$€£]\\s?\\d[\\d,]*(?:\\.\\d+)?"),
        Regex("\\d+(?:\\.\\d+)?%"),
        Regex("\\b\\d{1,2}[/-]\\d{1,2}[/-]\\d{2,4}\\b"),
        Regex("\\b(?:[A-Z][a-z]{2,}\\s){1,2}[A-Z][a-z]{2,}\\b"),
        Regex("\\b[A-Z]{4,}\\b"),
        Regex("\\b[A-Za-z]*\\d+[A-Za-z\\d]*\\b")
    )

    private fun words(s: String): List<String> =
        Regex("[\\p{L}][\\p{L}'-]{2,}").findAll(s.lowercase()).map { it.value.trim('\'', '-') }.filter { it.length >= 3 && it !in STOP }.toList()

    private fun top(arr: FloatArray, k: Int): List<Int> = arr.indices.sortedByDescending { arr[it] }.take(k)

    private fun special(text: String): List<String> {
        val out = LinkedHashSet<String>()
        for (re in SPECIALS) re.findAll(text).forEach { m ->
            val t = m.value.trim().lowercase()
            if (t.length in 3..40 && t.count { it.isDigit() } < 8) out.add(t)     // never keep long digit strings (account / phone numbers)
        }
        return out.toList()
    }

    private fun other(inp: TagInput, general: List<String>): List<String> {
        val out = ArrayList<String>()
        if (inp.ts > 0) {
            val cal = Calendar.getInstance().apply { timeInMillis = inp.ts }
            out += cal.get(Calendar.YEAR).toString()
            cal.getDisplayName(Calendar.MONTH, Calendar.LONG, Locale.ENGLISH)?.let { out += it.lowercase() }
            cal.getDisplayName(Calendar.DAY_OF_WEEK, Calendar.LONG, Locale.ENGLISH)?.let { out += it.lowercase() }
            val h = cal.get(Calendar.HOUR_OF_DAY)
            out += when { h < 5 -> "late night"; h < 12 -> "morning"; h < 17 -> "afternoon"; h < 21 -> "evening"; else -> "night time" }
        }
        val p = (inp.path + " " + inp.name).lowercase()
        if (p.contains("screenshot")) out += "screenshot"
        if (p.contains("whatsapp")) out += "whatsapp"
        if (p.contains("download")) out += "downloaded"
        if (p.contains("dcim/camera") || p.contains("camera")) out += "camera photo"
        listOf("telegram", "instagram", "snapchat", "tiktok", "facebook", "twitter").forEach { if (p.contains(it)) out += it }
        inp.name.substringAfterLast('.', "").lowercase().takeIf { it.length in 2..4 }?.let { out += it }
        val mp = inp.width.toLong() * inp.height / 1_000_000.0
        if (inp.width > 0) out += if (mp < 0.3) "low resolution" else if (mp >= 8.0) "high resolution" else "standard resolution"
        out += when (inp.type) { "image" -> "photo or image"; "video" -> "video"; "audio" -> "audio"; else -> "document" }
        general.take(14).forEach { g -> SYN[g]?.let { out += it } }
        return out
    }

    /** Returns (visible, hidden): one list of tags per group, most important group first. */
    fun build(inp: TagInput): Pair<List<List<String>>, List<List<String>>> {
        val vt = ClipVocab.tags
        val full = inp.vocabFull; val center = inp.vocabCenter
        val text = if (inp.privateDoc) "" else inp.rawText

        val g0 = ArrayList<String>(); g0 += inp.clipTags
        if (full != null) top(full, 100).forEach { g0 += vt[it] }

        val g1 = ArrayList<String>()
        if (full != null && center != null) {          // what RISES when you look only at the middle = the focus
            val s = FloatArray(center.size) { center[it] + 0.5f * (center[it] - full[it]) }
            top(s, 100).forEach { g1 += vt[it] }
        }

        val w = words(text)
        val g2 = w.groupingBy { it }.eachCount().entries.filter { it.value >= 2 }
            .sortedWith(compareByDescending<Map.Entry<String, Int>> { it.value }.thenByDescending { it.key.length }).map { it.key }

        val g3 = ArrayList<String>()
        if (!inp.privateDoc) { for ((t, _) in inp.ocrBlocks) g3 += words(t); if (g3.isEmpty()) g3 += w }

        val g4 = if (inp.privateDoc) emptyList() else special(text)

        val dz = inp.distinct
        val g5 = if (dz != null && full != null && dz.size == full.size) top(full, 70).sortedByDescending { dz[it] }.map { vt[it] } else emptyList()

        val g6 = inp.mlLabels.sortedByDescending { it.second }.filter { it.second >= 0.5f }.map { it.first } + inp.facts
        val g7 = (PURPOSE[inp.folder] ?: emptyList()) + listOf("save for later")
        val g8 = other(inp, g0)

        return allocate(listOf(g0, g1, g2, g3, g4, g5, g6, g7, g8))
    }

    /** Fill each group's quota in importance order; leftover room goes to the most important groups that still have candidates. */
    private fun allocate(cands: List<List<String>>): Pair<List<List<String>>, List<List<String>>> {
        val n = cands.size
        val seen = HashSet<String>()
        val pools = cands.map { c -> c.map { it.trim().lowercase() }.filter { it.length in 2..40 }.distinct().toMutableList() }
        val vis = List(n) { ArrayList<String>() }; val hid = List(n) { ArrayList<String>() }
        fun take(g: Int, into: MutableList<String>, k: Int) {
            val it = pools[g].iterator(); var c = 0
            while (c < k && it.hasNext()) { val t = it.next(); it.remove(); if (seen.add(t)) { into.add(t); c++ } }
        }
        fun total(l: List<List<String>>) = l.sumOf { it.size }
        for (g in 0 until n) take(g, vis[g], TagGroups.VIS[g])
        var guard = 0
        while (total(vis) < TagGroups.TOTAL_VIS && pools.any { it.isNotEmpty() } && guard++ < 400)
            for (g in 0 until n) if (total(vis) < TagGroups.TOTAL_VIS) take(g, vis[g], 1)
        for (g in 0 until n) take(g, hid[g], TagGroups.HID[g])
        guard = 0
        while (total(hid) < TagGroups.TOTAL_HID && pools.any { it.isNotEmpty() } && guard++ < 400)
            for (g in 0 until n) if (total(hid) < TagGroups.TOTAL_HID) take(g, hid[g], 1)
        return vis to hid
    }
}

/** Tags are stored as numbers (a shared dictionary holds each word once) in a tiny byte format: ~250 bytes for 150 tags. */
object TagCodec {
    private fun writeVar(o: ByteArrayOutputStream, value: Int) {
        var v = value
        while (v >= 0x80) { o.write((v and 0x7F) or 0x80); v = v ushr 7 }
        o.write(v)
    }

    fun encode(visible: List<List<Int>>, hidden: List<List<Int>>): ByteArray {
        val o = ByteArrayOutputStream()
        o.write(1)
        for (g in visible.indices) {
            writeVar(o, visible[g].size); writeVar(o, hidden[g].size)
            visible[g].forEach { writeVar(o, it) }; hidden[g].forEach { writeVar(o, it) }
        }
        return o.toByteArray()
    }

    fun decode(b: ByteArray): Pair<List<List<Int>>, List<List<Int>>>? {
        var p = 0
        fun readVar(): Int { var r = 0; var s = 0; while (true) { val x = b[p++].toInt() and 0xFF; r = r or ((x and 0x7F) shl s); if (x < 0x80) return r; s += 7 } }
        return try {
            if (b.isEmpty() || b[p++].toInt() != 1) return null
            val vis = ArrayList<List<Int>>(); val hid = ArrayList<List<Int>>()
            repeat(TagGroups.NAMES.size) {
                val nv = readVar(); val nh = readVar()
                vis += List(nv) { readVar() }; hid += List(nh) { readVar() }
            }
            vis to hid
        } catch (_: Exception) { null }
    }
}

/** word <-> number dictionary. The vocabulary words come first, so they get the smallest numbers (1 byte). */
class TagDict(private val dao: MediaDao) {
    private val ids = HashMap<String, Int>()
    private val pending = ArrayList<TagEntry>()
    private var next = 0

    suspend fun load() {
        dao.allTags().forEach { ids[it.tag] = it.id; if (it.id >= next) next = it.id + 1 }
        ClipVocab.tags.forEach { idOf(it) }        // makes sure the vocabulary owns the lowest numbers
        flush()
    }

    fun idOf(tag: String): Int = ids[tag] ?: next++.also { ids[tag] = it; pending += TagEntry(it, tag) }
    fun ids(l: List<List<String>>): List<List<Int>> = l.map { g -> g.map { idOf(it) } }

    suspend fun flush() { if (pending.isNotEmpty()) { dao.insertTags(pending.toList()); pending.clear() } }
}
