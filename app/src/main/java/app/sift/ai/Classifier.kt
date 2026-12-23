package app.sift.ai

import org.json.JSONObject

data class Verdict(val folder: String, val summary: String, val tags: List<String>, val also: List<String> = emptyList(),
                   val conf: Float = 0.8f, val alts: List<Pair<String, Float>> = emptyList())

class Classifier(private val gen: ((String) -> String)?) {
    companion object {
        const val MAX_FOLDERS = 60
        /** Brands/carriers/apps are tags, never folders. */
        val BRANDS = setOf("airtel", "mtn", "glo", "etisalat", "9mobile", "opay", "palmpay", "kuda", "moniepoint", "gtbank", "zenith", "uba",
            "instagram", "tiktok", "whatsapp", "facebook", "twitter", "telegram", "youtube", "snapchat", "google", "apple", "samsung",
            "tecno", "infinix", "itel", "amazon", "jumia", "netflix", "spotify", "paystack", "flutterwave", "nigeria", "android", "iphone")
        val GENERIC = setOf("images", "image", "videos", "video", "audio", "music", "photos", "photo", "downloads",
            "download", "screenshots", "screenshot", "media", "misc", "files", "pictures", "other")

        fun cleanFolder(raw: String): String =
            raw.replace(Regex("[^A-Za-z0-9 &'-]"), "").trim().split(Regex("\\s+")).filter { it.isNotBlank() }
                .take(3).joinToString(" ") { it.replaceFirstChar(Char::uppercase) }

        fun cleanTags(list: List<String>, folder: String): List<String> =
            list.map { it.lowercase().replace(Regex("[^a-z0-9 -]"), "").trim() }
                .filter { it.isNotBlank() && it != folder.lowercase() }.distinct().take(10)
    }

    /** [folders] = existing folder -> its most common tags, so the model reuses what's already there. */
    fun classify(type: String, name: String, text: String, folders: Map<String, List<String>>): Verdict {
        if (gen == null) {
            val labels = Regex("\\[Visual] (.*)").find(text)?.groupValues?.get(1)?.split(", ") ?: emptyList()
            return Verdict("Unsorted", name, cleanTags(labels, ""))
        }
        val existing = if (folders.isEmpty()) "none yet" else
            folders.entries.take(8).joinToString("\n") { "- ${it.key} (tags: ${it.value.take(3).joinToString(", ")})" }
        val prompt = """
You organize a phone's media library. Each item goes into ONE topical folder, plus tags.
- Folder = the specific topic/collection (1-3 words, Title Case). Examples: Recipes, Inspiration Quotes, Coding Tips, Memes, Receipts, Travel, Pets, Workout Ideas, Design Inspiration.
- NEVER use generic folders like Images, Videos, Audio, Photos, Downloads, Screenshots, Media.
- The folder is the TOPIC of the main content. NEVER name a folder after a company, brand, carrier, app, country or person (those go in tags).
- Small text in a corner or status bar (carrier name, clock) is NOT the topic.
- Tags = 3-6 lowercase words. Put the sub-category FIRST (e.g. in Recipes: dinner, snack, dessert), then descriptors.
- Reuse an existing folder ONLY if the content is clearly the same topic. When unsure, answer "Unsorted".
- Use ONLY the extracted text below. If it does not clearly show a topic, answer folder "Unsorted". Never guess.

Existing folders:
$existing

Example: text "Garlic butter pasta. 200g spaghetti, 4 cloves garlic" ->
{"folder":"Recipes","summary":"Garlic butter pasta recipe","tags":["dinner","pasta","quick"]}
Example: text "Discipline is choosing what you want most over what you want now" ->
{"folder":"Inspiration Quotes","summary":"Quote about discipline","tags":["discipline","motivation"]}
Example: text "git rebase -i HEAD~3 squash commits" ->
{"folder":"Coding Tips","summary":"Git interactive rebase tip","tags":["git","terminal"]}

Example: text "ok see you tomorrow" ->
{"folder":"Unsorted","summary":"Short chat message","tags":[]}

Now classify this item.
Type: $type
File name: $name
Extracted text: ${text.take(400).ifBlank { "(none)" }}
Reply with ONLY JSON: {"folder":"...","summary":"one sentence","tags":["..."]}
""".trimIndent()
        return try {
            val raw = gen.invoke(prompt)
            val j = JSONObject(raw.substring(raw.indexOf('{'), raw.lastIndexOf('}') + 1))
            val folder = normalize(j.optString("folder"), folders.keys)
            val tags = j.optJSONArray("tags")?.let { a -> List(a.length()) { a.getString(it) } } ?: emptyList()
            Verdict(folder, j.optString("summary", name).ifBlank { name }, cleanTags(tags, folder))
        } catch (_: Exception) { Verdict("Unsorted", name, emptyList()) }
    }

    /** Stops "Recipe"/"Recipes"/"recipes " becoming three folders; bans generic names. */
    fun normalize(raw: String, existing: Collection<String>): String {
        val clean = cleanFolder(raw)
        if (clean.isBlank() || clean.lowercase() in GENERIC) return "Unsorted"
        if (clean.lowercase().split(' ').any { it in BRANDS }) return "Unsorted"
        fun key(s: String) = s.lowercase().replace("&", "and").removeSuffix("s")
        existing.firstOrNull { key(it) == key(clean) }?.let { return it }
        return if (existing.size >= MAX_FOLDERS) "Unsorted" else clean
    }
}
