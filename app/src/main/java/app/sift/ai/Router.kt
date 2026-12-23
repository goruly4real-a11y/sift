package app.sift.ai

import app.sift.Config

data class Topic(val folder: String, val desc: String)

/** Splits extracted text into the readable body and the image labels. */
data class Evidence(val body: String, val labels: List<String>) {
    val all: String get() = (body + " " + labels.joinToString(" ")).trim()
    companion object {
        fun parse(text: String): Evidence {
            val labels = Regex("\\[Visual] (.*)").findAll(text).flatMap { it.groupValues[1].split(", ") }
                .map { it.trim().lowercase() }.filter { it.isNotBlank() }.distinct().toList()
            val body = text.replace(Regex("\\[Visual] .*"), "").replace(Regex("\\[(On-screen text|Transcript)] "), "").trim()
            return Evidence(body, labels)
        }
    }
}

object Taxonomy {
    /** Seed topics matched by meaning. The LLM can still create new folders for text-rich items. */
    val topics = listOf(
        Topic("Recipes & Food", "recipe cooking ingredients meal food dish baking dessert snack dinner lunch breakfast"),
        Topic("Documents & IDs", "identity card passport driver licence certificate official document form number"),
        Topic("Code & Terminal", "programming code terminal command line software developer git error script"),
        Topic("Inspiration Quotes", "motivational quote inspiration mindset success discipline wisdom"),
        Topic("Memes & Funny", "meme funny joke humor laugh caption"),
        Topic("Chats & Messages", "chat conversation messages whatsapp telegram reply text message"),
        Topic("Social Media", "instagram tiktok twitter profile account followers following posts username"),
        Topic("Receipts & Payments", "receipt invoice payment transfer bank transaction amount naira balance"),
        Topic("Travel & Places", "travel trip vacation landmark hotel city airport tourist"),
        Topic("Animals & Pets", "animal pet dog cat bird wildlife zoo gorilla fur"),
        Topic("People & Selfies", "selfie portrait friends family people smiling group photo"),
        Topic("Study & Notes", "lecture notes study school university textbook homework exam course"),
        Topic("Design & UI", "app interface design ui ux mockup website layout screen"),
        Topic("Fitness & Health", "workout exercise gym fitness health muscle training"),
        Topic("Fashion & Style", "outfit clothes fashion style shoes dress"),
        Topic("Greetings & Holidays", "happy holiday greeting christmas new year eid celebration wishes"),
        Topic("News & Articles", "news article headline report breaking story"),
        Topic("Money & Business", "business money finance investing crypto startup market price"),
        Topic("Games & Anime", "game gaming anime manga character level player"),
        Topic("Music & Songs", "music song lyrics artist album singer beat"),
        Topic("Nature & Scenery", "nature landscape sunset mountain beach forest sky"),
        Topic("Cars & Vehicles", "car vehicle motorcycle engine truck automotive")
    )
    /** Sub-category words that become tags when found (dinner, snack, python…). */
    val subTags = listOf("breakfast", "lunch", "dinner", "snack", "dessert", "drink", "soup", "rice", "chicken", "pasta", "cake", "baking",
        "python", "javascript", "kotlin", "git", "linux", "android", "bash", "api", "css", "html",
        "motivation", "discipline", "success", "love", "funny", "workout", "diet", "math", "physics", "chemistry", "biology",
        "crypto", "invoice", "transfer", "birthday", "christmas", "new year", "eid", "wedding", "football", "anime", "selfie")
}

/** Which kinds of tags make sense for a folder. A terminal screenshot has no platform or @handle; an ID card must not be tagged with its contents. */
data class TagProfile(
    val platform: Boolean = false, val handles: Boolean = false, val tech: Boolean = false, val banks: Boolean = false,
    val subTags: Boolean = true, val nameHints: Boolean = true, val keywords: Int = 5, val labels: Int = 3
)

object Profiles {
    fun forFolder(folder: String): TagProfile = when (folder) {
        "Social Media" -> TagProfile(platform = true, handles = true, keywords = 4, labels = 0)
        "Chats & Messages" -> TagProfile(platform = true, keywords = 3, labels = 0)
        "Memes & Funny", "News & Articles", "Inspiration Quotes" -> TagProfile(platform = true, keywords = 4, labels = 0)
        "Code & Terminal" -> TagProfile(tech = true, subTags = false, nameHints = false, keywords = 0, labels = 0)
        "Documents & IDs" -> TagProfile(subTags = false, nameHints = false, keywords = 0, labels = 0)   // never tag personal details
        "Receipts & Payments" -> TagProfile(banks = true, subTags = false, nameHints = false, keywords = 0, labels = 0)
        "Greetings & Holidays" -> TagProfile(keywords = 2, labels = 0, nameHints = false)
        "Animals & Pets", "People & Selfies", "Nature & Scenery", "Cars & Vehicles", "Travel & Places" ->
            TagProfile(subTags = false, nameHints = false, keywords = 0, labels = 5)
        else -> TagProfile()
    }
}

/** Deterministic, category-aware tag extraction. Makes items findable by the details that matter for THEIR kind of content. */
object Tagger {
    private val PLATFORMS = mapOf("instagram" to "instagram", "insta" to "instagram", "tiktok" to "tiktok", "twitter" to "twitter",
        "whatsapp" to "whatsapp", "facebook" to "facebook", "telegram" to "telegram", "youtube" to "youtube", "snapchat" to "snapchat",
        "linkedin" to "linkedin", "pinterest" to "pinterest", "reddit" to "reddit", "x.com" to "twitter")
    private val STOP = ("this that with from have your what when where will would about there their they them then than also just like more most " +
        "some such into over only other being been were which while after before again very much many make made know need want " +
        "followers following posts post likes like reply share comment comments message messages send view home search edit story stories " +
        "reels profile settings notifications update download open close save back next done cancel okay yes the and for are you not but all can " +
        "has had was its our out too how why who get got one two see use using now new").split(" ").toSet()
    private val NAME_NOISE = setOf("screenshot", "screenshots", "image", "photo", "video", "audio", "whatsapp", "recording", "download", "file")
    private val TECH = listOf("git", "github", "npm", "node", "pip", "python", "pkg", "apt", "sudo", "bash", "termux", "gradle", "kotlin",
        "java", "docker", "ssh", "curl", "linux", "adb", "javascript", "html", "css", "react", "sql", "api", "android", "compose", "ollama")
    private val BANKS = listOf("opay", "palmpay", "kuda", "moniepoint", "gtbank", "gtb", "access bank", "zenith", "uba", "first bank",
        "fcmb", "wema", "sterling", "ecobank", "paystack", "flutterwave", "paypal", "cash app", "wise")
    private val MONEY_KINDS = listOf("transfer", "debit", "credit", "airtime", "data", "withdrawal", "deposit", "refund", "subscription")

    fun platform(hay: String): List<String> = PLATFORMS.filter { hay.contains(it.key) }.values.distinct()

    fun handles(body: String): List<String> =
        Regex("(?<![A-Za-z0-9])@[A-Za-z0-9_.]{3,}").findAll(body).map { it.value.lowercase().trimEnd('.') }
            .filter { !it.startsWith("@localhost") }.distinct().take(3).toList() +
        Regex("#[A-Za-z][A-Za-z0-9_]{3,}").findAll(body).map { it.value.lowercase() }.filter { it != "#include" && it != "#define" }.distinct().take(2).toList()

    fun keywords(body: String, max: Int): List<String> {
        if (max <= 0) return emptyList()
        val words = Regex("[A-Za-z][A-Za-z']{3,}").findAll(body).map { it.value.lowercase() }
            .filter { it !in STOP }.groupingBy { it }.eachCount()
        return words.entries.sortedWith(compareByDescending<Map.Entry<String, Int>> { it.value }.thenByDescending { it.key.length })
            .map { it.key }.take(max)
    }

    fun tech(body: String): List<String> {
        val b = body.lowercase()
        val tools = TECH.filter { Regex("(?<![a-z])" + Regex.escape(it) + "(?![a-z])").containsMatchIn(b) }
        val cmds = Regex("(?m)^[^\n]{0,40}[$#>]\\s+([a-z][a-z0-9._-]{1,20})").findAll(body).map { it.groupValues[1].lowercase() }.toList()
        val out = mutableListOf<String>()
        out += if (cmds.isNotEmpty()) "terminal" else "code"
        if (listOf("error", "failed", "exception", "traceback", "denied").any { b.contains(it) }) out += "error"
        if (b.contains("gradle") || b.contains("build")) out += "build"
        return (out + tools + cmds.filter { it.length > 1 }).distinct().take(8)
    }

    fun banks(hay: String): List<String> {
        val out = BANKS.filter { hay.contains(it) }.map { it.replace(" ", "") } + MONEY_KINDS.filter { hay.contains(it) }
        return (out + if (hay.contains("₦") || hay.contains("ngn") || hay.contains("naira")) listOf("naira") else emptyList()).distinct()
    }

    fun docType(b: String): String = when {
        b.contains("passport") -> "passport"
        b.contains("driver") -> "drivers-licence"
        b.contains("voter") -> "voters-card"
        b.contains("national id") || b.contains("national identity") -> "national-id"
        b.contains("certificate") -> "certificate"
        else -> "id"
    }

    fun nameTags(name: String): List<String> {
        val base = name.substringBeforeLast('.').lowercase()
        val t = mutableListOf<String>()
        if (base.contains("screenshot")) t += "screenshot"
        t += Regex("[a-z]{4,}").findAll(base).map { it.value }.filter { it !in NAME_NOISE && it !in setOf("img", "pxl", "vid") }.take(2)
        return t
    }

    /** Final tag list for an item: only the tag kinds that apply to its folder. */
    fun forItem(folder: String, ev: Evidence, name: String, base: List<String>): List<String> {
        val p = Profiles.forFolder(folder)
        val hay = (name + " " + ev.body).lowercase()
        val out = base.toMutableList()
        if (p.platform) out += platform(hay)
        if (p.handles) out += handles(ev.body)
        if (p.tech) out += tech(ev.body)
        if (p.banks) out += banks(hay)
        if (p.subTags) out += Taxonomy.subTags.filter { (hay + " " + ev.labels.joinToString(" ")).contains(it) }
        out += keywords(ev.body, p.keywords)
        out += ev.labels.take(p.labels)
        if (p.nameHints) out += nameTags(name)
        return Classifier.cleanTags(out, folder)
    }
}

class Router(private val embedder: Embedder) {
    private val topicVecs: List<Pair<Topic, FloatArray>> by lazy {
        if (embedder.isReal) Taxonomy.topics.map { it to embedder.embed(it.desc) } else emptyList()
    }

    private companion object {
        val CODE = listOf("sudo", "git ", "npm ", "pip ", "apt ", "pkg ", "def ", "function", "import ", "#include", "traceback", "console",
            "=>", "->", "bash", "termux", "cd ~", "~ $", "$ ", "exception", "error:", "gradle", "kotlin", "python", "localhost")
        val DOC = listOf("passport", "identity card", "national identity", "national id", "identification", "driver's licen", "drivers licen",
            "licence", "date of birth", "surname", "given names", "nationality", "voter", "valid until", "expiry date", "id no", "federal republic")
        val MONEY = listOf("transaction", "transfer", "receipt", "debit", "credit", "₦", "ngn", "payment", "amount", "balance", "account number", "successful")
        val GREET = listOf("happy", "merry", "christmas", "new year", "eid", "holiday", "season's", "greetings", "congratulations", "celebrat")
        val SOCIAL = listOf("followers", "following", "posts", "likes", "reply", "retweet", "profile", "bio", "message", "story")
        val ANIMAL = setOf("animal", "dog", "cat", "bird", "pet", "horse", "fish", "puppy", "kitten", "wildlife", "reptile", "insect", "cattle", "goat", "sheep", "cow", "rabbit")
        val FOOD = setOf("food", "dish", "cuisine", "meal", "dessert", "fruit", "vegetable", "baked goods", "recipe", "ingredient", "snack", "cake", "pizza")
        val PEOPLE = setOf("face", "smile", "selfie", "person", "skin", "hair", "beard", "eyebrow", "forehead", "chin", "cheek", "head", "facial expression", "portrait", "nose", "lip")
        val NATURE = setOf("sky", "mountain", "beach", "sea", "tree", "cloud", "lake", "sunset", "plant", "flower", "nature", "grass", "water", "landscape", "forest")
        val VEHICLE = setOf("car", "vehicle", "wheel", "motorcycle", "aircraft", "tire", "automotive", "land vehicle")
        fun hits(s: String, words: List<String>) = words.count { s.contains(it) }
    }

    /** Fast, high-precision routing. Returns null when the evidence isn't clear -> caller falls back to the LLM or "Unsorted". */
    fun route(type: String, text: String, name: String = "", textOnly: Boolean = false): Verdict? {
        val ev = Evidence.parse(text); val b = ev.body.lowercase(); val l = ev.labels.toSet()
        fun mk(folder: String, extra: List<String> = emptyList(), conf: Float = 0.85f): Verdict {
            val plat = if (Profiles.forFolder(folder).platform) Tagger.platform((name + " " + b).lowercase()).firstOrNull()?.let { "$it · " } ?: "" else ""
            val summary = when {
                folder == "Documents & IDs" -> "Identity / official document"
                ev.body.isNotBlank() -> plat + ev.body.replace('\n', ' ').take(90)
                else -> "$folder: ${ev.labels.take(3).joinToString(", ")}"
            }
            return Verdict(folder, summary.trim(), Classifier.cleanTags(extra, folder), emptyList(), conf)
        }
        fun mkLow(f: String, e: List<String> = emptyList()) = mk(f, e, 0.6f)      // a stray photo label is weak evidence
        if (textOnly) {   // vision model decides everything except clear text-only categories
            if (b.length >= 8) {
                if (hits(b, CODE) >= 2) return mk("Code & Terminal", listOf("code"))
                if (hits(b, DOC) >= 1) return mk("Documents & IDs", listOf("document", Tagger.docType(b)))
                if (hits(b, MONEY) >= 2) return mk("Receipts & Payments", listOf("payment"))
            }
            return null
        }
        if (b.length >= 8) {
            if (hits(b, CODE) >= 2) return mk("Code & Terminal", listOf("code"))
            if (hits(b, DOC) >= 1) return mk("Documents & IDs", listOf("document", Tagger.docType(b)))
            if (hits(b, MONEY) >= 2) return mk("Receipts & Payments", listOf("payment"))
            if (hits(b, SOCIAL) >= 2) {
                val extra = mutableListOf<String>()
                if (b.contains("followers") || b.contains("following")) extra += listOf("account", "profile")
                if (b.contains("story")) extra += "story"
                if (b.contains("likes") || b.contains("comment")) extra += "post"
                return mk("Social Media", extra)
            }
            if (hits(b, GREET) >= 1) return mk("Greetings & Holidays", listOf("greeting"))
        }
        if (b.length < 25) {
            // people first: a selfie must never be filed under animals/food because of a stray label
            if (l.count { it in PEOPLE } >= 2) return mkLow("People & Selfies")
            if (l.any { it in ANIMAL }) return mkLow("Animals & Pets", listOf("animal"))
            if (l.any { it in FOOD }) return mkLow("Recipes & Food", listOf("food"))
            if (l.count { it in NATURE } >= 2) return mkLow("Nature & Scenery")
            if (l.count { it in VEHICLE } >= 2) return mkLow("Cars & Vehicles")
        }
        if (topicVecs.isNotEmpty() && ev.all.length >= 3) {
            val q = embedder.embed(ev.all.take(400))
            var best = -1f; var second = -1f; var bi = -1; var si = -1
            topicVecs.forEachIndexed { i, (_, v) ->
                val sc = cosine(q, v)
                if (sc > best) { second = best; si = bi; best = sc; bi = i } else if (sc > second) { second = sc; si = i }
            }
            if (best >= Config.ROUTE_MIN) {
                // a close runner-up means the item genuinely belongs in two folders: link it, don't copy it
                val also = if (si >= 0 && second >= Config.ROUTE_MIN && second >= best - 0.08f) listOf(topicVecs[si].first.folder) else emptyList()
                return mk(topicVecs[bi].first.folder).copy(also = also, conf = ((best - 0.5f) / 0.3f).coerceIn(0.5f, 0.95f))
            }
        }
        return null
    }

    /** Guards against the small LLM inventing a folder that has nothing to do with the content. */
    fun supported(v: Verdict, text: String): Boolean {
        if (v.folder == "Unsorted") return true
        val ev = Evidence.parse(text).all.lowercase()
        val toks = (v.folder + " " + v.tags.joinToString(" ")).lowercase().split(Regex("[^a-z0-9]+")).filter { it.length >= 4 }
        if (toks.any { ev.contains(it.take(5)) }) return true
        if (embedder.isReal) return cosine(embedder.embed(v.folder + " " + v.tags.joinToString(" ")), embedder.embed(ev.take(400))) >= 0.35f
        return false
    }
}
