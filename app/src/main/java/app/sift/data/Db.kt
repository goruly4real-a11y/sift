package app.sift.data

import android.content.Context
import androidx.room.*
import androidx.room.migration.Migration
import androidx.sqlite.db.SupportSQLiteDatabase
import java.nio.ByteBuffer

@Entity(tableName = "media", indices = [Index("sourceUri", unique = true)])
data class MediaItem(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val sourceUri: String,
    val type: String,            // image | video | audio
    val name: String,
    val folder: String,          // topical collection, e.g. "Recipes"
    val summary: String,
    val tags: String,            // comma-separated sub-categories + descriptors, e.g. "dinner,pasta"
    val extractedText: String,
    val outputUri: String?,      // organized copy (null when mirroring is off)
    val embedding: ByteArray?,
    val deleted: Boolean = false, // tombstone so removed items aren't re-imported
    val takenAt: Long = 0,        // when the media was taken/saved (ms)
    val seriesId: Long? = null,   // items saved together (e.g. slideshow screenshots) share one id
    val seriesTitle: String? = null,
    val links: String = "",
    val visual: ByteArray? = null,   // CLIP image vector: lets you search pictures by describing them
    val tagBlob: ByteArray? = null,  // up to 150 tags in 9 groups (100 visible + 50 hidden), packed by TagCodec
    val confidence: Float = 1f,      // 0..1: how sure the app was about the folder
    val reviewed: Boolean = false,   // you confirmed or fixed it yourself
    val alts: String = "",            // runner-up folders, "Folder:0.31|Other:0.22"
    val later: Boolean = false,      // you pressed "Save for later" in Review
        // extra folders this item ALSO appears in (one file, several folders)
    val processedAt: Long = System.currentTimeMillis()
)

/** Lightweight projection for UI lists (no embedding / full text). */
data class ItemRow(
    val id: Long, val sourceUri: String, val type: String, val name: String,
    val folder: String, val summary: String, val tags: String, val outputUri: String?,
    val takenAt: Long, val seriesId: Long?, val seriesTitle: String?, val links: String,
    val confidence: Float, val reviewed: Boolean, val alts: String, val later: Boolean
) {
    val uri: String get() = outputUri ?: sourceUri
    fun tagList(): List<String> = tags.split(',').map { it.trim() }.filter { it.isNotBlank() }
    fun altList(): List<Pair<String, Float>> = alts.split('|').filter { it.contains(':') }.mapNotNull { a ->
        a.substringAfterLast(':').toFloatOrNull()?.let { a.substringBeforeLast(':') to it }
    }
    fun linkList(): List<String> = links.split(',').map { it.trim() }.filter { it.isNotBlank() }
    fun inFolder(f: String): Boolean = folder == f || f in linkList()
}

data class FolderCount(val folder: String, val n: Int)
data class VisualRow(val id: Long, val folder: String, val visual: ByteArray)

/** A picture you filed by hand: its visual fingerprint + the folder you chose. Kept even after "Re-sort everything". */
@Entity(tableName = "lesson")
data class Lesson(
    @PrimaryKey(autoGenerate = true) val id: Long = 0,
    val folder: String,
    val visual: ByteArray,
    val createdAt: Long = System.currentTimeMillis()
)

/** Every tag word is stored ONCE here; pictures only keep small numbers pointing at it. */
@Entity(tableName = "tagdict", indices = [Index(value = ["tag"], unique = true)])
data class TagEntry(@PrimaryKey val id: Int, val tag: String)

@Dao
interface MediaDao {
    @Query("UPDATE media SET reviewed = 1, confidence = 1.0 WHERE id = :id") suspend fun markReviewed(id: Long)
    @Query("UPDATE media SET later = 1 WHERE id = :id") suspend fun markLater(id: Long)
    @Query("UPDATE media SET later = 0 WHERE later = 1") suspend fun clearLater()
    @Query("SELECT id, folder, visual FROM media WHERE deleted = 0 AND reviewed = 0 AND visual IS NOT NULL") suspend fun visualRows(): List<VisualRow>
    @Query("UPDATE media SET confidence = :c, alts = :a WHERE id = :id") suspend fun updateGuess(id: Long, c: Float, a: String)
    @Query("SELECT * FROM media WHERE deleted = 0 AND tagBlob IS NULL AND visual IS NOT NULL LIMIT :n") suspend fun untagged(n: Int): List<MediaItem>
    @Query("UPDATE media SET tagBlob = :b WHERE id = :id") suspend fun setTagBlob(id: Long, b: ByteArray)
    @Query("SELECT COUNT(*) FROM media WHERE deleted = 0 AND length(tagBlob) > 0") suspend fun taggedCount(): Int
    @Insert(onConflict = OnConflictStrategy.IGNORE) suspend fun insertTags(t: List<TagEntry>)
    @Query("SELECT * FROM tagdict") suspend fun allTags(): List<TagEntry>
    @Query("SELECT * FROM tagdict WHERE id IN (:ids)") suspend fun tagsByIds(ids: List<Int>): List<TagEntry>
    @Insert suspend fun insertLesson(l: Lesson)
    @Query("SELECT * FROM lesson") suspend fun lessons(): List<Lesson>
    @Query("SELECT COUNT(*) FROM lesson") suspend fun lessonCount(): Int
    @Insert(onConflict = OnConflictStrategy.IGNORE) suspend fun insert(item: MediaItem): Long
    @Query("SELECT COUNT(*) FROM media WHERE sourceUri = :uri") suspend fun exists(uri: String): Int
    @Query("SELECT sourceUri FROM media") suspend fun allSourceUris(): List<String>
    @Query("UPDATE media SET outputUri = NULL") suspend fun clearOutputUris()
    @Query("UPDATE media SET links = :l WHERE id = :id") suspend fun updateLinks(id: Long, l: String)
    @Query("SELECT * FROM media WHERE deleted = 0") suspend fun all(): List<MediaItem>
    @Query("SELECT * FROM media WHERE id = :id") suspend fun get(id: Long): MediaItem?
    @Query("SELECT id, sourceUri, type, name, folder, summary, tags, outputUri, takenAt, seriesId, seriesTitle, links, confidence, reviewed, alts, later FROM media WHERE deleted = 0 ORDER BY processedAt DESC")
    suspend fun rows(): List<ItemRow>
    @Query("SELECT id FROM media WHERE folder = :f AND deleted = 0") suspend fun idsIn(f: String): List<Long>
    @Query("SELECT folder, COUNT(*) AS n FROM media WHERE deleted = 0 GROUP BY folder ORDER BY n DESC") suspend fun folders(): List<FolderCount>
    @Query("SELECT COUNT(*) FROM media WHERE deleted = 0") suspend fun count(): Int
    @Query("SELECT * FROM media WHERE type IN (:types) AND deleted = 0") suspend fun byTypes(types: List<String>): List<MediaItem>
    @Query("UPDATE media SET embedding = :e WHERE id = :id") suspend fun updateEmbedding(id: Long, e: ByteArray)
    @Query("DELETE FROM media WHERE id = :id") suspend fun hardDelete(id: Long)
    @Query("SELECT * FROM media WHERE deleted = 0 AND type = :type AND takenAt > 0 AND takenAt BETWEEN :a AND :b") suspend fun near(type: String, a: Long, b: Long): List<MediaItem>
    @Query("UPDATE media SET seriesId = :sid, seriesTitle = :t WHERE id = :id") suspend fun setSeries(id: Long, sid: Long, t: String?)
    @Query("UPDATE media SET seriesId = :toId WHERE seriesId = :fromId") suspend fun mergeSeries(fromId: Long, toId: Long)
    @Query("SELECT id FROM media WHERE seriesId = :sid AND deleted = 0") suspend fun idsInSeries(sid: Long): List<Long>
    @Query("UPDATE media SET folder = :f WHERE id = :id") suspend fun updateFolder(id: Long, f: String)
    @Query("UPDATE media SET name = :n WHERE id = :id") suspend fun rename(id: Long, n: String)
    @Query("UPDATE media SET tags = :t WHERE id = :id") suspend fun updateTags(id: Long, t: String)
    @Query("UPDATE media SET deleted = 1 WHERE id = :id") suspend fun softDelete(id: Long)
}

@Database(entities = [MediaItem::class, Lesson::class, TagEntry::class], version = 9, exportSchema = false)
abstract class AppDb : RoomDatabase() {
    abstract fun dao(): MediaDao
    companion object {
        @Volatile private var inst: AppDb? = null
        fun get(ctx: Context): AppDb = inst ?: synchronized(this) {
            inst ?: Room.databaseBuilder(ctx.applicationContext, AppDb::class.java, "sift.db")
                .addMigrations(MIGRATION_2_3, MIGRATION_3_4, MIGRATION_4_5, MIGRATION_5_6, MIGRATION_6_7, MIGRATION_7_8, MIGRATION_8_9).fallbackToDestructiveMigration().build().also { inst = it }
        }
    }
}

val MIGRATION_2_3 = object : Migration(2, 3) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE media ADD COLUMN takenAt INTEGER NOT NULL DEFAULT 0")
        db.execSQL("ALTER TABLE media ADD COLUMN seriesId INTEGER")
        db.execSQL("ALTER TABLE media ADD COLUMN seriesTitle TEXT")
    }
}

val MIGRATION_3_4 = object : Migration(3, 4) {
    override fun migrate(db: SupportSQLiteDatabase) { db.execSQL("ALTER TABLE media ADD COLUMN links TEXT NOT NULL DEFAULT ''") }
}

val MIGRATION_4_5 = object : Migration(4, 5) {
    override fun migrate(db: SupportSQLiteDatabase) { db.execSQL("ALTER TABLE media ADD COLUMN visual BLOB") }
}

val MIGRATION_8_9 = object : Migration(8, 9) {
    override fun migrate(db: SupportSQLiteDatabase) { db.execSQL("ALTER TABLE media ADD COLUMN later INTEGER NOT NULL DEFAULT 0") }
}

val MIGRATION_7_8 = object : Migration(7, 8) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE media ADD COLUMN confidence REAL NOT NULL DEFAULT 1")
        db.execSQL("ALTER TABLE media ADD COLUMN reviewed INTEGER NOT NULL DEFAULT 0")
        db.execSQL("ALTER TABLE media ADD COLUMN alts TEXT NOT NULL DEFAULT ''")
    }
}

val MIGRATION_6_7 = object : Migration(6, 7) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("ALTER TABLE media ADD COLUMN tagBlob BLOB")
        db.execSQL("CREATE TABLE IF NOT EXISTS `tagdict` (`id` INTEGER NOT NULL, `tag` TEXT NOT NULL, PRIMARY KEY(`id`))")
        db.execSQL("CREATE UNIQUE INDEX IF NOT EXISTS `index_tagdict_tag` ON `tagdict` (`tag`)")
    }
}

val MIGRATION_5_6 = object : Migration(5, 6) {
    override fun migrate(db: SupportSQLiteDatabase) {
        db.execSQL("CREATE TABLE IF NOT EXISTS `lesson` (`id` INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, `folder` TEXT NOT NULL, `visual` BLOB NOT NULL, `createdAt` INTEGER NOT NULL)")
    }
}

fun FloatArray.toBlob(): ByteArray { val b = ByteBuffer.allocate(size * 4); forEach { b.putFloat(it) }; return b.array() }
fun ByteArray.toFloats(): FloatArray { val b = ByteBuffer.wrap(this); return FloatArray(size / 4) { b.getFloat() } }
