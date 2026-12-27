package `in`.offline.retailscanner.data

import androidx.room.ColumnInfo
import androidx.room.Dao
import androidx.room.Database
import androidx.room.Entity
import androidx.room.Index
import androidx.room.Insert
import androidx.room.PrimaryKey
import androidx.room.Query
import androidx.room.RoomDatabase
import kotlinx.coroutines.flow.Flow

/** One atomic insert stores both the scan and its durable outbound message. */
@Entity(tableName = "scanned_items", indices = [Index(value = ["delivered_at", "timestamp"])])
data class ScannedItem(
    @PrimaryKey val id: String,
    val timestamp: Long,
    @ColumnInfo(name = "item_type") val itemType: String,
    @ColumnInfo(name = "primary_label") val primaryLabel: String,
    val confidence: Float, // Percentage, 0..100; barcode checksum success = 100.
    @ColumnInfo(name = "payload_json") val payloadJson: String,
    @ColumnInfo(name = "delivered_at") val deliveredAt: Long? = null,
)

@Dao
interface ScanDao {
    @Insert suspend fun insert(item: ScannedItem)

    @Query("SELECT * FROM scanned_items WHERE delivered_at IS NULL ORDER BY timestamp, id LIMIT 1")
    suspend fun nextPending(): ScannedItem?

    @Query("UPDATE scanned_items SET delivered_at = :at WHERE id = :id AND delivered_at IS NULL")
    suspend fun markDelivered(id: String, at: Long)

    @Query("SELECT COUNT(*) FROM scanned_items WHERE delivered_at IS NULL")
    fun observePendingCount(): Flow<Int>

    @Query("SELECT * FROM scanned_items ORDER BY timestamp DESC, id DESC LIMIT 1")
    fun observeLatest(): Flow<ScannedItem?>

    @Query("SELECT COUNT(*) FROM scanned_items")
    fun observeTotalCount(): Flow<Int>

    // Stable pagination even when several scans share a timestamp. ACKs can
    // update delivery status without changing page membership or scan order.
    @Query("""SELECT * FROM scanned_items
        WHERE :beforeTimestamp IS NULL OR timestamp < :beforeTimestamp
           OR (timestamp = :beforeTimestamp AND id < :beforeId)
        ORDER BY timestamp DESC, id DESC LIMIT :limit""")
    fun observeHistoryPage(beforeTimestamp: Long?, beforeId: String?, limit: Int): Flow<List<ScannedItem>>

    @Query("SELECT * FROM scanned_items WHERE id = :id")
    suspend fun find(id: String): ScannedItem?
}

@Database(entities = [ScannedItem::class], version = 1, exportSchema = true)
abstract class ScanDatabase : RoomDatabase() {
    abstract fun scans(): ScanDao
}
