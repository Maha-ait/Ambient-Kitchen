package `in`.offline.retailscanner.data

import `in`.offline.retailscanner.ScannerConfig
import `in`.offline.retailscanner.network.SocketOutbox
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.async
import org.json.JSONArray
import org.json.JSONObject
import java.util.UUID
import kotlin.math.roundToInt

data class Candidate(val label: String, val confidence: Float) // probability, 0..1

class ScanRepository(
    private val dao: ScanDao,
    private val outbox: SocketOutbox,
    private val applicationScope: CoroutineScope,
) {
    suspend fun barcode(value: String, format: String, timestamp: Long) = persist(
        "BARCODE", value, 100f, timestamp,
        JSONObject().put("type", "BARCODE_DETECTED").put("barcode", value).put("format", format),
    )

    suspend fun produce(candidates: List<Candidate>, timestamp: Long) {
        require(candidates.size in 1..3)
        if (!candidates.first().confidence.isFinite() || candidates.first().confidence <= ScannerConfig.CONFIDENCE_THRESHOLD) return
        val jsonCandidates = JSONArray()
        candidates.forEach {
            jsonCandidates.put(JSONObject().put("label", it.label)
                .put("confidence", (it.confidence * 100).roundToInt()))
        }
        persist("AI", candidates.first().label, candidates.first().confidence * 100, timestamp,
            JSONObject().put("type", "PRODUCE_DETECTED").put("candidates", jsonCandidates))
    }

    private suspend fun persist(
        type: String, label: String, confidence: Float, timestamp: Long, payload: JSONObject,
    ) {
        // This application-owned write survives cancellation of the camera/activity.
        // The analyzer awaits it to bound in-flight writes instead of building a RAM queue.
        applicationScope.async {
            val id = UUID.randomUUID().toString()
            payload.put("timestamp", timestamp).put("event_id", id)
            dao.insert(ScannedItem(id, timestamp, type, label, confidence, payload.toString()))
            outbox.wake() // Only after Room commits. A process restart also drains pending rows.
        }.await()
    }
}
