package `in`.offline.retailscanner

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import androidx.room.Room
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import `in`.offline.retailscanner.data.Candidate
import `in`.offline.retailscanner.data.ScanDatabase
import `in`.offline.retailscanner.data.ScanRepository
import `in`.offline.retailscanner.data.ScannedItem
import `in`.offline.retailscanner.network.SocketOutbox
import `in`.offline.retailscanner.vision.ProduceClassifier
import `in`.offline.retailscanner.vision.RgbInputBuffer
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.first
import kotlinx.coroutines.runBlocking
import kotlinx.coroutines.withTimeout
import okhttp3.OkHttpClient
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.json.JSONObject
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.net.InetAddress
import java.util.UUID

@RunWith(AndroidJUnit4::class)
class OfflinePipelineTest {
    private val context get() = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun historyPaginationKeepsTiedTimestampsStableAcrossNewScansAndDelivery() = runBlocking {
        val database = Room.inMemoryDatabaseBuilder(context, ScanDatabase::class.java).build()
        try {
            val dao = database.scans()
            for ((id, timestamp) in listOf("a" to 300L, "b" to 300L, "c" to 300L,
                    "d" to 200L, "e" to 100L)) {
                dao.insert(ScannedItem(id, timestamp, "AI", "grapes", 95f, "{}"))
            }
            val newest = dao.observeHistoryPage(null, null, 3).first()
            assertEquals(listOf("c", "b", "a"), newest.map { it.id })
            // Two displayed rows plus one look-ahead. Continue after b, not after a.
            assertEquals(listOf("a", "d", "e"), dao.observeHistoryPage(300, "b", 3).first().map { it.id })
            dao.insert(ScannedItem("z", 400, "BARCODE", "001234", 100f, "{}"))
            dao.markDelivered("a", 500)
            val older = dao.observeHistoryPage(300, "b", 3).first()
            assertEquals(listOf("a", "d", "e"), older.map { it.id })
            assertEquals(500L, older.first().deliveredAt)
            assertEquals(6, dao.observeTotalCount().first())
            assertEquals(listOf("e"), dao.observeHistoryPage(200, "d", 3).first().map { it.id })
        } finally { database.close() }
    }

    /** Regression photos exercise this model's label map and the real Room save path. */
    @Test fun bundledExpandedModelRecognizesOrangePersistsAndRejectsNonFood() = runBlocking {
        val database = Room.inMemoryDatabaseBuilder(context, ScanDatabase::class.java).build()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val client = OkHttpClient()
        val outbox = SocketOutbox(database.scans(), client, scope, "ws://127.0.0.1:8765")
        val repository = ScanRepository(database.scans(), outbox, scope)
        val testAssets = InstrumentationRegistry.getInstrumentation().context.assets
        try {
            ProduceClassifier(context.assets).use { classifier ->
                assertEquals(56, classifier.allowedLabels.size)
                assertTrue("orange" in classifier.allowedLabels)
                assertFalse("unknown_non_food" in classifier.allowedLabels)
                for (label in listOf("orange", "unknown_non_food")) {
                    val bitmap = testAssets.open("fixtures/$label.png").use {
                        BitmapFactory.decodeStream(it, null, BitmapFactory.Options().apply {
                            inPreferredConfig = Bitmap.Config.ARGB_8888
                        })!!
                    }
                    try {
                        val result = classifier.classify(bitmap)
                        if (label == "orange") {
                            assertTrue(result.isWhitelisted)
                            assertEquals("orange", result.primaryLabel)
                            repository.produce(classifier.snapshotCandidates(), 400)
                            val saved = database.scans().nextPending()!!
                            assertEquals("AI", saved.itemType)
                            assertEquals("orange", saved.primaryLabel)
                            assertTrue(saved.confidence > 60f)
                            assertEquals("PRODUCE_DETECTED", JSONObject(saved.payloadJson).getString("type"))
                        } else {
                            assertFalse(result.isWhitelisted)
                            assertEquals("UNKNOWN_PRODUCE", result.primaryLabel)
                            assertEquals(0f, result.confidenceScore)
                            assertTrue(classifier.snapshotCandidates().isEmpty())
                        }
                    } finally { bitmap.recycle() }
                }
            }
        } finally {
            scope.cancel()
            database.close()
            client.dispatcher.executorService.shutdown()
        }
    }

    @Test fun savedPayloadSurvivesDatabaseReopenAndRequiresMatchingAck() = runBlocking {
        val name = "outbox-test-${UUID.randomUUID()}.db"
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val client = OkHttpClient()
        val server = MockWebServer()
        var database = Room.databaseBuilder(context, ScanDatabase::class.java, name).build()
        var outbox: SocketOutbox? = null
        try {
            server.start(InetAddress.getByName("127.0.0.1"), 0)
            val firstMessage = CompletableDeferred<JSONObject>()
            val automaticReplay = CompletableDeferred<String>()
            server.enqueue(MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    webSocket.send("{\"type\":\"ACK\",\"event_id\":\"wrong-event\"}")
                    firstMessage.complete(JSONObject(text))
                    webSocket.close(1000, "Exercise automatic reconnect")
                }
            }))
            server.enqueue(MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    automaticReplay.complete(JSONObject(text).getString("event_id"))
                    // Keep this connection open without ACK; the restart must retain this row.
                }
            }))
            val id = UUID.randomUUID().toString()
            val payload = JSONObject().put("type", "BARCODE_DETECTED").put("timestamp", 42)
                .put("event_id", id).put("barcode", "8901234567890").toString()
            database.scans().insert(ScannedItem(id, 42, "BARCODE", "8901234567890", 100f, payload))
            val endpoint = "ws://127.0.0.1:${server.port}"
            outbox = SocketOutbox(database.scans(), client, scope, endpoint).also { it.start() }
            assertEquals(id, withTimeout(10_000) { firstMessage.await() }.getString("event_id"))
            assertEquals(id, withTimeout(10_000) { automaticReplay.await() })
            outbox.stop()
            assertNull(database.scans().find(id)!!.deliveredAt)
            database.close()

            // Simulate process restart: construct a new Room instance and a new socket manager.
            database = Room.databaseBuilder(context, ScanDatabase::class.java, name).build()
            val replay = CompletableDeferred<String>()
            server.enqueue(MockResponse().withWebSocketUpgrade(object : WebSocketListener() {
                override fun onMessage(webSocket: WebSocket, text: String) {
                    val eventId = JSONObject(text).getString("event_id")
                    replay.complete(eventId)
                    webSocket.send(JSONObject().put("type", "ACK").put("event_id", eventId).toString())
                }
            }))
            outbox = SocketOutbox(database.scans(), client, scope, endpoint).also { it.start() }
            assertEquals(id, withTimeout(10_000) { replay.await() })
            withTimeout(5_000) {
                while (database.scans().find(id)!!.deliveredAt == null) delay(10)
            }
            assertNull(database.scans().nextPending())
            assertNotNull(database.scans().find(id)) // History is retained after delivery.
        } finally {
            outbox?.stop()
            scope.cancel()
            database.close()
            context.deleteDatabase(name)
            server.shutdown()
            client.dispatcher.executorService.shutdown()
            client.connectionPool.evictAll()
        }
    }

    @Test fun thresholdIsStrictAndBarcodeAndProducePayloadsArePersisted() = runBlocking {
        val database = Room.inMemoryDatabaseBuilder(context, ScanDatabase::class.java).build()
        val scope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
        val client = OkHttpClient()
        val outbox = SocketOutbox(database.scans(), client, scope, "ws://127.0.0.1:8765")
        val repository = ScanRepository(database.scans(), outbox, scope)
        try {
            repository.produce(listOf(Candidate("bhindi", .6f), Candidate("karela", .2f), Candidate("tomato", .2f)), 100)
            assertNull(database.scans().nextPending())
            repository.barcode("8901234567890", "EAN_13", 200)
            val barcode = database.scans().nextPending()!!
            assertEquals("BARCODE", barcode.itemType)
            assertEquals(barcode.id, JSONObject(barcode.payloadJson).getString("event_id"))
            repository.produce(listOf(Candidate("bhindi", .92f), Candidate("karela", .05f), Candidate("tomato", .03f)), 300)
            val produce = database.scans().observeLatest().first()!!
            val json = JSONObject(produce.payloadJson)
            assertEquals("AI", produce.itemType)
            assertEquals("PRODUCE_DETECTED", json.getString("type"))
            assertEquals(3, json.getJSONArray("candidates").length())
            assertEquals("bhindi", json.getJSONArray("candidates").getJSONObject(0).getString("label"))
        } finally {
            scope.cancel()
            database.close()
            client.dispatcher.executorService.shutdown()
        }
    }

    @Test fun argbPixelsBecomeNormalizedRgbWithoutBgrInversionOrNewBuffers() {
        val bitmap = Bitmap.createBitmap(2, 2, Bitmap.Config.ARGB_8888)
        try {
            RgbInputBuffer(1, 1).use { input ->
                val reusable = input.buffer
                for (rotation in listOf(0, 90, 180, 270)) {
                    bitmap.eraseColor(Color.RED)
                    assertSame(reusable, input.fill(bitmap, rotation))
                    assertEquals(1f, reusable.getFloat(0), 0.00001f)
                    assertEquals(-1f, reusable.getFloat(4), 0.00001f)
                    assertEquals(-1f, reusable.getFloat(8), 0.00001f)
                    bitmap.eraseColor(Color.BLUE)
                    input.fill(bitmap, rotation)
                    assertEquals(-1f, reusable.getFloat(0), 0.00001f)
                    assertEquals(1f, reusable.getFloat(8), 0.00001f)
                }
            }
        } finally { bitmap.recycle() }
    }

    @Test fun missingCustomModelFailsClosedInsteadOfUsingImageNet() {
        org.junit.Assume.assumeFalse(context.assets.list("")!!.contains("custom_indian_produce.tflite"))
        assertThrows(java.io.FileNotFoundException::class.java) { ProduceClassifier(context.assets) }
    }
}
