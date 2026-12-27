package `in`.offline.retailscanner.network

import `in`.offline.retailscanner.data.ScanDao
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CompletableDeferred
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.collectLatest
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.selects.select
import kotlinx.coroutines.withTimeout
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.Response
import okhttp3.WebSocket
import okhttp3.WebSocketListener
import org.json.JSONObject
import java.io.IOException
import kotlin.random.Random

/** At-least-once delivery. The dashboard must deduplicate event_id and ACK after committing. */
class SocketOutbox(
    private val dao: ScanDao,
    private val client: OkHttpClient,
    private val scope: CoroutineScope,
    initialEndpoint: String,
) {
    private val endpoint = MutableStateFlow(LocalEndpoint.validate(initialEndpoint))
    private val signals = Channel<Unit>(Channel.CONFLATED)
    private val mutableStatus = MutableStateFlow("Dashboard disconnected")
    val status = mutableStatus.asStateFlow()
    private var job: Job? = null

    fun start() {
        if (job != null) return
        job = scope.launch { endpoint.collectLatest { runConnection(it) } }
    }

    fun setEndpoint(url: String) { endpoint.value = LocalEndpoint.validate(url) }
    fun wake() { signals.trySend(Unit) }
    suspend fun stop() { job?.cancel(); job?.join(); job = null }

    private suspend fun runConnection(url: String) {
        var backoff = 1_000L
        while (currentCoroutineContext().isActive) {
            val opened = CompletableDeferred<Unit>()
            val disconnected = CompletableDeferred<Unit>()
            val acks = Channel<String>(16)
            mutableStatus.value = "Connecting to dashboard"
            val socket = client.newWebSocket(Request.Builder().url(url).build(), object : WebSocketListener() {
                override fun onOpen(webSocket: WebSocket, response: Response) { opened.complete(Unit) }
                override fun onMessage(webSocket: WebSocket, text: String) {
                    if (text.length > 4096) return
                    runCatching {
                        val message = JSONObject(text)
                        if (message.optString("type") == "ACK") {
                            acks.trySend(message.getString("event_id"))
                        }
                    }
                }
                override fun onFailure(webSocket: WebSocket, t: Throwable, response: Response?) {
                    response?.close()
                    opened.completeExceptionally(t)
                    disconnected.complete(Unit)
                }
                override fun onClosing(webSocket: WebSocket, code: Int, reason: String) {
                    webSocket.close(code, null)
                    disconnected.complete(Unit)
                }
                override fun onClosed(webSocket: WebSocket, code: Int, reason: String) {
                    disconnected.complete(Unit)
                }
            })
            try {
                withTimeout(10_000) { opened.await() }
                mutableStatus.value = "Dashboard connected"
                while (currentCoroutineContext().isActive) {
                    val row = dao.nextPending()
                    if (row == null) {
                        select<Unit> {
                            signals.onReceive { }
                            disconnected.onAwait { throw IOException("Socket closed") }
                        }
                        continue
                    }
                    if (!socket.send(row.payloadJson)) throw IOException("Socket rejected payload")
                    // send() means queued, NOT received. Retain the row until a matching ACK.
                    withTimeout(5_000) {
                        var acknowledged = false
                        while (!acknowledged) {
                            acknowledged = select {
                                acks.onReceive { it == row.id }
                                disconnected.onAwait { throw IOException("Socket closed before ACK") }
                            }
                        }
                    }
                    dao.markDelivered(row.id, System.currentTimeMillis())
                    backoff = 1_000L
                }
            } catch (cancelled: CancellationException) {
                // Timeouts are retryable; endpoint changes / application shutdown are cancellation.
                if (!currentCoroutineContext().isActive) throw cancelled
                mutableStatus.value = "Dashboard timeout; scans saved locally"
            } catch (_: Exception) {
                mutableStatus.value = "Dashboard offline; scans saved locally"
            } finally {
                socket.cancel()
                acks.close()
            }
            // Reconnection alone uses a suspending delay. The camera never waits on this loop.
            delay(backoff + Random.nextLong(0, backoff / 4 + 1))
            backoff = (backoff * 2).coerceAtMost(30_000)
        }
    }
}
