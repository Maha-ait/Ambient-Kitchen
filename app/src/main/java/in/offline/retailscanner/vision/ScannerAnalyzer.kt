package `in`.offline.retailscanner.vision

import android.content.res.AssetManager
import android.os.SystemClock
import android.util.Log
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import `in`.offline.retailscanner.data.ScanRepository
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.CoroutineStart
import kotlinx.coroutines.ExecutorCoroutineDispatcher
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancelAndJoin
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.concurrent.Executors

class ScannerAnalyzer(
    private val repository: ScanRepository,
    private val onStatus: (String) -> Unit,
) : ImageAnalysis.Analyzer {
    private val executor = Executors.newSingleThreadExecutor { runnable -> Thread(runnable, "retail-vision") }
    private val dispatcher: ExecutorCoroutineDispatcher = executor.asCoroutineDispatcher()
    private val job = SupervisorJob()
    private val scope = CoroutineScope(job + dispatcher)
    private val gate = FrameRateGate()
    private val frames = FrameBuffers()
    private val barcode = BarcodeDecoder()
    private val bounds = IntArray(4)
    private var classifier: ProduceClassifier? = null
    @Volatile private var closed = false
    @Volatile var geometry: ReticleGeometry? = null
    val analysisExecutor get() = executor

    suspend fun initialize(assets: AssetManager) = withContext(dispatcher) {
        try {
            classifier = ProduceClassifier(assets)
            onStatus("Barcode + produce recognition ready")
        } catch (error: Exception) {
            Log.e("RetailVision", "Model initialization failed", error)
            onStatus("Custom produce model missing or invalid; barcode scanning ready")
        }
    }

    override fun analyze(image: ImageProxy) {
        if (closed || geometry == null || !gate.accept(SystemClock.elapsedRealtimeNanos())) {
            image.close()
            return
        }
        // CameraX only hands us its next image after close(). Holding one during the suspend
        // Room write bounds memory and leaves Preview free through KEEP_ONLY_LATEST.
        // UNDISPATCHED installs finally even if shutdown races with launch.
        scope.launch(start = CoroutineStart.UNDISPATCHED) {
            try {
                val timestamp = System.currentTimeMillis()
                val crop = image.cropRect
                val rotation = image.imageInfo.rotationDegrees
                geometry?.map(crop.left, crop.top, crop.right, crop.bottom, rotation, bounds)
                    ?: return@launch
                val result = barcode.decode(image, bounds, rotation)
                if (result != null) {
                    repository.barcode(result.text, result.barcodeFormat.name, timestamp)
                    onStatus("Barcode saved: ${result.text}")
                    return@launch
                }
                val activeClassifier = classifier ?: return@launch
                val full = frames.rgb(image)
                val prediction = activeClassifier.classify(full, rotation, bounds)
                if (prediction.isWhitelisted) {
                    val savedLabel = prediction.primaryLabel // The borrowed result must not cross a suspension.
                    val candidates = activeClassifier.snapshotCandidates()
                    repository.produce(candidates, timestamp)
                    onStatus("Produce saved: $savedLabel")
                } else {
                    onStatus("UNKNOWN_PRODUCE — place one trained produce item inside the square")
                }
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (error: Exception) {
                // Never report a failed database insert as a successful scan.
                Log.e("RetailVision", "Frame processing or persistence failed", error)
                onStatus("Scan not saved; check model or available storage")
            } finally {
                image.close()
            }
        }
    }

    suspend fun close() {
        closed = true
        job.cancelAndJoin()
        withContext(dispatcher) { classifier?.close(); classifier = null; frames.close() }
        dispatcher.close()
    }
}
