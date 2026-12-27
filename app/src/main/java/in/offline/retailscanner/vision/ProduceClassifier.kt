package `in`.offline.retailscanner.vision

import android.content.res.AssetManager
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Matrix
import android.graphics.Paint
import `in`.offline.retailscanner.data.Candidate
import org.json.JSONObject
import org.tensorflow.lite.DataType
import org.tensorflow.lite.Interpreter
import org.tensorflow.lite.support.common.ops.NormalizeOp
import org.tensorflow.lite.support.image.ColorSpaceType
import org.tensorflow.lite.support.image.TensorImage
import org.tensorflow.lite.support.tensorbuffer.TensorBuffer
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel
import java.security.MessageDigest

/** Borrowed, reusable result. Consume on the analyzer thread; copy() for an owned snapshot. */
data class ClassificationResult(
    var primaryLabel: String = "UNKNOWN_PRODUCE",
    var confidenceScore: Float = 0.0f,
    var isWhitelisted: Boolean = false,
)

/** Check global Top-1 BEFORE filtering. A rejected winner never promotes a runner-up. */
internal class WhitelistFilter(
    private val labels: List<String>,
    val allowedLabels: Set<String>,
    private val threshold: Float = 0.60f,
) {
    private val result = ClassificationResult()
    private val top = IntArray(3)
    var candidateCount = 0
        private set

    init {
        require(labels.size >= 2 && labels.distinct().size == labels.size)
        require(labels.all { it.matches(Regex("[a-z][a-z0-9_]*")) })
        require(allowedLabels.isNotEmpty() && allowedLabels.all { it in labels })
        require(allowedLabels.none { it in setOf("background", "unknown_non_food", "unknown_produce") })
        require(threshold.isFinite() && threshold in 0f..1f)
    }

    fun select(scores: FloatArray): ClassificationResult {
        result.primaryLabel = "UNKNOWN_PRODUCE"
        result.confidenceScore = 0f
        result.isWhitelisted = false
        candidateCount = 0
        if (scores.size != labels.size) return result
        var best = 0
        var sum = 0f
        for (index in scores.indices) {
            val score = scores[index]
            if (!score.isFinite() || score !in 0f..1f) return result
            sum += score
            // Conservatively reject a tie with a non-whitelisted class.
            if (score > scores[best] || (score == scores[best] && labels[index] !in allowedLabels)) best = index
        }
        if (sum !in 0.98f..1.02f || labels[best] !in allowedLabels || scores[best] <= threshold) return result
        result.primaryLabel = labels[best]
        result.confidenceScore = scores[best]
        result.isWhitelisted = true
        top.fill(-1)
        for (index in scores.indices) {
            if (labels[index] !in allowedLabels) continue
            for (rank in 0..2) {
                if (top[rank] == -1 || scores[index] > scores[top[rank]]) {
                    for (move in 2 downTo rank + 1) top[move] = top[move - 1]
                    top[rank] = index
                    break
                }
            }
        }
        for (index in top) if (index >= 0) candidateCount++
        return result
    }

    /** Allocate small owned payload objects only when an accepted event is being saved. */
    fun snapshotCandidates(scores: FloatArray): List<Candidate> =
        List(candidateCount) { rank -> Candidate(labels[top[rank]], scores[top[rank]]) }
}

/** Evaluate the SDK op once so the camera path can reuse all 256 possible channel results. */
internal fun normalizedRgbValues(): FloatArray {
    val ramp = TensorBuffer.createFixedSize(intArrayOf(1, 256, 3), DataType.FLOAT32)
    ramp.loadArray(FloatArray(256 * 3) { (it / 3).toFloat() })
    val rampImage = TensorImage(DataType.FLOAT32).apply { load(ramp, ColorSpaceType.RGB) }
    val floats = NormalizeOp(127.5f, 127.5f).apply(rampImage.tensorBuffer).floatArray
    return FloatArray(256) { floats[it * 3] }
}

/** Reusable ARGB bitmap and RGB TensorImage; all large allocations are initialization-only. */
internal class RgbInputBuffer(private val width: Int, private val height: Int) : AutoCloseable {
    private val bitmap = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
    private val canvas = Canvas(bitmap)
    private val matrix = Matrix()
    private val paint = Paint(Paint.FILTER_BITMAP_FLAG)
    private val pixels = IntArray(width * height)
    private val tensor = TensorBuffer.createFixedSize(intArrayOf(height, width, 3), DataType.FLOAT32)
    private val image = TensorImage(DataType.FLOAT32).apply { load(tensor, ColorSpaceType.RGB) }
    val buffer: ByteBuffer = image.buffer.order(ByteOrder.nativeOrder())

    // NormalizeOp.apply() allocates a float array/tensor. Evaluate it once on a
    // TensorImage containing every possible channel value, then reuse its exact
    // outputs. This applies the SDK's [-1,1] normalization without per-frame copies.
    private val normalized = normalizedRgbValues()

    fun fill(source: Bitmap, rotation: Int, crop: IntArray? = null): ByteBuffer {
        require(!source.isRecycled && rotation in 0..270 && rotation % 90 == 0)
        require(source.config != Bitmap.Config.HARDWARE) { "Decode images as software ARGB_8888" }
        val left = crop?.get(0) ?: 0
        val top = crop?.get(1) ?: 0
        val right = crop?.get(2) ?: source.width
        val bottom = crop?.get(3) ?: source.height
        require(left >= 0 && top >= 0 && right <= source.width && bottom <= source.height && right > left && bottom > top)
        val cropWidth = right - left
        val cropHeight = bottom - top
        val rotatedWidth = if (rotation % 180 == 0) cropWidth else cropHeight
        val rotatedHeight = if (rotation % 180 == 0) cropHeight else cropWidth
        matrix.reset()
        matrix.postTranslate(-(left + cropWidth / 2f), -(top + cropHeight / 2f))
        matrix.postRotate(rotation.toFloat())
        matrix.postScale(width.toFloat() / rotatedWidth, height.toFloat() / rotatedHeight)
        matrix.postTranslate(width / 2f, height / 2f)
        canvas.drawColor(android.graphics.Color.BLACK)
        // The fixed model canvas clips the reticle; no temporary crop bitmap.
        canvas.drawBitmap(source, matrix, paint)
        bitmap.getPixels(pixels, 0, width, 0, 0, width, height)
        buffer.clear()
        for (pixel in pixels) {
            // Logical ARGB integers, not raw bitmap bytes: explicitly write R,G,B.
            buffer.putFloat(normalized[(pixel ushr 16) and 255])
            buffer.putFloat(normalized[(pixel ushr 8) and 255])
            buffer.putFloat(normalized[pixel and 255])
        }
        buffer.rewind()
        return buffer
    }

    override fun close() { bitmap.recycle() }
}

/** Single-thread confined. FP16 weights have FLOAT32 input/output in this model contract. */
class ProduceClassifier(assets: AssetManager) : AutoCloseable {
    private val model = assets.openFd("custom_indian_produce.tflite").use { descriptor ->
        FileInputStream(descriptor.fileDescriptor).use { stream ->
            stream.channel.map(FileChannel.MapMode.READ_ONLY, descriptor.startOffset, descriptor.declaredLength)
        }
    }
    private val manifest = assets.open("produce_manifest.json").bufferedReader().use { JSONObject(it.readText()) }
    private val labels: List<String> = manifest.getJSONArray("labels").let { array ->
        List(array.length()) { array.getString(it) }
    }
    /** Exact master whitelist exported by training; no fuzzy aliases or case folding. */
    val allowedLabels: Set<String> = manifest.getJSONArray("allowed_labels").let { array ->
        val entries = List(array.length()) { array.getString(it) }
        require(entries.distinct().size == entries.size) { "Duplicate whitelist labels" }
        entries.toSet()
    }
    private val filter = WhitelistFilter(labels, allowedLabels)
    private val interpreter: Interpreter
    private val rgb: RgbInputBuffer
    private val scores = FloatArray(labels.size)
    private val output = ByteBuffer.allocateDirect(labels.size * 4).order(ByteOrder.nativeOrder())
    private val inputs: Array<Any>
    private val outputs: Map<Int, Any> = mapOf(0 to output)
    private var closed = false

    init {
        require(manifest.getInt("version") == 1)
        require(manifest.getDouble("input_mean") == 127.5 && manifest.getDouble("input_std") == 127.5)
        val hash = MessageDigest.getInstance("SHA-256").apply { update(model.duplicate()) }
            .digest().joinToString("") { "%02x".format(it.toInt() and 255) }
        require(manifest.getString("model_sha256") == hash) { "Model and whitelist manifest do not match" }
        interpreter = Interpreter(model, Interpreter.Options().apply { setNumThreads(2); setUseXNNPACK(true) })
        try {
            require(interpreter.inputTensorCount == 1 && interpreter.outputTensorCount == 1)
            val input = interpreter.getInputTensor(0)
            val out = interpreter.getOutputTensor(0)
            require(input.dataType() == DataType.FLOAT32 && out.dataType() == DataType.FLOAT32)
            require(input.shape().contentEquals(intArrayOf(1, 224, 224, 3)))
            require(out.shape().contentEquals(intArrayOf(1, labels.size)))
            rgb = RgbInputBuffer(224, 224)
            inputs = arrayOf(rgb.buffer)
        } catch (error: Throwable) {
            interpreter.close()
            throw error
        }
    }

    /** Reused result; confidence 0..1. Unknown or invalid predictions fail closed. */
    fun classify(bitmap: Bitmap, rotation: Int = 0, crop: IntArray? = null): ClassificationResult {
        check(!closed) { "Classifier is closed" }
        rgb.fill(bitmap, rotation, crop)
        output.clear()
        interpreter.runForMultipleInputsOutputs(inputs, outputs)
        output.rewind()
        for (index in scores.indices) scores[index] = output.float
        return filter.select(scores)
    }

    /** Consume immediately after accepted classify(), before the next frame. */
    fun snapshotCandidates(): List<Candidate> = filter.snapshotCandidates(scores)

    override fun close() {
        if (!closed) { closed = true; interpreter.close(); rgb.close() }
    }
}
