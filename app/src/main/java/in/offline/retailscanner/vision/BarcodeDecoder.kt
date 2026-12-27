package `in`.offline.retailscanner.vision

import androidx.camera.core.ImageProxy
import com.google.zxing.BarcodeFormat
import com.google.zxing.BinaryBitmap
import com.google.zxing.DecodeHintType
import com.google.zxing.LuminanceSource
import com.google.zxing.MultiFormatReader
import com.google.zxing.NotFoundException
import com.google.zxing.Result
import com.google.zxing.common.HybridBinarizer

class BarcodeDecoder {
    private val reader = MultiFormatReader().apply {
        setHints(mapOf(DecodeHintType.POSSIBLE_FORMATS to BarcodeFormat.entries.toList(),
            DecodeHintType.TRY_HARDER to true))
    }
    private var source: ReusableLuminance? = null

    fun decode(image: ImageProxy, bounds: IntArray, rotation: Int): Result? {
        val width = bounds[2] - bounds[0]
        val height = bounds[3] - bounds[1]
        val uprightWidth = if (rotation % 180 == 0) width else height
        val uprightHeight = if (rotation % 180 == 0) height else width
        var luminance = source
        if (luminance == null || luminance.width != uprightWidth || luminance.height != uprightHeight) {
            luminance = ReusableLuminance(uprightWidth, uprightHeight)
            source = luminance
        }
        val plane = image.planes[0]
        val buffer = plane.buffer
        val start = buffer.position()
        for (y in 0 until height) {
            val row = start + (bounds[1] + y) * plane.rowStride
            for (x in 0 until width) {
                val destination = when (rotation) {
                    0 -> y * width + x
                    90 -> x * height + height - 1 - y
                    180 -> (height - 1 - y) * width + width - 1 - x
                    270 -> (width - 1 - x) * height + y
                    else -> error("Unsupported rotation")
                }
                luminance.bytes[destination] = buffer.get(row + (bounds[0] + x) * plane.pixelStride)
            }
        }
        return try {
            // ZXing caches per-image thresholds; these small wrappers must be new each frame.
            reader.decodeWithState(BinaryBitmap(HybridBinarizer(luminance)))
        } catch (_: NotFoundException) {
            null // Routine no-barcode frames do not produce logs or stack traces.
        } finally {
            reader.reset()
        }
    }

    /** Large luma arrays are reused; ZXing may request a rotated image for vertical 1D codes. */
    private class ReusableLuminance(width: Int, height: Int, private val canRotate: Boolean = true) :
        LuminanceSource(width, height) {
        val bytes = ByteArray(width * height)
        private var rotated: ReusableLuminance? = null
        override fun getMatrix() = bytes
        override fun getRow(y: Int, row: ByteArray?): ByteArray {
            require(y in 0 until height)
            val target = if (row == null || row.size < width) ByteArray(width) else row
            bytes.copyInto(target, 0, y * width, (y + 1) * width)
            return target
        }
        override fun isRotateSupported() = canRotate
        override fun rotateCounterClockwise(): LuminanceSource {
            val target = rotated ?: ReusableLuminance(height, width, false).also { rotated = it }
            for (y in 0 until height) for (x in 0 until width) {
                target.bytes[(width - 1 - x) * height + y] = bytes[y * width + x]
            }
            return target
        }
    }
}
