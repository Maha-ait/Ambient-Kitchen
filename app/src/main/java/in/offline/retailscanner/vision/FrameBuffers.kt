package `in`.offline.retailscanner.vision

import android.graphics.Bitmap
import androidx.camera.core.ImageProxy

/** Single analyzer thread only. CameraX delivers YUV_420_888; no JPEG round trip. */
class FrameBuffers : AutoCloseable {
    private var bitmap: Bitmap? = null
    private var pixels = IntArray(0)

    fun rgb(image: ImageProxy): Bitmap {
        val width = image.width
        val height = image.height
        var target = bitmap
        if (target == null || target.width != width || target.height != height) {
            target?.recycle()
            target = Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888)
            bitmap = target
            pixels = IntArray(width * height)
        }
        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]
        val yBuffer = yPlane.buffer
        val uBuffer = uPlane.buffer
        val vBuffer = vPlane.buffer
        val yStart = yBuffer.position()
        val uStart = uBuffer.position()
        val vStart = vBuffer.position()
        // Respect each plane's independent row/pixel stride and current buffer position.
        // Integer BT.601 limited-range conversion is appropriate for the camera's SDR YUV.
        for (y in 0 until height) {
            val yRow = yStart + y * yPlane.rowStride
            val uRow = uStart + (y / 2) * uPlane.rowStride
            val vRow = vStart + (y / 2) * vPlane.rowStride
            for (x in 0 until width) {
                val yy = ((yBuffer.get(yRow + x * yPlane.pixelStride).toInt() and 255) - 16).coerceAtLeast(0)
                val uu = (uBuffer.get(uRow + (x / 2) * uPlane.pixelStride).toInt() and 255) - 128
                val vv = (vBuffer.get(vRow + (x / 2) * vPlane.pixelStride).toInt() and 255) - 128
                val red = ((298 * yy + 409 * vv + 128) shr 8).coerceIn(0, 255)
                val green = ((298 * yy - 100 * uu - 208 * vv + 128) shr 8).coerceIn(0, 255)
                val blue = ((298 * yy + 516 * uu + 128) shr 8).coerceIn(0, 255)
                pixels[y * width + x] = (255 shl 24) or (red shl 16) or (green shl 8) or blue
            }
        }
        target.setPixels(pixels, 0, width, 0, 0, width, height)
        return target
    }

    override fun close() { bitmap?.recycle(); bitmap = null; pixels = IntArray(0) }
}
