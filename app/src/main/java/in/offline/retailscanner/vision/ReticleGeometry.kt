package `in`.offline.retailscanner.vision

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.min

/** Immutable UI geometry, published on layout. Maps a shared CameraX ViewPort crop back to sensor pixels. */
class ReticleGeometry(viewWidth: Int, viewHeight: Int, fraction: Float) {
    private val side = min(viewWidth, viewHeight) * fraction
    val left = (viewWidth - side) / 2f
    val top = (viewHeight - side) / 2f
    val right = left + side
    val bottom = top + side
    private val l = left / viewWidth
    private val t = top / viewHeight
    private val r = right / viewWidth
    private val b = bottom / viewHeight

    fun map(cropLeft: Int, cropTop: Int, cropRight: Int, cropBottom: Int, rotation: Int, out: IntArray) {
        val x0: Float; val y0: Float; val x1: Float; val y1: Float
        when (rotation) {
            0 -> { x0 = l; y0 = t; x1 = r; y1 = b }
            90 -> { x0 = t; y0 = 1 - r; x1 = b; y1 = 1 - l }
            180 -> { x0 = 1 - r; y0 = 1 - b; x1 = 1 - l; y1 = 1 - t }
            270 -> { x0 = 1 - b; y0 = l; x1 = 1 - t; y1 = r }
            else -> error("Camera rotation must be a multiple of 90 degrees")
        }
        val width = cropRight - cropLeft
        val height = cropBottom - cropTop
        out[0] = (cropLeft + floor(x0 * width).toInt()).coerceIn(cropLeft, cropRight - 1)
        out[1] = (cropTop + floor(y0 * height).toInt()).coerceIn(cropTop, cropBottom - 1)
        out[2] = (cropLeft + ceil(x1 * width).toInt()).coerceIn(out[0] + 1, cropRight)
        out[3] = (cropTop + ceil(y1 * height).toInt()).coerceIn(out[1] + 1, cropBottom)
    }
}
