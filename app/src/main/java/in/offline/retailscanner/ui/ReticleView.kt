package `in`.offline.retailscanner.ui

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.View
import `in`.offline.retailscanner.ScannerConfig
import `in`.offline.retailscanner.vision.ReticleGeometry

class ReticleView(context: Context, attrs: AttributeSet? = null) : View(context, attrs) {
    private val shade = Paint().apply { color = 0x55000000 }
    private val outline = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.rgb(131, 226, 175)
        style = Paint.Style.STROKE
        strokeWidth = 3 * resources.displayMetrics.density
    }
    var geometry: ReticleGeometry? = null
        private set

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        geometry = if (w > 0 && h > 0) ReticleGeometry(w, h, ScannerConfig.RETICLE_FRACTION) else null
    }

    override fun onDraw(canvas: Canvas) {
        val rect = geometry ?: return
        canvas.drawRect(0f, 0f, width.toFloat(), rect.top, shade)
        canvas.drawRect(0f, rect.bottom, width.toFloat(), height.toFloat(), shade)
        canvas.drawRect(0f, rect.top, rect.left, rect.bottom, shade)
        canvas.drawRect(rect.right, rect.top, width.toFloat(), rect.bottom, shade)
        canvas.drawRect(rect.left, rect.top, rect.right, rect.bottom, outline)
    }
}
