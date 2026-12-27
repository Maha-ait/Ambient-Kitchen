package `in`.offline.retailscanner

object ScannerConfig {
    const val DEFAULT_ENDPOINT = "ws://192.168.1.10:8765"
    const val CONFIDENCE_THRESHOLD = 0.60f // Strictly greater than 60%, before rounding.
    const val RETICLE_FRACTION = 0.72f
}
