package `in`.offline.retailscanner.vision

/** Samples arrival times, without a timer, a sleep, or catch-up bursts after a slow frame. */
class FrameRateGate {
    private var lastAccepted = Long.MIN_VALUE

    fun accept(nowNanos: Long): Boolean {
        if (lastAccepted != Long.MIN_VALUE && nowNanos >= lastAccepted &&
            nowNanos - lastAccepted < 333_333_333L) return false
        lastAccepted = nowNanos
        return true
    }
}
