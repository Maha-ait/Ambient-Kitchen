package `in`.offline.retailscanner

import `in`.offline.retailscanner.vision.WhitelistFilter
import `in`.offline.retailscanner.vision.normalizedRgbValues
import org.junit.Assert.*
import org.junit.Test

class WhitelistFilterTest {
    private fun filter() = WhitelistFilter(listOf("background", "bhindi", "tomato"), setOf("bhindi", "tomato"))

    @Test fun `cached TensorImage NormalizeOp values match minus one to one contract`() {
        val values = normalizedRgbValues()
        assertEquals(256, values.size)
        for (channel in 0..255) assertEquals((channel - 127.5f) / 127.5f, values[channel], 0.000001f)
    }

    @Test fun `blocked global winner is never replaced with a produce runner up`() {
        val classifier = filter()
        val result = classifier.select(floatArrayOf(.7f, .2f, .1f))
        assertEquals("UNKNOWN_PRODUCE", result.primaryLabel)
        assertEquals(0f, result.confidenceScore)
        assertFalse(result.isWhitelisted)
        assertTrue(classifier.snapshotCandidates(floatArrayOf(.7f, .2f, .1f)).isEmpty())
    }

    @Test fun `confidence must strictly exceed point six`() {
        val classifier = filter()
        assertFalse(classifier.select(floatArrayOf(.1f, .6f, .3f)).isWhitelisted)
        val result = classifier.select(floatArrayOf(.1f, .6001f, .2999f))
        assertTrue(result.isWhitelisted)
        assertEquals("bhindi", result.primaryLabel)
        assertEquals(.6001f, result.confidenceScore)
    }

    @Test fun `only whitelisted candidates survive without renormalizing scores`() {
        val classifier = filter()
        val scores = floatArrayOf(.2f, .7f, .1f)
        classifier.select(scores)
        val candidates = classifier.snapshotCandidates(scores)
        assertEquals(listOf("bhindi", "tomato"), candidates.map { it.label })
        assertEquals(.7f, candidates[0].confidence)
        assertEquals(.1f, candidates[1].confidence)
    }

    @Test fun `invalid output fails closed and clears a previous accepted result`() {
        val classifier = filter()
        val accepted = classifier.select(floatArrayOf(.1f, .8f, .1f))
        assertTrue(accepted.isWhitelisted)
        for (scores in listOf(floatArrayOf(Float.NaN, .8f, .1f),
            floatArrayOf(-.1f, .8f, .3f), floatArrayOf(0f, .1f, .1f), floatArrayOf(.8f))) {
            val unknown = classifier.select(scores)
            assertSame(accepted, unknown) // Reused result: consumers must copy for retention.
            assertEquals("UNKNOWN_PRODUCE", unknown.primaryLabel)
            assertFalse(unknown.isWhitelisted)
            assertEquals(0, classifier.candidateCount)
        }
    }

    @Test fun `rejection classes and mismatched label maps cannot enter the whitelist`() {
        assertThrows(IllegalArgumentException::class.java) {
            WhitelistFilter(listOf("background", "bhindi"), setOf("background", "bhindi"))
        }
        assertThrows(IllegalArgumentException::class.java) {
            WhitelistFilter(listOf("karela", "bhindi"), setOf("tomato"))
        }
    }
}
