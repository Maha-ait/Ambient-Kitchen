package `in`.offline.retailscanner

import `in`.offline.retailscanner.network.LocalEndpoint
import `in`.offline.retailscanner.vision.FrameRateGate
import `in`.offline.retailscanner.vision.ReticleGeometry
import org.junit.Assert.*
import org.junit.Test

class ScannerLogicTest {
    @Test fun `first frame is immediate and long stalls never cause catch up bursts`() {
        val gate = FrameRateGate()
        assertTrue(gate.accept(0))
        assertFalse(gate.accept(333_333_332))
        assertTrue(gate.accept(333_333_333))
        assertFalse(gate.accept(333_333_334))
        assertTrue(gate.accept(8_000_000_000))
        assertFalse(gate.accept(8_000_000_001))
        assertTrue(gate.accept(8_333_333_333))
    }

    @Test fun `reticle maps through all rotations with nonzero viewport offset`() {
        val geometry = ReticleGeometry(100, 200, 0.8f)
        val out = IntArray(4)
        geometry.map(100, 200, 1100, 2200, 0, out)
        assertArrayEquals(intArrayOf(200, 800, 1000, 1600), out)
        geometry.map(100, 200, 2100, 1200, 90, out)
        assertArrayEquals(intArrayOf(700, 300, 1500, 1100), out)
        geometry.map(100, 200, 1100, 2200, 180, out)
        assertArrayEquals(intArrayOf(200, 800, 1000, 1600), out)
        geometry.map(100, 200, 2100, 1200, 270, out)
        assertArrayEquals(intArrayOf(700, 300, 1500, 1100), out)
    }

    @Test fun `only private numeric IPv4 websocket endpoints are accepted`() {
        assertEquals("ws://192.168.1.10:8765/scans", LocalEndpoint.validate(" ws://192.168.1.10:8765/scans "))
        listOf("wss://10.0.0.2", "ws://172.16.0.1:80", "ws://127.0.0.1:8765").forEach(LocalEndpoint::validate)
        listOf("https://192.168.1.2", "ws://example.com", "ws://8.8.8.8", "ws://172.32.0.1",
            "ws://192.168.1.256", "ws://user:secret@192.168.1.2", "ws://192.168.1.2:0",
            "ws://192.168.1.2#fragment").forEach {
            assertThrows(IllegalArgumentException::class.java) { LocalEndpoint.validate(it) }
        }
    }
}
