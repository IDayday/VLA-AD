package cn.framemate.camera

import cn.framemate.framing.freshInView
import org.junit.Assert.*
import org.junit.Test

class FramingGeometryTest {
    @Test fun mirrorKeepsOffscreenCoordinatesAndFlipsOnlyHorizontalDirection() {
        val box = Bounds(-.2f, .05f, .8f, .95f)
        assertEquals(box, box.display(false))
        val mirrored = box.display(true)
        assertEquals(.2f, mirrored.left, .00001f)
        assertEquals(1.2f, mirrored.right, .00001f)
        assertEquals(box.top, mirrored.top, 0f)
        assertEquals(directionLabel("left", false), directionLabel("right", true))
        assertEquals(directionLabel("up", false), directionLabel("up", true))
        assertEquals("可以拍摄", directionLabel("hold", true))
    }

    @Test fun captureTimeKeepsQueuedFramesAgeAcrossDifferentClockOrigins() {
        val clock = FrameClock(false)
        assertEquals(500L, clock.captureTime(10_000_000L, 500))
        assertEquals(520L, clock.captureTime(30_000_000L, 800))
        assertEquals(490L, FrameClock(true).captureTime(490_000_000L, 502))
    }

    @Test fun reenabledViewsRejectBufferedFramesAndAcceptTheFirstFreshSampleOnEitherClock() {
        val hardware = FrameClock(true)
        val unrelatedOrigin = FrameClock(false)
        assertTrue(freshInView(unrelatedOrigin.captureTime(8_000_000L, 500), 500, 500))
        // The analyzer was delayed until 574 ms. Both sensors actually captured at 519 ms,
        // before the new local-reference / upload epoch started at 550 ms.
        assertFalse(freshInView(unrelatedOrigin.captureTime(27_000_000L, 574), 550, 574))
        assertFalse(freshInView(hardware.captureTime(519_000_000L, 574), 550, 574))
        assertTrue(freshInView(unrelatedOrigin.captureTime(75_000_000L, 574), 550, 574))
        assertTrue(freshInView(hardware.captureTime(567_000_000L, 574), 550, 574))
        assertFalse(freshInView(550, 550, 3050))
    }

    @Test fun smoothingInterpolatesAllFourBoundariesWithoutClipping() {
        val first = Bounds(-1f, 0f, 0f, 1f)
        val next = Bounds(0f, -1f, 1f, 2f)
        assertEquals(Bounds(-.5f, -.5f, .5f, 1.5f), first.blend(next, .5f))
    }

    @Test fun allScenesHaveThreeDistinctPlansAndHardwareAperturesAreDiscrete() {
        for (scene in sceneNames.keys) {
            assertTrue(recommended(scene) in styleNames.keys)
            val plans = styleNames.keys.map { targets(it, scene) }.toSet()
            assertEquals(3, plans.size)
            assertTrue(plans.all { it.exposureUs > 0 && it.iso > 0 && it.kelvin > 0 && it.aperture > 0 })
        }
        assertEquals(2.4f, nearestAperture(floatArrayOf(1.8f, 2.4f), 2.8f)!!, 0f)
        assertNull(nearestAperture(floatArrayOf(), 2.8f))
    }
}
