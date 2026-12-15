package cn.framemate.camera

import cn.framemate.framing.Box
import cn.framemate.framing.Guide
import org.junit.Assert.*
import org.junit.Test

class ContinuousGuidanceTest {
    @Test fun displayExpiryCanBridgeOnlyConsecutiveCapturesOfTheSameStableTarget() {
        val hold = frame("hold")
        val filter = ContinuousGuidance()
        assertNull(filter.update(hold, 0)?.direction)
        // 1800 ms replies: #2 was captured before #1 expired but arrives after its display deadline.
        filter.expireDisplay()
        assertNull(filter.bounds)
        assertEquals("hold", filter.update(hold, 1800)?.direction)
        filter.expireDisplay()
        assertEquals("up", filter.update(frame("up"), 3600)?.direction)
        filter.expireDisplay()
        assertNull(filter.update(hold, 5400)?.direction)
        assertEquals("hold", filter.update(hold, 7200)?.direction)
        filter.expireDisplay()
        assertNull(filter.update(hold, 9700)?.direction) // 2500 ms capture gap
        assertEquals("hold", filter.update(hold, 10000)?.direction)
        filter.expireDisplay()
        assertNull(filter.update(frame("hold", scene = "macro"), 10700)?.direction)
    }

    @Test fun clearingOrRefusingAnExpiredObservationRequiresTwoNewVotes() {
        for (reset in listOf(null, Guide(reason = "no_subject"))) {
            val filter = ContinuousGuidance()
            val hold = frame("hold")
            filter.update(hold, 1000)
            filter.expireDisplay()
            filter.update(reset, 2500)
            assertNull(filter.update(hold, 2800)?.direction)
            assertEquals("hold", filter.update(hold, 3100)?.direction)
        }
    }

    private fun frame(direction: String, x: Float = 0f, y: Float = 0f, scene: String = "landscape") =
        Guide(Box(.06f + x, .04f + y, .94f + x, .96f + y), direction, scene)

    private data class Sample(val observation: Guide, val expected: String, val phase: String)

    // A small translation crosses an action boundary while the intended framing remains
    // to the left (or above). The user then deliberately crosses over and settles.
    private fun sequence(horizontal: Boolean): List<Sample> {
        val toward = if (horizontal) "left" else "up"
        val opposite = if (horizontal) "right" else "down"
        fun sample(direction: String, offset: Float, expected: String, phase: String): Sample {
            val guide = if (horizontal) frame(direction, x = offset) else frame(direction, y = offset)
            return Sample(guide, expected, phase)
        }
        return listOf(
            sample(toward, -.09f, toward, "jitter"),
            sample(toward, -.07f, toward, "jitter"),
            sample(opposite, .03f, toward, "jitter"),
            sample(toward, -.06f, toward, "jitter"),
            sample("hold", -.01f, toward, "jitter"),
            sample(toward, -.08f, toward, "jitter"),
            sample(opposite, .02f, toward, "jitter"),
            sample(toward, -.05f, toward, "jitter"),
            sample("hold", .01f, toward, "jitter"),
            sample(toward, -.07f, toward, "jitter"),
            sample(opposite, .10f, opposite, "turn"),
            sample(opposite, .15f, opposite, "turn"),
            sample(opposite, .17f, opposite, "turn"),
            sample("hold", .02f, "hold", "settle"),
            sample("hold", .01f, "hold", "settle"),
            sample("hold", .01f, "hold", "settle")
        )
    }

    private data class Scores(val reversals: Int, val falseHolds: Int, val turnObservation: Int, val holdObservation: Int)

    private fun score(samples: List<Sample>, display: (Guide) -> String?): Scores {
        val output = samples.map { display(it.observation) }
        val jitter = samples.indices.filter { samples[it].phase == "jitter" }
        val moves = jitter.mapNotNull { output[it] }.filter { it != "hold" }
        // Each replay has a single movement axis. A switch of sign is a reversal.
        val flips = moves.zipWithNext().count { (a, b) -> a != b }
        val falseHolds = samples.indices.count { output[it] == "hold" && samples[it].expected != "hold" }
        fun firstMatch(phase: String): Int {
            val index = samples.indices.filter { samples[it].phase == phase }
                .indexOfFirst { output[it] == samples[it].expected }
            return if (index >= 0) index + 1 else Int.MAX_VALUE
        }
        return Scores(flips, falseHolds, firstMatch("turn"), firstMatch("settle"))
    }

    @Test fun replaySameTwoAxisSequencesAgainstTheSingleFrameBaseline() {
        for (horizontal in listOf(true, false)) {
            val samples = sequence(horizontal)
            // 006d74d smooths only the box. Its direction is exactly the current v1 enum.
            val old = score(samples) { it.direction }
            val filter = ContinuousGuidance()
            val new = score(samples) { filter.update(it)?.direction }
            println("A09 ${if (horizontal) "horizontal" else "vertical"} ${samples.size} observations: $old -> $new")
            assertEquals(Scores(4, 2, 1, 1), old)
            assertEquals(Scores(0, 0, 2, 2), new)
        }
    }

    @Test fun resetSceneAndGeometricCutsNeverBlendOldTargetOrCarryAReadyVote() {
        val ready = frame("hold")
        val filter = ContinuousGuidance()
        fun verifyCut(next: Guide) {
            filter.update(null)
            filter.update(ready)
            assertEquals("hold", filter.update(ready)?.direction)
            assertNull(filter.update(next)?.direction)
            val b = next.box!!
            assertEquals(Bounds(b.left, b.top, b.right, b.bottom), filter.bounds)
            assertEquals("hold", filter.update(next)?.direction)
        }
        verifyCut(frame("hold", scene = "portrait"))
        verifyCut(frame("hold", x = -.42f))
        verifyCut(Guide(Box(1.1f, .2f, 1.3f, .5f), "hold", "landscape"))

        for (cleared in listOf(null, Guide(reason = "no_subject"), Guide(reason = "low_confidence"), Guide(reason = "low_light"))) {
            assertEquals(cleared, filter.update(cleared))
            assertNull(filter.bounds)
            assertNull(filter.update(ready)?.direction)
            assertEquals("hold", filter.update(ready)?.direction)
        }
    }

    @Test fun twoHoldVotesWithMovingEdgesDoNotConfirmUntilTheTargetSettles() {
        val filter = ContinuousGuidance()
        assertNull(filter.update(frame("hold", x = -.14f))?.direction)
        assertNull(filter.update(frame("hold", x = -.06f))?.direction)
        assertNull(filter.update(frame("hold", x = .03f))?.direction)
        assertEquals("hold", filter.update(frame("hold", x = .02f))?.direction)
        assertNull(filter.update(frame("hold", x = .13f))?.direction)
        assertEquals("right", filter.update(frame("right", x = .14f))?.direction)
    }

    @Test fun firstMovementOnNewTargetIsImmediateAndJitterStillSmoothsTheBox() {
        val filter = ContinuousGuidance()
        val start = frame("left", x = -.12f)
        val next = frame("right", x = -.09f)
        assertEquals("left", filter.update(start)?.direction)
        assertEquals("left", filter.update(next)?.direction)
        val displayed = filter.bounds!!
        assertTrue(displayed.left > start.box!!.left && displayed.left < next.box!!.left)
        assertEquals("up", filter.update(frame("up", scene = "night"))?.direction)
    }

    @Test fun conflictingFreshFramesWithdrawTheArrowUntilTheDirectionAgreesAgain() {
        val filter = ContinuousGuidance()
        val input = listOf("left", "up", "hold", "right", "hold", "up", "hold", "right", "hold",
            "left", "up", "right", "right", "hold", "hold")
        val expected = listOf("left", "left", null, null, null, null, null, null, null,
            null, null, null, "right", "right", "hold")
        val actual = input.map { direction ->
            val sample = when (direction) {
                "left" -> frame(direction, x = -.09f)
                "right" -> frame(direction, x = .09f)
                "up" -> frame(direction, y = -.09f)
                else -> frame(direction)
            }
            val result = filter.update(sample)
            assertNotNull(filter.bounds)
            assertEquals("landscape", result?.scene)
            result?.direction
        }
        assertEquals(expected, actual)
    }

    @Test fun movingHoldBoxesCannotProlongTheOldArrowOrConfirmReady() {
        val filter = ContinuousGuidance()
        val wide = frame("hold")
        val narrow = Guide(Box(.20f, .18f, .80f, .82f), "hold", "landscape")
        filter.update(frame("left", x = -.09f))
        assertEquals("left", filter.update(wide)?.direction)
        assertNull(filter.update(narrow)?.direction)
        assertNull(filter.update(wide)?.direction)
        assertEquals("hold", filter.update(wide)?.direction)
    }

    @Test fun edgeNoiseCanConfirmHoldButTheFirstMoveReplacesIt() {
        val filter = ContinuousGuidance()
        val a = Guide(Box(-.09f, 0f, .98f, 1f), "hold", "portrait")
        val b = a.copy(box = Box(0f, 0f, 1f, 1f))
        assertNull(filter.update(a)?.direction)
        for (vote in listOf(b, a, b)) assertEquals("hold", filter.update(vote)?.direction)
        assertEquals("up", filter.update(b.copy(direction = "up"))?.direction)
        assertNull(filter.update(null))
        assertNull(filter.update(b)?.direction)
    }

    @Test fun repeatedHoldVotesCannotConfirmDuringTranslationOrZoom() {
        val start = Box(.3f, .3f, .7f, .7f)
        val sequences = listOf(
            (0..4).map { val shift = it * .04f; start.copy(left = start.left + shift, right = start.right + shift) },
            (0..4).map { val pad = it * .055f; start.copy(top = start.top - pad, bottom = start.bottom + pad) },
            (0..4).map { val pad = it * .15f; Box(-pad, -pad, 1f + pad, 1f + pad) }
        )
        for (boxes in sequences) {
            val filter = ContinuousGuidance()
            for (box in boxes) assertNull(filter.update(Guide(box, "hold", "macro"))?.direction)
        }
    }
}
