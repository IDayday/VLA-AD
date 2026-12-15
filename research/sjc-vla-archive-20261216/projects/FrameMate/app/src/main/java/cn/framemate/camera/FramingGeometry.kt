package cn.framemate.camera

import cn.framemate.framing.Box
import cn.framemate.framing.FRAME_LIFETIME_MS
import cn.framemate.framing.Guide
import kotlin.math.abs

internal data class Bounds(val left: Float, val top: Float, val right: Float, val bottom: Float) {
    fun display(mirror: Boolean) = if (mirror) Bounds(1f - right, top, 1f - left, bottom) else this

    fun blend(next: Bounds, weight: Float = 0.42f): Bounds {
        fun mix(a: Float, b: Float) = a * (1f - weight) + b * weight
        return Bounds(mix(left, next.left), mix(top, next.top), mix(right, next.right), mix(bottom, next.bottom))
    }
}

/** Filters consecutive, validated v1 observations from a single camera view. */
internal class ContinuousGuidance {
    private var previous: Guide? = null
    private var previousCapture: Long? = null
    private var direction: String? = null
    // The first move after acquiring a target or confirming hold can be shown immediately.
    private var awaitingFirstMove = true
    var bounds: Bounds? = null
        private set

    // A new frame may already have been captured before this display timed out.
    // Only a hold vote can help confirm it; the expired arrow and box are gone.
    fun expireDisplay() {
        previous = previous?.takeIf { it.direction == "hold" }
        direction = null
        bounds = null
        awaitingFirstMove = true
    }

    // Untimed archived sequences supply consecutive observations in capture order.
    fun update(observation: Guide?, capturedAt: Long? = null): Guide? {
        val lastCapture = previousCapture
        val box = observation?.box
        previousCapture = if (box == null) null else capturedAt
        if (box == null) {
            previous = null
            direction = null
            bounds = null
            return observation // Preserve low-light / no-subject explanations.
        }

        val prior = previous.takeIf {
            lastCapture == null || capturedAt == null || capturedAt - lastCapture in 1L until FRAME_LIFETIME_MS
        }
        val oldBox = prior?.box
        val edgeChange = if (oldBox == null) Float.POSITIVE_INFINITY else largestEdgeChange(oldBox, box)
        // Coordinates are fractions of the visible frame, including out-of-bounds edges.
        // A new category, disjoint box, or a one-third-frame jump starts a new target.
        val sameTarget = oldBox != null && prior.scene == observation.scene && edgeChange < 1f / 3 &&
            oldBox.left < box.right && box.left < oldBox.right && oldBox.top < box.bottom && box.top < oldBox.bottom
        val next = Bounds(box.left, box.top, box.right, box.bottom)
        bounds = if (sameTarget) bounds?.blend(next) ?: next else next

        if (!sameTarget) awaitingFirstMove = true
        val vote = observation.direction
        direction = when {
            vote == "hold" && sameTarget && prior?.direction == "hold" &&
                stableAxis(oldBox!!.left, oldBox.right, box.left, box.right) &&
                stableAxis(oldBox.top, oldBox.bottom, box.top, box.bottom) -> {
                awaitingFirstMove = true
                "hold"
            }
            vote != "hold" && (awaitingFirstMove || vote == prior?.direction) -> {
                awaitingFirstMove = false
                vote
            }
            // Bridge one dissenting frame. Once withdrawn, an arrow needs agreement to return.
            sameTarget && direction != "hold" && (direction == vote || direction == prior?.direction) -> direction
            else -> null
        }
        previous = observation
        return observation.copy(direction = direction)
    }

    private fun largestEdgeChange(a: Box, b: Box) = maxOf(
        abs(a.left - b.left), abs(a.right - b.right), abs(a.top - b.top), abs(a.bottom - b.bottom)
    )

    // One uncertain edge can move while the target stays centered. Test the
    // displacement and the change in extent separately, on the unclipped boxes.
    private fun stableAxis(start: Float, end: Float, nextStart: Float, nextEnd: Float): Boolean {
        val extent = end - start
        val nextExtent = nextEnd - nextStart
        val smaller = minOf(extent, nextExtent)
        val centerShift = abs((nextStart - start) + (nextEnd - end)) * .5f
        return centerShift <= minOf(1f, smaller) / 16f && abs(nextExtent - extent) <= smaller / 8f
    }
}

internal fun directionLabel(direction: String?, mirror: Boolean) = when (direction) {
    "left" -> if (mirror) "向右一点 →" else "← 向左一点"
    "right" -> if (mirror) "← 向左一点" else "向右一点 →"
    "up" -> "↑ 抬高一点"
    "down" -> "↓ 压低一点"
    "hold" -> "可以拍摄"
    else -> null
}

/** Unknown camera clock origins are aligned on the analyzer thread. The smallest observed
 * delivery offset discounts scheduling delays on subsequent frames. */
internal class FrameClock(private val realtime: Boolean) {
    private var offsetMs = Long.MAX_VALUE

    fun captureTime(timestampNanos: Long, arrivalMs: Long): Long {
        val sensorMs = timestampNanos / 1_000_000
        if (realtime) return sensorMs.coerceAtMost(arrivalMs)
        offsetMs = minOf(offsetMs, arrivalMs - sensorMs)
        return sensorMs + offsetMs
    }
}

internal val styleNames = linkedMapOf("film" to "胶片低饱和", "clear" to "清透高对比", "soft" to "柔和氛围感")
internal val sceneNames = mapOf("landscape" to "风光", "night" to "夜景", "macro" to "微距", "portrait" to "人像")
internal fun recommended(scene: String?) = when (scene) {
    "landscape", "macro" -> "clear"
    "portrait" -> "soft"
    "night" -> "film"
    else -> null
}

internal data class Targets(val exposureUs: Long, val iso: Int, val kelvin: Int, val aperture: Float)
internal fun targets(style: String, scene: String?): Targets {
    val base = when (scene) {
        "night" -> Targets(33_333L, 800, 3900, 1.8f)
        "macro" -> Targets(4_000L, 200, 5300, 5.6f)
        "landscape" -> Targets(2_000L, 100, 5600, 8f)
        else -> Targets(8_000L, 160, 5100, 2.8f)
    }
    return when (style) {
        "film" -> base.copy(kelvin = base.kelvin + 350)
        "soft" -> base.copy(exposureUs = base.exposureUs * 5 / 4, kelvin = base.kelvin + 200, aperture = 1.8f)
        "clear" -> base.copy(exposureUs = base.exposureUs * 4 / 5, iso = base.iso * 5 / 4)
        else -> base
    }
}

internal fun nearestAperture(available: FloatArray, target: Float) = available.minByOrNull { abs(it - target) }
