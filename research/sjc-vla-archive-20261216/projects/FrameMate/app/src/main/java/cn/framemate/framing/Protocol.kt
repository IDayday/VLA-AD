package cn.framemate.framing

import kotlinx.serialization.SerialName
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json


@Serializable
data class Box(val left: Float, val top: Float, val right: Float, val bottom: Float)

@Serializable
private sealed interface Reply {
    val frame_id: String

    @Serializable @SerialName("ok")
    data class Ok(override val frame_id: String, val box: Box, val direction: String, val scene: String) : Reply

    @Serializable @SerialName("no_guidance")
    data class Empty(override val frame_id: String, val reason: String) : Reply
}

data class Guide(val box: Box? = null, val direction: String? = null, val scene: String? = null, val reason: String? = null)

private val wire = Json { classDiscriminator = "status"; ignoreUnknownKeys = true }

internal fun decodeGuide(body: String, expectedId: String): Guide {
    val reply = wire.decodeFromString<Reply>(body)
    require(reply.frame_id == expectedId)
    return when (reply) {
        is Reply.Ok -> {
            require(reply.direction in setOf("up","down","left","right","hold"))
            require(reply.scene in setOf("landscape","night","macro","portrait"))
            with(reply.box) {
                require(listOf(left, top, right, bottom).all { it.isFinite() } && left < right && top < bottom)
            }
            Guide(reply.box, reply.direction, reply.scene)
        }
        is Reply.Empty -> {
            require(reply.reason in setOf("no_subject","low_confidence","low_light"))
            Guide(reason = reply.reason)
        }
    }
}

internal const val FRAME_LIFETIME_MS = 2500L
// A displayed result must disappear within three seconds of capture. Reserve
// time for the main thread and Compose to draw the cleared state.
internal const val DISPLAY_LIFETIME_MS = 2850L

// All three times use elapsed realtime in milliseconds. Accept the boundary millisecond:
// a camera whose time origin is unknown maps its initial observation to delivery time.
internal fun freshInView(capturedAt: Long, viewStartedAt: Long, now: Long): Boolean =
    capturedAt in viewStartedAt..now && now - capturedAt < FRAME_LIFETIME_MS

internal class Backoff {
    private var failures = 0
    @Volatile var until: Long = 0
        private set
    @Synchronized fun failed(now: Long, retrySeconds: Long? = null) {
        val seconds = maxOf(1L shl failures.coerceAtMost(3), retrySeconds ?: 0)
        until = now + seconds.coerceIn(0, (Long.MAX_VALUE - now) / 1000) * 1000
        failures = (failures + 1).coerceAtMost(3)
    }
    @Synchronized fun reset() { until = 0; failures = 0 }
}
