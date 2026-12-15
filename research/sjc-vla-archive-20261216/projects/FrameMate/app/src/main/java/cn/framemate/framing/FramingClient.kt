package cn.framemate.framing

import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import cn.framemate.BuildConfig
import okhttp3.Call
import okhttp3.Callback
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import okhttp3.Response
import java.io.IOException
import java.util.UUID
import java.util.concurrent.TimeUnit

private val transport = OkHttpClient.Builder()
    .followRedirects(false).followSslRedirects(false).retryOnConnectionFailure(false)
    .callTimeout(FRAME_LIFETIME_MS, TimeUnit.MILLISECONDS).build()

// Retry-After applies to the endpoint even when Android recreates the camera view.
private val serviceBackoff = Backoff()

class FramingClient(private val onResult: (Guide?, Long) -> Unit, private val onDisplayExpired: () -> Unit) {
    private val main = Handler(Looper.getMainLooper())
    private val clock = SystemClock::elapsedRealtime
    private var enabled = false
    private var epoch = 0L
    private var current: String? = null
    private var call: Call? = null
    private var nextFrame = 0L
    private var viewStartedAt = 0L
    private var encodeEdge = 1280

    private var expiry: Runnable? = null

    @Synchronized fun setActive(active: Boolean) {
        if (active == enabled) return
        enabled = active
        resetView()
    }

    @Synchronized fun resetView() {
        epoch++
        viewStartedAt = clock()
        call?.cancel()
        call = null
        current = null
        nextFrame = 0
        publish(null, 0)
    }

    fun close() = setActive(false)

    fun offer(capturedAt: Long, jpeg: (Int) -> ByteArray) {
        val id: String
        val edge: Int
        synchronized(this) {
            val now = clock()
            if (!enabled || current != null || now < maxOf(nextFrame, serviceBackoff.until) || !freshInView(capturedAt, viewStartedAt, now)) return
            id = UUID.randomUUID().toString()
            current = id
            edge = encodeEdge
            nextFrame = now + 500
        }
        val bytes = try { jpeg(edge) } catch (_: Exception) { byteArrayOf() }
        synchronized(this) {
            if (current != id) return
            if (bytes.isEmpty() || bytes.size > 524288 || clock() - capturedAt >= FRAME_LIFETIME_MS) {
                current = null
                return
            }
            val request = Request.Builder().url(BuildConfig.FRAMING_ENDPOINT + "/v1/framing/analyze")
                .header("X-Frame-Id", id).post(bytes.toRequestBody("image/jpeg".toMediaType())).build()
            call = transport.newCall(request).also { activeCall ->
                activeCall.enqueue(object : Callback {
                    override fun onFailure(call: Call, e: IOException) = finish(id, capturedAt, null, true, null)
                    override fun onResponse(call: Call, response: Response) {
                        response.use {
                            if (it.code == 413) synchronized(this@FramingClient) {
                                if (current == id) encodeEdge = (minOf(edge, 640) / 2).coerceAtLeast(80)
                            }
                            val media = it.body?.contentType()
                            val guide = if (it.code == 200 && media?.type == "application" && media.subtype == "json")
                                runCatching { decodeGuide(it.body!!.string(), id) }.getOrNull()
                            else null
                            val transient = it.code == 429 || it.code >= 500 || (it.code == 200 && guide == null)
                            finish(id, capturedAt, guide, transient, if (it.code == 429) it.header("Retry-After")?.toLongOrNull() else null)
                        }
                    }
                })
            }
        }
    }

    @Synchronized private fun finish(id: String, capturedAt: Long, guide: Guide?, transient: Boolean, retry: Long?) {
        if (!enabled || current != id) return
        call = null
        current = null
        val now = clock()
        if (transient || now - capturedAt >= FRAME_LIFETIME_MS) {
            serviceBackoff.failed(now, retry)
            publish(null, 0)
        } else {
            if (guide != null) serviceBackoff.reset()
            publish(guide, capturedAt)
        }
    }

    // Serialize result delivery with view changes and expire even when the camera stops producing frames.
    private fun publish(guide: Guide?, capturedAt: Long) {
        val generation = epoch
        val deliver = Runnable {
            synchronized(this) {
                if (epoch != generation) return@Runnable
                expiry?.let(main::removeCallbacks)
                expiry = null
                if (guide == null || !enabled || clock() - capturedAt >= FRAME_LIFETIME_MS) {
                    onResult(null, capturedAt)
                } else {
                    onResult(guide, capturedAt)
                    expiry = Runnable(onDisplayExpired).also {
                        main.postDelayed(it, (capturedAt + DISPLAY_LIFETIME_MS - clock()).coerceAtLeast(0))
                    }
                }
            }
        }
        if (Looper.myLooper() == Looper.getMainLooper()) deliver.run() else main.post(deliver)
    }
}
