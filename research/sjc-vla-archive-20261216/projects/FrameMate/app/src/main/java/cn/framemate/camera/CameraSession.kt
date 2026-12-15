package cn.framemate.camera

import android.content.Context
import android.graphics.Bitmap
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraMetadata
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Rational
import android.util.Size
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2Interop
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.*
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.lifecycle.LifecycleOwner
import androidx.lifecycle.Observer
import cn.framemate.camera.reference.Mark
import cn.framemate.camera.reference.ReferenceState
import cn.framemate.camera.reference.ReferenceTracker
import cn.framemate.camera.reference.referencePixels
import cn.framemate.edit.renderPreview
import cn.framemate.framing.FramingClient
import cn.framemate.framing.Guide
import cn.framemate.framing.freshInView
import java.io.File
import java.util.UUID
import java.util.concurrent.Executors

internal data class CameraCapabilities(val front: Boolean, val switchLens: Boolean, val flash: Boolean,
    val zooms: List<Float>, val parameters: CaptureParameters)

@androidx.annotation.OptIn(ExperimentalCamera2Interop::class)
internal class CameraSession(
    private val context: Context,
    private val owner: LifecycleOwner,
    private val view: PreviewView,
    private val preferFront: Boolean,
    private val aspect: Rational,
    private val rotation: Int,
    guide: (Guide?, Bounds?) -> Unit,
    private val ready: (CameraCapabilities?) -> Unit,
    private val status: (String?) -> Unit,
    private val localImage: (Bitmap?) -> Unit,
    private val referenceChanged: (ReferenceState) -> Unit,
) {
    private val guidance = ContinuousGuidance()
    private val client = FramingClient(
        onResult = { observation, capturedAt ->
            val result = guidance.update(observation, capturedAt)
            guide(result, guidance.bounds)
        },
        onDisplayExpired = {
            guidance.expireDisplay()
            guide(null, null)
        },
    )
    private val main = ContextCompat.getMainExecutor(context)
    private val worker = Executors.newSingleThreadExecutor()
    private var provider: ProcessCameraProvider? = null
    private var camera: Camera? = null
    private var capture: ImageCapture? = null
    private var useCases = emptyArray<UseCase>()
    private var capabilities: CameraCapabilities? = null
    private var stateObserver: Observer<CameraState>? = null
    private var zoomRevision = 0
    @Volatile private var zoomReady = false
    @Volatile private var reference: ReferenceTracker? = null
    @Volatile private var referenceStartedAt = 0L
    private var lastReferenceSample = 0L
    private val mainHandler = Handler(Looper.getMainLooper())
    private var referenceExpiry: Runnable? = null
    private var activeRequested = false
    @Volatile private var closed = false
    @Volatile private var bindingActive = false
    private var capturing = false
    private data class LocalRender(val style: String, val commands: List<String>, val snapshot: Boolean)
    @Volatile private var render = LocalRender("original", emptyList(), false)
    private var deliveredSnapshot: LocalRender? = null
    private var lastRender = 0L
    @Volatile private var lastStill: Pair<Long?, String>? = null

    fun start(initialZoom: Float) {
        val pending = ProcessCameraProvider.getInstance(context)
        pending.addListener({
            if (closed) return@addListener
            try {
                val p = pending.get()
                provider = p
                val back = p.hasCamera(CameraSelector.DEFAULT_BACK_CAMERA)
                val front = p.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)
                check(back || front)
                val useFront = front && (preferFront || !back)
                val selector = if (useFront) CameraSelector.DEFAULT_FRONT_CAMERA else CameraSelector.DEFAULT_BACK_CAMERA
                val previewBuilder = Preview.Builder().setTargetRotation(rotation)
                Camera2Interop.Extender(previewBuilder).setSessionCaptureCallback(object : CameraCaptureSession.CaptureCallback() {
                    override fun onCaptureCompleted(session: CameraCaptureSession, request: CaptureRequest, result: TotalCaptureResult) {
                        if (request.get(CaptureRequest.CONTROL_CAPTURE_INTENT) == CameraMetadata.CONTROL_CAPTURE_INTENT_STILL_CAPTURE) {
                            lastStill = result.get(android.hardware.camera2.CaptureResult.SENSOR_TIMESTAMP) to result.measured()
                        }
                    }
                })
                val preview = previewBuilder.build().also { it.surfaceProvider = view.surfaceProvider }
                val still = ImageCapture.Builder().setTargetRotation(rotation)
                    .setCaptureMode(ImageCapture.CAPTURE_MODE_MINIMIZE_LATENCY).build()
                val analysis = ImageAnalysis.Builder().setTargetRotation(rotation)
                    .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                        ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)).build())
                    .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
                val group = UseCaseGroup.Builder().setViewPort(ViewPort.Builder(aspect, rotation)
                    .setScaleType(ViewPort.FILL_CENTER).build()).addUseCase(preview).addUseCase(still).addUseCase(analysis).build()
                useCases = arrayOf(preview, still, analysis)
                val selected = p.bindToLifecycle(owner, selector, group)
                camera = selected
                capture = still
                val info = selected.cameraInfo
                val zoom = info.zoomState.value
                val choices = listOf(.5f, 1f, 2f).filter { zoom != null && it in zoom.minZoomRatio..zoom.maxZoomRatio }
                val caps = CameraCapabilities(useFront, back && front, info.hasFlashUnit(), choices, CaptureParameters(info))
                capabilities = caps
                val clock = FrameClock(caps.parameters.realtime)
                analysis.setAnalyzer(worker) { frame ->
                    try { analyze(frame, caps, clock) } catch (_: RuntimeException) {
                        // Camera may be closing while a buffer is being converted.
                    } finally { frame.close() }
                }
                val observer = Observer<CameraState> { state ->
                    if (!closed) {
                        bindingActive = state.type == CameraState.Type.OPEN
                        if (!bindingActive && reference != null) endReference()
                        refreshActive()
                        ready(if (bindingActive) caps else null)
                        status(if (state.error != null) "相机暂不可用，请关闭占用相机的应用" else null)
                    }
                }
                stateObserver = observer
                info.cameraState.observe(owner, observer)
                changeZoom(initialZoom.takeIf { it in choices } ?: 1f)
            } catch (_: Exception) {
                ready(null)
                status("无法打开相机，可前往作品库导入照片")
            }
        }, main)
    }

    private fun analyze(frame: ImageProxy, caps: CameraCapabilities, clock: FrameClock) {
        if (closed || !bindingActive) return
        val now = SystemClock.elapsedRealtime()
        val capturedAt = clock.captureTime(frame.imageInfo.timestamp, now)
        val tracker = reference
        if (tracker != null) {
            // Reference pixels and template never enter FramingClient or the still-image renderer.
            if (zoomReady && freshInView(capturedAt, referenceStartedAt, now) && now - lastReferenceSample >= 160) {
                lastReferenceSample = now
                val current = tracker.observe(frame.referencePixels(caps.front))
                main.execute {
                    if (!closed && reference === tracker && tracker.state === current) publishReference(tracker, current, capturedAt)
                }
            }
        } else client.offer(capturedAt) { maxEdge ->
            val pixels = frame.visibleBitmap(maxEdge)
            try { pixels.frameJpeg() } finally { pixels.recycle() }
        }
        val job = render
        if ((!job.snapshot && job.commands.isEmpty()) || (job.snapshot && deliveredSnapshot === job) || now - lastRender < 160) return
        lastRender = now
        val clean = frame.visibleBitmap(640, caps.front)
        val processed = if (job.snapshot) clean else try {
            renderPreview(clean, job.style, job.commands)
        } catch (e: Exception) { clean.recycle(); throw e }
        if (processed !== clean) clean.recycle()
        if (job.snapshot) deliveredSnapshot = job
        main.execute {
            if (!closed && render === job) localImage(processed) else processed.recycle()
        }
    }

    fun setLocalRender(style: String, commands: List<String>, snapshot: Boolean) {
        val next = LocalRender(style, if (snapshot) emptyList() else commands, snapshot)
        if (render == next) return
        render = next
        localImage(null)
    }

    private fun clearReferenceExpiry() {
        referenceExpiry?.let(mainHandler::removeCallbacks)
        referenceExpiry = null
    }

    private fun publishReference(tracker: ReferenceTracker, observed: ReferenceState, capturedAt: Long) {
        clearReferenceExpiry()
        if (observed is ReferenceState.Tracking && observed.actual != null) {
            val remaining = capturedAt + 2500L - SystemClock.elapsedRealtime()
            val expire = Runnable {
                if (reference === tracker && tracker.expire(observed)) referenceChanged(ReferenceState.WaitingForFrame)
            }
            if (remaining <= 0) { expire.run(); return }
            referenceExpiry = expire
            mainHandler.postDelayed(expire, remaining)
        }
        referenceChanged(observed)
    }

    fun setReferenceEnabled(enabled: Boolean) {
        if (enabled == (reference != null)) return
        if (enabled) beginReference() else endReference()
    }

    fun beginReference() {
        clearReferenceExpiry()
        client.setActive(false)
        referenceStartedAt = SystemClock.elapsedRealtime()
        reference = ReferenceTracker()
        referenceChanged(ReferenceState.Selecting())
    }

    fun pickReference(point: Mark) { reference?.let { referenceChanged(it.select(point)) } }

    fun endReference() {
        if (reference == null) return
        clearReferenceExpiry()
        reference = null
        referenceChanged(ReferenceState.Off)
        refreshActive()
    }

    private fun refreshActive() {
        client.setActive(activeRequested && reference == null && zoomReady && bindingActive && !closed)
    }

    fun setActive(enabled: Boolean) { activeRequested = enabled; refreshActive() }

    fun changeZoom(ratio: Float) {
        val c = camera ?: return
        val revision = ++zoomRevision
        zoomReady = false
        if (reference != null) beginReference()
        refreshActive()
        client.resetView()
        val applied = c.cameraControl.setZoomRatio(ratio)
        applied.addListener({
            if (closed || revision != zoomRevision) return@addListener
            zoomReady = try {
                applied.get()
                referenceStartedAt = SystemClock.elapsedRealtime()
                true
            } catch (_: Exception) { false }
            refreshActive()
            if (!zoomReady) status("无法应用该焦段")
        }, main)
    }

    fun checkPlan(style: String, scene: String?, flash: Boolean) {
        val caps = capabilities
        val message = when {
            caps == null || !bindingActive -> "相机尚未就绪，可前往作品库导入照片"
            style == "original" -> null
            else -> runCatching { caps.parameters.request(targets(style, scene), caps.flash && flash) }
                .exceptionOrNull()?.let { "设备无法应用该方案，请选择原片拍摄" }
        }
        status(message)
    }

    fun shoot(style: String, scene: String?, flash: Boolean, onSaved: (File) -> Unit, onEnd: () -> Unit) {
        val c = camera ?: return onEnd()
        val still = capture ?: return onEnd()
        val caps = capabilities ?: return onEnd()
        if (closed || capturing || !bindingActive) return onEnd()
        capturing = true
        val controls = Camera2CameraControl.from(c.cameraControl)
        fun finish(message: String?) {
            capturing = false
            controls.clearCaptureRequestOptions()
            if (!closed) { status(message); onEnd() }
        }
        val useFlash = caps.flash && flash
        still.flashMode = if (useFlash) ImageCapture.FLASH_MODE_ON else ImageCapture.FLASH_MODE_OFF
        val options = try {
            if (style == "original") controls.clearCaptureRequestOptions()
            else controls.setCaptureRequestOptions(caps.parameters.request(targets(style, scene), useFlash))
        } catch (_: Exception) {
            finish("无法应用拍摄参数，请选择原片或重试")
            return
        }
        options.addListener({
            if (closed) return@addListener
            try {
                options.get()
                still.takePicture(worker, object : ImageCapture.OnImageCapturedCallback() {
                    override fun onCaptureSuccess(image: ImageProxy) {
                        val timestamp = image.imageInfo.timestamp
                        val exifValues = image.jpegMeasurements()
                        val input = File(File(context.filesDir, "edit-inputs").apply { mkdirs() }, "${UUID.randomUUID()}.jpg")
                        try {
                            image.use {
                                val bitmap = it.visibleBitmap(mirror = caps.front)
                                try { input.outputStream().use { output -> check(bitmap.compress(Bitmap.CompressFormat.JPEG, 96, output)) } }
                                finally { bitmap.recycle() }
                            }
                            main.execute {
                                if (closed) { input.delete(); return@execute }
                                val values = lastStill?.takeIf { it.first == timestamp }?.second?.takeIf { it.isNotEmpty() } ?: exifValues
                                val prefs = context.getSharedPreferences("camera", Context.MODE_PRIVATE)
                                prefs.edit().putString("lastCapture", values?.takeIf { it.isNotBlank() } ?: "设备未报告成片参数").apply()
                                finish(null)
                                onSaved(input)
                            }
                        } catch (_: Exception) {
                            input.delete()
                            main.execute { finish("拍摄未保存，请检查可用空间后重试") }
                        }
                    }
                    override fun onError(exception: ImageCaptureException) { main.execute { finish("拍摄失败，请重试") } }
                })
            } catch (_: Exception) { finish("无法应用拍摄参数，请重试") }
        }, main)
    }

    fun close() {
        closed = true
        clearReferenceExpiry()
        reference = null
        client.close()
        stateObserver?.let { camera?.cameraInfo?.cameraState?.removeObserver(it) }
        if (useCases.isNotEmpty()) provider?.unbind(*useCases)
        worker.shutdown()
    }
}
