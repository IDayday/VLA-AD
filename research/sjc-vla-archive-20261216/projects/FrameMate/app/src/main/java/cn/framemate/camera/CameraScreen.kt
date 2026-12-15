package cn.framemate.camera

import android.content.Context
import android.content.res.Configuration
import android.graphics.BitmapFactory
import android.graphics.Bitmap
import android.graphics.ColorMatrixColorFilter
import android.graphics.Paint
import android.hardware.display.DisplayManager
import android.util.Rational
import android.view.Surface
import android.view.View
import androidx.activity.compose.BackHandler
import androidx.camera.view.PreviewView
import androidx.compose.foundation.*
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onSizeChanged
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.IntSize
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import cn.framemate.camera.reference.ReferenceOverlay
import cn.framemate.camera.reference.ReferenceState
import cn.framemate.edit.ColorCommandPanel
import cn.framemate.edit.styleMatrix
import cn.framemate.edit.renderPreview
import cn.framemate.framing.Guide
import cn.framemate.gallery.GalleryStore
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.roundToInt

private val Ink = Color(0xff151a16)
private val SurfaceDark = Color(0xff252d25)
private val Lime = Color(0xffdcfb80)
private val Muted = Color(0xffb4bdad)

/** The camera binding and the live observations that expire with it. */
@Stable
private class CameraUiState {
    var caps by mutableStateOf<CameraCapabilities?>(null)
    var error by mutableStateOf<String?>(null)
    var result by mutableStateOf<Guide?>(null)
    var bounds by mutableStateOf<Bounds?>(null)
    var local by mutableStateOf<Bitmap?>(null)
    var busy by mutableStateOf(false)
    var session by mutableStateOf<CameraSession?>(null)
    var referenceState by mutableStateOf<ReferenceState>(ReferenceState.Off)
    var measured by mutableStateOf(IntSize.Zero)

    fun clearBinding() {
        session = null
        caps = null
        error = null
        result = null
        bounds = null
        local = null
        busy = false
        referenceState = ReferenceState.Off
    }
}

@Composable
fun CameraScreen(cloudEnabled: Boolean, onLibrary: () -> Unit, onSettings: () -> Unit, onImport: () -> Unit,
    onCapture: (File, String, List<String>) -> Unit) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val camera = remember { CameraUiState() }
    val prefs = remember { context.getSharedPreferences("camera", Context.MODE_PRIVATE) }
    val latestThumb by produceState<Bitmap?>(null, context) {
        value = withContext(Dispatchers.IO) { runCatching {
            val store = GalleryStore(context)
            store.list().maxByOrNull { it.created }?.let { BitmapFactory.decodeFile(store.thumbnail(it.id).path) }
        }.getOrNull() }
    }
    var ai by remember { mutableStateOf(prefs.getBoolean("ai", false)) }
    var style by rememberSaveable { mutableStateOf("original") }
    var commands by rememberSaveable { mutableStateOf(arrayListOf<String>()) }
    var square by rememberSaveable { mutableStateOf(false) }
    var front by rememberSaveable { mutableStateOf(false) }
    var flash by rememberSaveable { mutableStateOf(false) }
    var zoom by rememberSaveable { mutableFloatStateOf(1f) }
    var page by rememberSaveable { mutableStateOf("shoot") }
    var chosenScene by rememberSaveable { mutableStateOf<String?>(null) }
    var styleScene by rememberSaveable { mutableStateOf<String?>(null) }
    val panelSource = camera.local?.takeIf { page == "color" }
    val panelImage by produceState<Bitmap?>(null, panelSource, style, commands) {
        value = if (panelSource == null) null else withContext(Dispatchers.Default) {
            runCatching { renderPreview(panelSource, style, commands) }.getOrNull()
        }
    }
    // Only the mode survives a configuration change; points and camera samples never enter a Bundle.
    var referenceActive by rememberSaveable { mutableStateOf(false) }
    fun onReferenceClick() { camera.session?.beginReference(); referenceActive = true }
    fun onCancelReference() { referenceActive = false; camera.session?.endReference() }
    val preview = remember(context) {
        PreviewView(context).apply { implementationMode = PreviewView.ImplementationMode.COMPATIBLE; scaleType = PreviewView.ScaleType.FILL_CENTER }
    }
    var rotation by remember { mutableIntStateOf(preview.display?.rotation ?: Surface.ROTATION_0) }
    val landscape = LocalConfiguration.current.orientation == Configuration.ORIENTATION_LANDSCAPE
    val ratio = if (square) Rational(1, 1) else if (landscape) Rational(4, 3) else Rational(3, 4)
    val aspect = ratio.toFloat()
    var resumed by remember { mutableStateOf(owner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)) }

    DisposableEffect(owner, preview) {
        val listener = LifecycleEventObserver { _, event ->
            resumed = owner.lifecycle.currentState.isAtLeast(Lifecycle.State.RESUMED)
            if (event == Lifecycle.Event.ON_PAUSE || event == Lifecycle.Event.ON_STOP) {
                camera.session?.setActive(false)
                camera.session?.endReference()
            }
        }
        owner.lifecycle.addObserver(listener)
        val manager = context.getSystemService(DisplayManager::class.java)
        val displayListener = object : DisplayManager.DisplayListener {
            override fun onDisplayAdded(displayId: Int) = Unit
            override fun onDisplayRemoved(displayId: Int) = Unit
            override fun onDisplayChanged(displayId: Int) { preview.display?.let { rotation = it.rotation } }
        }
        manager.registerDisplayListener(displayListener, null)
        onDispose { owner.lifecycle.removeObserver(listener); manager.unregisterDisplayListener(displayListener) }
    }
    val laidOut = camera.measured.width > 0 && camera.measured.height > 0
    DisposableEffect(owner, preview, laidOut, ratio, rotation, front) {
        val binding = if (laidOut) CameraSession(context, owner, preview, front,
            ratio, rotation, { guide, bounds ->
                camera.result = guide
                camera.bounds = bounds
            }, { camera.caps = it }, { camera.error = it }, { camera.local = it }, { camera.referenceState = it }) else null
        camera.session = binding
        binding?.start(zoom)
        onDispose { binding?.close(); camera.clearBinding() }
    }
    SideEffect {
        camera.session?.setActive(resumed && cloudEnabled && ai && page == "shoot" && !referenceActive)
        camera.session?.setReferenceEnabled(resumed && page == "shoot" && referenceActive)
        camera.session?.setLocalRender(style, commands, page == "color")
    }
    val paint = remember(style) { Paint().apply { colorFilter = ColorMatrixColorFilter(styleMatrix(style)) } }
    fun leavePanel() {
        if (page == "style") camera.session?.checkPlan(style, chosenScene, flash)
        page = "shoot"
    }
    BackHandler(page == "shoot" && referenceActive) { onCancelReference() }
    BackHandler(page != "shoot") { leavePanel() }

    Column(Modifier.fillMaxSize().background(Ink)) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), Arrangement.SpaceBetween, Alignment.CenterVertically) {
            if (page == "shoot") {
                CameraChip(if (flash) "闪光 开" else "闪光 关", enabled = !camera.busy && camera.caps?.flash == true) { flash = !flash }
                CameraChip(if (square) "1:1" else "4:3", enabled = !camera.busy) { camera.session?.setActive(false); square = !square }
                CameraChip(if (ai) "AI 开" else "AI 关", ai, enabled = !camera.busy) {
                    ai = !ai
                    if (!ai) camera.session?.setActive(false)
                    prefs.edit().putBoolean("ai", ai).apply()
                }
                CameraChip("设置", enabled = !camera.busy) { camera.session?.setActive(false); onSettings() }
            } else {
                CameraChip("返回") { leavePanel() }
                Text(if (page == "style") "风格参谋" else "一句话调色", color = Color.White, fontWeight = FontWeight.SemiBold)
                Spacer(Modifier.width(48.dp))
            }
        }

        val viewfinder: @Composable (Modifier) -> Unit = { modifier ->
            BoxWithConstraints(modifier.background(Color.Black), contentAlignment = Alignment.Center) {
                val frameWidth = minOf(maxWidth, maxHeight * aspect)
                Box(Modifier.size(frameWidth, frameWidth / aspect).clip(RoundedCornerShape(1.dp)).onSizeChanged {
                    camera.measured = it
                    preview.display?.let { display -> rotation = display.rotation }
                }) {
                    AndroidView({ preview }, Modifier.fillMaxSize(), update = {
                        it.setLayerType(View.LAYER_TYPE_HARDWARE, if (style == "original") null else paint)
                    })
                    val bitmap = if (page == "color") panelImage else camera.local?.takeIf { commands.isNotEmpty() }
                    if (bitmap != null) {
                        Image(bitmap.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.FillBounds)
                    }
                    if (page == "shoot") {
                        val mirror = camera.caps?.front == true
                        Canvas(Modifier.fillMaxSize()) {
                            val grid = Color.White.copy(alpha = .30f)
                            for (fraction in listOf(1f / 3, 2f / 3)) {
                                drawLine(grid, Offset(size.width * fraction, 0f), Offset(size.width * fraction, size.height))
                                drawLine(grid, Offset(0f, size.height * fraction), Offset(size.width, size.height * fraction))
                            }
                            if (!referenceActive) camera.bounds?.display(mirror)?.let { b ->
                                drawRect(Lime, Offset(b.left * size.width, b.top * size.height),
                                    Size((b.right - b.left) * size.width, (b.bottom - b.top) * size.height), style = Stroke(2.dp.toPx()))
                            }
                        }
                        if (referenceActive) ReferenceOverlay(camera.referenceState) { point -> camera.session?.pickReference(point) }
                        val hint = if (referenceActive) when (val state = camera.referenceState) {
                            is ReferenceState.Selecting -> state.hint
                            is ReferenceState.Tracking -> state.hint
                            ReferenceState.WaitingForFrame -> "等待新的取景画面…"
                            ReferenceState.Off -> null
                        } else when (camera.result?.reason) {
                            "low_light" -> "光线不足"
                            "no_subject" -> "未找到明确主体"
                            else -> directionLabel(camera.result?.direction, mirror)
                        }
                        if (hint != null) Text(hint, Modifier.align(Alignment.TopCenter).padding(10.dp)
                            .background(Ink.copy(alpha = .87f), RoundedCornerShape(20.dp)).padding(horizontal = 16.dp, vertical = 6.dp),
                            color = Lime, fontWeight = FontWeight.Medium)
                        Row(Modifier.align(Alignment.BottomCenter).padding(bottom = 6.dp),
                            horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                            camera.caps?.zooms?.forEach { ratio ->
                                CameraChip(if (ratio < 1) "0.5×" else "${ratio.toInt()}×", zoom == ratio, !camera.busy) {
                                    if (zoom != ratio) { zoom = ratio; camera.session?.changeZoom(ratio) }
                                }
                            }
                        }
                    }
                    camera.error?.let { Text(it, Modifier.align(Alignment.Center).background(Ink.copy(alpha = .8f)).padding(10.dp), color = Color.White) }
                }
            }
        }

        val controls: @Composable (Modifier) -> Unit = { modifier ->
            when (page) {
                "color" -> Box(modifier) { ColorCommandPanel(camera.local, commands, { commands = ArrayList(it) }, { leavePanel() }) }
                "style" -> Column(modifier.verticalScroll(rememberScrollState()).padding(horizontal = 16.dp, vertical = 8.dp),
                    verticalArrangement = Arrangement.spacedBy(5.dp)) {
                    Text(styleScene?.let { sceneNames[it] }?.let { "$it · 风格推荐" } ?: "选择风格", color = Color.White, fontWeight = FontWeight.Bold)
                    Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(5.dp)) {
                        styleNames.forEach { (id, label) ->
                            val prefix = if (recommended(styleScene) == id) "✦ " else ""
                            CameraChip(prefix + label, style == id) { style = id; chosenScene = styleScene }
                        }
                        CameraChip("原片", style == "original") { style = "original"; chosenScene = null }
                    }
                    val target = targets(style, chosenScene)
                    val params = camera.caps?.parameters
                    if (style != "original") {
                        Text("目标  1/${(1_000_000.0 / target.exposureUs).roundToInt()} s · ISO ${target.iso} · ${target.kelvin} K",
                            color = Color.White, fontSize = 13.sp)
                        val ap = params?.apertures ?: floatArrayOf()
                        val aperture = when (ap.size) {
                            0 -> "景深参考 f/${target.aperture} · 设备未报告光圈"
                            1 -> "本机光圈固定 f/${ap.first()} · 等效景深参考 f/${target.aperture}"
                            else -> "目标 f/${target.aperture} · 本机 f/${nearestAperture(ap, target.aperture)}"
                        }
                        Text(aperture, color = Muted, fontSize = 12.sp)
                        Text(params?.capabilityText(flash) ?: "等待相机能力", color = Muted, fontSize = 12.sp)
                    }
                    prefs.getString("lastCapture", null)?.let { Text("上次实拍  $it", color = Muted, fontSize = 12.sp) }
                    Button({ leavePanel() }, enabled = camera.caps != null, modifier = Modifier.fillMaxWidth(),
                        colors = ButtonDefaults.buttonColors(containerColor = Lime, contentColor = Ink)) { Text("应用方案，继续拍摄") }
                }
                else -> Column(modifier.padding(horizontal = 8.dp, vertical = 2.dp),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center) {
                    FlowRow(Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(4.dp, Alignment.CenterHorizontally)) {
                        if (referenceActive) {
                            CameraChip("重选参照", enabled = !camera.busy) { onReferenceClick() }
                            CameraChip("取消帮拍", enabled = !camera.busy) { onCancelReference() }
                        } else {
                            CameraChip("拍摄", selected = true) {}
                            CameraChip("风格", enabled = !camera.busy) {
                                styleScene = camera.result?.scene
                                camera.session?.setActive(false)
                                page = "style"
                            }
                            CameraChip("参考帮拍", enabled = !camera.busy && camera.caps != null) { onReferenceClick() }
                        }
                        CameraChip("一句话调色", enabled = !camera.busy && camera.caps != null) {
                            camera.session?.setActive(false)
                            page = "color"
                        }
                    }
                    Box(Modifier.fillMaxWidth().height(76.dp), contentAlignment = Alignment.Center) {
                        val thumb = latestThumb
                        Box(Modifier.align(Alignment.CenterStart).padding(start = 12.dp)
                            .size(48.dp).clip(RoundedCornerShape(10.dp)).background(SurfaceDark)
                            .semantics { contentDescription = "作品库缩略图" }
                            .clickable(enabled = !camera.busy) { camera.session?.setActive(false); onLibrary() },
                            contentAlignment = Alignment.Center) {
                            if (thumb != null) Image(thumb.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop)
                            else Text("相册", color = Muted, fontSize = 13.sp)
                        }
                        Box(Modifier.size(68.dp).clip(CircleShape)
                            .semantics { contentDescription = if (camera.busy) "正在拍摄" else "快门" }
                            .border(2.dp, if (camera.caps == null) Muted else Lime, CircleShape)
                            .clickable(enabled = camera.caps != null && !camera.busy) {
                                if (!camera.busy) {
                                    camera.busy = true
                                    camera.session?.shoot(style, chosenScene, flash, { file -> onCapture(file, style, commands) }, { camera.busy = false })
                                }
                            }.padding(6.dp).background(if (camera.busy || camera.caps == null) SurfaceDark else Color.White, CircleShape),
                            contentAlignment = Alignment.Center) {
                            if (camera.busy) CircularProgressIndicator(Modifier.size(24.dp), color = Lime, strokeWidth = 2.dp)
                        }
                        Box(Modifier.align(Alignment.CenterEnd).padding(end = 8.dp)) {
                            CameraChip("翻转", enabled = camera.caps?.switchLens == true && !camera.busy) {
                                camera.session?.setActive(false); front = camera.caps?.front != true; zoom = 1f; flash = false
                            }
                        }
                    }
                    Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceAround) {
                        CameraChip("作品", enabled = !camera.busy) { camera.session?.setActive(false); onLibrary() }
                        CameraChip("导入照片", enabled = !camera.busy) { camera.session?.setActive(false); onImport() }
                        CameraChip("我的", enabled = !camera.busy) { camera.session?.setActive(false); onSettings() }
                    }
                }
            }
        }
        if (landscape) {
            Row(Modifier.fillMaxSize()) {
                viewfinder(Modifier.weight(1.1f).fillMaxHeight())
                controls(Modifier.weight(1f).fillMaxHeight().verticalScrollIfCamera(page))
            }
        } else {
            viewfinder(Modifier.fillMaxWidth().weight(if (page == "color") .30f else 1f))
            val panelModifier = if (page == "color") Modifier.fillMaxWidth().weight(.70f) else Modifier.fillMaxWidth().heightIn(max = 320.dp)
            controls(panelModifier)
        }
    }
}

@Composable
private fun Modifier.verticalScrollIfCamera(page: String) =
    if (page == "shoot") verticalScroll(rememberScrollState()) else this

@Composable
private fun CameraChip(text: String, selected: Boolean = false, enabled: Boolean = true, onClick: () -> Unit) {
    TextButton(onClick = onClick, enabled = enabled, shape = RoundedCornerShape(20.dp),
        colors = ButtonDefaults.textButtonColors(containerColor = if (selected) Lime else SurfaceDark,
            contentColor = if (selected) Ink else Color.White, disabledContentColor = Muted.copy(alpha = .5f)),
        contentPadding = PaddingValues(horizontal = 11.dp, vertical = 3.dp)) {
        Text(text, fontSize = 13.sp, maxLines = 1)
    }
}
