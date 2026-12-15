package cn.framemate.edit

import android.graphics.Bitmap
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.delay
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.withContext
import kotlin.math.roundToInt

@Composable
fun EditorScreen(session: EditSession, onBack: () -> Unit, onSave: (EditSession) -> Unit) {
    val context = LocalContext.current
    var state by remember(session) { mutableStateOf(session) }
    var commandsOpen by rememberSaveable(session.sourcePath) { mutableStateOf(false) }
    var tool by rememberSaveable { mutableStateOf("曝光") }
    var original by remember { mutableStateOf(false) }
    var highlight by remember { mutableStateOf<Region?>(null) }
    var confirmReset by rememberSaveable { mutableStateOf(false) }
    var applying by remember { mutableStateOf(false) }
    var rendering by remember { mutableStateOf(false) }
    var showProgress by remember { mutableStateOf(false) }
    var dragging by remember(state.edits) { mutableStateOf<Adjustments?>(null) }
    val visible = dragging ?: state.edits
    var source by remember(session.sourcePath) { mutableStateOf<Bitmap?>(null) }
    var rendered by remember(session.sourcePath) { mutableStateOf<Bitmap?>(null) }
    var renderedRange by remember { mutableStateOf<Region?>(null) }
    var error by remember(session.sourcePath) { mutableStateOf("") }

    fun commit(new: EditSession) {
        state = new
        EditDrafts.save(context, new)
    }
    fun showEffect() {
        original = false
        highlight = null
    }
    fun closePanel() {
        commandsOpen = false
        applying = false
        showEffect()
    }

    LaunchedEffect(session) { EditDrafts.save(context, session) }
    LaunchedEffect(session.sourcePath) {
        val result = withContext(Dispatchers.IO) { runCatching { EditRenderer.decode(session.sourcePath, EditRenderer.PREVIEW_EDGE) } }
        source = result.getOrNull()
        if (source == null) error = "无法读取原片，请返回重选照片"
    }
    LaunchedEffect(source, visible, state.style, highlight) {
        val bitmap = source ?: return@LaunchedEffect
        rendering = true
        val requested = highlight
        val output = withContext(Dispatchers.Default) {
            val job = currentCoroutineContext()
            runCatching { EditRenderer.render(bitmap, state.style, visible, highlight = requested,
                checkActive = { job.ensureActive() }) { SemanticRegions.forFile(session.sourcePath, bitmap) } }
        }
        rendered = output.getOrNull() ?: bitmap
        renderedRange = requested.takeIf { output.isSuccess }
        error = if (output.isFailure) "预览暂时失败，可撤销最近调整或重试" else ""
        rendering = false
    }
    LaunchedEffect(rendering) {
        if (rendering) delay(180)
        showProgress = rendering
    }
    val back = { if (commandsOpen) closePanel() else onBack() }
    BackHandler(onBack = back)

    if (confirmReset) AlertDialog(onDismissRequest = { confirmReset = false },
        title = { Text("还原本次调整？") }, text = { Text("将清空调色图层、基础参数和操作记录，保留原片及已选风格。") },
        confirmButton = { TextButton(onClick = { commit(state.reset()); showEffect(); confirmReset = false }) { Text("确认还原") } },
        dismissButton = { TextButton(onClick = { confirmReset = false }) { Text("保留编辑") } })

    Column(Modifier.fillMaxSize()) {
        Row(Modifier.fillMaxWidth().padding(horizontal = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            TextButton(onClick = back) { Text("返回") }
            Box(Modifier.weight(1f), contentAlignment = Alignment.Center) {
                Text(when {
                    commandsOpen -> "一句话调色"
                    state.origin == "sample" -> "示例预览"
                    else -> "编辑作品"
                }, style = MaterialTheme.typography.titleMedium)
            }
            if (state.origin != "sample") TextButton(enabled = source != null && !applying && dragging == null,
                onClick = { onSave(state) }) { Text("保存") }
            else Spacer(Modifier.width(60.dp))
        }
        BoxWithConstraints(Modifier.fillMaxSize()) {
            val compact = maxWidth > maxHeight
            val panelLimit = maxHeight * if (commandsOpen) .62f else .5f
            val photo: @Composable (Modifier) -> Unit = { modifier ->
                Box(modifier.background(Color(0xff101310)), contentAlignment = Alignment.Center) {
                    val display = if (original) source else rendered ?: source
                    val rangeLabel = if (original) null else renderedRange?.let { "${it.label}范围" }
                    if (display != null) Image(display.asImageBitmap(),
                        if (original) "原片" else rangeLabel ?: "编辑预览", Modifier.fillMaxSize(), contentScale = ContentScale.Fit)
                    else if (error.isEmpty()) CircularProgressIndicator()
                    if (rangeLabel != null || original) Surface(Modifier.align(Alignment.TopStart).padding(6.dp),
                        shape = MaterialTheme.shapes.small, color = Color.Black.copy(alpha = .72f)) {
                        Text(rangeLabel ?: "原片", Modifier.padding(horizontal = 8.dp, vertical = 3.dp), color = Color.White,
                            style = MaterialTheme.typography.labelMedium)
                    }
                    if (showProgress && !original) LinearProgressIndicator(Modifier.fillMaxWidth().align(Alignment.BottomCenter)
                        .semantics { contentDescription = "正在更新预览" })
                    if (error.isNotBlank()) Text(error, color = Color.White, modifier = Modifier.background(Color.DarkGray))
                }
            }
            val panel: @Composable (Modifier) -> Unit = { modifier ->
                Box(modifier) {
                    if (commandsOpen) CommandLayers(source, state.edits.layers, onDone = ::closePanel,
                        onChange = { commit(state.change(state.edits.copy(layers = it))) },
                        undo = if (state.undo.isEmpty()) null else ({ commit(state.undoLast()) }),
                        redo = if (state.redo.isEmpty()) null else ({ commit(state.redoLast()) }),
                        onBusy = { applying = it }, onSelect = ::showEffect) { index ->
                        val region = remember(visible.layers[index].command) { parseCommand(visible.layers[index].command)?.region }
                        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())) {
                            if (region != null && region != Region.ALL) TextButton(onClick = {
                                original = false; highlight = if (highlight == region) null else region
                            }) { Text(if (highlight == region) "隐藏范围" else "查看范围") }
                            TextButton(onClick = { highlight = null; original = !original }) { Text(if (original) "返回效果" else "查看原片") }
                        }
                        val percent = visible.layers[index].strength
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text("图层强度", Modifier.weight(1f), style = MaterialTheme.typography.labelMedium)
                            Text("${percent}%", style = MaterialTheme.typography.labelLarge)
                        }
                        Slider(value = percent.toFloat(), valueRange = 0f..200f,
                            modifier = Modifier.semantics { contentDescription = "图层强度" },
                            onValueChange = {
                                showEffect()
                                dragging = state.edits.withStrength(index, it.roundToInt())
                            }, onValueChangeFinished = {
                                dragging?.let { commit(state.change(it)) }; dragging = null
                            })
                    }
                    else Column(Modifier.fillMaxWidth().verticalScroll(rememberScrollState()).padding(horizontal = 12.dp)) {
                        Row(Modifier.fillMaxWidth().horizontalScroll(rememberScrollState())) {
                            TextButton(onClick = { original = !original }) { Text(if (original) "返回效果" else "查看原片") }
                            TextButton(enabled = state.undo.isNotEmpty(), onClick = { showEffect(); commit(state.undoLast()) }) { Text("撤销") }
                            TextButton(enabled = state.redo.isNotEmpty(), onClick = { showEffect(); commit(state.redoLast()) }) { Text("重做") }
                            TextButton(enabled = state.edits != Adjustments() || state.undo.isNotEmpty() || state.redo.isNotEmpty(),
                                onClick = { confirmReset = true }) { Text("还原") }
                        }
                        Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            AssistChip(onClick = { commandsOpen = true; showEffect() }, label = { Text("一句话调色") })
                            listOf("曝光","对比","色温").forEach {
                                FilterChip(selected = it == tool, onClick = { tool = it; showEffect() }, label = { Text(it) })
                            }
                        }
                        val current = when (tool) { "曝光" -> visible.exposure; "对比" -> visible.contrast; else -> visible.warmth }
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(tool, Modifier.weight(1f), style = MaterialTheme.typography.labelMedium)
                            Text(if (tool == "曝光") java.lang.String.format(java.util.Locale.ROOT,"%+.1f EV",current)
                                else "%+d".format((current * 100f).roundToInt()))
                        }
                        Slider(value = current, valueRange = if (tool == "曝光") -2f..2f else -1f..1f,
                            modifier = Modifier.semantics { contentDescription = "${tool}滑杆" },
                            onValueChange = {
                                original = false
                                dragging = when (tool) {
                                    "曝光" -> state.edits.copy(exposure = it)
                                    "对比" -> state.edits.copy(contrast = it)
                                    else -> state.edits.copy(warmth = it)
                                }
                            },
                            onValueChangeFinished = { dragging?.let { commit(state.change(it)) }; dragging = null })
                    }
                }
            }
            if (compact) Row(Modifier.fillMaxSize()) {
                photo(Modifier.weight(1.1f).fillMaxHeight()); panel(Modifier.weight(1f).fillMaxHeight())
            } else Column(Modifier.fillMaxSize()) {
                photo(Modifier.weight(1f).fillMaxWidth())
                panel(Modifier.fillMaxWidth().heightIn(max = panelLimit))
            }
        }
    }
}
