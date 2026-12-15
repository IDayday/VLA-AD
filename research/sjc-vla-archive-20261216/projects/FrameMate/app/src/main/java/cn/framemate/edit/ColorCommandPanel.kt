package cn.framemate.edit

import android.content.Intent
import android.graphics.Bitmap
import android.os.Build
import android.os.Bundle
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.text.KeyboardOptions
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.input.ImeAction
import androidx.compose.ui.unit.dp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
private fun OfflineDictation(setText: (String) -> Unit, status: (String) -> Unit) {
    val context = LocalContext.current
    val onText by rememberUpdatedState(setText)
    val onStatus by rememberUpdatedState(status)
    var listening by remember { mutableStateOf(false) }
    val speech = remember(context) {
        if (Build.VERSION.SDK_INT >= 31 && SpeechRecognizer.isOnDeviceRecognitionAvailable(context))
            runCatching { SpeechRecognizer.createOnDeviceSpeechRecognizer(context) }.getOrNull() else null
    }
    DisposableEffect(speech) {
        speech?.setRecognitionListener(object : RecognitionListener {
            override fun onReadyForSpeech(params: Bundle?) { onStatus("正在聆听…") }
            override fun onBeginningOfSpeech() = Unit
            override fun onRmsChanged(rmsdB: Float) = Unit
            override fun onBufferReceived(buffer: ByteArray?) = Unit
            override fun onEndOfSpeech() { onStatus("正在识别…") }
            override fun onPartialResults(partialResults: Bundle?) = Unit
            override fun onEvent(eventType: Int, params: Bundle?) = Unit
            override fun onError(error: Int) {
                listening = false
                onStatus("未能识别，可再次录音或输入文字")
            }
            override fun onResults(results: Bundle?) {
                listening = false
                val words = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION)?.firstOrNull()
                if (words.isNullOrBlank()) onStatus("未听清，可再次录音或输入文字")
                else { onText(words.take(100)); onStatus("请确认文字，然后应用") }
            }
        })
        onDispose { speech?.destroy() }
    }
    TextButton(onClick = {
        if (speech == null) onStatus("本机离线语音不可用，可输入文字或使用快捷指令")
        else if (listening) speech.stopListening()
        else runCatching {
            speech.startListening(Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
                putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM)
                putExtra(RecognizerIntent.EXTRA_LANGUAGE, "zh-CN")
                putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, true)
            })
            listening = true
        }.onFailure { listening = false; onStatus("离线语音启动失败，可使用文字或快捷指令") }
    }) { Text(if (listening) "停止录音" else "离线语音") }
}

@Composable
fun ColorCommandPanel(
    source: Bitmap?,
    commands: List<String>,
    onCommandsChange: (List<String>) -> Unit,
    onDone: () -> Unit,
) {
    var previous by remember { mutableStateOf(emptyList<List<String>>()) }
    var next by remember { mutableStateOf(emptyList<List<String>>()) }
    CommandLayers(source, commands.map { ColorLayer(it) }, onDone,
        onChange = { layers ->
            previous = previous + listOf(commands)
            next = emptyList()
            onCommandsChange(layers.map { it.command })
        },
        undo = if (previous.isEmpty()) null else ({
            next = next + listOf(commands); onCommandsChange(previous.last()); previous = previous.dropLast(1)
        }),
        redo = if (next.isEmpty()) null else ({
            previous = previous + listOf(commands); onCommandsChange(next.last()); next = next.dropLast(1)
        }))
}

@Composable
internal fun CommandLayers(
    source: Bitmap?,
    layers: List<ColorLayer>,
    onDone: () -> Unit,
    onChange: (List<ColorLayer>) -> Unit,
    undo: (() -> Unit)?,
    redo: (() -> Unit)?,
    onBusy: (Boolean) -> Unit = {},
    onSelect: () -> Unit = {},
    controls: (@Composable (Int) -> Unit)? = null,
) {
    val scope = rememberCoroutineScope()
    val currentLayers by rememberUpdatedState(layers)
    val currentOnChange by rememberUpdatedState(onChange)
    var selection by rememberSaveable { mutableIntStateOf(layers.lastIndex) }
    val selected = if (layers.isEmpty()) -1 else selection.coerceIn(0, layers.lastIndex)
    var text by rememberSaveable { mutableStateOf("") }
    var message by remember { mutableStateOf("") }
    var showInput by rememberSaveable { mutableStateOf(false) }
    var applying by remember { mutableStateOf(false) }

    fun apply(raw: String) {
        if (applying) return
        val input = raw.trim()
        val parsed = parseCommand(input)
        if (parsed == null) { message = "暂未识别这条指令，试试「天空提蓝」或「整体更暖」"; return }
        if (source == null) { message = "等待照片画面就绪"; return }
        applying = true
        onBusy(true)
        message = if (parsed.region == Region.ALL) "" else "正在识别${parsed.region.label}…"
        scope.launch {
            try {
                val found = parsed.region == Region.ALL || withContext(Dispatchers.Default) {
                    SemanticRegions.mask(source).contains(parsed.region)
                }
                if (found) {
                    selection = currentLayers.size
                    onSelect()
                    currentOnChange(currentLayers + ColorLayer(input))
                    text = ""; message = ""; showInput = false
                } else message = "未找到${parsed.region.label}区域，已保留原有图层"
            } catch (cancelled: kotlinx.coroutines.CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                message = "本地区域识别暂时失败，可重试或调整整体色调"
            } finally {
                applying = false
                onBusy(false)
            }
        }
    }

    Column(Modifier.fillMaxWidth().padding(horizontal = 12.dp)) {
        Column(Modifier.weight(1f, fill = false).verticalScroll(rememberScrollState())) {
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                listOf("天空提蓝", "水面压暗", "整体更暖").forEach { label ->
                    AssistChip(onClick = { apply(label) }, label = { Text(label) }, enabled = !applying)
                }
            }
            if (applying) LinearProgressIndicator(Modifier.fillMaxWidth())
            if (message.isNotBlank()) Text(message, color = MaterialTheme.colorScheme.primary,
                style = MaterialTheme.typography.bodySmall)
            if (selected >= 0) {
                if (layers.size > 1) Row(Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    layers.forEachIndexed { index, layer ->
                        FilterChip(selected = selected == index, enabled = !applying, onClick = {
                            selection = index; message = ""; onSelect()
                        }, label = { Text("${index + 1} · ${layer.command}") })
                    }
                }
                Row(Modifier.fillMaxWidth(), verticalAlignment = Alignment.CenterVertically) {
                    Text(layers[selected].command, Modifier.weight(1f), style = MaterialTheme.typography.titleSmall)
                    TextButton(enabled = !applying, onClick = {
                        currentOnChange(layers.filterIndexed { i, _ -> i != selected })
                        selection = (selected - 1).coerceAtLeast(0)
                        onSelect()
                        message = "已移除图层，可撤销"
                    }) { Text("删除图层") }
                }
                controls?.invoke(selected)
            }
            TextButton(onClick = { showInput = !showInput }) { Text(if (showInput) "收起输入" else "文字或语音") }
            if (showInput) {
                OutlinedTextField(text, { text = it.take(100) }, modifier = Modifier.fillMaxWidth(),
                    singleLine = true, label = { Text("调色指令") }, placeholder = { Text("例如，让天空更蓝一点") },
                    keyboardOptions = KeyboardOptions(imeAction = ImeAction.Done))
                Row(verticalAlignment = Alignment.CenterVertically) {
                    OfflineDictation({ text = it }, { message = it })
                    Spacer(Modifier.weight(1f))
                    Text("${text.length}/100", style = MaterialTheme.typography.labelSmall)
                    TextButton(enabled = !applying && text.isNotBlank(), onClick = { apply(text) }) { Text("应用指令") }
                }
            }
        }
        Row(verticalAlignment = Alignment.CenterVertically) {
            Row(Modifier.weight(1f).horizontalScroll(rememberScrollState())) {
                TextButton(enabled = !applying && undo != null, onClick = { onSelect(); undo?.invoke(); message = "" }) { Text("撤销") }
                TextButton(enabled = !applying && redo != null, onClick = { onSelect(); redo?.invoke(); message = "" }) { Text("重做") }
            }
            Button(onClick = onDone, enabled = !applying) { Text("应用方案") }
        }
    }
}
