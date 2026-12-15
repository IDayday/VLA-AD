package cn.framemate.gallery

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.rotate
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import cn.framemate.edit.EditDrafts
import cn.framemate.edit.EditRenderer
import cn.framemate.edit.EditSession
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.util.UUID

@Composable
fun SaveScreen(session: EditSession, onBack: () -> Unit, onCamera: () -> Unit, onLibrary: (String) -> Unit) {
    val context = LocalContext.current
    val store = remember { GalleryStore(context) }
    val scope = rememberCoroutineScope()
    val interrupted = remember(session) { store.interruptedExport(session) }
    val id = rememberSaveable(session) { interrupted?.first ?: UUID.randomUUID().toString() }
    var complete by rememberSaveable(id) { mutableStateOf(false) }
    var format by rememberSaveable(id) { mutableStateOf(interrupted?.second ?: ExportFormat.JPEG) }
    var writing by remember { mutableStateOf(false) }
    var checking by remember(id) { mutableStateOf(true) }
    val busy = writing || checking
    var error by remember { mutableStateOf<String?>(null) }
    if (session.origin == "sample") {
        LaunchedEffect(Unit) { onBack() }
        return
    }
    // If rotation interrupted the UI callback, the IO transaction may already have finished.
    // completed() and save() share the store lock and the same saved operation ID.
    LaunchedEffect(id) {
        if (!complete) {
            val finished = withContext(Dispatchers.IO) {
                runCatching { store.completed(id) }.getOrNull()?.also { EditDrafts.clearIfMatches(context, session) }
            }
            if (finished != null) complete = true
        }
        checking = false
    }
    fun toLibrary() { store.acknowledge(id); onLibrary(id) }
    BackHandler { if (!busy) { if (complete) toLibrary() else onBack() } }
    if (complete) {
        BoxWithConstraints(Modifier.fillMaxSize().padding(16.dp)) {
            val landscape = maxWidth > maxHeight
            val photoWidth = if (landscape) minOf(maxWidth * .4f, maxHeight * .82f)
                else minOf(maxWidth * .88f, maxHeight * .46f)
            val photo: @Composable () -> Unit = {
                Box(Modifier.width(photoWidth).aspectRatio(.94f).rotate(-3f).background(Color(0xffe5e9df))
                    .padding(start = 8.dp, end = 8.dp, top = 8.dp, bottom = 26.dp)) {
                    PhotoThumbnail(store.thumbnail(id), "已保存作品")
                }
            }
            val actions: @Composable () -> Unit = {
                Text("这一刻，收好了。", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
                Text("已保存到系统相册，原片与调整可在作品库中重新编辑。", style = MaterialTheme.typography.bodyMedium)
                Button(onClick = { store.acknowledge(id); onCamera() }, modifier = Modifier.fillMaxWidth()) { Text("继续拍摄") }
                OutlinedButton(onClick = ::toLibrary, modifier = Modifier.fillMaxWidth()) { Text("查看我的作品") }
            }
            if (landscape) Row(Modifier.fillMaxSize(), horizontalArrangement = Arrangement.spacedBy(24.dp),
                verticalAlignment = Alignment.CenterVertically) {
                photo()
                Column(Modifier.weight(1f).verticalScroll(rememberScrollState()),
                    verticalArrangement = Arrangement.spacedBy(8.dp)) { actions() }
            } else Column(Modifier.fillMaxSize().verticalScroll(rememberScrollState()),
                horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(18.dp)) {
                photo()
                actions()
            }
        }
    } else {
        val preview by produceState<android.graphics.Bitmap?>(null, session) {
            value = withContext(Dispatchers.IO) { runCatching { EditRenderer.render(session, 800) }.getOrNull() }
        }
        Box(Modifier.fillMaxSize(), contentAlignment = Alignment.Center) {
            preview?.let { Image(it.asImageBitmap(), null, Modifier.fillMaxSize(), contentScale = ContentScale.Fit) }
            Box(Modifier.fillMaxSize().background(Color.Black.copy(alpha = .62f)))
            Surface(Modifier.padding(22.dp).widthIn(max = 460.dp), shape = RoundedCornerShape(24.dp),
                color = MaterialTheme.colorScheme.surfaceContainerHigh) {
                Column(Modifier.verticalScroll(rememberScrollState()).padding(22.dp),
                    verticalArrangement = Arrangement.spacedBy(14.dp), horizontalAlignment = Alignment.CenterHorizontally) {
                    Text("保存作品", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
                    Text("保留原片与编辑，选择相册中的图片格式。", style = MaterialTheme.typography.bodyMedium)
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                        ExportFormat.entries.forEach {
                            FilterChip(selected = it == format, onClick = { format = it }, enabled = !busy, label = { Text(it.label) })
                        }
                    }
                    error?.let { Text(it, color = MaterialTheme.colorScheme.error) }
                    Button(enabled = !busy, modifier = Modifier.fillMaxWidth(), onClick = {
                        writing = true
                        scope.launch {
                            try {
                                withContext(Dispatchers.IO) {
                                    store.save(session, format, id)
                                    EditDrafts.clearIfMatches(context, session)
                                }
                                complete = true
                            } catch (_: OutOfMemoryError) {
                                error = "照片过大，设备内存不足。可释放内存后重试。"
                            } catch (_: Exception) {
                                error = "保存失败，请检查存储空间后重试。编辑已保留。"
                            } finally {
                                writing = false
                            }
                        }
                    }) { Text(if (busy) "正在保存…" else if (error == null) "保存到系统相册" else "重试保存") }
                    TextButton(onClick = onBack, enabled = !busy) { Text("取消，继续编辑") }
                }
            }
        }
    }
}
