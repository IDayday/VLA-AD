package cn.framemate.gallery

import android.graphics.BitmapFactory
import android.widget.Toast
import androidx.activity.compose.BackHandler
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Image
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.*
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.material3.pulltorefresh.PullToRefreshBox
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import cn.framemate.edit.EditSession
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

internal enum class SortChoice(val label: String) { NEWEST("最新优先"), OLDEST("最早优先"), NAME("名称顺序") }

internal fun List<Work>.sortedFor(choice: SortChoice): List<Work> = when (choice) {
    SortChoice.NEWEST -> sortedByDescending { it.created }
    SortChoice.OLDEST -> sortedBy { it.created }
    SortChoice.NAME -> sortedWith(compareBy<Work> { it.name }.thenByDescending { it.created })
}

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun GalleryScreen(
    onEdit: (EditSession) -> Unit, onCamera: () -> Unit, onSettings: () -> Unit, highlight: String?, onImport: () -> Unit
) {
    val context = LocalContext.current
    val store = remember { GalleryStore(context) }
    val scope = rememberCoroutineScope()
    var list by remember { mutableStateOf(emptyList<Work>()) }
    var loading by remember { mutableStateOf(true) }

    var revision by remember { mutableIntStateOf(0) }
    var sort by rememberSaveable { mutableStateOf(SortChoice.NEWEST) }
    var showSort by remember { mutableStateOf(false) }
    var renaming by remember { mutableStateOf<Work?>(null) }
    var deleting by remember { mutableStateOf<Work?>(null) }
    fun inform(message: String) = Toast.makeText(context, message, Toast.LENGTH_LONG).show()
    LaunchedEffect(revision) {
        loading = true
        try { list = withContext(Dispatchers.IO) { store.list() } }
        catch (_: java.io.IOException) { inform("无法读取作品，请下拉重试") }
        finally { loading = false }
    }
    val colors = MaterialTheme.colorScheme
    Column(Modifier.fillMaxSize().padding(horizontal = 16.dp)) {
        Row(Modifier.fillMaxWidth().padding(top = 14.dp, bottom = 12.dp), verticalAlignment = Alignment.CenterVertically) {
            Text("我的作品", Modifier.weight(1f), style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
            FilledTonalButton(onClick = onImport) { Text("＋ 导入照片") }
        }
        PullToRefreshBox(isRefreshing = loading, onRefresh = { revision++ }, modifier = Modifier.weight(1f)) {
            LazyVerticalGrid(
                columns = GridCells.Adaptive(144.dp), modifier = Modifier.fillMaxSize(),
                horizontalArrangement = Arrangement.spacedBy(10.dp), verticalArrangement = Arrangement.spacedBy(12.dp),
                contentPadding = PaddingValues(bottom = 16.dp)
            ) {
                item(span = { GridItemSpan(maxLineSpan) }) {
                    Row(verticalAlignment = Alignment.CenterVertically) {
                        Text("个人作品 · ${list.size}", Modifier.weight(1f), style = MaterialTheme.typography.titleMedium)
                        Box {
                            TextButton(onClick = { showSort = true }) { Text(sort.label + " ▾") }
                            DropdownMenu(expanded = showSort, onDismissRequest = { showSort = false }) {
                                SortChoice.entries.forEach {
                                    DropdownMenuItem(text = { Text(it.label) }, onClick = { sort = it; showSort = false })
                                }
                            }
                        }
                    }
                }
                if (list.isEmpty() && !loading) item(span = { GridItemSpan(maxLineSpan) }) {
                    Surface(shape = RoundedCornerShape(16.dp), color = colors.surfaceContainer) {
                        Column(Modifier.padding(16.dp)) {
                            Text("还没有保存的作品", style = MaterialTheme.typography.titleMedium)
                            Row {
                                TextButton(onClick = onCamera) { Text("去拍一张") }
                                TextButton(onClick = onImport) { Text("导入照片") }
                            }
                        }
                    }
                }
                items(list.sortedFor(sort), key = { it.id }) { work ->
                    var actions by remember { mutableStateOf(false) }
                    Column(Modifier.fillMaxWidth()) {
                        Box(Modifier.fillMaxWidth().aspectRatio(1.12f).clip(RoundedCornerShape(14.dp))
                            .then(if (work.id == highlight) Modifier.border(3.dp, colors.primary, RoundedCornerShape(14.dp)) else Modifier)
                            .clickable { onEdit(work.session) }) {
                            PhotoThumbnail(store.thumbnail(work.id), work.name)
                        }
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(work.name, Modifier.weight(1f).clickable { onEdit(work.session) },
                                maxLines = 1, overflow = TextOverflow.Ellipsis, style = MaterialTheme.typography.bodyMedium)
                            Box {
                                IconButton(onClick = { actions = true }, modifier = Modifier.semantics { contentDescription = "管理${work.name}" }) { Text("⋯") }
                                DropdownMenu(expanded = actions, onDismissRequest = { actions = false }) {
                                    DropdownMenuItem(text = { Text("重命名") }, onClick = { actions = false; renaming = work })
                                    DropdownMenuItem(text = { Text("删除作品") }, onClick = { actions = false; deleting = work })
                                }
                            }
                        }
                    }
                }
                item(span = { GridItemSpan(maxLineSpan) }) {
                    Text("示例作品 · 非你的相册", Modifier.padding(top = 12.dp), style = MaterialTheme.typography.titleMedium)
                }
                items(examples, key = { it.key }) { example ->
                    val session by produceState<EditSession?>(null, example) {
                        value = withContext(Dispatchers.IO) { runCatching { store.openExample(example) }.getOrNull() }
                    }
                    Column(Modifier.clickable(enabled = session != null) { session?.let(onEdit) }) {
                        Box(Modifier.fillMaxWidth().aspectRatio(1.12f).clip(RoundedCornerShape(14.dp))) {
                            session?.let { PhotoThumbnail(File(it.sourcePath), example.title) }
                        }
                        Text(example.title, Modifier.padding(top = 6.dp), style = MaterialTheme.typography.bodyMedium)
                    }
                }
            }
        }
        HorizontalDivider()
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceEvenly) {
            TextButton(onClick = onCamera) { Text("拍摄") }
            TextButton(onClick = { revision++ }) { Text("作品", fontWeight = FontWeight.Bold) }
            TextButton(onClick = onSettings) { Text("我的") }
        }
    }

    fun change(action: () -> Unit) {
        scope.launch {
            try { withContext(Dispatchers.IO) { action() }; revision++ }
            catch (_: Exception) { inform("作品更新失败，请重试") }
        }
    }
    renaming?.let { work ->
        var name by remember(work.id) { mutableStateOf(work.name) }
        AlertDialog(onDismissRequest = { renaming = null }, title = { Text("重命名作品") }, text = {
            OutlinedTextField(name, { if (it.length <= 80) name = it }, singleLine = true, label = { Text("作品名称") })
        }, confirmButton = { TextButton(onClick = {
            renaming = null; change { store.rename(work, name) }
        }, enabled = name.isNotBlank()) { Text("确定") } },
            dismissButton = { TextButton(onClick = { renaming = null }) { Text("取消") } })
    }
    deleting?.let { work ->
        AlertDialog(onDismissRequest = { deleting = null }, title = { Text("删除「${work.name}」？") },
            text = { Text("将移除作品及可编辑内容。系统相册中的导出图片会保留。") },
            confirmButton = { TextButton(onClick = { deleting = null; change { store.delete(work) } }) { Text("删除") } },
            dismissButton = { TextButton(onClick = { deleting = null }) { Text("取消") } })
    }
}

@Composable
internal fun PhotoThumbnail(file: File, description: String, modifier: Modifier = Modifier.fillMaxSize()) {
    val bitmap by produceState<android.graphics.Bitmap?>(null, file.path) {
        value = withContext(Dispatchers.IO) { BitmapFactory.decodeFile(file.path) }
    }
    bitmap?.let { Image(it.asImageBitmap(), description, modifier, contentScale = ContentScale.Crop) }
}
