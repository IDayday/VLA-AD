package cn.framemate.gallery

import android.widget.Toast
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.PickVisualMediaRequest
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.ui.platform.LocalContext
import cn.framemate.edit.EditSession
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File

internal data class PhotoImportAction(val busy: Boolean, val launch: () -> Unit)

/** Both entry points use the system picker and only copy the item selected by the user. */
@Composable
internal fun rememberPhotoImport(onEdit: (EditSession) -> Unit): PhotoImportAction {
    val context = LocalContext.current
    val store = remember(context) { GalleryStore(context) }
    val scope = rememberCoroutineScope()
    val open by rememberUpdatedState(onEdit)
    // The system picker may recreate this activity before delivering the selected URI.
    var picking by rememberSaveable { mutableStateOf(false) }
    var job by remember { mutableStateOf<Job?>(null) }
    val picker = rememberLauncherForActivityResult(ActivityResultContracts.PickVisualMedia()) { uri ->
        picking = false
        if (uri != null) job = scope.launch {
            var unused: EditSession? = null
            try {
                val edit = withContext(Dispatchers.IO) { store.importPhoto(uri).also { unused = it } }
                open(edit)
                unused = null
            } catch (cancelled: CancellationException) {
                throw cancelled
            } catch (_: Exception) {
                Toast.makeText(context, "无法读取所选照片，请检查照片或设备空间", Toast.LENGTH_LONG).show()
            } finally {
                unused?.let { File(it.sourcePath).delete() }
                job = null
            }
        }
    }
    if (job != null) AlertDialog(onDismissRequest = { job?.cancel() },
        title = { Text("正在打开照片") }, text = { LinearProgressIndicator() },
        confirmButton = { TextButton({ job?.cancel() }) { Text("取消") } })
    return PhotoImportAction(picking || job != null) {
        if (!picking && job == null) {
            picking = true
            try {
                picker.launch(PickVisualMediaRequest(ActivityResultContracts.PickVisualMedia.ImageOnly))
            } catch (_: android.content.ActivityNotFoundException) {
                picking = false
                Toast.makeText(context, "系统照片选择器暂不可用", Toast.LENGTH_LONG).show()
            }
        }
    }
}
