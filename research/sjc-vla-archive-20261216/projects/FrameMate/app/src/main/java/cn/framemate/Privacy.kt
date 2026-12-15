package cn.framemate

import android.Manifest
import androidx.compose.foundation.background
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp

internal const val POLICY_VERSION = 1
internal const val UPLOAD = "framing-upload-v1"

internal fun missingGrants(camera: Boolean, mic: Boolean, onlineBuild: Boolean, upload: Boolean) = buildList {
    if (!camera) add(Manifest.permission.CAMERA)
    if (!mic) add(Manifest.permission.RECORD_AUDIO)
    if (onlineBuild && !upload) add(UPLOAD)
}

internal val palette = darkColorScheme(primary = Color(0xFFD1EA84), onPrimary = Color(0xFF202914),
    background = Color(0xFF111612), surface = Color(0xFF171D18), surfaceVariant = Color(0xFF283027),
    onSurface = Color(0xFFF1F4EC), onBackground = Color(0xFFF1F4EC), secondary = Color(0xFFB4C3A2))

private val policyText = listOf(
    "隐私政策" to "光影参谋在手机上完成取景、拍摄、选图、调色、草稿恢复和作品管理。使用本应用无需账号。",
    "相机和相册" to "相机权限用于实时预览及拍摄。导入时由系统照片选择器提供你选定的一张图片。保存时应用将 JPEG 或 PNG 写入系统相册。原片、个人作品和草稿保存在本机。",
    "参考帮拍" to "选定的参照只在本机内存中比对。帮拍期间暂停上传取景帧。退出帮拍后释放参照，取景辅助标记只在屏幕上显示。",
    "麦克风和调色" to "麦克风用于本机离线语音识别。语音和调色指令留在设备内。本机缺少离线识别能力时，可以输入文字或点击快捷指令。",
    "取景帧上传" to "联网构建单独征得取景帧上传同意。云端推理默认关闭。你在设置中主动开启云端，并在相机打开 AI 后，应用才会在前台取景期间发送压缩画面，用于构图和场景识别。服务在内存中处理后释放，不保存图像或用于训练。关闭任一开关或离开相机即停止发送。",
    "管理数据和权限" to "在「我的」可前往系统设置管理权限、关闭云端或清除编辑草稿。你可在作品库管理个人作品。已导出到系统相册的照片由你在相册管理。",
    "用户协议" to "你可以使用光影参谋拍摄、编辑和导出有权处理的照片。请尊重被摄者的隐私与作品权利。构图提示和风格参数供拍摄参考，实际效果取决于画面和设备。四张示例提供临时编辑预览。可随时停止使用。"
)

@Composable internal fun PrivacyPolicy(gate: Boolean, confirm: () -> Unit, cancel: () -> Unit) {
    Column(Modifier.fillMaxSize().background(MaterialTheme.colorScheme.background).padding(22.dp)) {
        Text(if (gate) "隐私政策与用户协议" else "隐私与使用条款", style = MaterialTheme.typography.headlineSmall, fontWeight = FontWeight.Bold)
        Text("光影参谋   /   第 1 版", color = MaterialTheme.colorScheme.primary, modifier = Modifier.padding(vertical = 10.dp))
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
            policyText.forEach { (title, body) ->
                Text(title, fontWeight = FontWeight.Bold, modifier = Modifier.padding(top = 14.dp, bottom = 5.dp))
                Text(body, style = MaterialTheme.typography.bodyMedium)
            }
        }
        if (gate) {
            Button(confirm, Modifier.fillMaxWidth().padding(top = 10.dp)) { Text("同意并继续") }
            TextButton(cancel, Modifier.fillMaxWidth()) { Text("不同意并退出") }
        } else Button(cancel, Modifier.fillMaxWidth()) { Text("返回设置") }
    }
}

@Composable internal fun SettingsScreen(cloud: Boolean, online: Boolean, setCloud: (Boolean) -> Unit,
    permissions: () -> Unit, clearDraft: () -> Unit, back: () -> Unit, library: () -> Unit) {
    var dialog by remember { mutableStateOf("") }
    var cleared by remember { mutableStateOf(false) }
    androidx.activity.compose.BackHandler(enabled = dialog.isNotEmpty()) { dialog = "" }
    if (dialog == "policy") {
        PrivacyPolicy(false, {}, { dialog = "" })
        return
    }
    Column(Modifier.fillMaxSize().padding(20.dp)) {
        Text("隐私与设置", style = MaterialTheme.typography.headlineMedium, fontWeight = FontWeight.Bold)
        Column(Modifier.weight(1f).verticalScroll(rememberScrollState())) {
            Text("本地创作者", style = MaterialTheme.typography.titleLarge, modifier = Modifier.padding(top = 30.dp))
            Text("无需登录，即可拍摄与编辑", color = MaterialTheme.colorScheme.secondary)
            Spacer(Modifier.height(20.dp))
            listOf("相机权限" to "已允许", "麦克风权限" to "已允许", "相册写入" to "系统相册 · 无需授权").forEach { (label, value) ->
                TextButton(permissions, Modifier.fillMaxWidth()) {
                    Text(label, Modifier.weight(1f)); Text(value, color = MaterialTheme.colorScheme.secondary)
                }
                HorizontalDivider()
            }
            Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.padding(vertical = 12.dp)) {
                Column(Modifier.weight(1f)) { Text("云端推理"); Text(if (online) "仅在相机 AI 开启时发送取景帧" else "此版本使用离线取景",style=MaterialTheme.typography.bodySmall) }
                Switch(cloud, setCloud, enabled = online, modifier = Modifier.semantics { contentDescription = "云端推理开关" })
            }
            HorizontalDivider()
            TextButton({ dialog = "policy" }) { Text("隐私政策与用户协议") }
            TextButton({ dialog = "clear" }) { Text("清除本地编辑草稿") }
            if (cleared) Text("草稿已清除", color = MaterialTheme.colorScheme.primary)
        }
        Row(Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.SpaceBetween) {
            TextButton(back) { Text("拍摄") }; TextButton(library) { Text("作品") }; Text("我的", modifier=Modifier.padding(12.dp))
        }
    }
    if (dialog == "clear") AlertDialog(onDismissRequest = { dialog = "" }, title = { Text("清除编辑草稿？") },
        text = { Text("未保存的本次调整将被清除。个人作品和系统相册中的照片会保留。") },
        confirmButton = { TextButton({ clearDraft(); cleared = true; dialog = "" }) { Text("清除草稿") } },
        dismissButton = { TextButton({ dialog = "" }) { Text("取消") } })
}
