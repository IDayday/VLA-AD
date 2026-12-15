package cn.framemate

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.ConnectivityManager
import android.net.Network
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import androidx.activity.ComponentActivity
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.runtime.saveable.rememberSaveable
import androidx.compose.runtime.saveable.rememberSaveableStateHolder
import androidx.compose.runtime.saveable.Saver
import kotlinx.serialization.json.Json
import androidx.compose.ui.Modifier
import cn.framemate.camera.CameraScreen
import cn.framemate.edit.*
import cn.framemate.gallery.rememberPhotoImport
import cn.framemate.gallery.GalleryScreen
import cn.framemate.gallery.SaveScreen

private enum class Gate { Check, Policy, Permission, Blocked, Upload, Ready }

class MainActivity : ComponentActivity() {
    private val prefs by lazy { getSharedPreferences("privacy", MODE_PRIVATE) }
    private val online = BuildConfig.FRAMING_ENDPOINT.isNotEmpty()
    private var gate by mutableStateOf(Gate.Check)
    private var cloud by mutableStateOf(false)
    private var foreground by mutableStateOf(false)
    private var connected by mutableStateOf(false)
    private val queue = ArrayDeque<String>()
    private var awaitingSettings = false
    private var recheckOnReturn = false
    private var navigationKey by mutableIntStateOf(0)
    private val net by lazy { getSystemService(ConnectivityManager::class.java) }
    private val networkCallback = object : ConnectivityManager.NetworkCallback() {
        override fun onAvailable(network: Network) = updateNetwork()
        override fun onLost(network: Network) = updateNetwork()
    }
    private fun updateNetwork() = runOnUiThread { connected = net.activeNetwork != null }

    private val request = registerForActivityResult(ActivityResultContracts.RequestPermission()) { ok ->
        if (ok) advance() else {
            queue.firstOrNull()?.let { prefs.edit().putBoolean("blocked-$it", !shouldShowRequestPermissionRationale(it)).apply() }
            leave()
        }
    }
    private val systemSettings = registerForActivityResult(ActivityResultContracts.StartActivityForResult()) {
        if (awaitingSettings) {
            awaitingSettings = false
            if (queue.firstOrNull()?.let(::granted) == true) advance() else leave()
        }
    }
    private fun granted(key: String) = checkSelfPermission(key) == PackageManager.PERMISSION_GRANTED
    private fun missing() = missingGrants(granted(Manifest.permission.CAMERA), granted(Manifest.permission.RECORD_AUDIO), online, prefs.getBoolean(UPLOAD, false))
    private fun leave() { gate = Gate.Check; finishAndRemoveTask() }

    private fun checkEntry() {
        queue.clear()
        queue.addAll(missing())
        gate = if (queue.isEmpty() && prefs.getInt("policy",0) == POLICY_VERSION) Gate.Ready else Gate.Policy
        if (gate == Gate.Policy) navigationKey++
    }

    private fun advance() {
        if (queue.isNotEmpty()) queue.removeFirst()
        next()
    }
    private fun next() {
        val key = queue.firstOrNull()
        gate = when {
            key == null -> Gate.Ready
            key == UPLOAD -> Gate.Upload
            prefs.getBoolean("blocked-$key", false) && !shouldShowRequestPermissionRationale(key) -> Gate.Blocked
            else -> Gate.Permission
        }
        if (gate == Gate.Permission && key != null) {
            request.launch(key)
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        navigationKey = savedInstanceState?.getInt("navKey") ?: 0
        cloud = online && prefs.getBoolean("cloud", false)
        EditRenderer.initialize(applicationContext)
        val pending = savedInstanceState?.getString("gate")?.let(Gate::valueOf)
        if (pending in listOf(Gate.Permission, Gate.Blocked, Gate.Upload)) {
            queue.addAll(savedInstanceState?.getStringArrayList("queue").orEmpty())
            awaitingSettings = savedInstanceState?.getBoolean("settings") == true
            gate = pending!!
        }
        setContent {
            MaterialTheme(colorScheme = palette) { Surface(Modifier.fillMaxSize()) {
                Box(Modifier.fillMaxSize().safeDrawingPadding()) {
                    BackHandler(gate != Gate.Ready) { leave() }
                    when (gate) {
                        Gate.Check, Gate.Permission -> Unit
                        Gate.Policy -> PrivacyPolicy(true, {
                            prefs.edit().putInt("policy", POLICY_VERSION).apply(); next()
                        }, ::leave)
                        Gate.Blocked, Gate.Upload -> {
                            val upload = gate == Gate.Upload
                            val label = if (queue.firstOrNull() == Manifest.permission.CAMERA) "相机" else "麦克风"
                            AlertDialog(onDismissRequest = ::leave, title = { Text(if (upload) "取景帧上传授权" else "请开启${label}权限") },
                                text = { Text(if (upload) "开启云端推理和相机 AI 后，压缩取景帧将发送到推理服务。云端推理默认关闭。是否同意？"
                                    else "系统已停止弹出此权限请求。请在应用权限设置中允许使用${label}，然后返回。") },
                                confirmButton = { Button({
                                    if (upload) { prefs.edit().putBoolean(UPLOAD, true).apply(); advance() }
                                    else { awaitingSettings = true; systemSettings.launch(settingsIntent()) }
                                }) { Text(if (upload) "同意上传" else "前往设置") } },
                                dismissButton = { TextButton(::leave) { Text("拒绝并退出") } })
                        }
                        Gate.Ready -> key(navigationKey) { Product() }
                    }
                }
            } }
        }
    }
    override fun onStart() {
        super.onStart()
        if (recheckOnReturn || gate == Gate.Check || gate == Gate.Ready || gate == Gate.Policy) checkEntry()
        recheckOnReturn = false
        connected = net.activeNetwork != null
        net.registerDefaultNetworkCallback(networkCallback)
    }
    override fun onResume() { super.onResume(); foreground = true }
    override fun onPause() { foreground = false; super.onPause() }
    override fun onStop() {
        recheckOnReturn = gate in setOf(Gate.Upload, Gate.Blocked) && !awaitingSettings
        net.unregisterNetworkCallback(networkCallback)
        super.onStop()
    }
    override fun onSaveInstanceState(outState: Bundle) {
        outState.putInt("navKey", navigationKey)
        outState.putString("gate", gate.name)
        outState.putStringArrayList("queue", ArrayList(queue))
        outState.putBoolean("settings", awaitingSettings)
        super.onSaveInstanceState(outState)
    }
    private fun settingsIntent() = Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName"))

    @Composable private fun Product() {
        var page by rememberSaveable { mutableStateOf("camera") }
        val sessionSaver = remember {
            Saver<EditSession?, String>(save = { value -> value?.let {
                Json.encodeToString(it.copy(undo = emptyList(), redo = emptyList()))
            } }, restore = { stored ->
                val snapshot = Json.decodeFromString<EditSession>(stored)
                EditDrafts.load(this)?.takeIf { it.sourcePath == snapshot.sourcePath } ?: snapshot
            })
        }
        var session by rememberSaveable(stateSaver = sessionSaver) { mutableStateOf<EditSession?>(null) }
        var highlight by rememberSaveable { mutableStateOf<String?>(null) }
        var offerResume by rememberSaveable { mutableStateOf(page == "camera" && EditDrafts.load(this) != null) }
        val draft = remember(offerResume) { if (offerResume) EditDrafts.load(this) else null }
        val editorState = rememberSaveableStateHolder()
        fun openEditor(s: EditSession) {
            offerResume = false
            session = s
            page = "edit"
        }
        fun forgetEditor() {
            session?.let { editorState.removeState(it.sourcePath) }
            session = null
        }
        fun endEditor() {
            val destination = if ((session ?: draft)?.returnsToCamera == true) "camera" else "gallery"
            forgetEditor()
            page = destination
        }
        val importPhoto = rememberPhotoImport { openEditor(it.copy(importedFromCamera = page == "camera")) }
        val active = session ?: if (page in listOf("edit","save")) draft else null
        BackHandler(page != "camera") {
            when (page) { "save" -> page = "edit"; "edit" -> endEditor(); else -> page = "camera" }
        }
        when {
            page == "gallery" -> GalleryScreen(::openEditor, { page = "camera" }, { page = "settings" }, highlight, importPhoto.launch)
            page == "settings" -> SettingsScreen(cloud, online, {
                cloud = it; prefs.edit().putBoolean("cloud", it).apply()
            }, { startActivity(settingsIntent()) }, { EditDrafts.clear(this); offerResume = false }, { page = "camera" }, { page = "gallery" })
            active != null && page == "save" -> SaveScreen(active, { page = "edit" }, {
                offerResume = false; forgetEditor(); page = "camera"
            }, { highlight = it; offerResume = false; forgetEditor(); page = "gallery" })
            active != null && page == "edit" -> editorState.SaveableStateProvider(active.sourcePath) {
                EditorScreen(active, ::endEditor) { session = it; page = "save" }
            }
            else -> CameraScreen(cloud && foreground && connected && draft == null && !importPhoto.busy, { page = "gallery" }, { page = "settings" }, importPhoto.launch) { file, style, commands ->
                openEditor(EditSession.captured(file, style, commands))
            }
        }
        if (page == "camera" && draft != null) AlertDialog(onDismissRequest = { offerResume = false },
            title = { Text("继续上次编辑？") }, text = { Text("本机保存了一份未完成的草稿。") },
            confirmButton = { Button({ draft?.let(::openEditor) }) { Text("恢复草稿") } },
            dismissButton = { TextButton({ offerResume = false }) { Text("继续拍摄") } })
    }
}
