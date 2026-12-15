package cn.framemate.gallery

import android.content.ContentUris
import android.content.ContentValues
import android.content.Context
import android.graphics.Bitmap
import android.graphics.ImageDecoder
import android.net.Uri
import android.provider.MediaStore
import android.util.AtomicFile
import cn.framemate.edit.EditRenderer
import cn.framemate.edit.EditSession
import kotlinx.serialization.Serializable
import kotlinx.serialization.json.Json
import java.io.File
import java.io.IOException
import java.security.MessageDigest
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.UUID
import kotlin.math.roundToInt

internal enum class ExportFormat(val label: String, val extension: String, val mime: String, val codec: Bitmap.CompressFormat) {
    JPEG("原尺寸 JPEG", "jpg", "image/jpeg", Bitmap.CompressFormat.JPEG),
    PNG("高清 PNG", "png", "image/png", Bitmap.CompressFormat.PNG)
}

@Serializable
internal data class Work(val id: String, val name: String, val created: Long, val session: EditSession, val albumUri: String)

internal data class Example(val key: String, val title: String)

internal val examples = listOf(
    Example("rocket", "蓝调时刻"), Example("coffee", "一杯手作"),
    Example("chelsea", "凝视"), Example("astronaut", "肖像练习")
)

private fun File.writeAtomic(text: String) {
    val file = AtomicFile(this)
    val output = file.startWrite()
    try {
        output.write(text.toByteArray(Charsets.UTF_8))
        file.finishWrite(output)
    } catch (e: Throwable) {
        file.failWrite(output)
        throw e
    }
}

private val json = Json { ignoreUnknownKeys = true }
private val collection = MediaStore.Images.Media.getContentUri(MediaStore.VOLUME_EXTERNAL_PRIMARY)
private const val albumPath = "Pictures/FrameMate/"

internal class GalleryStore(private val context: Context, private val render: (EditSession) -> Bitmap = { EditRenderer.render(it) }) {
    private val root = File(context.filesDir, "works").apply { mkdirs() }
    private val resolver get() = context.contentResolver
    private val receipt = context.getSharedPreferences("gallery-export", Context.MODE_PRIVATE)

    // The durable draft can outlive Activity saved state. Reconnect its exact edits to the
    // same export after a cold restart, even if MediaStore already published the image.
    private fun fingerprint(session: EditSession): String {
        val state = json.encodeToString(session.copy(undo = emptyList(), redo = emptyList()))
        val digest = MessageDigest.getInstance("SHA-256").digest(state.toByteArray(Charsets.UTF_8))
        return android.util.Base64.encodeToString(digest, android.util.Base64.NO_WRAP)
    }

    fun interruptedExport(session: EditSession): Pair<String, ExportFormat>? {
        val stored = receipt.all
        if (stored["edits"] != fingerprint(session)) return null
        val id = stored["id"] as? String ?: return null
        val format = stored["format"] as? String ?: return null
        return id to ExportFormat.valueOf(format)
    }

    fun acknowledge(id: String) = synchronized(lock) {
        if (receipt.getString("id", null) == id) receipt.edit().clear().apply()
    }

    private fun metadata(dir: File) = File(dir, "work.json")
    private fun record(dir: File): Work = json.decodeFromString(AtomicFile(metadata(dir)).openRead().bufferedReader().use { it.readText() })
    fun thumbnail(id: String) = File(File(root, id), "thumbnail.jpg")

    fun openExample(example: Example): EditSession {
        require(example in examples)
        val target = File(context.cacheDir, "examples/${example.key}.jpg")
        synchronized(lock) {
            if (!target.exists()) {
                target.parentFile!!.mkdirs()
                val scratch = File(target.parentFile, "${example.key}.tmp")
                context.assets.open("examples/${example.key}.jpg").use { input -> scratch.outputStream().use(input::copyTo) }
                if (!scratch.renameTo(target)) throw IOException("无法读取示例")
            }
        }
        return EditSession(sourcePath = target.path, origin = "sample")
    }

    fun importPhoto(uri: Uri): EditSession {
        val dir = File(context.filesDir, "edit-inputs").apply { mkdirs() }
        val source = File(dir, "${UUID.randomUUID()}.image")
        try {
            val input = resolver.openInputStream(uri) ?: throw IOException("无法读取所选照片")
            input.use { source.outputStream().use(it::copyTo) }
            // Decode a bounded upright thumbnail to reject unreadable selections before replacing the draft.
            ImageDecoder.decodeBitmap(ImageDecoder.createSource(source)) { decoder, _, _ -> decoder.setTargetSize(1, 1) }.recycle()
            return EditSession(sourcePath = source.path, origin = "import")
        } catch (e: Throwable) {
            source.delete()
            throw e
        }
    }

    fun completed(id: String): Work? = synchronized(lock) {
        val target = File(root, id)
        if (target.isDirectory) return@synchronized record(target)
        val stage = File(root, ".pending-$id")
        if (metadata(stage).isFile) publish(stage, record(stage)) else null
    }

    fun list(): List<Work> = synchronized(lock) {
        root.listFiles().orEmpty().filter { it.name.startsWith(".pending-") }.forEach { stage ->
            if (metadata(stage).exists()) {
                // A process death can fall between writing both copies and making them visible.
                runCatching { publish(stage, record(stage)) }
            } else {
                rollback(stage)
            }
        }
        root.listFiles().orEmpty().filter { it.isDirectory && !it.name.startsWith(".") }.map(::record)
    }

    fun rename(work: Work, name: String) = synchronized(lock) {
        require(name.isNotBlank() && name.trim().length <= 80)
        val dir = File(root, work.id)
        metadata(dir).writeAtomic(json.encodeToString(record(dir).copy(name = name.trim())))
    }

    fun delete(work: Work) = synchronized(lock) {
        val dir = File(root, work.id)
        val trash = File(root, ".deleted-${work.id}")
        if (!dir.renameTo(trash)) throw IOException("删除失败")
        trash.deleteRecursively()
        Unit
    }

    fun save(session: EditSession, format: ExportFormat, id: String): Work = synchronized(lock) {
        require(session.origin in setOf("capture", "work", "import")) { "示例仅供预览" }
        require(UUID.fromString(id).toString() == id)
        if (!receipt.edit().putString("edits", fingerprint(session)).putString("id", id)
                .putString("format", format.name).commit()) throw IOException("无法记录保存进度")
        val target = File(root, id)
        if (target.exists()) return@synchronized record(target)
        val stage = File(root, ".pending-$id")
        if (metadata(stage).exists()) return@synchronized publish(stage, record(stage))
        if (stage.exists()) rollback(stage)
        if (!stage.mkdir()) throw IOException("无法建立作品目录")
        try {
            val now = Date()
            val name = "光影 " + SimpleDateFormat("MM-dd HH.mm.ss", Locale.CHINA).format(now)
            val filename = "FrameMate_$id.${format.extension}"
            File(session.sourcePath).copyTo(File(stage, "original"))
            File(stage, "filename").writeAtomic(filename)
            val values = ContentValues().apply {
                put(MediaStore.MediaColumns.DISPLAY_NAME, filename)
                put(MediaStore.MediaColumns.MIME_TYPE, format.mime)
                put(MediaStore.MediaColumns.RELATIVE_PATH, albumPath)
                put(MediaStore.MediaColumns.IS_PENDING, 1)
            }
            val uri = resolver.insert(collection, values) ?: throw IOException("系统相册暂不可写")
            val bitmap = render(session)
            try {
                resolver.openOutputStream(uri, "w")?.use {
                    if (!bitmap.compress(format.codec, 96, it)) throw IOException("照片编码失败")
                } ?: throw IOException("系统相册暂不可写")
                writeThumbnail(bitmap, File(stage, "thumbnail.jpg"))
            } finally {
                bitmap.recycle()
            }
            val editable = session.copy(sourcePath = File(target, "original").path, origin = "work", undo = emptyList(), redo = emptyList())
            val work = Work(id, name, now.time, editable, uri.toString())
            metadata(stage).writeAtomic(json.encodeToString(work))
            publish(stage, work)
        } catch (e: Throwable) {
            // After this marker, retry the same publish operation without inserting another row.
            if (!metadata(stage).exists()) rollback(stage)
            throw e
        }
    }

    private fun publish(stage: File, work: Work): Work {
        val values = ContentValues().apply { put(MediaStore.MediaColumns.IS_PENDING, 0) }
        if (resolver.update(Uri.parse(work.albumUri), values, null, null) != 1) throw IOException("无法发布到系统相册")
        if (!stage.renameTo(File(root, work.id))) throw IOException("无法写入作品库，请重试")
        return work
    }

    @Suppress("DEPRECATION")
    private fun rollback(stage: File) {
        val marker = File(stage, "filename")
        if (marker.exists()) {
            val filename = AtomicFile(marker).openRead().bufferedReader().use { it.readText() }
            val pending = MediaStore.setIncludePending(collection)
            val predicate = "${MediaStore.MediaColumns.DISPLAY_NAME}=? AND ${MediaStore.MediaColumns.RELATIVE_PATH}=? AND ${MediaStore.MediaColumns.IS_PENDING}=1"
            val ids = resolver.query(pending, arrayOf("_id"), predicate, arrayOf(filename, albumPath), null)?.use {
                buildList { while (it.moveToNext()) add(it.getLong(0)) }
            }.orEmpty()
            ids.forEach { resolver.delete(ContentUris.withAppendedId(collection, it), null, null) }
        }
        stage.deleteRecursively()
    }

    private fun writeThumbnail(bitmap: Bitmap, output: File) {
        val scale = minOf(1f, 512f / maxOf(bitmap.width, bitmap.height))
        val thumb = Bitmap.createScaledBitmap(bitmap, (bitmap.width * scale).roundToInt().coerceAtLeast(1),
            (bitmap.height * scale).roundToInt().coerceAtLeast(1), true)
        try {
            output.outputStream().use { if (!thumb.compress(Bitmap.CompressFormat.JPEG, 88, it)) throw IOException("缩略图写入失败") }
        } finally {
            if (thumb !== bitmap) thumb.recycle()
        }
    }

    private companion object { val lock = Any() }
}
