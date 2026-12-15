package cn.framemate.gallery

import android.graphics.BitmapFactory
import android.net.Uri
import android.provider.MediaStore
import androidx.exifinterface.media.ExifInterface
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import cn.framemate.edit.ColorLayer
import cn.framemate.edit.Adjustments
import cn.framemate.edit.EditRenderer
import cn.framemate.edit.EditSession
import org.junit.After
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File
import java.io.IOException
import java.util.UUID
import java.util.concurrent.Executors

@RunWith(AndroidJUnit4::class)
class GalleryExportTest {
    private val instrumentation = InstrumentationRegistry.getInstrumentation()
    private val context = instrumentation.targetContext
    private val store = GalleryStore(context)
    private val originals = mutableListOf<File>()
    private val exported = mutableListOf<Work>()
    private fun id() = UUID.randomUUID().toString()

    @After fun cleanup() {
        exported.forEach {
            store.acknowledge(it.id)
            if (File(it.session.sourcePath).exists()) store.delete(it)
            context.contentResolver.delete(Uri.parse(it.albumUri), null, null)
        }
        originals.forEach { it.delete() }
    }

    private fun input(): EditSession {
        val image = File.createTempFile("gallery-input", ".jpg", context.cacheDir).also(originals::add)
        context.assets.open("examples/coffee.jpg").use { image.outputStream().use(it::copyTo) }
        ExifInterface(image).run {
            setAttribute(ExifInterface.TAG_ORIENTATION, ExifInterface.ORIENTATION_ROTATE_90.toString())
            saveAttributes()
        }
        return store.importPhoto(Uri.fromFile(image)).also { originals += File(it.sourcePath) }
    }

    @Test fun bothFormatsAreUprightAndReopenWithIndependentOriginalAndEdits() {
        val edit = input().copy(style = "film", edits = Adjustments(exposure = .2f, layers = listOf(ColorLayer("整体更暖", 45))))
        val first = store.save(edit, ExportFormat.JPEG, id()).also(exported::add)
        assertEquals(edit.edits, first.session.edits)
        assertEquals("film", first.session.style)
        assertEquals("work", first.session.origin)
        assertTrue(File(edit.sourcePath).readBytes().contentEquals(File(first.session.sourcePath).readBytes()))
        val second = store.save(first.session, ExportFormat.PNG, id()).also(exported::add)
        assertNotEquals(first.session.sourcePath, second.session.sourcePath)
        listOf(first to "image/jpeg", second to "image/png").forEach { (work, mime) ->
            val uri = Uri.parse(work.albumUri)
            assertEquals(mime, context.contentResolver.getType(uri))
            val bounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            context.contentResolver.openInputStream(uri)!!.use { BitmapFactory.decodeStream(it, null, bounds) }
            assertEquals(mime, bounds.outMimeType)
            assertEquals(400, bounds.outWidth)
            assertEquals(600, bounds.outHeight)
        }
        store.rename(first, "编辑前")
        val saved = store.list().associateBy { it.id }
        assertEquals("编辑前", saved[first.id]?.name)
        assertEquals(second.session, saved[second.id]?.session)
        store.delete(first)
        assertFalse(store.list().any { it.id == first.id })
        assertTrue(File(second.session.sourcePath).isFile)
        context.contentResolver.openInputStream(Uri.parse(first.albumUri))!!.use { assertTrue(it.read() >= 0) }
    }

    @Test fun failedRenderRollsBackAndRetryProducesOneAlbumEntry() {
        val edit = input()
        val token = id()
        val broken = GalleryStore(context) { throw IOException("simulated storage failure") }
        assertTrue(runCatching { broken.save(edit, ExportFormat.PNG, token) }.isFailure)
        assertTrue(File(edit.sourcePath).isFile)
        val resumed = GalleryStore(context).interruptedExport(edit)
        assertEquals(token to ExportFormat.PNG, resumed)
        assertNull(store.interruptedExport(edit.copy(edits = Adjustments(warmth = 1f))))
        assertFalse(store.list().any { it.id == token })
        val pool = Executors.newFixedThreadPool(2)
        val saved = try {
            List(2) { pool.submit<Work> { store.save(edit, ExportFormat.PNG, token) } }.map { it.get() }
        } finally { pool.shutdown() }
        val first = saved.first().also(exported::add)
        assertEquals(first, saved.last())
        // Simulate process death after MediaStore published the row but before the private directory rename.
        val target = File(first.session.sourcePath).parentFile!!
        assertTrue(target.renameTo(File(target.parentFile, ".pending-$token")))
        assertEquals(first, GalleryStore(context).completed(token))
        val collection = MediaStore.setIncludePending(MediaStore.Images.Media.EXTERNAL_CONTENT_URI)
        context.contentResolver.query(collection, arrayOf("_id"), "${MediaStore.MediaColumns.DISPLAY_NAME}=?", arrayOf("FrameMate_$token.png"), null)!!.use {
            assertEquals(1, it.count)
        }
        assertEquals(1, store.list().count { it.id == token })
        store.acknowledge(token)
        assertNull(store.interruptedExport(edit))
    }

    @Test fun samplesOnlyPermitPreview() {
        assertEquals(4, examples.size)
        for (example in examples) {
            val edit = store.openExample(example)
            assertEquals("sample", edit.origin)
            assertTrue(File(edit.sourcePath).isFile)
            assertTrue(runCatching { store.save(edit, ExportFormat.PNG, id()) }.exceptionOrNull() is IllegalArgumentException)
        }
    }

    @Test fun heicAnd72MegapixelPhotoCanBeImportedWithBoundedPreview() {
        for ((asset, expectedWidth) in listOf("two-colors.heic" to 128, "panorama.jpg" to 512)) {
            val selected = File.createTempFile("photo", ".bin", context.cacheDir).also(originals::add)
            instrumentation.context.assets.open("gallery/$asset").use { selected.outputStream().use(it::copyTo) }
            val edit = store.importPhoto(Uri.fromFile(selected))
            originals += File(edit.sourcePath)
            val preview = EditRenderer.render(edit, 512)
            try {
                assertEquals(expectedWidth, preview.width)
                assertEquals(expectedWidth / 2, preview.height)
            } finally { preview.recycle() }
        }
    }
}
