package cn.framemate.edit

import android.graphics.Bitmap
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import java.io.File
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class EditorIntegrationTest {
    private val context = InstrumentationRegistry.getInstrumentation().targetContext

    @Test fun localSegmentationAndLayerReplayOnPhotographs() {
        EditRenderer.initialize(context)
        fun read(name: String): Bitmap = context.assets.open("examples/$name.jpg").use {
            android.graphics.BitmapFactory.decodeStream(it)
        }
        val rocket = read("rocket")
        val mug = read("coffee")
        val mask = SemanticRegions.mask(rocket)
        assertTrue(mask.contains(Region.SKY))
        assertFalse(SemanticRegions.mask(mug).contains(Region.SKY))
        assertFalse(SemanticRegions.mask(mug).contains(Region.WATER))
        // Cropped from the project's basic-editing layout reference (lake, mountains, and boat).
        val lake = InstrumentationRegistry.getInstrumentation().context.assets.open("edit/lake-prototype.jpg").use {
            android.graphics.BitmapFactory.decodeStream(it)
        }
        val lakeMask = SemanticRegions.mask(lake)
        assertTrue(lakeMask.contains(Region.WATER))
        val darkened = renderPreview(lake, "original", listOf("水面压暗"))
        var changedWater = 0
        for (y in 0 until lake.height step 3) for (x in 0 until lake.width step 3) {
            val water = lakeMask.at(x * lakeMask.side / lake.width, y * lakeMask.side / lake.height) == Region.WATER.ordinal
            val pixel = darkened.getPixel(x, y)
            if (water && pixel != lake.getPixel(x, y)) changedWater++
            if (!water) assertEquals(lake.getPixel(x, y), pixel)
        }
        assertTrue(changedWater > 20)
        val result = renderPreview(rocket, "original", listOf("天空提蓝"))
        var changedSky = 0
        var unchangedGround = 0
        for (y in 0 until rocket.height step 5) for (x in 0 until rocket.width step 5) {
            val original = rocket.getPixel(x, y)
            val pixel = result.getPixel(x, y)
            if (mask.at(x * mask.side / rocket.width, y * mask.side / rocket.height) == Region.SKY.ordinal) {
                if (pixel != original) changedSky++
            } else {
                assertEquals(original, pixel)
                unchangedGround++
            }
        }
        assertTrue(changedSky > 20 && unchangedGround > 20)
        assertTrue(rocket.sameAs(renderPreview(rocket, "original", emptyList())))
    }

    @Test fun waterMaskAndStrengthSharePixelsWithOriginalSizeExport() {
        EditRenderer.initialize(context)
        val source = File.createTempFile("scope-strength", ".jpg", context.cacheDir)
        try {
            InstrumentationRegistry.getInstrumentation().context.assets.open("edit/lake-prototype.jpg").use { input ->
                source.outputStream().use(input::copyTo)
            }
            val base = EditRenderer.decode(source.path)
            val mask = SemanticRegions.forFile(source.path)
            val water = Adjustments(layers = listOf(ColorLayer("水面压暗")))
            val session = EditSession(source.path, edits = water)
            val zero = EditRenderer.render(session.copy(edits = water.withStrength(0, 0)))
            assertTrue(base.sameAs(zero))
            val half = EditRenderer.render(session.copy(edits = water.withStrength(0, 50)))
            val full = EditRenderer.render(session)
            val double = EditRenderer.render(session.copy(edits = water.withStrength(0, 200)))
            val overlay = EditRenderer.render(base, "original", water, highlight = Region.WATER) { mask }
            val scaled = EditRenderer.render(session, maxEdge = 120)
            val smallBase = EditRenderer.decode(source.path, 120)
            val smallExpected = EditRenderer.render(smallBase, "original", water) { mask }
            assertEquals(scaled.width, smallExpected.width)
            assertEquals(scaled.height, smallExpected.height)
            assertEquals(scaled.hasAlpha(), smallExpected.hasAlpha())
            for (y in 0 until scaled.height) for (x in 0 until scaled.width) {
                assertEquals("Preview and export at ($x,$y)", scaled.getPixel(x, y), smallExpected.getPixel(x, y))
            }
            var changedInside = 0
            var unchangedOutside = 0
            for (y in 0 until base.height) for (x in 0 until base.width) {
                val waterPixel = mask.at(x * mask.side / base.width, y * mask.side / base.height) == Region.WATER.ordinal
                val rgb = base.getPixel(x, y)
                if (!waterPixel) {
                    assertEquals(rgb, half.getPixel(x, y))
                    assertEquals(rgb, full.getPixel(x, y))
                    assertEquals(rgb, double.getPixel(x, y))
                    assertEquals(rgb, overlay.getPixel(x, y))
                    unchangedOutside++
                } else {
                    val green = rgb shr 8 and 255
                    fun editedGreen(image: Bitmap) = image.getPixel(x, y) shr 8 and 255
                    assertEquals(Math.round(green * .88f), editedGreen(half))
                    assertEquals(Math.round(green * .76f), editedGreen(full))
                    assertEquals(Math.round(green * .52f), editedGreen(double))
                    if (editedGreen(half) != editedGreen(full) && overlay.getPixel(x, y) != full.getPixel(x, y)) changedInside++
                }
            }
            assertTrue(changedInside > 100)
            assertTrue(unchangedOutside > 100)
        } finally { source.delete() }
    }

    @Test fun draftRestoresSourceAndHistoryButSampleCannotReplaceIt() {
        val file = File.createTempFile("draft-integration", ".jpg", context.cacheDir)
        try {
            val settings = context.getSharedPreferences("edit-draft", 0)
            val existing = settings.getString("session", null)
            // Isolate the persisted record; avoid touching a preexisting user's source asset.
            settings.edit().remove("session").commit()
            try {
                val work = EditSession(file.path, "import", "soft").change(Adjustments(.2f, .3f, .4f))
                EditDrafts.save(context, work)
                EditDrafts.save(context, work.copy(origin = "sample"))
                assertEquals(work, EditDrafts.load(context))
                EditDrafts.clearIfMatches(context, work.reset())
                assertEquals(work, EditDrafts.load(context))
                EditDrafts.clearIfMatches(context, work)
                assertNull(EditDrafts.load(context))
                assertTrue(file.exists())
            } finally {
                settings.edit().putString("session", existing).commit()
            }
        } finally { file.delete() }
    }
}
