package cn.framemate.camera

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import android.graphics.Rect
import androidx.test.ext.junit.runners.AndroidJUnit4
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class CameraFrameTest {
    @Test fun cleanFrameCropsVisibleSensorRegionBeforeRotationAndDisplayMirroring() {
        fun frame(mirror: Boolean): Bitmap {
            val raw = Bitmap.createBitmap(8, 6, Bitmap.Config.ARGB_8888)
            for (y in 0 until 6) for (x in 0 until 8)
                raw.setPixel(x, y, if (y < 3) Color.RED else Color.BLUE)
            return visibleBitmap(raw, Rect(2, 1, 6, 5), 90, 1280, mirror)
        }
        val clean = frame(false)
        assertEquals(4, clean.width)
        assertEquals(Color.BLUE, clean.getPixel(0, 1))
        val mirrored = frame(true)
        assertEquals(Color.RED, mirrored.getPixel(0, 1))
        clean.recycle()
        mirrored.recycle()
    }

    @Test fun landscapePortraitAndSquareProduceDecodableBoundedJpegs() {
        for ((crop, angle) in listOf(Rect(0, 0, 1600, 1200) to 0, Rect(0, 0, 1600, 1200) to 90,
            Rect(200, 0, 1400, 1200) to 90)) {
            val source = Bitmap.createBitmap(1600, 1200, Bitmap.Config.ARGB_8888)
            val pixels = visibleBitmap(source, crop, angle, 1280, false)
            val jpeg = pixels.frameJpeg()
            assertTrue(jpeg.size <= 524288)
            val image = BitmapFactory.decodeByteArray(jpeg, 0, jpeg.size)
            assertTrue(maxOf(image.width, image.height) <= 1280)
            assertEquals(if (angle == 0) crop.width() / crop.height().toFloat() else crop.height() / crop.width().toFloat(),
                image.width / image.height.toFloat(), .001f)
            pixels.recycle()
            image.recycle()
        }
    }
}
