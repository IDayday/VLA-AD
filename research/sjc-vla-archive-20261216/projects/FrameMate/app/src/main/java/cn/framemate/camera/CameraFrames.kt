package cn.framemate.camera

import android.graphics.Bitmap
import android.graphics.Matrix
import android.graphics.Rect
import androidx.camera.core.ImageProxy
import java.io.ByteArrayOutputStream
import java.io.ByteArrayInputStream
import androidx.exifinterface.media.ExifInterface
import kotlin.math.roundToInt

/** ViewPort supplies a cropRect in each use case's own buffer coordinates. */
internal fun ImageProxy.visibleBitmap(longEdge: Int = Int.MAX_VALUE, mirror: Boolean = false): Bitmap =
    visibleBitmap(toBitmap(), cropRect, imageInfo.rotationDegrees, longEdge, mirror)

internal fun visibleBitmap(source: Bitmap, rect: Rect, rotation: Int, longEdge: Int, mirror: Boolean): Bitmap {
    val scale = (longEdge.toFloat() / maxOf(rect.width(), rect.height())).coerceAtMost(1f)
    val transform = Matrix().apply {
        setScale(scale, scale)
        postRotate(rotation.toFloat())
        if (mirror) postScale(-1f, 1f)
    }
    return Bitmap.createBitmap(source, rect.left, rect.top, rect.width(), rect.height(), transform, true)
        .also { if (it !== source) source.recycle() }
}

/** CameraX may deliver a processed JPEG after the camera2 still callback. Its EXIF
 * describes this exact exposure, even when the device omits the paired callback. */
internal fun ImageProxy.jpegMeasurements(): String? = runCatching {
    val buffer = planes.first().buffer.duplicate()
    buffer.rewind()
    val bytes = ByteArray(buffer.remaining()).also(buffer::get)
    val exif = ExifInterface(ByteArrayInputStream(bytes))
    listOfNotNull(
        exif.getAttributeDouble(ExifInterface.TAG_EXPOSURE_TIME, 0.0).takeIf { it > 0 }
            ?.let { "1/${(1.0 / it).roundToInt().coerceAtLeast(1)} s" },
        exif.getAttributeInt(ExifInterface.TAG_PHOTOGRAPHIC_SENSITIVITY, 0).takeIf { it > 0 }?.let { "ISO $it" },
        exif.getAttributeDouble(ExifInterface.TAG_F_NUMBER, 0.0).takeIf { it > 0 }?.let { "f/$it" }
    ).joinToString(" · ").takeIf { it.isNotEmpty() }
}.getOrNull()

/** Bitmap.compress constructs a fresh JPEG from pixels with no source EXIF or comments. */
internal fun Bitmap.frameJpeg(): ByteArray {
    var image = this
    val output = ByteArrayOutputStream()
    try {
        while (true) {
            for (quality in listOf(83, 64, 44)) {
                output.reset()
                check(image.compress(Bitmap.CompressFormat.JPEG, quality, output))
                if (output.size() <= 524288) return output.toByteArray()
            }
            val smaller = Bitmap.createScaledBitmap(image, (image.width * .75f).roundToInt().coerceAtLeast(1),
                (image.height * .75f).roundToInt().coerceAtLeast(1), true)
            if (image !== this) image.recycle()
            image = smaller
        }
    } finally {
        if (image !== this) image.recycle()
    }
}
