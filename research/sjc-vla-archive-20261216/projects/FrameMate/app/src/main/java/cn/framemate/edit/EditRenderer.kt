package cn.framemate.edit

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.ColorMatrix
import android.graphics.ColorMatrixColorFilter
import android.graphics.ColorSpace
import android.graphics.ImageDecoder
import android.graphics.Paint
import java.io.File
import kotlin.math.pow
import kotlin.math.roundToInt

private fun rgb(gain: Float, red: Float = 0f, green: Float = 0f, blue: Float = 0f) =
    ColorMatrix(floatArrayOf(
        gain, 0f, 0f, 0f, red,
        0f, gain, 0f, 0f, green,
        0f, 0f, gain, 0f, blue,
        0f, 0f, 0f, 1f, 0f,
    ))

fun styleMatrix(style: String): ColorMatrix {
    val color = ColorMatrix()
    when (style) {
        "film" -> { color.setSaturation(.73f); color.postConcat(rgb(.94f, 12f, 7f, 3f)) }
        "clear" -> { color.setSaturation(1.12f); color.postConcat(rgb(1.13f, -14f, -14f, -12f)) }
        "soft" -> { color.setSaturation(.88f); color.postConcat(rgb(.90f, 18f, 14f, 15f)) }
    }
    return color
}

private fun colorTransform(style: String, edits: Adjustments, layers: List<ColorInstruction>, region: Region): ColorMatrix {
    val matrix = styleMatrix(style)
    val contrast = 1f + edits.contrast * .65f
    val exposure = 2f.pow(edits.exposure)
    val level = (1f - contrast) * 128f
    matrix.postConcat(rgb(exposure * contrast, level + edits.warmth * 30f, level, level - edits.warmth * 30f))
    for (layer in layers) {
        if (layer.region != Region.ALL && layer.region != region) continue
        val k = layer.strength
        matrix.postConcat(when (layer.tone) {
            Tone.BLUE -> rgb(1f, -12f * k, 3f * k, 28f * k)
            Tone.WARM -> rgb(1f, 23f * k, 3f * k, -18f * k)
            Tone.COOL -> rgb(1f, -15f * k, 0f, 22f * k)
            Tone.DARK -> rgb(1f - .24f * k)
            Tone.BRIGHT -> rgb(1f + .17f * k, 4f * k, 4f * k, 4f * k)
        })
    }
    return matrix
}

/** A span is painted with a single already-selected transform. The hot pixel
 * loop only sees packed colors, never region IDs or a nullable semantic mask. */
private class SpanPaint(private val matrix: FloatArray, private val highlight: Boolean) {
    private fun channel(offset: Int, red: Int, green: Int, blue: Int) =
        (red * matrix[offset] + green * matrix[offset + 1] + blue * matrix[offset + 2] + matrix[offset + 4])
            .roundToInt().coerceIn(0, 255)

    fun apply(row: IntArray, start: Int, end: Int) {
        for (x in start until end) {
            val pixel = row[x]
            val red = pixel shr 16 and 255
            val green = pixel shr 8 and 255
            val blue = pixel and 255
            val r = channel(0, red, green, blue)
            val g = channel(5, red, green, blue)
            val b = channel(10, red, green, blue)
            val color = if (highlight) {
                (((r + 248) / 2) shl 16) or (((g + 58) / 2) shl 8) or ((b + 174) / 2)
            } else (r shl 16) or (g shl 8) or b
            row[x] = (pixel and -0x1000000) or color
        }
    }
}

object EditRenderer {
    internal const val PREVIEW_EDGE = 1080
    fun initialize(context: Context) = SemanticRegions.initialize(context)

    fun decode(sourcePath: String, maxEdge: Int? = null): Bitmap =
        ImageDecoder.decodeBitmap(ImageDecoder.createSource(File(sourcePath))) { decoder, info, _ ->
            decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
            decoder.setTargetColorSpace(ColorSpace.get(ColorSpace.Named.SRGB))
            decoder.isMutableRequired = true
            val longest = maxOf(info.size.width, info.size.height)
            if (maxEdge != null && longest > maxEdge) {
                val scale = maxEdge.toDouble() / longest
                decoder.setTargetSize((info.size.width * scale).roundToInt().coerceAtLeast(1),
                    (info.size.height * scale).roundToInt().coerceAtLeast(1))
            }
        }

    fun render(session: EditSession, maxEdge: Int? = null): Bitmap {
        val bitmap = decode(session.sourcePath, maxEdge)
        return render(bitmap, session.style, session.edits, inPlace = true, onMask = { SemanticRegions.forFile(session.sourcePath) })
    }

    internal fun render(source: Bitmap, style: String, edits: Adjustments, inPlace: Boolean = false, highlight: Region? = null,
                        checkActive: () -> Unit = {},
                        onMask: () -> SemanticMask = { SemanticRegions.mask(source) }): Bitmap {
        if (style == "original" && edits == Adjustments() && highlight == null) return source
        val layers = edits.layers.mapNotNull { layer ->
            parseCommand(layer.command)?.let { it.copy(strength = it.strength * layer.strength / 100f) }
        }
        val mask = if (highlight != null || layers.any { it.region != Region.ALL }) onMask() else null
        val transforms = Region.entries.map { colorTransform(style, edits, layers, it) }
        val width = source.width
        val height = source.height
        val output = if (inPlace) source else Bitmap.createBitmap(width, height, Bitmap.Config.ARGB_8888, source.hasAlpha())
        if (mask == null && !inPlace) {
            val paint = Paint().apply { colorFilter = ColorMatrixColorFilter(transforms[0]) }
            Canvas(output).drawBitmap(source, null, android.graphics.Rect(0, 0, width, height), paint)
            return output
        }
        // Only one full-resolution scanline is needed, including for in-place export.
        val paints = Region.entries.associateWith { region ->
            SpanPaint(transforms[region.ordinal].array, highlight == region)
        }
        val row = IntArray(width)
        var projectedY = -1
        var spans = listOf(RegionSpan(width, Region.ALL))
        for (y in 0 until height) {
            if (y % 32 == 0) checkActive()
            if (mask != null) {
                val maskY = (y.toLong() * mask.side / height).toInt()
                if (projectedY != maskY) {
                    spans = mask.projectRow(maskY, width)
                    projectedY = maskY
                }
            }
            source.getPixels(row, 0, width, 0, y, width, 1)
            var start = 0
            for (span in spans) {
                paints.getValue(span.region).apply(row, start, span.endExclusive)
                start = span.endExclusive
            }
            output.setPixels(row, 0, width, 0, y, width, 1)
        }
        return output
    }
}

fun renderPreview(source: Bitmap, style: String, commands: List<String>): Bitmap =
    EditRenderer.render(source, style, Adjustments(layers = commands.map { ColorLayer(it) }))
