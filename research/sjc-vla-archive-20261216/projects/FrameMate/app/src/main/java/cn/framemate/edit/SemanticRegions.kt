package cn.framemate.edit

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import java.io.File
import android.util.LruCache
import java.nio.FloatBuffer
import java.util.WeakHashMap

internal data class RegionSpan(val endExclusive: Int, val region: Region)

internal class SemanticMask(private val regions: ByteArray, val side: Int) {
    private val counts = IntArray(3).also { counts -> regions.forEach { counts[it.toInt()]++ } }
    fun contains(region: Region) = region == Region.ALL || counts[region.ordinal] >= regions.size / 200
    fun at(x: Int, y: Int) = regions[y * side + x].toInt()

    /** Map the mask to output pixel centers using the same floor(x * side / width)
     * convention as single-pixel lookup. A row boundary rounds up to the first
     * output x that can sample the next region. */
    fun projectRow(y: Int, width: Int): List<RegionSpan> = buildList {
        var start = 0
        var previousEnd = 0
        while (start < side) {
            val id = at(start, y)
            var end = start + 1
            while (end < side && at(end, y) == id) end++
            val outputEnd = ((end.toLong() * width + side - 1) / side).toInt()
            if (outputEnd > previousEnd) {
                add(RegionSpan(outputEnd, Region.entries[id]))
                previousEnd = outputEnd
            }
            start = end
        }
    }
}

internal object SemanticRegions {
    private const val SIDE = 512
    private const val PLANE = SIDE * SIDE
    private val cache = WeakHashMap<Bitmap, SemanticMask>()
    private val fileMasks = LruCache<String, SemanticMask>(3)

    // Editor, thumbnail, and full-size export use the same upright pixels for inference.
    @Synchronized
    fun forFile(path: String, canonicalPreview: Bitmap? = null): SemanticMask {
        val file = File(path)
        val key = "$path:${file.length()}:${file.lastModified()}"
        fileMasks.get(key)?.let { return it }
        val input = canonicalPreview ?: EditRenderer.decode(path, EditRenderer.PREVIEW_EDGE)
        val result = try { mask(input) } finally { if (canonicalPreview == null) input.recycle() }
        fileMasks.put(key, result)
        return result
    }

    private lateinit var context: Context
    fun initialize(context: Context) { this.context = context.applicationContext }

    private val environment by lazy { OrtEnvironment.getEnvironment() }
    private val network by lazy {
        val model = context.assets.open("edit/pp-mobileseg-tiny.onnx").use { it.readBytes() }
        OrtSession.SessionOptions().use {
            it.setIntraOpNumThreads(2)
            it.setInterOpNumThreads(1)
            environment.createSession(model, it)
        }
    }

    @Synchronized
    fun mask(source: Bitmap): SemanticMask = cache.getOrPut(source) {
        val small = Bitmap.createScaledBitmap(source, SIDE, SIDE, true)
        val pixels = IntArray(PLANE)
        small.getPixels(pixels, 0, SIDE, 0, 0, SIDE, SIDE)
        if (small !== source) small.recycle()
        val values = FloatArray(PLANE * 3)
        for (i in pixels.indices) {
            val color = pixels[i]
            values[i] = ((color shr 16 and 255) / 255f - .485f) / .229f
            values[i + PLANE] = ((color shr 8 and 255) / 255f - .456f) / .224f
            values[i + 2 * PLANE] = ((color and 255) / 255f - .406f) / .225f
        }
        OnnxTensor.createTensor(environment, FloatBuffer.wrap(values), longArrayOf(1, 3, SIDE.toLong(), SIDE.toLong())).use { tensor ->
            network.run(mapOf("x" to tensor)).use { result ->
                val labels = (result[0] as OnnxTensor).longBuffer
                val regions = ByteArray(PLANE) {
                    when (labels.get().toInt()) {
                        2 -> Region.SKY.ordinal.toByte()
                        21, 26, 60, 109, 113, 128 -> Region.WATER.ordinal.toByte()
                        else -> 0
                    }
                }
                SemanticMask(regions, SIDE)
            }
        }
    }
}
