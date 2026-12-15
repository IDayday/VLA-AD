package cn.framemate.edit

import java.io.File
import kotlinx.serialization.Serializable
import kotlinx.serialization.builtins.ListSerializer
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonElement
import kotlinx.serialization.json.JsonPrimitive
import kotlinx.serialization.json.JsonTransformingSerializer
import kotlinx.serialization.json.buildJsonObject
import kotlinx.serialization.json.put
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import kotlinx.serialization.json.int

@Serializable
data class ColorLayer(val command: String, val strength: Int = 100) {
    init { require(strength in 0..200) }
}

// Version 1 drafts and works (including undo/redo snapshots) stored command strings.
internal object LayerListSerializer : JsonTransformingSerializer<List<ColorLayer>>(ListSerializer(ColorLayer.serializer())) {
    // Preserve existing export receipt fingerprints for unchanged sessions.
    override fun transformSerialize(element: JsonElement) = JsonArray(element.jsonArray.map { item ->
        val layer = item.jsonObject
        if ((layer["strength"]?.jsonPrimitive?.int ?: 100) == 100) layer.getValue("command") else item
    })

    override fun transformDeserialize(element: JsonElement): JsonElement {
        if (element !is JsonArray) return element
        return JsonArray(element.map { item ->
            if (item is JsonPrimitive && item.isString) buildJsonObject { put("command", item.content) }
            else item
        })
    }
}

@Serializable
data class Adjustments(
    val exposure: Float = 0f,
    val contrast: Float = 0f,
    val warmth: Float = 0f,
    @Serializable(with = LayerListSerializer::class) val layers: List<ColorLayer> = emptyList(),
) {
    fun withStrength(index: Int, strength: Int) =
        copy(layers = layers.mapIndexed { i, layer -> if (i == index) layer.copy(strength = strength) else layer })
}

@Serializable
data class EditSession(
    val sourcePath: String,
    val origin: String = "capture",
    val style: String = "original",
    val edits: Adjustments = Adjustments(),
    val undo: List<Adjustments> = emptyList(),
    val redo: List<Adjustments> = emptyList(),
    val importedFromCamera: Boolean = false,
) {
    val returnsToCamera: Boolean get() = origin == "capture" || (origin == "import" && importedFromCamera)

    fun change(next: Adjustments) = if (next == edits) this
        else copy(edits = next, undo = undo + edits, redo = emptyList())

    fun undoLast() = undo.lastOrNull()?.let {
        copy(edits = it, undo = undo.dropLast(1), redo = redo + edits)
    } ?: this

    fun redoLast() = redo.lastOrNull()?.let {
        copy(edits = it, undo = undo + edits, redo = redo.dropLast(1))
    } ?: this

    fun reset() = copy(edits = Adjustments(), undo = emptyList(), redo = emptyList())

    companion object {
        fun captured(file: File, style: String, commands: List<String>) =
            EditSession(file.absolutePath, style = style, edits = Adjustments(layers = commands.map { ColorLayer(it) }))
    }
}

internal enum class Region(val label: String) { ALL("整体"), SKY("天空"), WATER("水面") }
internal enum class Tone { BLUE, DARK, WARM, COOL, BRIGHT }
internal data class ColorInstruction(val region: Region, val tone: Tone, val strength: Float)

internal fun parseCommand(input: String): ColorInstruction? {
    val text = input.trim()
    if (text.length !in 1..100 || listOf("不要", "别", "不想", "不要再").any(text::contains)) return null
    val regions = listOf(
        Region.SKY to listOf("天空", "天色", "蓝天"),
        Region.WATER to listOf("水面", "水域", "湖", "海面", "海水", "河", "水色"),
        Region.ALL to listOf("整体", "全图", "全局", "画面", "照片", "整张"),
    ).filter { (_, words) -> words.any(text::contains) }
    if (regions.size > 1) return null
    // Reject unknown subjects rather than interpreting a local request as a global edit.
    val region = regions.singleOrNull()?.first ?: return null
    val tones = listOf(
        Tone.BLUE to listOf("蓝", "青蓝"),
        Tone.DARK to listOf("压暗", "暗", "降低亮度"),
        Tone.BRIGHT to listOf("提亮", "亮一点", "更亮", "变亮", "调亮", "增亮"),
        Tone.WARM to listOf("暖", "温暖"),
        Tone.COOL to listOf("冷", "清凉"),
    ).filter { (_, words) -> words.any(text::contains) }
    val tone = tones.singleOrNull()?.first ?: return null
    val strength = when {
        listOf("稍", "一点", "一点点", "轻微").any(text::contains) -> 0.65f
        listOf("大幅", "很多", "明显").any(text::contains) -> 1.45f
        else -> 1f
    }
    return ColorInstruction(region, tone, strength)
}
