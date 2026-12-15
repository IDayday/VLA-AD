package cn.framemate.edit

import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json
import org.junit.Assert.*
import org.junit.Test

class EditSessionTest {
    @Test fun undoRedoAndMiddleLayerDeletionKeepIndependentParameters() {
        val base = EditSession("source.jpg", style = "film")
        val balanced = base.change(Adjustments(.8f, -.35f, .1f))
        val layers = balanced.change(balanced.edits.copy(layers = listOf(ColorLayer("整体更暖"),ColorLayer("天空提蓝"),ColorLayer("水面压暗"))))
        val deleted = layers.change(layers.edits.copy(layers = listOf(ColorLayer("整体更暖"),ColorLayer("水面压暗"))))
        assertEquals(layers.edits, deleted.undoLast().edits)
        assertEquals(deleted.edits, deleted.undoLast().redoLast().edits)
        assertEquals(.8f, deleted.edits.exposure)
        assertEquals(deleted, Json.decodeFromString<EditSession>(Json.encodeToString(deleted)))
        assertEquals(base, deleted.reset())
        assertTrue(deleted.undoLast().change(Adjustments(warmth = .4f)).redo.isEmpty())
    }

    @Test fun legacyLayersAndHistoryRoundTripWithoutChangingExportReceipt() {
        val legacy = """{"sourcePath":"a.jpg","edits":{"layers":["天空提蓝","水面压暗"]},"undo":[{"layers":["天空提蓝"]}]}"""
        val state = Json.decodeFromString<EditSession>(legacy)
        assertEquals(listOf(100, 100), state.edits.layers.map { it.strength })
        assertEquals(legacy, Json.encodeToString(state))
        val adjusted = state.change(state.edits.withStrength(1, 45))
        assertEquals(45, adjusted.edits.layers[1].strength)
        val restored = Json.decodeFromString<EditSession>(Json.encodeToString(adjusted))
        assertEquals(adjusted, restored)
        assertEquals(state.edits, restored.undoLast().edits)
        assertEquals(adjusted.edits, restored.undoLast().redoLast().edits)
        val deleted = restored.change(restored.edits.copy(layers = restored.edits.layers.drop(1)))
        assertEquals(listOf(ColorLayer("水面压暗", 45)), deleted.edits.layers)
        assertEquals(adjusted.edits, deleted.undoLast().edits)
    }

    @Test fun returnDestinationSurvivesImportDraftRestartsAndWorkReopen() {
        val old = Json.decodeFromString<EditSession>("""{"sourcePath":"a.jpg","origin":"import"}""")
        assertFalse(old.returnsToCamera)
        val fromCamera = old.copy(importedFromCamera = true)
        assertTrue(Json.decodeFromString<EditSession>(Json.encodeToString(fromCamera)).returnsToCamera)
        assertFalse(fromCamera.copy(origin = "work").returnsToCamera)
        assertTrue(EditSession("capture.jpg").returnsToCamera)
    }

    @Test fun runBoundariesProjectTheExactNearestMaskPixelAtEverySize() {
        val mask = SemanticMask(byteArrayOf(0, 1, 1, 2, 0, 2, 1, 0, 1), 3)
        for (width in listOf(1, 2, 3, 5, 17)) for (y in 0..2) {
            val spans = mask.projectRow(y, width)
            var start = 0
            for (span in spans) {
                assertTrue(span.endExclusive > start)
                for (x in start until span.endExclusive) assertEquals(mask.at(x * 3 / width, y), span.region.ordinal)
                start = span.endExclusive
            }
            assertEquals(width, start)
        }
    }

    @Test fun parserAcceptsTextAndShortcutsAndRejectsAmbiguousChanges() {
        assertEquals(ColorInstruction(Region.SKY, Tone.BLUE, .65f), parseCommand("请让天空更蓝一点"))
        assertEquals(ColorInstruction(Region.WATER, Tone.DARK, 1f), parseCommand("把水面压暗"))
        assertEquals(ColorInstruction(Region.ALL, Tone.WARM, 1f), parseCommand("整体更暖"))
        for (bad in listOf("提升锐度","水面更蓝，天空调暖","天空不要更蓝","把脸提亮","整体更暖" + "！".repeat(97))) {
            assertNull(bad, parseCommand(bad))
        }
    }
}
