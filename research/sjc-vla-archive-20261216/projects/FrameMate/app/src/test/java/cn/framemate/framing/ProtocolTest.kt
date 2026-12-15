package cn.framemate.framing

import java.io.File
import kotlinx.serialization.json.*
import org.junit.Assert.*
import org.junit.Test

class ProtocolTest {
    private val samples = Json.parseToJsonElement(File("../doc/api/openapi-v1.json").readText()).jsonObject
        .getValue("components").jsonObject.getValue("examples").jsonObject.values.map { it.jsonObject.getValue("value").jsonObject }
    @Test fun allFrozenSuccessVariantsDecode() {
        assertEquals(8, samples.size)
        for (sample in samples) {
            val id = sample.getValue("frame_id").jsonPrimitive.content
            val guide = decodeGuide(sample.toString(), id)
            assertEquals(sample["direction"]?.jsonPrimitive?.content, guide.direction)
            assertEquals(sample["reason"]?.jsonPrimitive?.content, guide.reason)
            assertThrows(IllegalArgumentException::class.java) { decodeGuide(sample.toString(), "stale") }
        }
    }
    @Test fun rejectsUnknownEnumsAndInvertedBoxes() {
        val s = samples.first { it["direction"]?.jsonPrimitive?.content == "left" }
        val id = s.getValue("frame_id").jsonPrimitive.content
        for (body in listOf(s.toString().replace("landscape","unknown"),s.toString().replace("-0.2","2.0"),
            s.toString().replace("\"ok\"","\"unexpected\""))) {
            assertThrows(IllegalArgumentException::class.java) { decodeGuide(body,id) }
        }
    }
    @Test fun retryAfterAndCappedBackoff() {
        val b = Backoff()
        listOf(1000L,2000L,4000L,8000L,8000L).forEach { b.failed(10); assertEquals(it+10,b.until) }
        b.failed(10,15); assertEquals(15010,b.until)
        b.reset(); b.failed(50); assertEquals(1050,b.until)
    }
}
