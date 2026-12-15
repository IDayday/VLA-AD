package cn.framemate.camera

import cn.framemate.framing.decodeGuide
import java.io.File
import java.util.zip.GZIPInputStream
import kotlinx.serialization.json.*
import org.junit.Assert.*
import org.junit.Test

class ArchivedGuidanceTest {
    private val evidence = File("../agents-log/evidence")
    private data class Segment(val key: String, val start: String, val shown: List<String>, val visible: List<Double>) {
        val sustained get() = shown.size == 4 && shown.drop(1).all { it == "hold" }
        val recovered get() = visible.last() >= .98 && shown.last() == "hold"
    }

    private fun replay(split: String, archive: File): List<Segment> =
        GZIPInputStream(archive.inputStream()).bufferedReader().useLines { lines ->
            lines.map { Json.parseToJsonElement(it).jsonObject }.mapNotNull { row ->
                fun field(name: String) = row[name]?.jsonPrimitive?.content
                val start = field("start") ?: return@mapNotNull null
                if (field("split") != split || field("model") != "B10" ||
                    start !in listOf("jitter", "up", "down", "left", "right")) return@mapNotNull null
                val filter = ContinuousGuidance()
                val events = row.getValue("events").jsonArray.map { it.jsonObject }
                val shown = events.map { event ->
                    assertEquals(200, event.getValue("http_status").jsonPrimitive.int)
                    val reply = event.getValue("response").jsonObject
                    val guide = decodeGuide(reply.toString(), reply.getValue("frame_id").jsonPrimitive.content)
                    filter.update(guide)?.direction ?: "-"
                }
                val visible = events.map { if (start == "jitter") 1.0 else it.getValue("visible").jsonPrimitive.double }
                Segment("$split\t${field("id")}\t$start", start, shown, visible)
            }.toList()
        }

    private fun bothBatches() =
        replay("blind", File(evidence, "011/first/trajectories.jsonl.gz")) +
            replay("blind2", File(evidence, "011/trajectories.jsonl.gz"))

    @Test fun exportArchivedDisplay() {
        val segments = bothBatches()
        val report = File("build/reports/a15/display.tsv")
        requireNotNull(report.parentFile).mkdirs()
        report.writeText("split\tid\tstart\tshown\n" +
            segments.joinToString("\n", postfix = "\n") { "${it.key}\t${it.shown.joinToString(",")}" })
        assertEquals(288, segments.map { it.key }.distinct().size)
    }

    @Test fun checkA15ThresholdsAgainstBaseline() {
        val segments = bothBatches()
        val baseline = File(evidence, "012/baseline.tsv").readLines().drop(1).associate {
            it.substringBeforeLast('\t') to it.substringAfterLast('\t').split(',')
        }
        assertEquals(segments.map { it.key }.toSet(), baseline.keys)
        for ((split, runs) in segments.groupBy { it.key.substringBefore('\t') }) {
            val jitter = runs.filter { it.start == "jitter" }
            assertEquals(48, jitter.size)
            assertTrue(jitter.all { it.shown.size == 4 })
            assertEquals(36, jitter.count { it.copy(shown = baseline.getValue(it.key)).sustained })
            assertTrue(jitter.count { it.sustained } >= if (split == "blind2") 40 else 36)
            if (split == "blind2") {
                assertTrue(jitter.count { it.shown.last() == "hold" } >= 42)
                val cut = runs.filter { it.start != "jitter" }
                assertEquals(96, cut.size)
                val previouslyRecovered = cut.filter { it.copy(shown = baseline.getValue(it.key)).recovered }
                assertEquals(83, previouslyRecovered.size)
                previouslyRecovered.forEach { assertTrue(it.key, it.recovered) }
                var oldEarlyFrames = 0
                for (run in cut) {
                    val old = baseline.getValue(run.key)
                    assertEquals(run.key, old.size, run.shown.size)
                    for (i in run.visible.indices.filter { run.visible[it] < .98 }) {
                        if (old[i] == "hold") oldEarlyFrames++
                        else assertNotEquals("${run.key} frame ${i + 1}", "hold", run.shown[i])
                    }
                }
                assertEquals(7, oldEarlyFrames)
            }
        }
    }
}
