package cn.framemate.gallery

import cn.framemate.edit.EditSession
import org.junit.Assert.assertEquals
import org.junit.Test

class GalleryOrderingTest {
    @Test fun sortingUsesTitleOrCaptureTimeAndKeepsEachWork() {
        fun work(id: String, name: String, created: Long) =
            Work(id, name, created, EditSession("/sample/$id"), "content://gallery/$id")
        val works = listOf(work("1", "B", 10), work("2", "A", 20), work("3", "B", 30))
        assertEquals(listOf("3", "2", "1"), works.sortedFor(SortChoice.NEWEST).map { it.id })
        assertEquals(listOf("1", "2", "3"), works.sortedFor(SortChoice.OLDEST).map { it.id })
        assertEquals(listOf("2", "3", "1"), works.sortedFor(SortChoice.NAME).map { it.id })
    }
}
