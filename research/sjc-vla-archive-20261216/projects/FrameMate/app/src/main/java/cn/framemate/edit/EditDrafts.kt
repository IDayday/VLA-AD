package cn.framemate.edit

import android.content.Context
import java.io.File
import kotlinx.serialization.encodeToString
import kotlinx.serialization.json.Json

object EditDrafts {
    private val codec = Json { ignoreUnknownKeys = true }
    private fun prefs(context: Context) = context.getSharedPreferences("edit-draft", Context.MODE_PRIVATE)

    @Synchronized
    fun load(context: Context): EditSession? {
        val json = prefs(context).getString("session", null) ?: return null
        return runCatching { codec.decodeFromString<EditSession>(json) }.getOrNull()
            ?.takeIf { it.origin != "sample" && File(it.sourcePath).isFile }
    }

    @Synchronized
    fun save(context: Context, session: EditSession) {
        if (session.origin == "sample") return
        val previous = load(context)
        if (prefs(context).edit().putString("session", codec.encodeToString(session)).commit()
            && previous?.sourcePath != session.sourcePath) cleanInput(context, previous)
    }

    @Synchronized
    fun clear(context: Context) {
        val previous = load(context)
        if (prefs(context).edit().clear().commit()) cleanInput(context, previous)
    }

    @Synchronized
    fun clearIfMatches(context: Context, expected: EditSession) {
        if (load(context) == expected) clear(context)
    }

    private fun cleanInput(context: Context, previous: EditSession?) {
        if (previous == null || previous.origin !in listOf("capture", "import")) return
        val input = File(previous.sourcePath)
        if (input.canonicalFile.parentFile == File(context.filesDir, "edit-inputs").canonicalFile) input.delete()
    }
}
