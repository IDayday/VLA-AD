package cn.framemate.gallery

import android.app.Activity
import android.content.Intent
import android.net.Uri
import android.os.ParcelFileDescriptor
import android.os.SystemClock
import androidx.activity.compose.LocalActivityResultRegistryOwner
import androidx.activity.compose.setContent
import androidx.activity.result.ActivityResultRegistry
import androidx.activity.result.ActivityResultRegistryOwner
import androidx.activity.result.contract.ActivityResultContract
import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.SideEffect
import androidx.core.app.ActivityOptionsCompat
import androidx.test.core.app.ActivityScenario
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import cn.framemate.MainActivity
import cn.framemate.edit.EditSession
import java.io.File
import java.util.concurrent.atomic.AtomicReference
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class PhotoImportGateTest {
    @Test fun pickerAndSlowPhotoCopyKeepUploadGateClosedUntilCompletion() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val action = AtomicReference<PhotoImportAction>()
        val result = AtomicReference<EditSession>()
        var request = 0
        val registry = object : ActivityResultRegistry() {
            override fun <I, O> onLaunch(requestCode: Int, contract: ActivityResultContract<I, O>,
                input: I, options: ActivityOptionsCompat?) { request = requestCode }
        }
        val owner = object : ActivityResultRegistryOwner { override val activityResultRegistry = registry }
        fun awaitState(check: () -> Boolean) {
            val deadline = SystemClock.elapsedRealtime() + 6000L
            while (!check() && SystemClock.elapsedRealtime() < deadline) SystemClock.sleep(15)
            assertTrue(check())
        }
        ActivityScenario.launch(MainActivity::class.java).use { scenario ->
            scenario.onActivity { activity ->
                activity.setContent {
                    MaterialTheme {
                        CompositionLocalProvider(LocalActivityResultRegistryOwner provides owner) {
                            val current = rememberPhotoImport { result.set(it) }
                            SideEffect { action.set(current) }
                        }
                    }
                }
            }
            awaitState { action.get() != null }
            fun open() {
                instrumentation.runOnMainSync { action.get().launch() }
                awaitState { action.get().busy }
            }
            open()
            instrumentation.runOnMainSync { registry.dispatchResult(request, Activity.RESULT_CANCELED, null) }
            awaitState { !action.get().busy }
            open()
            // Compression and remote media providers can delay a picker URI. Feed the selected
            // image through a pipe so the Activity is resumed while the local copy is blocked.
            val pipe = ParcelFileDescriptor.createPipe()
            try {
                ParcelFileDescriptor.AutoCloseOutputStream(pipe[1]).use { output ->
                    val selected = Uri.fromFile(File("/proc/self/fd/${pipe[0].fd}"))
                    instrumentation.runOnMainSync {
                        registry.dispatchResult(request, Activity.RESULT_OK, Intent().setData(selected))
                    }
                    instrumentation.waitForIdleSync()
                    SystemClock.sleep(230)
                    assertTrue(action.get().busy)
                    assertNull(result.get())
                    instrumentation.targetContext.assets.open("examples/coffee.jpg").use { it.copyTo(output) }
                }
                awaitState { result.get() != null && !action.get().busy }
            } finally {
                pipe[0].close()
                result.get()?.let { File(it.sourcePath).delete() }
            }
        }
    }
}
