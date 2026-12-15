package cn.framemate

import android.Manifest
import org.junit.Assert.assertEquals
import org.junit.Test

class PrivacyTest {
    @Test fun queuesOnlyMissingInStableOrder() {
        assertEquals(listOf(Manifest.permission.CAMERA, Manifest.permission.RECORD_AUDIO, UPLOAD), missingGrants(false,false,true,false))
        assertEquals(listOf(Manifest.permission.RECORD_AUDIO), missingGrants(true,false,true,true))
        assertEquals(emptyList<String>(), missingGrants(true,true,false,false))
        assertEquals(emptyList<String>(), missingGrants(true,true,true,true))
    }
}
