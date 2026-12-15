import java.net.URI
import org.jetbrains.kotlin.gradle.dsl.JvmTarget

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("org.jetbrains.kotlin.plugin.serialization")
}

val debugEndpoint = providers.gradleProperty("frameMateDebugEndpoint").orElse("http://10.0.2.2:8000").get()
require(URI.create(debugEndpoint).let {
    it.scheme == "http" && it.host in setOf("10.0.2.2", "127.0.0.1") &&
        it.userInfo == null && it.query == null && it.fragment == null
}) { "Debug endpoint must use the emulator host or loopback" }

val productionEndpoint = providers.gradleProperty("frameMateEndpoint").orElse("").get()
require(productionEndpoint.isEmpty() || (
    productionEndpoint.startsWith("https://") &&
    URI.create(productionEndpoint).let { it.host != null && it.userInfo == null && it.query == null && it.fragment == null }
))

android {
    namespace = "cn.framemate"
    compileSdk = 36
    defaultConfig {
        applicationId = "cn.framemate"
        minSdk = 29
        targetSdk = 36
        versionCode = 1
        versionName = "0.1"
        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }
    buildFeatures { compose = true; buildConfig = true }
    buildTypes {
        debug {
            if (providers.gradleProperty("acceptanceApp").isPresent) applicationIdSuffix = ".acceptance"
            buildConfigField("String", "FRAMING_ENDPOINT", "\"${debugEndpoint.trimEnd('/')}\"")
        }
        release {
            buildConfigField("String", "FRAMING_ENDPOINT", "\"${productionEndpoint.trimEnd('/')}\"")
        }
    }
    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    androidResources { noCompress += "onnx" }
}

kotlin { compilerOptions { jvmTarget.set(JvmTarget.JVM_17) } }

dependencies {
    implementation("androidx.activity:activity-compose:1.11.0")
    implementation("androidx.compose.material3:material3:1.4.0")
    implementation("androidx.compose.ui:ui:1.9.4")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.9.4")
    listOf("camera-core", "camera-camera2", "camera-lifecycle", "camera-view").forEach {
        implementation("androidx.camera:$it:1.5.3")
    }
    implementation("androidx.exifinterface:exifinterface:1.4.1")
    implementation("com.squareup.okhttp3:okhttp:4.12.0")
    implementation("org.jetbrains.kotlinx:kotlinx-serialization-json:1.9.0")
    implementation("com.microsoft.onnxruntime:onnxruntime-android:1.20.0")
    testImplementation("junit:junit:4.13.2")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
}
