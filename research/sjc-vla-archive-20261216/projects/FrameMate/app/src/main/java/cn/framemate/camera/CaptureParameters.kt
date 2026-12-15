package cn.framemate.camera

import android.hardware.camera2.CameraCharacteristics as C
import android.hardware.camera2.CameraMetadata as M
import android.hardware.camera2.CaptureRequest as R
import android.hardware.camera2.CaptureResult as Result
import android.hardware.camera2.TotalCaptureResult
import android.os.Build
import android.util.Range
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.core.CameraInfo
import kotlin.math.abs
import kotlin.math.roundToInt

@androidx.annotation.OptIn(androidx.camera.camera2.interop.ExperimentalCamera2Interop::class)
internal class CaptureParameters(info: CameraInfo) {
    private val c = Camera2CameraInfo.from(info)
    private val capabilities = c.getCameraCharacteristic(C.REQUEST_AVAILABLE_CAPABILITIES) ?: intArrayOf()
    private val exposure = c.getCameraCharacteristic(C.SENSOR_INFO_EXPOSURE_TIME_RANGE)
    private val sensitivity = c.getCameraCharacteristic(C.SENSOR_INFO_SENSITIVITY_RANGE)
    private val awb = c.getCameraCharacteristic(C.CONTROL_AWB_AVAILABLE_MODES) ?: intArrayOf()
    val apertures = c.getCameraCharacteristic(C.LENS_INFO_AVAILABLE_APERTURES) ?: floatArrayOf()
    val manual = M.REQUEST_AVAILABLE_CAPABILITIES_MANUAL_SENSOR in capabilities && exposure != null && sensitivity != null
    val realtime = c.getCameraCharacteristic(C.SENSOR_INFO_TIMESTAMP_SOURCE) == M.SENSOR_INFO_TIMESTAMP_SOURCE_REALTIME
    private val kelvinRange: Range<Int>? = if (Build.VERSION.SDK_INT >= 36 &&
        M.COLOR_CORRECTION_MODE_CCT in (c.getCameraCharacteristic(C.COLOR_CORRECTION_AVAILABLE_MODES) ?: intArrayOf())) {
        c.getCameraCharacteristic(C.COLOR_CORRECTION_COLOR_TEMPERATURE_RANGE)
    } else null

    fun request(target: Targets, flash: Boolean): CaptureRequestOptions {
        val builder = CaptureRequestOptions.Builder()
        // Flash requires the automatic exposure / pre-capture sequence.
        if (manual && !flash) {
            builder.setCaptureRequestOption(R.CONTROL_AE_MODE, M.CONTROL_AE_MODE_OFF)
            builder.setCaptureRequestOption(R.SENSOR_EXPOSURE_TIME, exposure!!.clamp(target.exposureUs * 1000))
            builder.setCaptureRequestOption(R.SENSOR_SENSITIVITY, sensitivity!!.clamp(target.iso))
        }
        if (apertures.size > 1) {
            builder.setCaptureRequestOption(R.LENS_APERTURE, nearestAperture(apertures, target.aperture)!!)
        }
        if (Build.VERSION.SDK_INT >= 36 && kelvinRange != null && M.CONTROL_AWB_MODE_OFF in awb) {
            builder.setCaptureRequestOption(R.CONTROL_AWB_MODE, M.CONTROL_AWB_MODE_OFF)
            builder.setCaptureRequestOption(R.COLOR_CORRECTION_MODE, M.COLOR_CORRECTION_MODE_CCT)
            builder.setCaptureRequestOption(R.COLOR_CORRECTION_COLOR_TEMPERATURE, kelvinRange.clamp(target.kelvin))
        } else {
            val nearest = awbTemperatures.filterKeys { it in awb }.minByOrNull { abs(it.value - target.kelvin) }
            if (nearest != null) builder.setCaptureRequestOption(R.CONTROL_AWB_MODE, nearest.key)
        }
        return builder.build()
    }

    fun capabilityText(flash: Boolean): String {
        val exposureLabel = if (manual && !flash) "快门、ISO 按本机范围下发" else "快门、ISO 为参考值，实拍自动曝光"
        val whiteBalance = if (kelvinRange != null) "色温可调" else "色温按本机白平衡模式近似"
        return "$exposureLabel · $whiteBalance"
    }
}

private val awbTemperatures = mapOf(M.CONTROL_AWB_MODE_INCANDESCENT to 2850, M.CONTROL_AWB_MODE_FLUORESCENT to 4000,
    M.CONTROL_AWB_MODE_DAYLIGHT to 5500, M.CONTROL_AWB_MODE_CLOUDY_DAYLIGHT to 6500, M.CONTROL_AWB_MODE_SHADE to 7500)

internal fun TotalCaptureResult.measured(): String = listOfNotNull(
    get(Result.SENSOR_EXPOSURE_TIME)?.takeIf { it > 0 }?.let { "1/${(1e9 / it).roundToInt().coerceAtLeast(1)} s" },
    get(Result.SENSOR_SENSITIVITY)?.let { "ISO $it" },
    get(Result.LENS_APERTURE)?.let { "f/$it" },
    (if (Build.VERSION.SDK_INT >= 36) get(Result.COLOR_CORRECTION_COLOR_TEMPERATURE)?.takeIf { it > 0 } else null)
        ?.let { "${it} K" } ?: when (get(Result.CONTROL_AWB_MODE)) {
        M.CONTROL_AWB_MODE_AUTO -> "自动白平衡"
        M.CONTROL_AWB_MODE_DAYLIGHT -> "日光白平衡"
        M.CONTROL_AWB_MODE_CLOUDY_DAYLIGHT -> "阴天白平衡"
        M.CONTROL_AWB_MODE_FLUORESCENT -> "荧光灯白平衡"
        M.CONTROL_AWB_MODE_INCANDESCENT -> "白炽灯白平衡"
        M.CONTROL_AWB_MODE_SHADE -> "阴影白平衡"
        else -> null
    }
).joinToString(" · ")
