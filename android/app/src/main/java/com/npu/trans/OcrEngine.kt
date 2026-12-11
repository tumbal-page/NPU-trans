package com.npu.trans

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Matrix
import android.system.Os
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.nio.FloatBuffer
import java.nio.IntBuffer
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

enum class OcrMode(val label: String) {
    NAR("MangaOCR-NAR"),
    PPOCR_CTC("PP-OCRv6-CTC")
}

class OcrEngine(
    context: Context,
    private val modelPath: String,
    dictPath: String,
    private val backend: BackendType
) : AutoCloseable {

    private val env: OrtEnvironment
    private val htpFile: File
    private val gpuFile: File
    private val profilePrefix: String
    private val fallbackChain: List<BackendType>
    private var chainIdx = 0
    private var session: OrtSession

    val mode: OcrMode
    val inputShapeStr: String
    var activeBackendLabel: String
        private set
    private val hasValidMask: Boolean
    private val inputName: String
    private val vocab: List<String>

    private val qnnLibFound: Boolean
    private var initError: String? = null
    private var profilingEnded = false

    init {
        val nativeLibDir = context.applicationInfo.nativeLibraryDir
        val adspPaths = listOf(
            nativeLibDir,
            "/odm/lib/rfsa/adsp",
            "/vendor/lib/rfsa/adsp",
            "/system/lib/rfsa/adsp",
            "/system/vendor/lib/rfsa/adsp",
            "/dsp"
        ).joinToString(";")
        try {
            Os.setenv("ADSP_LIBRARY_PATH", adspPaths, true)
        } catch (_: Throwable) {
        }

        env = OrtEnvironment.getEnvironment(OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING, "NPU-Trans")
        htpFile = File(nativeLibDir, "libQnnHtp.so")
        gpuFile = File(nativeLibDir, "libQnnGpu.so")
        profilePrefix = File(context.cacheDir, "ort_ocr_prof").absolutePath

        qnnLibFound = when (backend) {
            BackendType.NPU -> htpFile.exists()
            BackendType.GPU -> gpuFile.exists()
            BackendType.CPU -> true
        }

        fallbackChain = when (backend) {
            BackendType.NPU -> listOf(BackendType.NPU, BackendType.GPU, BackendType.CPU)
            BackendType.GPU -> listOf(BackendType.GPU, BackendType.CPU)
            BackendType.CPU -> listOf(BackendType.CPU)
        }

        var created: OrtSession? = null
        var usedLabel = backend.label
        for ((idx, candidate) in fallbackChain.withIndex()) {
            try {
                created = env.createSession(modelPath, buildOptions(candidate))
                chainIdx = idx
                usedLabel = if (idx == 0) candidate.label else "${backend.label}->${candidate.label}"
                break
            } catch (t: Throwable) {
                if (initError == null) {
                    initError = "${candidate.label}: ${t.message?.take(100)}"
                }
            }
        }

        session = created ?: throw IllegalStateException("Gagal load OCR model: $initError")
        activeBackendLabel = usedLabel

        val inputs = session.inputInfo.keys
        mode = if ("P" in inputs && "R" in inputs && "C" in inputs) OcrMode.NAR else OcrMode.PPOCR_CTC
        hasValidMask = "V" in inputs
        inputName = session.inputInfo.keys.first()
        val ti = session.inputInfo[inputName]?.info as? TensorInfo
        inputShapeStr = ti?.shape?.joinToString(prefix = "[", postfix = "]") ?: "[?]"
        vocab = loadDictionary(File(dictPath), mode)
    }

    private fun buildOptions(target: BackendType): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(4)
            enableProfiling(profilePrefix)
            try {
                // Pin Paddle2ONNX (PP-OCRv4/v5/v6) & standard symbolic dims to static [1, 3, 48, 320]
                setSymbolicDimensionValue("N", 1L)
                setSymbolicDimensionValue("batch", 1L)
                setSymbolicDimensionValue("batch_size", 1L)
                setSymbolicDimensionValue("DynamicDimension.0", 1L)
                setSymbolicDimensionValue("p2o.DynamicDimension.0", 1L)
                setSymbolicDimensionValue("width", 320L)
                setSymbolicDimensionValue("dynamic_axes_1", 320L)
                setSymbolicDimensionValue("DynamicDimension.1", 320L)
                setSymbolicDimensionValue("p2o.DynamicDimension.1", 320L)
            } catch (_: Throwable) {
            }
            when (target) {
                BackendType.NPU -> {
                    val htpPath = if (htpFile.exists()) htpFile.absolutePath else "libQnnHtp.so"
                    addQnn(
                        mapOf(
                            "backend_path" to htpPath,
                            "htp_performance_mode" to "burst",
                            "enable_htp_fp16_precision" to "1",
                            "htp_arch" to "73",
                            "soc_model" to "68",
                            "htp_graph_finalization_optimization_mode" to "2"
                        )
                    )
                }
                BackendType.GPU -> {
                    val gpuPath = if (gpuFile.exists()) gpuFile.absolutePath else "libQnnGpu.so"
                    addQnn(mapOf("backend_path" to gpuPath))
                }
                BackendType.CPU -> Unit
            }
        }
    }

    private fun switchToNextBackend(cause: Throwable): Boolean {
        if (initError == null) {
            initError = "${fallbackChain[chainIdx].label} run: ${cause.message?.take(100)}"
        }
        if (!profilingEnded) {
            try {
                File(session.endProfiling()).delete()
            } catch (_: Throwable) {
            }
        }
        try {
            session.close()
        } catch (_: Throwable) {
        }
        while (chainIdx + 1 < fallbackChain.size) {
            chainIdx++
            val candidate = fallbackChain[chainIdx]
            try {
                session = env.createSession(modelPath, buildOptions(candidate))
                profilingEnded = false
                activeBackendLabel = "${backend.label}->${candidate.label}"
                return true
            } catch (t: Throwable) {
                initError = "${candidate.label}: ${t.message?.take(100)}"
            }
        }
        return false
    }

    private fun <T> runWithFallback(block: (OrtSession) -> T): T {
        var lastErr: Throwable? = null
        while (true) {
            try {
                return block(session)
            } catch (t: Throwable) {
                lastErr = t
                if (!switchToNextBackend(t)) {
                    throw lastErr
                }
            }
        }
    }

    fun collectProfile(): ProviderProfile {
        if (profilingEnded) {
            return ProviderProfile(0, 0, 0, 0, qnnLibFound, initError)
        }
        profilingEnded = true
        return try {
            val tracePath = session.endProfiling()
            val traceFile = File(tracePath)
            val text = if (traceFile.exists()) traceFile.readText() else "[]"
            traceFile.delete()

            val arr = JSONArray(text)
            var qnnNodes = 0
            var cpuNodes = 0
            var otherNodes = 0
            var qnnUs = 0L
            var totalUs = 0L

            for (i in 0 until arr.length()) {
                val obj = arr.optJSONObject(i) ?: continue
                if (obj.optString("cat") != "Node") continue
                val dur = obj.optLong("dur", 0L)
                val provider = obj.optJSONObject("args")?.optString("provider") ?: ""
                totalUs += dur
                when {
                    provider.contains("QNN", ignoreCase = true) -> {
                        qnnNodes++
                        qnnUs += dur
                    }
                    provider.contains("CPU", ignoreCase = true) -> cpuNodes++
                    provider.isNotEmpty() -> otherNodes++
                }
            }

            val pct = if (totalUs > 0L) ((qnnUs * 100L) / totalUs).toInt() else 0
            ProviderProfile(qnnNodes, cpuNodes, otherNodes, pct, qnnLibFound, initError)
        } catch (t: Throwable) {
            ProviderProfile(0, 0, 0, 0, qnnLibFound, initError ?: "prof: ${t.message?.take(40)}")
        }
    }

    fun recognize(crop: Bitmap): Pair<String, Long> {
        val t0 = System.nanoTime()
        val text = when (mode) {
            OcrMode.NAR -> runNar(crop)
            OcrMode.PPOCR_CTC -> runPpOcr(crop)
        }
        val ms = (System.nanoTime() - t0) / 1_000_000L
        return text to ms
    }

    private fun runNar(crop: Bitmap): String {
        val (h, w, rw, rh) = narResizedSize(crop.height, crop.width)
        val small = Bitmap.createScaledBitmap(crop, rw, rh, true)
        val pixels = IntArray(rw * rh)
        small.getPixels(pixels, 0, rw, 0, 0, rw, rh)
        if (small !== crop) small.recycle()

        val borderCount = 2 * rw + 2 * rh
        val br = IntArray(borderCount)
        val bg = IntArray(borderCount)
        val bb = IntArray(borderCount)
        var bi = 0
        for (x in 0 until rw) {
            val cTop = pixels[x]
            br[bi] = (cTop ushr 16) and 0xFF; bg[bi] = (cTop ushr 8) and 0xFF; bb[bi] = cTop and 0xFF; bi++
            val cBot = pixels[(rh - 1) * rw + x]
            br[bi] = (cBot ushr 16) and 0xFF; bg[bi] = (cBot ushr 8) and 0xFF; bb[bi] = cBot and 0xFF; bi++
        }
        for (y in 0 until rh) {
            val cL = pixels[y * rw]
            br[bi] = (cL ushr 16) and 0xFF; bg[bi] = (cL ushr 8) and 0xFF; bb[bi] = cL and 0xFF; bi++
            val cR = pixels[y * rw + (rw - 1)]
            br[bi] = (cR ushr 16) and 0xFF; bg[bi] = (cR ushr 8) and 0xFF; bb[bi] = cR and 0xFF; bi++
        }
        br.sort(); bg.sort(); bb.sort()
        val medR = br[borderCount / 2]
        val medG = bg[borderCount / 2]
        val medB = bb[borderCount / 2]

        val gridH = h * PATCH
        val gridW = w * PATCH
        val normR = FloatArray(gridH * gridW)
        val normG = FloatArray(gridH * gridW)
        val normB = FloatArray(gridH * gridW)
        val fillR = (medR / 255f - NAR_MEAN[0]) / NAR_STD[0]
        val fillG = (medG / 255f - NAR_MEAN[1]) / NAR_STD[1]
        val fillB = (medB / 255f - NAR_MEAN[2]) / NAR_STD[2]
        normR.fill(fillR); normG.fill(fillG); normB.fill(fillB)

        for (y in 0 until rh) {
            val dstRow = y * gridW
            val srcRow = y * rw
            for (x in 0 until rw) {
                val c = pixels[srcRow + x]
                normR[dstRow + x] = (((c ushr 16) and 0xFF) / 255f - NAR_MEAN[0]) / NAR_STD[0]
                normG[dstRow + x] = (((c ushr 8) and 0xFF) / 255f - NAR_MEAN[1]) / NAR_STD[1]
                normB[dstRow + x] = ((c and 0xFF) / 255f - NAR_MEAN[2]) / NAR_STD[2]
            }
        }

        val n = h * w
        val cap = if (hasValidMask) BUDGET else n
        val pArr = FloatArray(cap * FEAT)
        val rArr = IntArray(cap)
        val cArr = IntArray(cap)
        val vArr = if (hasValidMask) FloatArray(BUDGET) else null

        var patchIdx = 0
        for (py in 0 until h) {
            for (px in 0 until w) {
                val base = patchIdx * FEAT
                var k = 0
                for (dy in 0 until PATCH) {
                    val rowOff = (py * PATCH + dy) * gridW + px * PATCH
                    for (dx in 0 until PATCH) {
                        pArr[base + k] = normR[rowOff + dx]
                        pArr[base + 196 + k] = normG[rowOff + dx]
                        pArr[base + 392 + k] = normB[rowOff + dx]
                        k++
                    }
                }
                rArr[patchIdx] = py
                cArr[patchIdx] = px
                if (vArr != null) vArr[patchIdx] = 1f
                patchIdx++
            }
        }

        val tensors = mutableMapOf<String, OnnxTensor>()
        try {
            tensors["P"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(pArr), longArrayOf(cap.toLong(), FEAT.toLong()))
            if (vArr != null) {
                tensors["V"] = OnnxTensor.createTensor(env, FloatBuffer.wrap(vArr), longArrayOf(BUDGET.toLong()))
            }
            tensors["R"] = OnnxTensor.createTensor(env, IntBuffer.wrap(rArr), longArrayOf(cap.toLong()))
            tensors["C"] = OnnxTensor.createTensor(env, IntBuffer.wrap(cArr), longArrayOf(cap.toLong()))
            tensors["H"] = OnnxTensor.createTensor(env, IntBuffer.wrap(intArrayOf(h)), longArrayOf(1L))
            tensors["W"] = OnnxTensor.createTensor(env, IntBuffer.wrap(intArrayOf(w)), longArrayOf(1L))

            return runWithFallback { s ->
                s.run(tensors).use { res ->
                    val ids = extractIds(res[0].value)
                    val eos = vocab.size
                    val sb = StringBuilder()
                    for (id in ids) {
                        if (id == eos) break
                        if (id in vocab.indices) sb.append(vocab[id])
                    }
                    sb.toString().trim()
                }
            }
        } finally {
            tensors.values.forEach { it.close() }
        }
    }

    private fun runPpOcr(crop: Bitmap): String {
        val work = if (crop.height > crop.width * 1.8f) {
            val m = Matrix().apply { postRotate(-90f) }
            Bitmap.createBitmap(crop, 0, 0, crop.width, crop.height, m, true)
        } else {
            crop
        }

        val targetH = 48
        val targetW = 320
        val resizedW = max(1, min(targetW, (targetH.toFloat() * work.width / max(1, work.height)).roundToInt()))
        val small = Bitmap.createScaledBitmap(work, resizedW, targetH, true)
        val pixels = IntArray(resizedW * targetH)
        small.getPixels(pixels, 0, resizedW, 0, 0, resizedW, targetH)
        if (small !== work) small.recycle()
        if (work !== crop) work.recycle()

        val plane = targetH * targetW
        val inputArr = FloatArray(3 * plane)
        for (y in 0 until targetH) {
            val dstRow = y * targetW
            val srcRow = y * resizedW
            for (x in 0 until resizedW) {
                val c = pixels[srcRow + x]
                inputArr[dstRow + x] = (((c ushr 16) and 0xFF) / 255f - 0.5f) / 0.5f
                inputArr[plane + dstRow + x] = (((c ushr 8) and 0xFF) / 255f - 0.5f) / 0.5f
                inputArr[2 * plane + dstRow + x] = ((c and 0xFF) / 255f - 0.5f) / 0.5f
            }
        }

        val shape = longArrayOf(1, 3, targetH.toLong(), targetW.toLong())
        OnnxTensor.createTensor(env, FloatBuffer.wrap(inputArr), shape).use { tensor ->
            val inputs = mapOf(inputName to tensor)
            return runWithFallback { s ->
                s.run(inputs).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    val arr3 = res[0].value as? Array<Array<FloatArray>> ?: return@use ""
                    val seq = arr3.firstOrNull() ?: return@use ""
                    val sb = StringBuilder()
                    var prev = 0
                    for (step in seq) {
                        var bestIdx = 0
                        var bestVal = Float.NEGATIVE_INFINITY
                        for (i in step.indices) {
                            if (step[i] > bestVal) {
                                bestVal = step[i]
                                bestIdx = i
                            }
                        }
                        if (bestIdx != 0 && bestIdx != prev) {
                            val charIdx = bestIdx - 1
                            if (charIdx in vocab.indices) {
                                sb.append(vocab[charIdx])
                            } else if (charIdx == vocab.size) {
                                sb.append(' ')
                            }
                        }
                        prev = bestIdx
                    }
                    sb.toString().trim()
                }
            }
        }
    }

    private fun extractIds(outVal: Any?): IntArray {
        return when (outVal) {
            is LongArray -> IntArray(outVal.size) { outVal[it].toInt() }
            is IntArray -> outVal
            is Array<*> -> {
                val flat = mutableListOf<Int>()
                fun walk(v: Any?) {
                    when (v) {
                        is LongArray -> v.forEach { flat.add(it.toInt()) }
                        is IntArray -> v.forEach { flat.add(it) }
                        is Array<*> -> v.forEach { walk(it) }
                    }
                }
                walk(outVal)
                flat.toIntArray()
            }
            else -> IntArray(0)
        }
    }

    private data class GridSpec(val h: Int, val w: Int, val rw: Int, val rh: Int)

    private fun narResizedSize(height: Int, width: Int): GridSpec {
        var lo = 1e-4
        var hi = 1000.0
        for (i in 0 until 60) {
            val mid = (lo + hi) / 2.0
            val gh = ceil(height * mid / PATCH).toInt()
            val gw = ceil(width * mid / PATCH).toInt()
            if (gh * gw <= BUDGET) lo = mid else hi = mid
        }
        val h = max(1, ceil(height * lo / PATCH).toInt())
        val w = max(1, ceil(width * lo / PATCH).toInt())
        val rw = max(1, min(w * PATCH, (width * lo).roundToInt()))
        val rh = max(1, min(h * PATCH, (height * lo).roundToInt()))
        return GridSpec(h, w, rw, rh)
    }

    override fun close() {
        if (!profilingEnded) {
            try {
                File(session.endProfiling()).delete()
            } catch (_: Throwable) {
            }
            profilingEnded = true
        }
        session.close()
    }

    companion object {
        private const val BUDGET = 324
        private const val PATCH = 14
        private const val FEAT = 588
        private val NAR_MEAN = floatArrayOf(0.48145466f, 0.4578275f, 0.40821073f)
        private val NAR_STD = floatArrayOf(0.26862954f, 0.26130258f, 0.27577711f)

        private fun loadDictionary(file: File, mode: OcrMode): List<String> {
            val text = file.readText(Charsets.UTF_8)
            val trimmed = text.trimStart()
            if (mode == OcrMode.NAR || trimmed.startsWith("{")) {
                val arr = JSONObject(text).getJSONArray("characters")
                return List(arr.length()) { arr.getString(it) }
            }
            if (text.contains("character_dict:")) {
                val out = mutableListOf<String>()
                var inDict = false
                for (line in text.lines()) {
                    if (!inDict) {
                        if (line.trimStart().startsWith("character_dict:")) inDict = true
                        continue
                    }
                    val t = line.trimStart()
                    if (t.startsWith("- ")) {
                        var v = t.removePrefix("- ")
                        if (v.length >= 2 && ((v.startsWith("'") && v.endsWith("'")) || (v.startsWith("\"") && v.endsWith("\"")))) {
                            v = v.substring(1, v.length - 1).replace("''", "'")
                        }
                        out.add(v)
                    } else if (t.isNotEmpty() && !line.startsWith(" ") && !line.startsWith("\t")) {
                        break
                    }
                }
                if (out.isNotEmpty()) return out
            }
            return text.lines().filter { it.isNotEmpty() }
        }
    }
}
