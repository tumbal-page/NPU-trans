package com.npu.trans

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtLoggingLevel
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.content.Context
import android.graphics.Bitmap
import android.system.Os
import org.json.JSONArray
import java.io.File
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.max
import kotlin.math.min

enum class DetectorMode(val label: String) {
    YOLO("YOLO"),
    CTD("CTD-YOLOv5"),
    RT_DETR("RT-DETR")
}

data class ProviderProfile(
    val qnnNodes: Int,
    val cpuNodes: Int,
    val otherNodes: Int,
    val qnnTimePct: Int,
    val qnnLibFound: Boolean,
    val initError: String?
)

class OnnxDetector(
    context: Context,
    private val modelPath: String,
    private val backend: BackendType,
    private val defaultDynamicSize: Long = 640L
) : AutoCloseable {

    private val env: OrtEnvironment
    private val htpFile: File
    private val gpuFile: File
    private val profilePrefix: String
    private val fallbackChain: List<BackendType>
    private var chainIdx = 0
    private var session: OrtSession

    val inputName: String
    val origSizeInputName: String?
    val mode: DetectorMode
    val inputSize: Int
    val inputShapeStr: String
    var activeBackendLabel: String
        private set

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
        } catch (t: Throwable) {
            initError = "ADSP env: ${t.message}"
        }

        env = OrtEnvironment.getEnvironment(OrtLoggingLevel.ORT_LOGGING_LEVEL_WARNING, "NPU-Trans")
        htpFile = File(nativeLibDir, "libQnnHtp.so")
        gpuFile = File(nativeLibDir, "libQnnGpu.so")
        profilePrefix = File(context.cacheDir, "ort_det_prof").absolutePath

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
                    initError = "${candidate.label}: ${t.message?.take(120)}"
                }
            }
        }

        session = created ?: throw IllegalStateException("Gagal buat ORT session: $initError")
        activeBackendLabel = usedLabel

        val inputKeys = session.inputInfo.keys
        origSizeInputName = inputKeys.firstOrNull { it.equals("orig_target_sizes", ignoreCase = true) }
        inputName = inputKeys.firstOrNull { it != origSizeInputName } ?: inputKeys.first()

        val outputKeys = session.outputInfo.keys
        val has4dMaskOut = session.outputInfo.values.any { info ->
            val ti = info.info as? TensorInfo
            ti != null && ti.shape.size == 4
        }
        mode = when {
            origSizeInputName != null ||
                (outputKeys.size >= 3 && outputKeys.any { it.equals("boxes", ignoreCase = true) }) -> DetectorMode.RT_DETR
            outputKeys.size >= 2 && (has4dMaskOut || outputKeys.any { it.equals("blk", ignoreCase = true) }) -> DetectorMode.CTD
            else -> DetectorMode.YOLO
        }

        val tensorInfo = session.inputInfo[inputName]?.info as? TensorInfo
        val shape = tensorInfo?.shape
        inputShapeStr = shape?.joinToString(prefix = "[", postfix = "]") ?: "[?]"
        val h = shape?.getOrNull(2)?.toInt() ?: defaultDynamicSize.toInt()
        inputSize = if (h > 0) h else defaultDynamicSize.toInt()
    }

    private fun buildOptions(target: BackendType): OrtSession.SessionOptions {
        return OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            setIntraOpNumThreads(4)
            enableProfiling(profilePrefix)
            try {
                setSymbolicDimensionValue("N", 1L)
                setSymbolicDimensionValue("batch", 1L)
                setSymbolicDimensionValue("batch_size", 1L)
                setSymbolicDimensionValue("height", defaultDynamicSize)
                setSymbolicDimensionValue("width", defaultDynamicSize)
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

    fun detectWindow(
        bitmap: Bitmap,
        confThreshold: Float = 0.35f
    ): Pair<List<DetectionBox>, Long> {
        val n = inputSize
        val pixels = IntArray(n * n)
        bitmap.getPixels(pixels, 0, n, 0, 0, n, n)

        val floatArray = FloatArray(3 * n * n)
        val planeSize = n * n
        for (i in 0 until planeSize) {
            val c = pixels[i]
            floatArray[i] = ((c ushr 16) and 0xFF) / 255f
            floatArray[planeSize + i] = ((c ushr 8) and 0xFF) / 255f
            floatArray[2 * planeSize + i] = (c and 0xFF) / 255f
        }

        val shape = longArrayOf(1, 3, n.toLong(), n.toLong())
        val t0 = System.nanoTime()
        val rawBoxes = if (mode == DetectorMode.RT_DETR) {
            val tensors = mutableMapOf<String, OnnxTensor>()
            try {
                tensors[inputName] = OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArray), shape)
                if (origSizeInputName != null) {
                    val sizes = longArrayOf(n.toLong(), n.toLong())
                    tensors[origSizeInputName] = OnnxTensor.createTensor(env, LongBuffer.wrap(sizes), longArrayOf(1L, 2L))
                }
                runWithFallback { s ->
                    s.run(tensors).use { results ->
                        parseRtDetrOutput(results, n.toFloat(), confThreshold)
                    }
                }
            } finally {
                tensors.values.forEach { it.close() }
            }
        } else {
            OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArray), shape).use { tensor ->
                val inputs = mapOf(inputName to tensor)
                runWithFallback { s ->
                    s.run(inputs).use { results ->
                        val bboxOut = findBboxOutput(results)
                        parseYoloOrCtdOutput(bboxOut, n.toFloat(), confThreshold)
                    }
                }
            }
        }
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        return rawBoxes to elapsedMs
    }

    private fun findBboxOutput(results: OrtSession.Result): Any? {
        val byBlk = results.get("blk").orElse(null)?.value
        if (byBlk != null) return byBlk
        for (i in 0 until results.size()) {
            val v = results[i].value
            if (v is Array<*> && v.firstOrNull() is Array<*>) {
                val inner = (v.firstOrNull() as? Array<*>)?.firstOrNull()
                if (inner is FloatArray) return v
            }
        }
        return if (results.size() > 0) results[0].value else null
    }

    private fun parseRtDetrOutput(
        results: OrtSession.Result,
        modelDim: Float,
        confThresh: Float
    ): List<DetectionBox> {
        val labelsVal = results.get("labels").orElse(null)?.value ?: if (results.size() > 0) results[0].value else null
        val boxesVal = results.get("boxes").orElse(null)?.value ?: if (results.size() > 1) results[1].value else null
        val scoresVal = results.get("scores").orElse(null)?.value ?: if (results.size() > 2) results[2].value else null

        val labels = flattenIntArray(labelsVal)
        val scores = flattenFloatArray(scoresVal)
        val boxes = extractBoxes2D(boxesVal)
        val count = min(scores.size, boxes.size)
        if (count == 0) return emptyList()

        val textBoxes = mutableListOf<DetectionBox>()
        val bubbleBoxes = mutableListOf<DetectionBox>()

        for (i in 0 until count) {
            val score = scores[i]
            if (score < confThresh) continue
            val b = boxes[i]
            if (b.size < 4) continue
            val scale = if (b[2] <= 1.5f && b[3] <= 1.5f) modelDim else 1f
            val x1 = (b[0] * scale).coerceIn(0f, modelDim)
            val y1 = (b[1] * scale).coerceIn(0f, modelDim)
            val x2 = (b[2] * scale).coerceIn(0f, modelDim)
            val y2 = (b[3] * scale).coerceIn(0f, modelDim)
            if (x2 - x1 < 4f || y2 - y1 < 4f) continue

            val cls = if (i < labels.size) labels[i] else 0
            val det = DetectionBox(x1, y1, x2, y2, score, cls)
            if (cls == 1 || cls == 2) {
                textBoxes.add(det)
            } else {
                bubbleBoxes.add(det)
            }
        }

        val keptText = nms(textBoxes, 0.45f)
        val keptBubbles = nms(bubbleBoxes, 0.45f)
        val finalBoxes = ArrayList<DetectionBox>(keptText.size + keptBubbles.size)
        finalBoxes.addAll(keptText)
        for (bub in keptBubbles) {
            val covered = keptText.any { txt ->
                val cx = (txt.x1 + txt.x2) * 0.5f
                val cy = (txt.y1 + txt.y2) * 0.5f
                val centerInside = cx in bub.x1..bub.x2 && cy in bub.y1..bub.y2
                centerInside || iou(bub, txt) > 0.15f
            }
            if (!covered) finalBoxes.add(bub)
        }
        return finalBoxes
    }

    private fun flattenIntArray(v: Any?): IntArray {
        return when (v) {
            is LongArray -> IntArray(v.size) { v[it].toInt() }
            is IntArray -> v
            is FloatArray -> IntArray(v.size) { v[it].toInt() }
            is Array<*> -> {
                val out = mutableListOf<Int>()
                fun walk(x: Any?) {
                    when (x) {
                        is LongArray -> x.forEach { out.add(it.toInt()) }
                        is IntArray -> x.forEach { out.add(it) }
                        is FloatArray -> x.forEach { out.add(it.toInt()) }
                        is Array<*> -> x.forEach { walk(it) }
                    }
                }
                walk(v)
                out.toIntArray()
            }
            else -> IntArray(0)
        }
    }

    private fun flattenFloatArray(v: Any?): FloatArray {
        return when (v) {
            is FloatArray -> v
            is Array<*> -> {
                val out = mutableListOf<Float>()
                fun walk(x: Any?) {
                    when (x) {
                        is FloatArray -> x.forEach { out.add(it) }
                        is Array<*> -> x.forEach { walk(it) }
                    }
                }
                walk(v)
                out.toFloatArray()
            }
            else -> FloatArray(0)
        }
    }

    @Suppress("UNCHECKED_CAST")
    private fun extractBoxes2D(v: Any?): Array<FloatArray> {
        return when (v) {
            is Array<*> -> {
                val first = v.firstOrNull()
                if (first is FloatArray) {
                    v as Array<FloatArray>
                } else if (first is Array<*>) {
                    (first as? Array<FloatArray>) ?: emptyArray()
                } else {
                    emptyArray()
                }
            }
            else -> emptyArray()
        }
    }

    private fun parseYoloOrCtdOutput(
        outVal: Any?,
        modelDim: Float,
        confThresh: Float
    ): List<DetectionBox> {
        @Suppress("UNCHECKED_CAST")
        val arr3 = outVal as? Array<Array<FloatArray>> ?: return emptyList()
        val matrix = arr3.firstOrNull() ?: return emptyList()
        if (matrix.isEmpty()) return emptyList()

        val rows = matrix.size
        val cols = matrix[0].size
        val candidates = mutableListOf<DetectionBox>()

        // 1. End-to-end NMS YOLO (e.g. YOLO26 [1, 300, 6] -> x1, y1, x2, y2, conf, cls)
        if (cols == 6 && rows in 7..1000) {
            for (r in 0 until rows) {
                val conf = matrix[r][4]
                if (conf < confThresh) continue
                val scale = if (matrix[r][2] <= 1.5f && matrix[r][3] <= 1.5f) modelDim else 1f
                candidates.add(
                    DetectionBox(
                        x1 = (matrix[r][0] * scale).coerceIn(0f, modelDim),
                        y1 = (matrix[r][1] * scale).coerceIn(0f, modelDim),
                        x2 = (matrix[r][2] * scale).coerceIn(0f, modelDim),
                        y2 = (matrix[r][3] * scale).coerceIn(0f, modelDim),
                        confidence = conf,
                        classId = matrix[r][5].toInt()
                    )
                )
            }
            return nms(candidates, 0.45f)
        }

        // 2. Comic Text Detector / YOLOv5 raw anchors [1, N(>1000), 6..64] -> cx, cy, w, h, obj_conf, cls_conf...
        if (mode == DetectorMode.CTD && cols in 6..64 && rows > 1000) {
            val numClasses = cols - 5
            for (r in 0 until rows) {
                val objConf = matrix[r][4]
                if (objConf < confThresh) continue
                var bestClsConf = 1f
                var bestCls = 0
                if (numClasses > 0) {
                    bestClsConf = 0f
                    for (cls in 0 until numClasses) {
                        val s = matrix[r][5 + cls]
                        if (s > bestClsConf) {
                            bestClsConf = s
                            bestCls = cls
                        }
                    }
                }
                val finalConf = objConf * bestClsConf
                if (finalConf < confThresh) continue

                val cx = matrix[r][0]
                val cy = matrix[r][1]
                val w = matrix[r][2]
                val h = matrix[r][3]
                val scale = if (cx <= 1.5f && w <= 1.5f) modelDim else 1f
                val x1 = ((cx - w / 2f) * scale).coerceIn(0f, modelDim)
                val y1 = ((cy - h / 2f) * scale).coerceIn(0f, modelDim)
                val x2 = ((cx + w / 2f) * scale).coerceIn(0f, modelDim)
                val y2 = ((cy + h / 2f) * scale).coerceIn(0f, modelDim)
                if (x2 - x1 < 4f || y2 - y1 < 4f) continue
                candidates.add(DetectionBox(x1, y1, x2, y2, finalConf, bestCls))
            }
            return nms(candidates, 0.45f)
        }

        // 3. YOLOv8/v11 [1, 4+C, N]
        if (rows in 5..64 && cols > rows) {
            val numClasses = rows - 4
            for (c in 0 until cols) {
                var bestConf = 0f
                var bestCls = 0
                for (cls in 0 until numClasses) {
                    val s = matrix[4 + cls][c]
                    if (s > bestConf) {
                        bestConf = s
                        bestCls = cls
                    }
                }
                if (bestConf < confThresh) continue

                val cx = matrix[0][c]
                val cy = matrix[1][c]
                val w = matrix[2][c]
                val h = matrix[3][c]
                val scale = if (cx <= 1.5f && w <= 1.5f) modelDim else 1f
                candidates.add(
                    DetectionBox(
                        x1 = ((cx - w / 2f) * scale).coerceIn(0f, modelDim),
                        y1 = ((cy - h / 2f) * scale).coerceIn(0f, modelDim),
                        x2 = ((cx + w / 2f) * scale).coerceIn(0f, modelDim),
                        y2 = ((cy + h / 2f) * scale).coerceIn(0f, modelDim),
                        confidence = bestConf,
                        classId = bestCls
                    )
                )
            }
            return nms(candidates, 0.45f)
        }

        // 4. Generic [1, N, 4+C] (non-CTD)
        if (cols in 5..64 && rows > cols) {
            val numClasses = cols - 4
            for (r in 0 until rows) {
                var bestConf = 0f
                var bestCls = 0
                for (cls in 0 until numClasses) {
                    val s = matrix[r][4 + cls]
                    if (s > bestConf) {
                        bestConf = s
                        bestCls = cls
                    }
                }
                if (bestConf < confThresh) continue

                val cx = matrix[r][0]
                val cy = matrix[r][1]
                val w = matrix[r][2]
                val h = matrix[r][3]
                val scale = if (cx <= 1.5f && w <= 1.5f) modelDim else 1f
                candidates.add(
                    DetectionBox(
                        x1 = ((cx - w / 2f) * scale).coerceIn(0f, modelDim),
                        y1 = ((cy - h / 2f) * scale).coerceIn(0f, modelDim),
                        x2 = ((cx + w / 2f) * scale).coerceIn(0f, modelDim),
                        y2 = ((cy + h / 2f) * scale).coerceIn(0f, modelDim),
                        confidence = bestConf,
                        classId = bestCls
                    )
                )
            }
            return nms(candidates, 0.45f)
        }

        return emptyList()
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
        fun nms(boxes: List<DetectionBox>, iouThresh: Float): List<DetectionBox> {
            val sorted = boxes.sortedByDescending { it.confidence }.toMutableList()
            val kept = mutableListOf<DetectionBox>()
            while (sorted.isNotEmpty()) {
                val best = sorted.removeAt(0)
                kept.add(best)
                sorted.removeAll { iou(best, it) > iouThresh }
            }
            return kept
        }

        private fun iou(a: DetectionBox, b: DetectionBox): Float {
            val ix1 = max(a.x1, b.x1)
            val iy1 = max(a.y1, b.y1)
            val ix2 = min(a.x2, b.x2)
            val iy2 = min(a.y2, b.y2)
            val iw = max(0f, ix2 - ix1)
            val ih = max(0f, iy2 - iy1)
            val inter = iw * ih
            if (inter <= 0f) return 0f
            val areaA = max(0f, a.x2 - a.x1) * max(0f, a.y2 - a.y1)
            val areaB = max(0f, b.x2 - b.x1) * max(0f, b.y2 - b.y1)
            return inter / max(1e-6f, areaA + areaB - inter)
        }
    }
}
