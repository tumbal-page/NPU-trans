package com.npu.trans

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import ai.onnxruntime.TensorInfo
import android.graphics.Bitmap
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

class OnnxDetector(
    private val modelPath: String,
    private val backend: BackendType
) : AutoCloseable {

    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val session: OrtSession
    val inputName: String
    val inputSize: Int
    val activeBackendLabel: String

    init {
        val opts = OrtSession.SessionOptions().apply {
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

        var usedLabel = backend.label
        try {
            when (backend) {
                BackendType.NPU -> {
                    opts.addQnn(
                        mapOf(
                            "backend_path" to "libQnnHtp.so",
                            "htp_performance_mode" to "burst",
                            "enable_htp_fp16_precision" to "1",
                            "htp_graph_finalization_optimization_mode" to "3"
                        )
                    )
                }
                BackendType.GPU -> {
                    opts.addQnn(
                        mapOf(
                            "backend_path" to "libQnnGpu.so"
                        )
                    )
                }
                BackendType.CPU -> {
                    opts.setIntraOpNumThreads(4)
                }
            }
        } catch (t: Throwable) {
            usedLabel = "CPU(fallback)"
        }

        session = try {
            env.createSession(modelPath, opts)
        } catch (t: Throwable) {
            usedLabel = "CPU(fallback)"
            val fallbackOpts = OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(4)
            }
            env.createSession(modelPath, fallbackOpts)
        }

        activeBackendLabel = usedLabel
        val firstInput = session.inputInfo.entries.first()
        inputName = firstInput.key
        val tensorInfo = firstInput.value.info as? TensorInfo
        val shape = tensorInfo?.shape
        val h = shape?.getOrNull(2)?.toInt() ?: 640
        inputSize = if (h > 0) h else 640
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
        val rawBoxes = OnnxTensor.createTensor(env, FloatBuffer.wrap(floatArray), shape).use { tensor ->
            session.run(mapOf(inputName to tensor)).use { results ->
                val outVal = results[0].value
                parseYoloOutput(outVal, n.toFloat(), confThreshold)
            }
        }
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000L
        return rawBoxes to elapsedMs
    }

    private fun parseYoloOutput(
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

        if (cols == 6 && rows > 6) {
            for (r in 0 until rows) {
                val conf = matrix[r][4]
                if (conf < confThresh) continue
                val scale = if (matrix[r][2] <= 1.5f && matrix[r][3] <= 1.5f) modelDim else 1f
                candidates.add(
                    DetectionBox(
                        x1 = matrix[r][0] * scale,
                        y1 = matrix[r][1] * scale,
                        x2 = matrix[r][2] * scale,
                        y2 = matrix[r][3] * scale,
                        confidence = conf,
                        classId = matrix[r][5].toInt()
                    )
                )
            }
            return nms(candidates, 0.45f)
        }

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
                        x1 = (cx - w / 2f) * scale,
                        y1 = (cy - h / 2f) * scale,
                        x2 = (cx + w / 2f) * scale,
                        y2 = (cy + h / 2f) * scale,
                        confidence = bestConf,
                        classId = bestCls
                    )
                )
            }
            return nms(candidates, 0.45f)
        }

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
                        x1 = (cx - w / 2f) * scale,
                        y1 = (cy - h / 2f) * scale,
                        x2 = (cx + w / 2f) * scale,
                        y2 = (cy + h / 2f) * scale,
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
