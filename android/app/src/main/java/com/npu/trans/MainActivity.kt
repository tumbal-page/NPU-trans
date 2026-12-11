package com.npu.trans

import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.lifecycle.lifecycleScope
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext
import java.io.File
import kotlin.math.max

class MainActivity : AppCompatActivity() {

    private lateinit var tvStatus: TextView
    private lateinit var btnBackend: Button
    private lateinit var rvStrip: RecyclerView

    private var stripReader: CbzStripReader? = null
    private var adapter: StripAdapter? = null
    private var modelFile: File? = null
    private var currentBackend = BackendType.NPU

    private val pickCbzLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        uri ?: return@registerForActivityResult
        loadCbz(uri)
    }

    private val pickModelLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        uri ?: return@registerForActivityResult
        loadModel(uri)
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)

        tvStatus = findViewById(R.id.tvStatus)
        btnBackend = findViewById(R.id.btnBackend)
        rvStrip = findViewById(R.id.rvStrip)
        rvStrip.layoutManager = LinearLayoutManager(this)

        findViewById<Button>(R.id.btnPickCbz).setOnClickListener {
            pickCbzLauncher.launch(arrayOf("*/*"))
        }

        findViewById<Button>(R.id.btnPickModel).setOnClickListener {
            pickModelLauncher.launch(arrayOf("*/*"))
        }

        btnBackend.setOnClickListener {
            currentBackend = when (currentBackend) {
                BackendType.NPU -> BackendType.GPU
                BackendType.GPU -> BackendType.CPU
                BackendType.CPU -> BackendType.NPU
            }
            btnBackend.text = currentBackend.label
        }

        findViewById<Button>(R.id.btnScan).setOnClickListener {
            runAutoScan()
        }

        val cachedModel = File(filesDir, "models/detector.onnx")
        if (cachedModel.exists()) {
            modelFile = cachedModel
            tvStatus.text = "Model siap: detector.onnx (${cachedModel.length() / 1024} KB). Pilih CBZ/ZIP."
        }
    }

    private fun loadCbz(uri: Uri) {
        tvStatus.text = "Membaca struktur CBZ/ZIP..."
        lifecycleScope.launch {
            try {
                val reader = withContext(Dispatchers.IO) {
                    val file = CbzStripReader.copyUriToCache(this@MainActivity, uri, "current.cbz")
                    CbzStripReader(file)
                }
                stripReader = reader
                adapter = StripAdapter(reader, lifecycleScope)
                rvStrip.adapter = adapter
                tvStatus.text = "Strip siap: ${reader.pages.size} hal (${reader.virtualWidth}x${reader.totalHeight}px)"
            } catch (t: Throwable) {
                tvStatus.text = "Gagal buka CBZ: ${t.message}"
            }
        }
    }

    private fun loadModel(uri: Uri) {
        tvStatus.text = "Menyalin model ONNX..."
        lifecycleScope.launch {
            try {
                val saved = withContext(Dispatchers.IO) {
                    val dir = File(filesDir, "models").apply { mkdirs() }
                    val out = File(dir, "detector.onnx")
                    contentResolver.openInputStream(uri)?.use { input ->
                        out.outputStream().use { output -> input.copyTo(output) }
                    }
                    out
                }
                modelFile = saved
                tvStatus.text = "Model tersimpan (${saved.length() / 1024} KB). Siap Scan."
            } catch (t: Throwable) {
                tvStatus.text = "Gagal salin model: ${t.message}"
            }
        }
    }

    private fun runAutoScan() {
        val reader = stripReader ?: run {
            tvStatus.text = "Pilih file .cbz/.zip dulu!"
            return
        }
        val model = modelFile ?: run {
            tvStatus.text = "Pilih model detector .onnx dulu!"
            return
        }

        tvStatus.text = "Memuat model di ${currentBackend.label}..."
        lifecycleScope.launch {
            try {
                val (finalBoxes, summary) = withContext(Dispatchers.IO) {
                    OnnxDetector(applicationContext, model.absolutePath, currentBackend).use { detector ->
                        val modelSize = detector.inputSize
                        val winSize = reader.virtualWidth
                        val step = max(1, (winSize * 0.75f).toInt())
                        val totalH = reader.totalHeight

                        val windowStarts = mutableListOf<Int>()
                        var y = 0
                        while (y < totalH) {
                            windowStarts.add(y)
                            if (y + winSize >= totalH) break
                            y += step
                        }

                        val collected = mutableListOf<DetectionBox>()
                        var totalInferMs = 0L

                        for ((idx, winTop) in windowStarts.withIndex()) {
                            val bmp = reader.renderWindow(winTop, winSize, modelSize)
                            val (winBoxes, ms) = detector.detectWindow(bmp)
                            bmp.recycle()
                            totalInferMs += ms

                            val isTopStrip = (winTop == 0)
                            val isBottomStrip = (winTop + winSize >= totalH)
                            val edgeMargin = modelSize * 0.02f

                            for (b in winBoxes) {
                                val cutTop = !isTopStrip && b.y1 < edgeMargin
                                val cutBottom = !isBottomStrip && b.y2 > (modelSize - edgeMargin)
                                if (cutTop || cutBottom) continue

                                val scale = winSize.toFloat() / modelSize.toFloat()
                                collected.add(
                                    DetectionBox(
                                        x1 = b.x1 * scale,
                                        y1 = winTop + b.y1 * scale,
                                        x2 = b.x2 * scale,
                                        y2 = winTop + b.y2 * scale,
                                        confidence = b.confidence,
                                        classId = b.classId
                                    )
                                )
                            }

                            withContext(Dispatchers.Main) {
                                tvStatus.text = "Scan ${idx + 1}/${windowStarts.size} (${detector.activeBackendLabel}, ${ms}ms)..."
                            }
                        }

                        val prof = detector.collectProfile()
                        val merged = OnnxDetector.nms(collected, 0.45f)
                        val avgMs = if (windowStarts.isNotEmpty()) totalInferMs / windowStarts.size else 0L

                        val epStatus = when {
                            currentBackend == BackendType.CPU -> "CPU (${prof.cpuNodes} node)"
                            prof.qnnNodes > 0 -> "${detector.activeBackendLabel} AKTIF (QNN ${prof.qnnTimePct}% waktu | QNN:${prof.qnnNodes} CPU:${prof.cpuNodes})"
                            else -> "${detector.activeBackendLabel} FALLBACK CPU! (QNN:0 CPU:${prof.cpuNodes} | so=${if (prof.qnnLibFound) "OK" else "MISSING"}${prof.initError?.let { " | $it" } ?: ""})"
                        }

                        val info = "$epStatus\nin=${detector.inputShapeStr} • ${windowStarts.size} win • avg ${avgMs}ms/win • ${merged.size} balon"
                        merged to info
                    }
                }

                adapter?.updateDetections(finalBoxes)
                tvStatus.text = summary
            } catch (t: Throwable) {
                tvStatus.text = "Scan error: ${t.message}"
            }
        }
    }
}
