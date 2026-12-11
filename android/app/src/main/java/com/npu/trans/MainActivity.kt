package com.npu.trans

import android.net.Uri
import android.os.Bundle
import android.widget.Button
import android.widget.TextView
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AlertDialog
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
    private var ocrModelFile: File? = null
    private var ocrDictFile: File? = null
    private var detectedBoxes: List<DetectionBox> = emptyList()
    private var currentBackend = BackendType.NPU

    private val pickCbzLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        uri ?: return@registerForActivityResult
        loadCbz(uri)
    }

    private val pickModelLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        uri ?: return@registerForActivityResult
        copyToModels(uri, "detector.onnx") { saved ->
            modelFile = saved
            tvStatus.text = "Detector siap (${saved.length() / 1024} KB)."
        }
    }

    private val pickOcrLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        uri ?: return@registerForActivityResult
        copyToModels(uri, "ocr.onnx") { saved ->
            ocrModelFile = saved
            tvStatus.text = "OCR model siap (${saved.length() / 1024} KB). Pilih OCR Dict jika belum."
        }
    }

    private val pickDictLauncher = registerForActivityResult(ActivityResultContracts.OpenDocument()) { uri: Uri? ->
        uri ?: return@registerForActivityResult
        copyToModels(uri, "ocr_dict.dat") { saved ->
            ocrDictFile = saved
            tvStatus.text = "OCR Dict siap (${saved.length() / 1024} KB)."
        }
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
        findViewById<Button>(R.id.btnPickOcr).setOnClickListener {
            pickOcrLauncher.launch(arrayOf("*/*"))
        }
        findViewById<Button>(R.id.btnPickDict).setOnClickListener {
            pickDictLauncher.launch(arrayOf("*/*"))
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
        findViewById<Button>(R.id.btnRunOcr).setOnClickListener {
            runOcrOnBoxes()
        }
        findViewById<Button>(R.id.btnShowTexts).setOnClickListener {
            showOcrDialog()
        }

        val dir = File(filesDir, "models")
        File(dir, "detector.onnx").takeIf { it.exists() }?.let { modelFile = it }
        File(dir, "ocr.onnx").takeIf { it.exists() }?.let { ocrModelFile = it }
        File(dir, "ocr_dict.dat").takeIf { it.exists() }?.let { ocrDictFile = it }

        val ready = buildList {
            modelFile?.let { add("Det:${it.length() / 1024}KB") }
            ocrModelFile?.let { add("OCR:${it.length() / 1024}KB") }
            ocrDictFile?.let { add("Dict:OK") }
        }
        if (ready.isNotEmpty()) {
            tvStatus.text = "Cache siap (${ready.joinToString(", ")}). Pilih CBZ/ZIP."
        }
    }

    private fun copyToModels(uri: Uri, destName: String, onDone: (File) -> Unit) {
        tvStatus.text = "Menyalin $destName..."
        lifecycleScope.launch {
            try {
                val saved = withContext(Dispatchers.IO) {
                    val dir = File(filesDir, "models").apply { mkdirs() }
                    val out = File(dir, destName)
                    contentResolver.openInputStream(uri)?.use { input ->
                        out.outputStream().use { output -> input.copyTo(output) }
                    }
                    out
                }
                onDone(saved)
            } catch (t: Throwable) {
                tvStatus.text = "Gagal salin $destName: ${t.message}"
            }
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
                detectedBoxes = emptyList()
                adapter = StripAdapter(reader, lifecycleScope)
                rvStrip.adapter = adapter
                tvStatus.text = "Strip siap: ${reader.pages.size} hal (${reader.virtualWidth}x${reader.totalHeight}px)"
            } catch (t: Throwable) {
                tvStatus.text = "Gagal buka CBZ: ${t.message}"
            }
        }
    }

    private fun runAutoScan() {
        val reader = stripReader ?: run {
            tvStatus.text = "Pilih file .cbz/.zip dulu!"
            return
        }
        val model = modelFile ?: run {
            tvStatus.text = "Pilih model Detector .onnx dulu!"
            return
        }

        tvStatus.text = "Memuat Detector di ${currentBackend.label}..."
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
                                tvStatus.text = "Scan ${idx + 1}/${windowStarts.size} (${detector.mode.label} • ${detector.activeBackendLabel}, ${ms}ms)..."
                            }
                        }

                        val prof = detector.collectProfile()
                        val merged = OnnxDetector.nms(collected, 0.45f)
                            .sortedWith(compareBy<DetectionBox> { (it.y1 / 120f).toInt() }.thenByDescending { it.x1 })
                        val avgMs = if (windowStarts.isNotEmpty()) totalInferMs / windowStarts.size else 0L

                        val epStatus = when {
                            currentBackend == BackendType.CPU -> "CPU (${prof.cpuNodes} node)"
                            prof.qnnNodes > 0 -> "${detector.activeBackendLabel} AKTIF (QNN ${prof.qnnTimePct}% | QNN:${prof.qnnNodes} CPU:${prof.cpuNodes})"
                            else -> "${detector.activeBackendLabel} FALLBACK CPU (QNN:0 CPU:${prof.cpuNodes})"
                        }

                        val info = "${detector.mode.label} • $epStatus\nin=${detector.inputShapeStr} • ${windowStarts.size} win • avg ${avgMs}ms/win • ${merged.size} balon"
                        merged to info
                    }
                }

                detectedBoxes = finalBoxes
                adapter?.updateDetections(finalBoxes)
                tvStatus.text = summary
            } catch (t: Throwable) {
                tvStatus.text = "Scan error: ${t.message}"
            }
        }
    }

    private fun runOcrOnBoxes() {
        val reader = stripReader ?: run {
            tvStatus.text = "Pilih CBZ & Scan balon dulu!"
            return
        }
        if (detectedBoxes.isEmpty()) {
            tvStatus.text = "Belum ada balon terdeteksi — tekan Scan dulu!"
            return
        }
        val ocrModel = ocrModelFile ?: run {
            tvStatus.text = "Pilih OCR ONNX dulu!"
            return
        }
        val ocrDict = ocrDictFile ?: run {
            tvStatus.text = "Pilih OCR Dict (.json / .txt / .yml) dulu!"
            return
        }

        tvStatus.text = "Memuat OCR model di ${currentBackend.label}..."
        lifecycleScope.launch {
            try {
                val (updated, summary) = withContext(Dispatchers.IO) {
                    OcrEngine(applicationContext, ocrModel.absolutePath, ocrDict.absolutePath, currentBackend).use { engine ->
                        val out = ArrayList<DetectionBox>(detectedBoxes.size)
                        var totalMs = 0L
                        var nonEmpty = 0

                        for ((idx, box) in detectedBoxes.withIndex()) {
                            val crop = reader.cropBox(box)
                            val (txt, ms) = if (crop != null) {
                                try {
                                    engine.recognize(crop)
                                } finally {
                                    crop.recycle()
                                }
                            } else {
                                "" to 0L
                            }
                            totalMs += ms
                            if (txt.isNotEmpty()) nonEmpty++
                            out.add(box.copy(text = txt))

                            if ((idx + 1) % 3 == 0 || idx == detectedBoxes.lastIndex) {
                                withContext(Dispatchers.Main) {
                                    tvStatus.text = "OCR ${idx + 1}/${detectedBoxes.size} (${engine.mode.label} • ${engine.activeBackendLabel} • ${ms}ms)..."
                                }
                            }
                        }

                        val prof = engine.collectProfile()
                        val avgMs = if (out.isNotEmpty()) totalMs / out.size else 0L
                        val epStatus = when {
                            currentBackend == BackendType.CPU -> "CPU (${prof.cpuNodes} node)"
                            prof.qnnNodes > 0 -> "${engine.activeBackendLabel} AKTIF (QNN ${prof.qnnTimePct}% | QNN:${prof.qnnNodes} CPU:${prof.cpuNodes})"
                            else -> "${engine.activeBackendLabel} FALLBACK CPU (QNN:0 CPU:${prof.cpuNodes})"
                        }
                        val info = "${engine.mode.label} • $epStatus\nin=${engine.inputShapeStr} • $nonEmpty/${out.size} balon • avg ${avgMs}ms/balon"
                        out to info
                    }
                }

                detectedBoxes = updated
                adapter?.updateDetections(updated)
                tvStatus.text = summary
            } catch (t: Throwable) {
                tvStatus.text = "OCR error: ${t.message}"
            }
        }
    }

    private fun showOcrDialog() {
        val withText = detectedBoxes.mapIndexedNotNull { idx, b ->
            if (b.text.isNotEmpty()) "#${idx + 1}: ${b.text}" else null
        }
        val body = if (withText.isEmpty()) {
            "Belum ada hasil OCR. Tekan Scan lalu Baca OCR dulu."
        } else {
            withText.joinToString("\n\n")
        }
        AlertDialog.Builder(this)
            .setTitle("Hasil OCR (${withText.size} balon)")
            .setMessage(body)
            .setPositiveButton("Tutup", null)
            .show()
    }
}
