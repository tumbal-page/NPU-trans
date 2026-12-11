package com.npu.trans

enum class BackendType(val label: String) {
    NPU("NPU"),
    GPU("GPU"),
    CPU("CPU")
}

data class PageInfo(
    val index: Int,
    val entryName: String,
    val origWidth: Int,
    val origHeight: Int,
    val virtualWidth: Int,
    val virtualHeight: Int,
    val globalTopY: Int,
    val globalBottomY: Int
)

data class DetectionBox(
    val x1: Float,
    val y1: Float,
    val x2: Float,
    val y2: Float,
    val confidence: Float,
    val classId: Int,
    val text: String = ""
)
