package com.npu.trans

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect
import android.net.Uri
import java.io.File
import java.io.FileOutputStream
import java.util.zip.ZipFile
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class CbzStripReader(private val archiveFile: File) {

    val pages: List<PageInfo>
    val virtualWidth: Int
    val totalHeight: Int

    init {
        val imageExts = setOf("jpg", "jpeg", "png", "webp", "bmp")
        val rawEntries = mutableListOf<String>()

        ZipFile(archiveFile).use { zip ->
            val entries = zip.entries()
            while (entries.hasMoreElements()) {
                val entry = entries.nextElement()
                if (!entry.isDirectory) {
                    val ext = entry.name.substringAfterLast('.', "").lowercase()
                    if (ext in imageExts && !entry.name.startsWith("__MACOSX")) {
                        rawEntries.add(entry.name)
                    }
                }
            }
        }

        rawEntries.sortWith(NaturalOrderComparator)

        val dims = mutableListOf<Triple<String, Int, Int>>()
        ZipFile(archiveFile).use { zip ->
            val opts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
            for (name in rawEntries) {
                val entry = zip.getEntry(name) ?: continue
                zip.getInputStream(entry).use { stream ->
                    BitmapFactory.decodeStream(stream, null, opts)
                }
                if (opts.outWidth > 0 && opts.outHeight > 0) {
                    dims.add(Triple(name, opts.outWidth, opts.outHeight))
                }
            }
        }

        virtualWidth = dims.firstOrNull()?.second ?: 1080
        var cursorY = 0
        val built = mutableListOf<PageInfo>()
        dims.forEachIndexed { idx, (name, w, h) ->
            val scaledH = max(1, (h.toFloat() * virtualWidth / w.toFloat()).roundToInt())
            built.add(
                PageInfo(
                    index = idx,
                    entryName = name,
                    origWidth = w,
                    origHeight = h,
                    virtualWidth = virtualWidth,
                    virtualHeight = scaledH,
                    globalTopY = cursorY,
                    globalBottomY = cursorY + scaledH
                )
            )
            cursorY += scaledH
        }
        pages = built
        totalHeight = cursorY
    }

    fun decodePageForDisplay(page: PageInfo, targetWidth: Int): Bitmap? {
        return ZipFile(archiveFile).use { zip ->
            val entry = zip.getEntry(page.entryName) ?: return@use null
            val sample = calculateInSampleSize(page.origWidth, targetWidth)
            val opts = BitmapFactory.Options().apply {
                inSampleSize = sample
                inPreferredConfig = Bitmap.Config.RGB_565
            }
            zip.getInputStream(entry).use { stream ->
                BitmapFactory.decodeStream(stream, null, opts)
            }
        }
    }

    fun renderWindow(winTopY: Int, winSize: Int, outSize: Int): Bitmap {
        val out = Bitmap.createBitmap(outSize, outSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.WHITE)

        val winBottomY = winTopY + winSize
        val scale = outSize.toFloat() / winSize.toFloat()

        ZipFile(archiveFile).use { zip ->
            for (page in pages) {
                if (page.globalBottomY <= winTopY || page.globalTopY >= winBottomY) continue

                val entry = zip.getEntry(page.entryName) ?: continue
                val sample = calculateInSampleSize(page.origWidth, outSize)
                val opts = BitmapFactory.Options().apply {
                    inSampleSize = sample
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                }
                val bmp = zip.getInputStream(entry).use { BitmapFactory.decodeStream(it, null, opts) }
                    ?: continue

                val intersectTop = max(winTopY, page.globalTopY)
                val intersectBottom = min(winBottomY, page.globalBottomY)

                val pageRelTop = (intersectTop - page.globalTopY).toFloat() / page.virtualHeight
                val pageRelBottom = (intersectBottom - page.globalTopY).toFloat() / page.virtualHeight

                val srcRect = Rect(
                    0,
                    (pageRelTop * bmp.height).roundToInt().coerceIn(0, bmp.height),
                    bmp.width,
                    (pageRelBottom * bmp.height).roundToInt().coerceIn(0, bmp.height)
                )

                val dstTop = ((intersectTop - winTopY) * scale).roundToInt()
                val dstBottom = ((intersectBottom - winTopY) * scale).roundToInt()
                val dstRect = Rect(0, dstTop, outSize, dstBottom)

                canvas.drawBitmap(bmp, srcRect, dstRect, null)
                bmp.recycle()
            }
        }
        return out
    }

    fun cropBox(box: DetectionBox, padRatio: Float = 0.04f): Bitmap? {
        val bw = max(1f, box.x2 - box.x1)
        val bh = max(1f, box.y2 - box.y1)
        val padX = bw * padRatio
        val padY = bh * padRatio

        val left = (box.x1 - padX).roundToInt().coerceIn(0, virtualWidth - 1)
        val right = (box.x2 + padX).roundToInt().coerceIn(left + 1, virtualWidth)
        val top = (box.y1 - padY).roundToInt().coerceIn(0, max(0, totalHeight - 1))
        val bottom = (box.y2 + padY).roundToInt().coerceIn(top + 1, max(1, totalHeight))

        val outW = max(1, right - left)
        val outH = max(1, bottom - top)
        val out = Bitmap.createBitmap(outW, outH, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(out)
        canvas.drawColor(Color.WHITE)

        ZipFile(archiveFile).use { zip ->
            for (page in pages) {
                if (page.globalBottomY <= top || page.globalTopY >= bottom) continue
                val entry = zip.getEntry(page.entryName) ?: continue
                val opts = BitmapFactory.Options().apply {
                    inSampleSize = 1
                    inPreferredConfig = Bitmap.Config.ARGB_8888
                }
                val bmp = zip.getInputStream(entry).use { BitmapFactory.decodeStream(it, null, opts) }
                    ?: continue

                val intersectTop = max(top, page.globalTopY)
                val intersectBottom = min(bottom, page.globalBottomY)

                val relL = left.toFloat() / virtualWidth
                val relR = right.toFloat() / virtualWidth
                val relT = (intersectTop - page.globalTopY).toFloat() / page.virtualHeight
                val relB = (intersectBottom - page.globalTopY).toFloat() / page.virtualHeight

                val srcRect = Rect(
                    (relL * bmp.width).roundToInt().coerceIn(0, bmp.width),
                    (relT * bmp.height).roundToInt().coerceIn(0, bmp.height),
                    (relR * bmp.width).roundToInt().coerceIn(0, bmp.width),
                    (relB * bmp.height).roundToInt().coerceIn(0, bmp.height)
                )
                val dstRect = Rect(0, intersectTop - top, outW, intersectBottom - top)
                canvas.drawBitmap(bmp, srcRect, dstRect, null)
                bmp.recycle()
            }
        }
        return out
    }

    private fun calculateInSampleSize(origWidth: Int, reqWidth: Int): Int {
        var inSampleSize = 1
        while (origWidth / (inSampleSize * 2) >= reqWidth) {
            inSampleSize *= 2
        }
        return inSampleSize
    }

    companion object {
        fun copyUriToCache(context: Context, uri: Uri, destName: String): File {
            val dir = File(context.cacheDir, "inputs").apply { mkdirs() }
            val outFile = File(dir, destName)
            context.contentResolver.openInputStream(uri)?.use { input ->
                FileOutputStream(outFile).use { output ->
                    input.copyTo(output)
                }
            } ?: error("Gagal membaca file dari URI")
            return outFile
        }
    }
}

private object NaturalOrderComparator : Comparator<String> {
    private val chunkRegex = Regex("(\\d+|\\D+)")
    override fun compare(a: String, b: String): Int {
        val ca = chunkRegex.findAll(a.lowercase()).map { it.value }.toList()
        val cb = chunkRegex.findAll(b.lowercase()).map { it.value }.toList()
        val n = min(ca.size, cb.size)
        for (i in 0 until n) {
            val pa = ca[i]
            val pb = cb[i]
            val na = pa.toLongOrNull()
            val nb = pb.toLongOrNull()
            val cmp = if (na != null && nb != null) na.compareTo(nb) else pa.compareTo(pb)
            if (cmp != 0) return cmp
        }
        return ca.size.compareTo(cb.size)
    }
}
