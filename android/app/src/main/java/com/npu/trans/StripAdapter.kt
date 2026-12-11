package com.npu.trans

import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.util.AttributeSet
import android.view.ViewGroup
import androidx.appcompat.widget.AppCompatImageView
import androidx.recyclerview.widget.RecyclerView
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class StripPageView @JvmOverloads constructor(
    context: Context,
    attrs: AttributeSet? = null
) : AppCompatImageView(context, attrs) {

    private var pageInfo: PageInfo? = null
    private var boxes: List<DetectionBox> = emptyList()

    private val boxPaint = Paint().apply {
        color = Color.parseColor("#00E676")
        style = Paint.Style.STROKE
        strokeWidth = 5f
        isAntiAlias = true
    }

    private val bgPaint = Paint().apply {
        color = Color.argb(200, 13, 17, 23)
        style = Paint.Style.FILL
    }

    private val textPaint = Paint().apply {
        color = Color.parseColor("#E6EDF3")
        textSize = 26f
        isAntiAlias = true
    }

    fun setOverlayData(page: PageInfo, pageBoxes: List<DetectionBox>) {
        this.pageInfo = page
        this.boxes = pageBoxes
        invalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        val page = pageInfo ?: return
        if (boxes.isEmpty() || width == 0 || height == 0) return

        val sx = width.toFloat() / page.virtualWidth.toFloat()
        val sy = height.toFloat() / page.virtualHeight.toFloat()

        for (b in boxes) {
            val l = b.x1 * sx
            val t = (b.y1 - page.globalTopY) * sy
            val r = b.x2 * sx
            val bt = (b.y2 - page.globalTopY) * sy
            canvas.drawRect(l, t, r, bt, boxPaint)

            val label = if (b.text.isNotEmpty()) {
                if (b.text.length > 18) b.text.take(18) + "…" else b.text
            } else {
                "${(b.confidence * 100).toInt()}%"
            }
            val tw = textPaint.measureText(label)
            val topY = (t - 32f).coerceAtLeast(0f)
            canvas.drawRect(l, topY, (l + tw + 12f).coerceAtMost(width.toFloat()), topY + 32f, bgPaint)
            canvas.drawText(label, l + 6f, topY + 24f, textPaint)
        }
    }
}

class StripAdapter(
    private val reader: CbzStripReader,
    private val scope: CoroutineScope
) : RecyclerView.Adapter<StripAdapter.PageHolder>() {

    private var allBoxes: List<DetectionBox> = emptyList()

    fun updateDetections(boxes: List<DetectionBox>) {
        allBoxes = boxes
        notifyDataSetChanged()
    }

    class PageHolder(val imageView: StripPageView) : RecyclerView.ViewHolder(imageView) {
        var loadJob: Job? = null
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): PageHolder {
        val iv = StripPageView(parent.context).apply {
            layoutParams = ViewGroup.LayoutParams(
                ViewGroup.LayoutParams.MATCH_PARENT,
                ViewGroup.LayoutParams.WRAP_CONTENT
            )
            scaleType = android.widget.ImageView.ScaleType.FIT_XY
            adjustViewBounds = true
        }
        return PageHolder(iv)
    }

    override fun getItemCount(): Int = reader.pages.size

    override fun onBindViewHolder(holder: PageHolder, position: Int) {
        val page = reader.pages[position]
        holder.loadJob?.cancel()
        holder.imageView.setImageBitmap(null)

        val screenW = holder.imageView.resources.displayMetrics.widthPixels
        val targetH = (page.virtualHeight.toFloat() * screenW / page.virtualWidth.toFloat()).toInt()
        holder.imageView.layoutParams = ViewGroup.LayoutParams(
            ViewGroup.LayoutParams.MATCH_PARENT,
            targetH.coerceAtLeast(1)
        )

        val pageBoxes = allBoxes.filter {
            it.y2 >= page.globalTopY && it.y1 <= page.globalBottomY
        }
        holder.imageView.setOverlayData(page, pageBoxes)

        holder.loadJob = scope.launch {
            val bmp: Bitmap? = withContext(Dispatchers.IO) {
                reader.decodePageForDisplay(page, screenW)
            }
            if (bmp != null) {
                holder.imageView.setImageBitmap(bmp)
            }
        }
    }
}
