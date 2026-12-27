package `in`.offline.retailscanner.ui

import android.content.res.Configuration
import android.os.Bundle
import android.util.Log
import android.view.View
import android.view.ViewGroup
import android.widget.BaseAdapter
import android.widget.Button
import android.widget.ListView
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import `in`.offline.retailscanner.R
import `in`.offline.retailscanner.ScannerApplication
import `in`.offline.retailscanner.data.ScannedItem
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Job
import kotlinx.coroutines.flow.catch
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch
import org.json.JSONObject
import java.text.DateFormat
import java.util.Date
import java.util.Locale

/** Reads the same Room database as the scanner; no copy, network or schema change. */
class SavedScansActivity : ComponentActivity() {
    private data class Cursor(val timestamp: Long, val id: String)
    private val dao get() = (application as ScannerApplication).database.scans()
    private val dateFormat = DateFormat.getDateTimeInstance(DateFormat.MEDIUM, DateFormat.MEDIUM)
    private val previous = mutableListOf<Cursor?>()
    private var before: Cursor? = null
    private var rows: List<ScannedItem> = emptyList()
    private var expandedId: String? = null
    private var pageJob: Job? = null
    private lateinit var list: ListView
    private lateinit var empty: TextView
    private lateinit var pageLabel: TextView
    private lateinit var newer: Button
    private lateinit var older: Button
    private lateinit var retry: Button

    private val adapter = object : BaseAdapter() {
        override fun getCount() = rows.size
        override fun getItem(position: Int) = rows[position]
        override fun getItemId(position: Int) = position.toLong()
        override fun getView(position: Int, convertView: View?, parent: ViewGroup): View {
            val view = convertView ?: layoutInflater.inflate(R.layout.row_saved_scan, parent, false)
            val scan = getItem(position)
            val label = if (scan.itemType == "AI") scan.primaryLabel.replace('_', ' ')
                .replaceFirstChar { it.titlecase(Locale.getDefault()) } else scan.primaryLabel
            view.findViewById<TextView>(R.id.scan_label).text = label
            val kind = if (scan.itemType == "AI") getString(R.string.history_produce, scan.confidence.toInt())
                else getString(R.string.history_barcode)
            val delivery = if (scan.deliveredAt == null) getString(R.string.history_pending)
                else getString(R.string.history_delivered)
            view.findViewById<TextView>(R.id.scan_summary).text = getString(R.string.history_row_summary,
                kind, dateFormat.format(Date(scan.timestamp)), delivery)
            view.findViewById<TextView>(R.id.scan_details).apply {
                visibility = if (scan.id == expandedId) View.VISIBLE else View.GONE
                if (visibility == View.VISIBLE) {
                    val payload = try { JSONObject(scan.payloadJson).toString(2) }
                        catch (_: org.json.JSONException) { scan.payloadJson }
                    text = getString(R.string.history_details, scan.id,
                        dateFormat.format(Date(scan.timestamp)), scan.deliveredAt?.let {
                            dateFormat.format(Date(it))
                        } ?: getString(R.string.history_pending), payload)
                }
            }
            view.findViewById<Button>(R.id.scan_disclosure).apply {
                val expanded = scan.id == expandedId
                setText(if (expanded) R.string.history_hide_details else R.string.history_show_details)
                contentDescription = getString(if (expanded) R.string.history_hide_details_for
                    else R.string.history_show_details_for, label)
                ViewCompat.setStateDescription(this, getString(if (expanded) R.string.history_expanded
                    else R.string.history_collapsed))
                setOnClickListener { toggleDetails(scan.id) }
            }
            return view
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_saved_scans)
        ViewCompat.setAccessibilityHeading(findViewById(R.id.history_title), true)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.history_root)) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        val ids = savedInstanceState?.getStringArrayList("cursor_ids")
        val times = savedInstanceState?.getLongArray("cursor_times")
        if (ids != null && times != null && ids.size == times.size && ids.isNotEmpty()) {
            val cursors = ids.mapIndexed { index, id ->
                // Scan IDs are generated nonempty UUIDs; empty denotes the newest page.
                if (id.isEmpty()) null else Cursor(times[index], id)
            }
            previous.addAll(cursors.dropLast(1))
            before = cursors.last()
        }
        expandedId = savedInstanceState?.getString("expanded_id")
        list = findViewById(R.id.history_list)
        empty = findViewById(R.id.history_empty)
        pageLabel = findViewById(R.id.history_page)
        newer = findViewById(R.id.history_newer)
        older = findViewById(R.id.history_older)
        retry = findViewById(R.id.history_retry)
        list.emptyView = empty
        list.itemsCanFocus = true
        list.adapter = adapter
        list.setOnItemClickListener { _, _, position, _ ->
            rows.getOrNull(position)?.let { toggleDetails(it.id) }
        }
        findViewById<Button>(R.id.history_back).setOnClickListener { finish() }
        findViewById<TextView>(R.id.history_storage).setText(R.string.history_storage)
        if (resources.configuration.orientation == Configuration.ORIENTATION_LANDSCAPE) {
            findViewById<View>(R.id.history_hint).visibility = View.GONE
            findViewById<View>(R.id.history_storage).visibility = View.GONE
            val padding = (8 * resources.displayMetrics.density).toInt()
            findViewById<View>(R.id.history_header).setPadding(padding, padding, padding, padding)
        }
        newer.setOnClickListener {
            if (previous.isNotEmpty()) {
                before = previous.removeAt(previous.lastIndex)
                expandedId = null
                loadPage()
            }
        }
        older.setOnClickListener {
            rows.lastOrNull()?.let {
                previous.add(before)
                before = Cursor(it.timestamp, it.id)
                expandedId = null
                loadPage()
            }
        }
        retry.setOnClickListener { loadPage() }
        loadPage()
    }

    private fun toggleDetails(id: String) {
        expandedId = if (expandedId == id) null else id
        adapter.notifyDataSetChanged()
    }

    private fun loadPage() {
        pageJob?.cancel()
        newer.isEnabled = false
        older.isEnabled = false
        retry.visibility = View.GONE
        rows = emptyList()
        adapter.notifyDataSetChanged()
        empty.setText(R.string.history_loading)
        val cursor = before
        var resetScroll = true
        pageJob = lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                combine(dao.observeHistoryPage(cursor?.timestamp, cursor?.id, PAGE_SIZE + 1),
                    dao.observeTotalCount()) { page, count -> page to count }
                    .catch { error ->
                        if (error is CancellationException) throw error
                        Log.e("SavedScans", "Could not read scan history", error)
                        empty.setText(R.string.history_failed)
                        retry.visibility = View.VISIBLE
                    }.collect { (page, count) ->
                        rows = page.take(PAGE_SIZE)
                        adapter.notifyDataSetChanged()
                        empty.setText(R.string.history_empty)
                        pageLabel.text = getString(R.string.history_page, previous.size + 1, count)
                        newer.isEnabled = previous.isNotEmpty()
                        older.isEnabled = page.size > PAGE_SIZE
                        if (resetScroll) { list.setSelection(0); resetScroll = false }
                    }
            }
        }
    }

    override fun onSaveInstanceState(outState: Bundle) {
        val cursors = previous + listOf(before)
        outState.putStringArrayList("cursor_ids", ArrayList(cursors.map { it?.id.orEmpty() }))
        outState.putLongArray("cursor_times", cursors.map { it?.timestamp ?: 0L }.toLongArray())
        outState.putString("expanded_id", expandedId)
        super.onSaveInstanceState(outState)
    }

    companion object { private const val PAGE_SIZE = 100 }
}
