package `in`.offline.retailscanner.ui

import android.Manifest
import android.app.AlertDialog
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.os.Bundle
import android.provider.Settings
import android.util.Size
import android.view.Surface
import android.view.View
import android.widget.Button
import android.widget.EditText
import android.widget.TextView
import androidx.activity.ComponentActivity
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.UseCaseGroup
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.doOnLayout
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.lifecycleScope
import androidx.lifecycle.repeatOnLifecycle
import `in`.offline.retailscanner.R
import `in`.offline.retailscanner.ScannerApplication
import `in`.offline.retailscanner.ScannerConfig
import `in`.offline.retailscanner.vision.ReticleGeometry
import `in`.offline.retailscanner.vision.ScannerAnalyzer
import kotlinx.coroutines.flow.combine
import kotlinx.coroutines.launch

class MainActivity : ComponentActivity() {
    private val app get() = application as ScannerApplication
    private lateinit var previewView: PreviewView
    private lateinit var status: TextView
    private lateinit var permissionButton: Button
    private var analyzer: ScannerAnalyzer? = null
    private var provider: ProcessCameraProvider? = null
    private var analysis: ImageAnalysis? = null
    private var starting = false
    private var permissionRequested = false
    private val permission = registerForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        if (granted) startCamera() else showPermission()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        permissionRequested = savedInstanceState?.getBoolean("permissionRequested") ?: false
        setContentView(R.layout.activity_main)
        ViewCompat.setOnApplyWindowInsetsListener(findViewById(R.id.root)) { view, insets ->
            val bars = insets.getInsets(WindowInsetsCompat.Type.systemBars())
            view.setPadding(bars.left, bars.top, bars.right, bars.bottom)
            insets
        }
        previewView = findViewById(R.id.preview)
        // SurfaceView-backed preview where supported; the CPU analysis never renders the preview.
        previewView.implementationMode = PreviewView.ImplementationMode.PERFORMANCE
        previewView.scaleType = PreviewView.ScaleType.FILL_CENTER
        status = findViewById(R.id.status)
        permissionButton = findViewById(R.id.permission)
        permissionButton.setOnClickListener {
            if (hasCameraPermission()) {
                permissionButton.visibility = View.GONE
                startCamera()
            } else if (permissionRequested && !shouldShowRequestPermissionRationale(Manifest.permission.CAMERA)) {
                startActivity(Intent(Settings.ACTION_APPLICATION_DETAILS_SETTINGS, Uri.parse("package:$packageName")))
            } else requestCameraPermission()
        }
        findViewById<Button>(R.id.dashboard).setOnClickListener { editEndpoint() }
        findViewById<Button>(R.id.saved_scans).setOnClickListener {
            startActivity(Intent(this, SavedScansActivity::class.java))
        }
        previewView.addOnLayoutChangeListener { _, _, _, _, _, _, _, _, _ ->
            if (hasCameraPermission()) startCamera(rebind = true)
        }
        val connection = findViewById<TextView>(R.id.connection)
        val result = findViewById<TextView>(R.id.result)
        lifecycleScope.launch {
            repeatOnLifecycle(Lifecycle.State.STARTED) {
                launch {
                    combine(app.outbox.status, app.database.scans().observePendingCount()) { state, count ->
                        "$state · $count awaiting delivery"
                    }.collect { connection.text = it }
                }
                launch {
                    app.database.scans().observeLatest().collect { scan ->
                        result.text = scan?.let { "${it.primaryLabel} · ${it.confidence.toInt()}% · saved" }
                            ?: getString(R.string.waiting)
                    }
                }
            }
        }
        previewView.doOnLayout {
            if (hasCameraPermission()) startCamera() else if (!permissionRequested) requestCameraPermission() else showPermission()
        }
    }

    override fun onResume() {
        super.onResume()
        if (::previewView.isInitialized && previewView.width > 0 && hasCameraPermission()) {
            permissionButton.visibility = View.GONE
            startCamera()
        }
    }

    private fun hasCameraPermission() = ContextCompat.checkSelfPermission(this, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
    private fun requestCameraPermission() { permissionRequested = true; permission.launch(Manifest.permission.CAMERA) }
    private fun showPermission() { permissionButton.setText(R.string.camera_permission); permissionButton.visibility = View.VISIBLE }

    private fun startCamera(rebind: Boolean = false) {
        if (isDestroyed || starting || previewView.width == 0 || !hasCameraPermission()) return
        if (analyzer != null) {
            if (rebind && provider != null) bindCamera()
            return
        }
        starting = true
        val scanner = ScannerAnalyzer(app.repository) { text ->
            runOnUiThread { if (!isDestroyed) status.text = text }
        }
        analyzer = scanner
        lifecycleScope.launch {
            try {
                scanner.initialize(assets)
                val future = ProcessCameraProvider.getInstance(this@MainActivity)
                future.addListener({
                    starting = false
                    if (!isDestroyed) {
                        try { provider = future.get(); bindCamera() }
                        catch (_: Exception) { cameraFailure() }
                    }
                }, ContextCompat.getMainExecutor(this@MainActivity))
            } catch (cancelled: kotlinx.coroutines.CancellationException) { throw cancelled }
            catch (_: Exception) { starting = false; cameraFailure() }
        }
    }

    private fun bindCamera() {
        val scanner = analyzer ?: return
        val cameraProvider = provider ?: return
        val viewport = previewView.viewPort ?: return
        scanner.geometry = ReticleGeometry(previewView.width, previewView.height, ScannerConfig.RETICLE_FRACTION)
        val rotation = previewView.display?.rotation ?: Surface.ROTATION_0
        val preview = Preview.Builder().setTargetRotation(rotation).build().also {
            it.setSurfaceProvider(previewView.surfaceProvider)
        }
        val imageAnalysis = ImageAnalysis.Builder()
            .setTargetRotation(rotation)
            .setResolutionSelector(ResolutionSelector.Builder().setResolutionStrategy(
                ResolutionStrategy(Size(640, 480), ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER)
            ).build())
            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
            .build()
        imageAnalysis.setAnalyzer(scanner.analysisExecutor, scanner)
        analysis?.clearAnalyzer()
        cameraProvider.unbindAll()
        try {
            // Shared ViewPort makes image.cropRect correspond to exactly the visible PreviewView.
            cameraProvider.bindToLifecycle(this, CameraSelector.DEFAULT_BACK_CAMERA,
                UseCaseGroup.Builder().setViewPort(viewport).addUseCase(preview).addUseCase(imageAnalysis).build())
            analysis = imageAnalysis
            permissionButton.visibility = View.GONE
        } catch (_: Exception) {
            imageAnalysis.clearAnalyzer()
            cameraFailure()
        }
    }

    private fun cameraFailure() {
        status.setText(R.string.camera_unavailable)
        permissionButton.setText(R.string.retry_camera)
        permissionButton.visibility = View.VISIBLE
        val old = analyzer
        analyzer = null
        analysis?.clearAnalyzer()
        analysis = null
        provider?.unbindAll()
        if (old != null) app.applicationScope.launch { old.close() }
    }

    private fun editEndpoint() {
        val input = EditText(this).apply {
            setSingleLine(true)
            setText(app.endpoint)
            hint = getString(R.string.dashboard_hint)
            inputType = android.text.InputType.TYPE_CLASS_TEXT or android.text.InputType.TYPE_TEXT_VARIATION_URI
            setPadding(24, 16, 24, 16)
        }
        val dialog = AlertDialog.Builder(this).setTitle(R.string.dashboard).setView(input)
            .setPositiveButton(R.string.save, null).setNegativeButton(R.string.cancel, null).create()
        dialog.setOnShowListener {
            dialog.getButton(AlertDialog.BUTTON_POSITIVE).setOnClickListener {
                try { app.setEndpoint(input.text.toString()); dialog.dismiss() }
                catch (error: IllegalArgumentException) { input.error = error.message }
            }
        }
        dialog.show()
    }

    override fun onSaveInstanceState(outState: Bundle) {
        outState.putBoolean("permissionRequested", permissionRequested)
        super.onSaveInstanceState(outState)
    }

    override fun onDestroy() {
        analysis?.clearAnalyzer()
        provider?.unbindAll()
        val old = analyzer
        analyzer = null
        if (old != null) app.applicationScope.launch { old.close() }
        super.onDestroy()
    }
}
