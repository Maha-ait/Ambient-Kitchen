package `in`.offline.retailscanner

import android.app.Application
import androidx.room.Room
import `in`.offline.retailscanner.data.ScanDatabase
import `in`.offline.retailscanner.data.ScanRepository
import `in`.offline.retailscanner.network.LocalEndpoint
import `in`.offline.retailscanner.network.SocketOutbox
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.SupervisorJob
import okhttp3.OkHttpClient
import java.util.concurrent.TimeUnit

class ScannerApplication : Application() {
    val applicationScope = CoroutineScope(SupervisorJob() + Dispatchers.IO)
    lateinit var database: ScanDatabase
        private set
    lateinit var outbox: SocketOutbox
        private set
    lateinit var repository: ScanRepository
        private set
    private val preferences by lazy { getSharedPreferences("scanner", MODE_PRIVATE) }
    val endpoint: String get() = preferences.getString("endpoint", null) ?: ScannerConfig.DEFAULT_ENDPOINT

    override fun onCreate() {
        super.onCreate()
        database = Room.databaseBuilder(this, ScanDatabase::class.java, "retail-scans.db").build()
        val client = OkHttpClient.Builder()
            .connectTimeout(5, TimeUnit.SECONDS)
            .readTimeout(0, TimeUnit.MILLISECONDS)
            .pingInterval(15, TimeUnit.SECONDS)
            .proxy(java.net.Proxy.NO_PROXY) // Local IPs never use a configured HTTP proxy.
            .build()
        outbox = SocketOutbox(database.scans(), client, applicationScope, endpoint)
        repository = ScanRepository(database.scans(), outbox, applicationScope)
        outbox.start()
    }

    fun setEndpoint(value: String) {
        val validated = LocalEndpoint.validate(value)
        preferences.edit().putString("endpoint", validated).apply()
        outbox.setEndpoint(validated)
    }
}
