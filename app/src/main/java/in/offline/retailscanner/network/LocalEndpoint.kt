package `in`.offline.retailscanner.network

import java.net.URI

object LocalEndpoint {
    fun validate(value: String): String {
        val url = value.trim()
        val uri = runCatching { URI(url) }.getOrNull()
        require(uri != null && uri.scheme in listOf("ws", "wss")) { "Use ws:// or wss://" }
        require(uri.rawUserInfo == null && uri.rawQuery == null && uri.rawFragment == null) {
            "Credentials, query strings and fragments are not supported"
        }
        val parts = uri.host?.split('.')?.map { part ->
            require(part.isNotEmpty() && part.all { it in '0'..'9' } &&
                (part == "0" || !part.startsWith('0'))) { "Use a numeric local IPv4 address" }
            part.toIntOrNull() ?: -1
        }
        require(parts?.size == 4 && parts.all { it in 0..255 }) { "Use a numeric local IPv4 address" }
        require(parts[0] == 10 || parts[0] == 127 ||
            (parts[0] == 192 && parts[1] == 168) ||
            (parts[0] == 172 && parts[1] in 16..31)) { "Use a private LAN IPv4 address" }
        require(uri.port == -1 || uri.port in 1..65535) { "Invalid port" }
        return url
    }
}
