@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
package app.sift.ui

import android.content.Context
import android.net.Uri
import android.util.LruCache
import android.util.Size
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext

object Thumbs {
    private val cache = LruCache<String, ImageBitmap>(250)
    suspend fun load(ctx: Context, uri: String): ImageBitmap? = cache.get(uri) ?: withContext(Dispatchers.IO) {
        try { ctx.contentResolver.loadThumbnail(Uri.parse(uri), Size(320, 320), null).asImageBitmap().also { cache.put(uri, it) } }
        catch (_: Exception) { null }
    }
}

@Composable
fun Thumb(uri: String, type: String, modifier: Modifier = Modifier) {
    val ctx = LocalContext.current
    val bmp by produceState<ImageBitmap?>(null, uri) { value = Thumbs.load(ctx, uri) }
    Box(modifier.background(Color(0xFF1E1E2A)), contentAlignment = Alignment.Center) {
        bmp?.let { Image(it, null, Modifier.fillMaxSize(), contentScale = ContentScale.Crop) }
            ?: Text(when (type) { "audio" -> "♪"; "video" -> "▶"; "doc" -> "📄"; else -> "" }, color = Color.Gray, fontSize = 22.sp)
        if (bmp != null && type != "image")
            Text(if (type == "video") "▶" else "♪", Modifier.align(Alignment.BottomStart).padding(4.dp), color = Color.White, fontSize = 12.sp)
    }
}

@Composable
fun TextDialog(title: String, initial: String, onDone: (String) -> Unit, onDismiss: () -> Unit) {
    var v by remember { mutableStateOf(initial) }
    AlertDialog(onDismissRequest = onDismiss, title = { Text(title) },
        text = { OutlinedTextField(v, { v = it }, singleLine = true) },
        confirmButton = { TextButton(onClick = { onDone(v.trim()) }) { Text("OK") } },
        dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } })
}

@Composable
fun FolderPickerDialog(folders: List<String>, onPick: (String) -> Unit, onDismiss: () -> Unit, heading: String = "Move to…") {
    var creating by remember { mutableStateOf(false) }
    if (creating) { TextDialog("New folder", "", onPick, onDismiss); return }
    AlertDialog(onDismissRequest = onDismiss, title = { Text(heading) },
        text = {
            LazyColumn {
                item { TextButton(onClick = { creating = true }) { Text("＋ New folder") } }
                items(folders) { f -> Text(f, Modifier.fillMaxWidth().clickable { onPick(f) }.padding(vertical = 12.dp)) }
            }
        },
        confirmButton = {}, dismissButton = { TextButton(onClick = onDismiss) { Text("Cancel") } })
}
