@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
package app.sift.ui

import android.content.Context
import android.content.Intent
import android.media.MediaPlayer
import android.net.Uri
import android.widget.MediaController
import android.widget.VideoView
import androidx.activity.compose.BackHandler
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.clickable
import androidx.compose.ui.text.font.FontWeight
import app.sift.ai.TagCodec
import app.sift.ai.TagGroups
import app.sift.data.AppDb
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.gestures.detectTransformGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import app.sift.data.ItemOps
import app.sift.data.ItemRow
import app.sift.extract.Extractors
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

@Composable
fun Viewer(item: ItemRow, folders: List<String>, siblings: List<ItemRow>, onNavigate: (ItemRow) -> Unit, onClose: () -> Unit, onChanged: () -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var dialog by remember { mutableStateOf("") }
    BackHandler(onBack = onClose)
    val uri = Uri.parse(item.uri)

    Column(Modifier.fillMaxSize().background(Color.Black)) {
        Row(Modifier.fillMaxWidth().padding(4.dp), verticalAlignment = Alignment.CenterVertically) {
            TextButton(onClick = onClose) { Text("← Back") }
            Text(item.name, color = Color.White, maxLines = 1, modifier = Modifier.weight(1f))
        }
        Box(Modifier.weight(1f).fillMaxWidth(), contentAlignment = Alignment.Center) {
            when (item.type) {
                "image" -> ZoomImage(uri)
                "video" -> AndroidView(factory = { c ->
                    VideoView(c).apply {
                        setVideoURI(uri)
                        setMediaController(MediaController(c).also { it.setAnchorView(this) })
                        setOnPreparedListener { start() }
                    }
                }, modifier = Modifier.fillMaxSize())
                "doc" -> DocCard(item)
                else -> AudioPlayer(uri)
            }
        }
        Column(Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
            Text(item.summary, color = Color.White)
            Text("Confidence: ${(item.confidence * 100).toInt()}%" + (if (item.reviewed) "  ·  confirmed by you ✓" else ""), color = Color(0xFF8A8A99))
            val tagInfo by produceState<Pair<Int, Int>?>(null, item.id) {
                value = withContext(Dispatchers.IO) {
                    AppDb.get(ctx).dao().get(item.id)?.tagBlob?.let { b -> TagCodec.decode(b)?.let { (v, h) -> v.sumOf { it.size } to h.sumOf { it.size } } }
                }
            }
            Text(tagInfo?.let { "🏷 ${it.first} visible + ${it.second} hidden tags  ›  tap to see all" } ?: "🏷 No extended tags yet (Setup → Add extended tags)",
                color = Color(0xFF8E6BFF), modifier = Modifier.clickable { dialog = "alltags" })
            Text("📁 ${item.folder}" + (if (item.linkList().isNotEmpty()) "  ·  also in: ${item.linkList().joinToString(", ")}" else "") + (item.seriesTitle?.let { "   ▤ Set: $it" } ?: ""), color = Color(0xFFAAAAAA))
            val idx = siblings.indexOfFirst { it.id == item.id }
            if (siblings.size > 1 && idx >= 0) Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(enabled = idx > 0, onClick = { onNavigate(siblings[idx - 1]) }) { Text("‹ Prev") }
                Text("${idx + 1} / ${siblings.size}", color = Color.White)
                TextButton(enabled = idx < siblings.size - 1, onClick = { onNavigate(siblings[idx + 1]) }) { Text("Next ›") }
            }
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                items(item.tagList()) { AssistChip(onClick = { dialog = "tags" }, label = { Text(it) }) }
            }
            Row(Modifier.horizontalScroll(rememberScrollState()), horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                TextButton(onClick = { dialog = "move" }) { Text("Move") }
                if (item.seriesId != null) TextButton(onClick = { dialog = "moveset" }) { Text("Move set") }
                TextButton(onClick = { dialog = "link" }) { Text("Also in…") }
                if (item.linkList().isNotEmpty()) TextButton(onClick = { dialog = "unlink" }) { Text("Unlink") }
                TextButton(onClick = { dialog = "rename" }) { Text("Rename") }
                TextButton(onClick = { dialog = "tags" }) { Text("Tags") }
                TextButton(onClick = { dialog = "alltags" }) { Text("All tags") }
                if (!item.reviewed) TextButton(onClick = { scope.launch { ItemOps.confirm(ctx, item.id); onChanged() } }) { Text("✓ Confirm") }
                TextButton(onClick = { dialog = "delete" }) { Text("Remove", color = Color(0xFFFF6B6B)) }
            }
        }
    }

    when (dialog) {
        "move" -> FolderPickerDialog(folders.filter { it != item.folder }, { f ->
            dialog = ""; scope.launch { ItemOps.userMove(ctx, item.id, f); onChanged() }
        }, { dialog = "" })
        "moveset" -> FolderPickerDialog(folders.filter { it != item.folder }, { f ->
            dialog = ""; scope.launch { item.seriesId?.let { ItemOps.userMoveSeries(ctx, it, f) }; onChanged() }
        }, { dialog = "" })
        "link" -> FolderPickerDialog(folders.filter { it != item.folder && it !in item.linkList() }, { f ->
            dialog = ""; scope.launch { ItemOps.userAddLink(ctx, item.id, f); onChanged() }
        }, { dialog = "" }, "Also show in…")
        "unlink" -> FolderPickerDialog(item.linkList(), { f ->
            dialog = ""; scope.launch { ItemOps.removeLink(ctx, item.id, f); onChanged() }
        }, { dialog = "" }, "Remove from…")
        "alltags" -> AllTagsDialog(ctx, item.id) { dialog = "" }
        "rename" -> TextDialog("Rename file", item.name, { n -> dialog = ""; scope.launch { ItemOps.rename(ctx, item.id, n); onChanged() } }, { dialog = "" })
        "tags" -> TextDialog("Tags (comma separated)", item.tags.replace(",", ", "), { t ->
            dialog = ""; scope.launch { ItemOps.setTags(ctx, item.id, t.split(",")); onChanged() }
        }, { dialog = "" })
        "delete" -> AlertDialog(onDismissRequest = { dialog = "" }, title = { Text("Remove from library?") },
            text = { Text("The original file stays untouched. Only the organized copy and its library entry are removed.") },
            confirmButton = { TextButton(onClick = { dialog = ""; scope.launch { ItemOps.delete(ctx, item.id); onChanged(); onClose() } }) { Text("Remove") } },
            dismissButton = { TextButton(onClick = { dialog = "" }) { Text("Cancel") } })
    }
}

@Composable
private fun ZoomImage(uri: Uri) {
    val ctx = LocalContext.current
    val bmp by produceState<ImageBitmap?>(null, uri) {
        value = withContext(Dispatchers.IO) { Extractors.decodeScaled(ctx, uri, 2048)?.asImageBitmap() }
    }
    var scale by remember { mutableStateOf(1f) }
    var off by remember { mutableStateOf(Offset.Zero) }
    bmp?.let {
        Image(it, null, Modifier.fillMaxSize()
            .pointerInput(Unit) { detectTransformGestures { _, pan, zoom, _ -> scale = (scale * zoom).coerceIn(1f, 5f); off += pan } }
            .graphicsLayer(scaleX = scale, scaleY = scale, translationX = off.x, translationY = off.y),
            contentScale = ContentScale.Fit)
    } ?: CircularProgressIndicator()
}

@Composable
private fun DocCard(item: ItemRow) {
    val ctx = LocalContext.current
    Column(horizontalAlignment = Alignment.CenterHorizontally, verticalArrangement = Arrangement.spacedBy(10.dp)) {
        Text("📄", style = MaterialTheme.typography.displayLarge)
        Text(item.name, color = Color.White)
        Button(onClick = {
            try {
                val mime = android.webkit.MimeTypeMap.getSingleton().getMimeTypeFromExtension(item.name.substringAfterLast('.', "").lowercase()) ?: "*/*"
                ctx.startActivity(Intent(Intent.ACTION_VIEW).setDataAndType(Uri.parse(item.uri), mime).addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION))
            } catch (_: Exception) {}
        }) { Text("Open with…") }
    }
}

@Composable
private fun AudioPlayer(uri: Uri) {
    val ctx = LocalContext.current
    val mp = remember { MediaPlayer.create(ctx, uri) }
    var playing by remember { mutableStateOf(false) }
    DisposableEffect(Unit) { onDispose { mp?.release() } }
    Column(horizontalAlignment = Alignment.CenterHorizontally) {
        Text("♪", color = Color.White, style = MaterialTheme.typography.displayLarge)
        Button(onClick = { mp?.let { if (it.isPlaying) { it.pause(); playing = false } else { it.start(); playing = true } } }) {
            Text(if (playing) "Pause" else "Play")
        }
    }
}


/** Shows every tag of the picture: 9 groups, visible ones first, hidden ones underneath. */
@Composable
private fun AllTagsDialog(ctx: Context, id: Long, onDismiss: () -> Unit) {
    var groups by remember { mutableStateOf<List<Triple<String, List<String>, List<String>>>?>(null) }
    LaunchedEffect(id) {
        groups = withContext(Dispatchers.IO) {
            val dao = AppDb.get(ctx).dao()
            val blob = dao.get(id)?.tagBlob ?: return@withContext emptyList()
            val dec = TagCodec.decode(blob) ?: return@withContext emptyList()
            val ids = (dec.first.flatten() + dec.second.flatten()).distinct()
            val names = dao.tagsByIds(ids).associate { it.id to it.tag }
            TagGroups.NAMES.indices.map { g ->
                Triple(TagGroups.NAMES[g], dec.first[g].mapNotNull { names[it] }, dec.second[g].mapNotNull { names[it] })
            }
        }
    }
    val total = groups?.sumOf { it.second.size + it.third.size } ?: 0
    AlertDialog(onDismissRequest = onDismiss,
        title = { Text(if (groups == null) "Tags" else "All tags ($total)") },
        text = {
            when {
                groups == null -> CircularProgressIndicator()
                groups!!.isEmpty() -> Text("No extended tags for this item yet. Tap Re-sort everything in Setup.")
                else -> androidx.compose.foundation.layout.Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(10.dp)) {
                    groups!!.forEach { (name, vis, hid) ->
                        if (vis.isNotEmpty() || hid.isNotEmpty()) {
                            Text("$name  (${vis.size} + ${hid.size} hidden)", fontWeight = FontWeight.Bold)
                            if (vis.isNotEmpty()) Text(vis.joinToString("  ·  "))
                            if (hid.isNotEmpty()) Text("hidden: " + hid.joinToString("  ·  "), color = Color(0xFF8A8A99))
                        }
                    }
                }
            }
        },
        confirmButton = { TextButton(onClick = onDismiss) { Text("Close") } })
}
