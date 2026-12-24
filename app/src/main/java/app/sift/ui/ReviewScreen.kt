@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
package app.sift.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.graphicsLayer
import androidx.compose.ui.input.pointer.pointerInput
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import app.sift.ai.Relearn
import app.sift.data.ItemOps
import app.sift.data.ItemRow
import kotlinx.coroutines.launch

/**
 * Pictures the app is unsure about. Answer them (swipe or pick a folder); every few answers it TRAINS on what you did
 * and re-arranges everything you haven't confirmed. "Save for later" is remembered. All offline.
 */
@Composable
fun ReviewScreen(rows: List<ItemRow>, onOpen: (ItemRow, List<ItemRow>) -> Unit, onChanged: () -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var threshold by remember { mutableStateOf(0.7f) }
    var mode by remember { mutableStateOf("swipe") }          // swipe | list | saved
    var answers by remember { mutableStateOf(0) }
    var learning by remember { mutableStateOf(false) }
    var learnMsg by remember { mutableStateOf("") }

    val base = rows.filter { !it.reviewed && (it.confidence < threshold || it.folder == "Unsorted") }.sortedBy { it.confidence }
    val queue = base.filter { !it.later }
    val saved = rows.filter { it.later && !it.reviewed }
    val folders = rows.map { it.folder }.distinct()

    fun learn() {
        if (learning) return
        learning = true; learnMsg = "Learning from your answers…"
        scope.launch {
            learnMsg = try {
                val r = Relearn.run(ctx)
                if (r.lessons < 6) "Answer ${6 - r.lessons} more and I can start learning."
                else "Learned from ${r.lessons} answers: re-arranged ${r.moved} pictures, ${r.confident} are now confident."
            } catch (e: Exception) { "Learning failed: ${e.message}" }
            learning = false; onChanged()
        }
    }
    fun answered() { answers++; onChanged(); if (answers % 5 == 0) learn() }

    Column(Modifier.fillMaxSize().padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text("Review (${queue.size})", style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
            OutlinedButton(enabled = !learning, onClick = { learn() }) { Text(if (learning) "Learning…" else "Learn now") }
        }
        if (learnMsg.isNotBlank()) Text(learnMsg, color = Color(0xFF3DDC84), style = MaterialTheme.typography.bodySmall)
        Text("Show pictures less than ${(threshold * 100).toInt()}% sure. Every 5 answers it re-sorts the rest.", style = MaterialTheme.typography.bodySmall)
        Slider(value = threshold, onValueChange = { threshold = it }, valueRange = 0.3f..0.95f)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(selected = mode == "swipe", onClick = { mode = "swipe" }, label = { Text("Swipe") })
            FilterChip(selected = mode == "list", onClick = { mode = "list" }, label = { Text("List") })
            FilterChip(selected = mode == "saved", onClick = { mode = "saved" }, label = { Text("Saved (${saved.size})") })
        }
        when {
            mode == "saved" -> {
                if (saved.isEmpty()) Text("Nothing saved for later.", Modifier.padding(24.dp))
                else {
                    TextButton(onClick = { scope.launch { ItemOps.bringBackSaved(ctx); onChanged() } }) { Text("Put all back in the queue") }
                    PictureGrid(saved) { onOpen(it, saved) }
                }
            }
            queue.isEmpty() -> Text("All caught up ✓  Nothing below ${(threshold * 100).toInt()}% needs your attention.", Modifier.padding(24.dp))
            mode == "list" -> PictureGrid(queue) { onOpen(it, queue) }
            else -> {
                val item = queue.first()
                SwipeCard(item, folders,
                    onConfirm = { scope.launch { ItemOps.confirm(ctx, item.id); answered() } },
                    onLater = { scope.launch { ItemOps.saveForLater(ctx, item.id); onChanged() } },
                    onPick = { f -> scope.launch { ItemOps.userMove(ctx, item.id, f); answered() } },
                    onOpen = { onOpen(item, queue) })
            }
        }
    }
}

@Composable
private fun PictureGrid(list: List<ItemRow>, onClick: (ItemRow) -> Unit) {
    LazyVerticalGrid(GridCells.Fixed(3), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
        items(list, key = { it.id }) { r ->
            Box(Modifier.fillMaxWidth().aspectRatio(1f).clickable { onClick(r) }) {
                Thumb(r.uri, r.type, Modifier.fillMaxSize())
                Text("${(r.confidence * 100).toInt()}%", color = Color.White, style = MaterialTheme.typography.labelMedium,
                    modifier = Modifier.align(Alignment.TopEnd).padding(4.dp).background(Color(0xCC000000), RoundedCornerShape(8.dp)).padding(horizontal = 6.dp, vertical = 2.dp))
                Text(r.folder, color = Color.White, style = MaterialTheme.typography.labelSmall, maxLines = 1,
                    modifier = Modifier.align(Alignment.BottomStart).fillMaxWidth().background(Color(0x99000000)).padding(3.dp))
            }
        }
    }
}

@Composable
private fun SwipeCard(item: ItemRow, folders: List<String>, onConfirm: () -> Unit, onLater: () -> Unit, onPick: (String) -> Unit, onOpen: () -> Unit) {
    var dx by remember(item.id) { mutableStateOf(0f) }
    var picking by remember(item.id) { mutableStateOf(false) }
    val pct = (item.confidence * 100).toInt()
    Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Box(Modifier.fillMaxWidth().aspectRatio(1f)
            .graphicsLayer(translationX = dx, rotationZ = dx / 40f)
            .pointerInput(item.id) {
                detectHorizontalDragGestures(
                    onDragEnd = { if (dx > 260f) onConfirm() else if (dx < -260f) onLater(); dx = 0f },
                    onDragCancel = { dx = 0f },
                    onHorizontalDrag = { _, d -> dx += d })
            }
            .clickable { onOpen() }) {
            Thumb(item.uri, item.type, Modifier.fillMaxSize())
            if (dx > 80f) Text("✓ CORRECT", color = Color(0xFF3DDC84), style = MaterialTheme.typography.headlineMedium, modifier = Modifier.align(Alignment.TopStart).padding(16.dp))
            if (dx < -80f) Text("SAVE FOR LATER", color = Color(0xFFFFB347), style = MaterialTheme.typography.headlineSmall, modifier = Modifier.align(Alignment.TopEnd).padding(16.dp))
        }
        Text("Looks like: ${item.folder}  ·  $pct% sure", style = MaterialTheme.typography.titleMedium)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = onConfirm) { Text("✓ Correct") }
            OutlinedButton(onClick = { picking = true }) { Text("Other folder…") }
        }
        OutlinedButton(onClick = onLater, modifier = Modifier.fillMaxWidth()) { Text("🕒 Save for later") }
        val alts = item.altList().filter { it.first != item.folder }.take(3)
        if (alts.isNotEmpty()) {
            Text("Or is it…", style = MaterialTheme.typography.labelLarge)
            alts.forEach { (name, p) -> OutlinedButton(onClick = { onPick(name) }, modifier = Modifier.fillMaxWidth()) { Text("$name  (${(p * 100).toInt()}%)") } }
        }
        Text("Swipe right = correct · left = save for later. Tap the picture to open it.", style = MaterialTheme.typography.bodySmall)
    }
    if (picking) FolderPickerDialog(folders.filter { it != item.folder }, { f -> picking = false; onPick(f) }, { picking = false })
}
