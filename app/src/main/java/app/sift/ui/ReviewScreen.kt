@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
package app.sift.ui

import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.gestures.detectHorizontalDragGestures
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.grid.GridCells
import androidx.compose.foundation.lazy.grid.LazyVerticalGrid
import androidx.compose.foundation.lazy.grid.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.rememberScrollState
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
import app.sift.data.ItemOps
import app.sift.data.ItemRow
import kotlinx.coroutines.launch

/**
 * Pictures the app is unsure about (low confidence, or left Unsorted). Swipe right = "yes, that folder is right",
 * swipe left = later, or pick the right folder. Every answer teaches the app. Everything here runs offline.
 */
@Composable
fun ReviewScreen(rows: List<ItemRow>, onOpen: (ItemRow, List<ItemRow>) -> Unit, onChanged: () -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var threshold by remember { mutableStateOf(0.7f) }
    var listMode by remember { mutableStateOf(false) }
    val skipped = remember { mutableStateListOf<Long>() }

    val pending = rows.filter { !it.reviewed && (it.confidence < threshold || it.folder == "Unsorted") }.sortedBy { it.confidence }
    val queue = pending.filter { it.id !in skipped } + pending.filter { it.id in skipped }
    val folders = rows.map { it.folder }.distinct()
    val avg = if (rows.isEmpty()) 0 else (rows.map { it.confidence }.average() * 100).toInt()

    Column(Modifier.fillMaxSize().padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Text("Review (${pending.size})", style = MaterialTheme.typography.titleLarge)
        Text("Pictures the app is unsure about. Confirm or fix them: every answer teaches it. Average confidence across your library: $avg%. Works fully offline.",
            style = MaterialTheme.typography.bodySmall)
        Text("Show pictures less than ${(threshold * 100).toInt()}% sure")
        Slider(value = threshold, onValueChange = { threshold = it }, valueRange = 0.3f..0.95f)
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            FilterChip(selected = !listMode, onClick = { listMode = false }, label = { Text("Swipe") })
            FilterChip(selected = listMode, onClick = { listMode = true }, label = { Text("List (lowest first)") })
        }
        when {
            queue.isEmpty() -> Text("All caught up ✓  Nothing below ${(threshold * 100).toInt()}% needs your attention.", Modifier.padding(24.dp))
            listMode -> LazyVerticalGrid(GridCells.Fixed(3), horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {
                items(queue, key = { it.id }) { r ->
                    Box(Modifier.fillMaxWidth().aspectRatio(1f).clickable { onOpen(r, queue) }) {
                        Thumb(r.uri, r.type, Modifier.fillMaxSize())
                        Text("${(r.confidence * 100).toInt()}%", color = Color.White, style = MaterialTheme.typography.labelMedium,
                            modifier = Modifier.align(Alignment.TopEnd).padding(4.dp).background(Color(0xCC000000), RoundedCornerShape(8.dp)).padding(horizontal = 6.dp, vertical = 2.dp))
                        Text(r.folder, color = Color.White, style = MaterialTheme.typography.labelSmall, maxLines = 1,
                            modifier = Modifier.align(Alignment.BottomStart).fillMaxWidth().background(Color(0x99000000)).padding(3.dp))
                    }
                }
            }
            else -> {
                val item = queue.first()
                SwipeCard(item, folders,
                    onConfirm = { scope.launch { ItemOps.confirm(ctx, item.id); onChanged() } },
                    onSkip = { skipped.add(item.id) },
                    onPick = { f -> scope.launch { ItemOps.userMove(ctx, item.id, f); onChanged() } },
                    onOpen = { onOpen(item, queue) })
            }
        }
    }
}

@Composable
private fun SwipeCard(item: ItemRow, folders: List<String>, onConfirm: () -> Unit, onSkip: () -> Unit, onPick: (String) -> Unit, onOpen: () -> Unit) {
    var dx by remember(item.id) { mutableStateOf(0f) }
    var picking by remember(item.id) { mutableStateOf(false) }
    val pct = (item.confidence * 100).toInt()
    Column(Modifier.verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(8.dp)) {
        Box(Modifier.fillMaxWidth().aspectRatio(1f)
            .graphicsLayer(translationX = dx, rotationZ = dx / 40f)
            .pointerInput(item.id) {
                detectHorizontalDragGestures(
                    onDragEnd = { if (dx > 260f) onConfirm() else if (dx < -260f) onSkip(); dx = 0f },
                    onDragCancel = { dx = 0f },
                    onHorizontalDrag = { _, d -> dx += d })
            }
            .clickable { onOpen() }) {
            Thumb(item.uri, item.type, Modifier.fillMaxSize())
            if (dx > 80f) Text("✓ CORRECT", color = Color(0xFF3DDC84), style = MaterialTheme.typography.headlineMedium, modifier = Modifier.align(Alignment.TopStart).padding(16.dp))
            if (dx < -80f) Text("LATER", color = Color(0xFFFFB347), style = MaterialTheme.typography.headlineMedium, modifier = Modifier.align(Alignment.TopEnd).padding(16.dp))
        }
        Text("Looks like: ${item.folder}  ·  $pct% sure", style = MaterialTheme.typography.titleMedium)
        if (item.summary.isNotBlank()) Text(item.summary, maxLines = 2, style = MaterialTheme.typography.bodySmall)
        val alts = item.altList().filter { it.first != item.folder }.take(3)
        if (alts.isNotEmpty()) {
            Text("Or is it…", style = MaterialTheme.typography.labelLarge)
            alts.forEach { (name, p) -> OutlinedButton(onClick = { onPick(name) }, modifier = Modifier.fillMaxWidth()) { Text("$name  (${(p * 100).toInt()}%)") } }
        }
        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
            Button(onClick = onConfirm) { Text("✓ Correct") }
            OutlinedButton(onClick = onSkip) { Text("Later") }
            OutlinedButton(onClick = { picking = true }) { Text("Other folder…") }
        }
        Text("Swipe the picture right = correct · left = later. Tap it to open.", style = MaterialTheme.typography.bodySmall)
    }
    if (picking) FolderPickerDialog(folders.filter { it != item.folder }, { f -> picking = false; onPick(f) }, { picking = false })
}
