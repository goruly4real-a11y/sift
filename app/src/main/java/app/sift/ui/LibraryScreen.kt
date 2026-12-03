@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
package app.sift.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.*
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import app.sift.ai.Searcher
import app.sift.data.ItemRow
import kotlinx.coroutines.launch

/**
 * Folders are topics (Social Media). Sub-categories are tags (account, instagram, @name) — one tap filters, no nested folders.
 * Pictures saved together (slideshow steps) appear as ONE stacked tile; tap it to open the set in order.
 */
@Composable
fun LibraryScreen(rows: List<ItemRow>, onOpen: (ItemRow, List<ItemRow>) -> Unit, onRenameFolder: (String, String) -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var folder by remember { mutableStateOf<String?>(null) }
    var tag by remember { mutableStateOf<String?>(null) }
    var seriesOpen by remember { mutableStateOf<Long?>(null) }
    var query by remember { mutableStateOf("") }
    var hits by remember { mutableStateOf<List<ItemRow>?>(null) }
    var renaming by remember { mutableStateOf(false) }

    BackHandler(enabled = folder != null || tag != null || hits != null || seriesOpen != null) {
        if (hits != null) hits = null else if (seriesOpen != null) seriesOpen = null else if (tag != null) tag = null else folder = null
    }

    val scoped = rows.filter { folder == null || it.inFolder(folder!!) }
    val tagCounts = scoped.flatMap { it.tagList() }.groupingBy { it }.eachCount().entries.sortedByDescending { it.value }.take(30)
    val seriesCounts = rows.filter { it.seriesId != null }.groupingBy { it.seriesId!! }.eachCount()
    val seen = HashSet<Long>()
    val collapsed = scoped.filter { (tag == null || tag in it.tagList()) && (it.seriesId == null || seen.add(it.seriesId)) }
    val seriesItems = seriesOpen?.let { sid -> rows.filter { it.seriesId == sid }.sortedBy { it.takenAt } }
    val shown = hits ?: seriesItems ?: collapsed
    // one file can be shown in several folders (primary folder + links); nothing is duplicated
    val folders = rows.flatMap { r -> (listOf(r.folder) + r.linkList()).distinct().map { it to r } }
        .groupBy({ it.first }, { it.second }).entries.sortedByDescending { it.value.size }
    val full = { GridItemSpan(6) }
    val atRoot = folder == null && tag == null && hits == null && seriesOpen == null

    LazyVerticalGrid(GridCells.Fixed(6), Modifier.fillMaxSize(), contentPadding = PaddingValues(12.dp),
        horizontalArrangement = Arrangement.spacedBy(6.dp), verticalArrangement = Arrangement.spacedBy(6.dp)) {

        item(span = { full() }) {
            OutlinedTextField(query, { query = it }, Modifier.fillMaxWidth(), singleLine = true,
                label = { Text("Search by what you remember…") },
                trailingIcon = {
                    TextButton(onClick = {
                        if (query.isBlank()) { hits = null; return@TextButton }
                        scope.launch {
                            val s = Searcher(ctx); val found = s.search(query, 30); s.close()
                            val byId = rows.associateBy { it.id }
                            seriesOpen = null; hits = found.mapNotNull { byId[it.id] }
                        }
                    }) { Text("Find") }
                })
        }
        if (folder != null && seriesOpen == null) item(span = { full() }) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = { folder = null; tag = null }) { Text("← All") }
                Text(folder!!, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
                TextButton(onClick = { renaming = true }) { Text("Rename") }
            }
        }
        if (seriesOpen != null) item(span = { full() }) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = { seriesOpen = null }) { Text("← Back") }
                Text("Set: ${seriesItems?.firstOrNull()?.seriesTitle ?: ""} (${seriesItems?.size ?: 0})",
                    style = MaterialTheme.typography.titleMedium, modifier = Modifier.weight(1f))
            }
        }
        if (hits == null && seriesOpen == null && tagCounts.isNotEmpty()) item(span = { full() }) {
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                items(tagCounts) { e ->
                    FilterChip(selected = tag == e.key, onClick = { tag = if (tag == e.key) null else e.key },
                        label = { Text("${e.key} · ${e.value}") })
                }
            }
        }
        if (rows.isEmpty()) item(span = { full() }) {
            Text("Nothing organized yet. Go to Setup → Organize now.", Modifier.padding(24.dp))
        }
        if (atRoot && rows.isNotEmpty()) {
            item(span = { full() }) { Text("Folders", style = MaterialTheme.typography.titleMedium) }
            items(folders, span = { GridItemSpan(3) }) { (name, list) ->
                Box(Modifier.fillMaxWidth().aspectRatio(1.5f).clickable { folder = name; tag = null }) {
                    Thumb(list.first().uri, list.first().type, Modifier.fillMaxSize())
                    Column(Modifier.align(Alignment.BottomStart).fillMaxWidth().background(Color(0xAA000000)).padding(8.dp)) {
                        Text(name, color = Color.White, style = MaterialTheme.typography.titleSmall, maxLines = 1)
                        Text("${list.size} items", color = Color(0xFFCCCCCC), style = MaterialTheme.typography.bodySmall)
                    }
                }
            }
        }
        if (rows.isNotEmpty() && seriesOpen == null) item(span = { full() }) {
            Text(when {
                hits != null -> "Results (${hits!!.size})"
                tag != null -> "#$tag"
                folder != null -> "Items"
                else -> "Everything"
            }, style = MaterialTheme.typography.titleMedium)
        }
        items(shown, key = { it.id }, span = { GridItemSpan(2) }) { r ->
            val isStack = r.seriesId != null && seriesOpen == null && hits == null
            Box(Modifier.fillMaxWidth().aspectRatio(1f).clickable {
                if (isStack) seriesOpen = r.seriesId else onOpen(r, shown)
            }) {
                Thumb(r.uri, r.type, Modifier.fillMaxSize())
                if (isStack) Text("▤ ${seriesCounts[r.seriesId] ?: 1}", color = Color.White, style = MaterialTheme.typography.labelMedium,
                    modifier = Modifier.align(Alignment.TopEnd).padding(4.dp).background(Color(0xCC000000), RoundedCornerShape(8.dp)).padding(horizontal = 6.dp, vertical = 2.dp))
            }
        }
    }

    if (renaming && folder != null) TextDialog("Rename folder", folder!!, { n ->
        renaming = false; if (n.isNotBlank()) { onRenameFolder(folder!!, n); folder = null; tag = null }
    }, { renaming = false })
}
