@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
package app.sift.ui

import androidx.activity.compose.BackHandler
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.grid.*
import androidx.compose.foundation.lazy.items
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

/** Folders are topics (Recipes). Sub-categories are tags (dinner, snack) — one tap filters, no nested folders. */
@Composable
fun LibraryScreen(rows: List<ItemRow>, onOpen: (ItemRow) -> Unit, onRenameFolder: (String, String) -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    var folder by remember { mutableStateOf<String?>(null) }
    var tag by remember { mutableStateOf<String?>(null) }
    var query by remember { mutableStateOf("") }
    var hits by remember { mutableStateOf<List<ItemRow>?>(null) }
    var renaming by remember { mutableStateOf(false) }

    BackHandler(enabled = folder != null || tag != null || hits != null) {
        if (hits != null) hits = null else if (tag != null) tag = null else folder = null
    }

    val scoped = rows.filter { folder == null || it.folder == folder }
    val tagCounts = scoped.flatMap { it.tagList() }.groupingBy { it }.eachCount().entries.sortedByDescending { it.value }.take(24)
    val shown = hits ?: scoped.filter { tag == null || tag in it.tagList() }
    val folders = rows.groupBy { it.folder }.entries.sortedByDescending { it.value.size }
    val full = { GridItemSpan(6) }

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
                            hits = found.mapNotNull { byId[it.id] }
                        }
                    }) { Text("Find") }
                })
        }
        if (folder != null) item(span = { full() }) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                TextButton(onClick = { folder = null; tag = null }) { Text("← All") }
                Text(folder!!, style = MaterialTheme.typography.titleLarge, modifier = Modifier.weight(1f))
                TextButton(onClick = { renaming = true }) { Text("Rename") }
            }
        }
        if (hits == null && tagCounts.isNotEmpty()) item(span = { full() }) {
            LazyRow(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                items(tagCounts) { e ->
                    FilterChip(selected = tag == e.key, onClick = { tag = if (tag == e.key) null else e.key },
                        label = { Text("${e.key} · ${e.value}") })
                }
            }
        }
        if (rows.isEmpty()) item(span = { full() }) {
            Text("Nothing organized yet. Go to Setup → grant access → Organize now.", Modifier.padding(24.dp))
        }
        if (folder == null && tag == null && hits == null && rows.isNotEmpty()) {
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
        if (rows.isNotEmpty()) item(span = { full() }) {
            Text(when {
                hits != null -> "Results (${hits!!.size})"
                tag != null -> "#$tag"
                folder != null -> "Items"
                else -> "Everything"
            }, style = MaterialTheme.typography.titleMedium)
        }
        items(if (folder == null && tag == null && hits == null) rows else shown, key = { it.id }, span = { GridItemSpan(2) }) { r ->
            Thumb(r.uri, r.type, Modifier.fillMaxWidth().aspectRatio(1f).clickable { onOpen(r) })
        }
    }

    if (renaming && folder != null) TextDialog("Rename folder", folder!!, { n ->
        renaming = false; if (n.isNotBlank()) { onRenameFolder(folder!!, n); folder = null; tag = null }
    }, { renaming = false })
}
