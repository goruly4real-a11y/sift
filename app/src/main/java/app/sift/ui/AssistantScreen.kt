@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
package app.sift.ui

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.lazy.rememberLazyListState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.animation.core.*
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.unit.dp
import app.sift.Config
import app.sift.ai.Assistant
import app.sift.ai.LlmHub
import app.sift.data.ItemRow
import kotlinx.coroutines.delay
import kotlinx.coroutines.launch
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.sin

enum class AvatarState { IDLE, THINKING, SPEAKING }

/** Particle-orb avatar: calm teal when idle, fast violet while thinking, warm amber while speaking. */
@Composable
fun AvatarOrb(state: AvatarState, modifier: Modifier = Modifier) {
    val t by rememberInfiniteTransition(label = "orb").animateFloat(
        0f, (2 * PI).toFloat(), infiniteRepeatable(tween(6000, easing = LinearEasing)), label = "t")
    val (color, mult, wobble) = when (state) {
        AvatarState.IDLE -> Triple(Color(0xFF3DDCC8), 1, 0.06f)
        AvatarState.THINKING -> Triple(Color(0xFF8E6BFF), 4, 0.14f)
        AvatarState.SPEAKING -> Triple(Color(0xFFFFB347), 2, 0.22f)
    }
    Canvas(modifier) {
        val c = Offset(size.width / 2, size.height / 2)
        val base = size.minDimension * 0.30f
        val core = base * (1f + wobble * sin(t * 3))
        drawCircle(color.copy(alpha = 0.18f), core * 1.9f, c)
        drawCircle(color.copy(alpha = 0.85f), core * 0.55f, c)
        for (i in 0 until 56) {
            val a = i * 2.399963f + t * mult * (1 + i % 2)           // integer multipliers => seamless loop
            val r = base * (0.9f + 0.55f * ((i * 37) % 100) / 100f) * (1f + wobble * sin(2 * t + i))
            drawCircle(color.copy(alpha = 0.35f + 0.5f * ((i * 53) % 100) / 100f), 2.5f + (i % 3) * 1.4f,
                Offset(c.x + r * cos(a), c.y + r * sin(a) * 0.9f))
        }
    }
}

private data class Msg(val fromUser: Boolean, val text: String, val items: List<ItemRow> = emptyList())

@Composable
fun AssistantScreen(rows: List<ItemRow>, onOpen: (ItemRow) -> Unit) {
    val ctx = LocalContext.current
    val scope = rememberCoroutineScope()
    val assistant = remember { Assistant(ctx) }
    DisposableEffect(Unit) { LlmHub.acquire(); onDispose { LlmHub.release(); assistant.close() } }

    val msgs = remember { mutableStateListOf<Msg>() }
    var input by remember { mutableStateOf("") }
    var state by remember { mutableStateOf(AvatarState.IDLE) }
    val list = rememberLazyListState()
    val byId = remember(rows) { rows.associateBy { it.id } }

    fun send(q: String) {
        if (q.isBlank() || state != AvatarState.IDLE) return
        input = ""
        val history = msgs.map { it.fromUser to it.text }
        msgs += Msg(true, q)
        scope.launch {
            state = AvatarState.THINKING
            val ans = assistant.ask(q, history)
            state = AvatarState.SPEAKING
            msgs += Msg(false, "", ans.itemIds.mapNotNull { byId[it] })
            val idx = msgs.lastIndex
            val words = ans.text.split(" ")
            for (i in 1..words.size) { msgs[idx] = msgs[idx].copy(text = words.take(i).joinToString(" ")); delay(40) }
            state = AvatarState.IDLE
        }
    }
    LaunchedEffect(msgs.size) { if (msgs.isNotEmpty()) list.animateScrollToItem(msgs.lastIndex) }

    Column(Modifier.fillMaxSize().padding(12.dp)) {
        AvatarOrb(state, Modifier.fillMaxWidth().height(170.dp))
        Text(when (state) { AvatarState.IDLE -> "${Config.ASSISTANT} · ask me about your media"
            AvatarState.THINKING -> "${Config.ASSISTANT} is thinking…"; AvatarState.SPEAKING -> "${Config.ASSISTANT}" },
            Modifier.align(Alignment.CenterHorizontally), style = MaterialTheme.typography.labelLarge)
        LazyColumn(Modifier.weight(1f).fillMaxWidth(), state = list, verticalArrangement = Arrangement.spacedBy(8.dp)) {
            if (msgs.isEmpty()) item {
                Column(verticalArrangement = Arrangement.spacedBy(6.dp)) {
                    listOf("What recipes did I save?", "Find the dark UI screenshot with a blue button", "What's in my Coding Tips?")
                        .forEach { s -> SuggestionChip(onClick = { send(s) }, label = { Text(s) }) }
                }
            }
            items(msgs) { m ->
                Column(Modifier.fillMaxWidth(), horizontalAlignment = if (m.fromUser) Alignment.End else Alignment.Start) {
                    Text(m.text, Modifier.background(if (m.fromUser) Color(0xFF2B2B44) else Color(0xFF1B2A2A), RoundedCornerShape(14.dp)).padding(10.dp))
                    if (m.items.isNotEmpty()) LazyRow(Modifier.padding(top = 6.dp), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        items(m.items) { r -> Thumb(r.uri, r.type, Modifier.size(84.dp).clickable { onOpen(r) }) }
                    }
                }
            }
        }
        Row(Modifier.fillMaxWidth().padding(top = 8.dp), verticalAlignment = Alignment.CenterVertically) {
            OutlinedTextField(input, { input = it }, Modifier.weight(1f), singleLine = true, label = { Text("Ask ${Config.ASSISTANT}…") })
            TextButton(onClick = { send(input) }, enabled = state == AvatarState.IDLE) { Text("Send") }
        }
    }
}
