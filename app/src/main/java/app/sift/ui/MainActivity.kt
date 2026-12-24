@file:OptIn(androidx.compose.material3.ExperimentalMaterial3Api::class)
package app.sift.ui

import android.Manifest
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.os.Environment
import android.provider.Settings
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.compose.setContent
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import app.sift.Config
import app.sift.Diagnostics
import app.sift.Guard
import androidx.compose.foundation.text.selection.SelectionContainer
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.unit.sp
import app.sift.ai.ModelStore
import app.sift.ai.Models
import app.sift.ai.TagUpgrade
import app.sift.ai.Vision
import app.sift.ai.VisionStore
import app.sift.extract.SpeechModel
import app.sift.data.AppDb
import app.sift.data.ItemOps
import androidx.work.WorkManager
import app.sift.work.RunStats
import app.sift.work.Scheduler
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

class MainActivity : ComponentActivity() {
    private var resumeTick by mutableStateOf(0)
    override fun onResume() { super.onResume(); resumeTick++ }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        Guard.installCrashHandler(this); Guard.onLaunch(this)
        Thread { try { VisionStore.deleteUnused(this) } catch (_: Exception) {} }.start()
        Scheduler.schedulePeriodic(this)
        setContent {
            MaterialTheme(colorScheme = darkColorScheme(primary = Color(0xFF8E6BFF), background = Color(0xFF0E0E14),
                surface = Color(0xFF14141C), secondaryContainer = Color(0xFF2B2B44))) { Surface(Modifier.fillMaxSize()) { Root() } }
        }
    }

    @Composable
    fun Root() {
        val dao = remember { AppDb.get(this).dao() }
        val scope = rememberCoroutineScope()
        var tab by remember { mutableStateOf(0) }
        var version by remember { mutableStateOf(0) }
        var rows by remember { mutableStateOf(listOf<app.sift.data.ItemRow>()) }
        var viewingId by remember { mutableStateOf<Long?>(null) }
        var viewingList by remember { mutableStateOf(listOf<app.sift.data.ItemRow>()) }
        LaunchedEffect(version) { rows = dao.rows() }
        val viewing = rows.firstOrNull { it.id == viewingId }
        val pending = rows.count { !it.reviewed && !it.later && (it.confidence < 0.7f || it.folder == "Unsorted") }

        if (viewing != null) {
            val alive = rows.associateBy { it.id }
            Viewer(viewing, rows.map { it.folder }.distinct(), viewingList.mapNotNull { alive[it.id] }, { viewingId = it.id },
                onClose = { viewingId = null }, onChanged = { version++ })
            return
        }
        Scaffold(bottomBar = {
            NavigationBar {
                listOf("📚" to "Library", "🔍" to (if (pending > 0) "Review ($pending)" else "Review"), "✨" to Config.ASSISTANT, "⚙️" to "Setup").forEachIndexed { i, (ic, label) ->
                    NavigationBarItem(selected = tab == i, onClick = { tab = i }, icon = { Text(ic) }, label = { Text(label) })
                }
            }
        }) { pad ->
            Box(Modifier.padding(pad).fillMaxSize()) {
                when (tab) {
                    0 -> LibraryScreen(rows, { r, list -> viewingId = r.id; viewingList = list }, { old, new -> scope.launch { ItemOps.renameFolder(this@MainActivity, old, new); version++ } })
                    1 -> ReviewScreen(rows, { r, list -> viewingId = r.id; viewingList = list }) { version++ }
                    2 -> AssistantScreen(rows) { viewingId = it.id; viewingList = listOf(it) }
                    else -> SetupScreen(rows.size) { version++ }
                }
            }
        }
    }

    @Composable
    fun SetupScreen(count: Int, onProgress: () -> Unit) {
        val scope = rememberCoroutineScope()
        var status by remember { mutableStateOf("") }
        var busy by remember { mutableStateOf(false) }
        var mirror by remember { mutableStateOf(Config.mirror(this)) }
        var speechReady by remember { mutableStateOf(SpeechModel.ready(this@MainActivity)) }
        var embReady by remember { mutableStateOf(Models.embedderReady(this@MainActivity)) }
        var visionOn by remember { mutableStateOf(Config.vision(this@MainActivity)) }
        var clipModel by remember { mutableStateOf(Config.clipModel(this@MainActivity)) }
        var visionReady by remember { mutableStateOf(VisionStore.wantedReady(this@MainActivity)) }
        var confirmDelete by remember { mutableStateOf(false) }
        var confirmClean by remember { mutableStateOf(false) }
        var report by remember { mutableStateOf<String?>(null) }
        var off by remember { mutableStateOf(Guard.offList(this@MainActivity)) }
        val wm = remember { WorkManager.getInstance(this@MainActivity) }
        val infos by wm.getWorkInfosForUniqueWorkFlow(Scheduler.MANUAL).collectAsState(initial = emptyList())
        val job = infos.lastOrNull()
        val running = job != null && !job.state.isFinished
        val doneN = (if (running) job?.progress else job?.outputData)?.getInt("done", 0) ?: 0
        LaunchedEffect(doneN, running) { onProgress() }
        val askNotif = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) {}
        var camera by remember { mutableStateOf(Config.camera(this)) }
        val perms = if (Build.VERSION.SDK_INT >= 33)
            arrayOf(Manifest.permission.READ_MEDIA_IMAGES, Manifest.permission.READ_MEDIA_VIDEO, Manifest.permission.READ_MEDIA_AUDIO)
        else arrayOf(Manifest.permission.READ_EXTERNAL_STORAGE)
        val ask = rememberLauncherForActivityResult(ActivityResultContracts.RequestMultiplePermissions()) {}
        var modelReady by remember { mutableStateOf(ModelStore.llmReady(this@MainActivity)) }
        // No PC/adb needed: pick the downloaded .task file and the app copies it into its private model folder.
        val pickModel = rememberLauncherForActivityResult(ActivityResultContracts.OpenDocument()) { u ->
            if (u != null) scope.launch {
                status = "Importing model… (large file, keep the app open)"
                val ok = withContext(Dispatchers.IO) {
                    try {
                        val dest = ModelStore.llmFile(this@MainActivity); val tmp = java.io.File(dest.path + ".part")
                        contentResolver.openInputStream(u)?.use { i -> tmp.outputStream().use { o -> i.copyTo(o) } }
                        tmp.renameTo(dest)
                    } catch (_: Exception) { false }
                }
                modelReady = ModelStore.llmReady(this@MainActivity)
                status = if (ok) "Model imported ✓" else "Import failed"
            }
        }

        val dlInfos by wm.getWorkInfosForUniqueWorkFlow(Scheduler.DOWNLOAD).collectAsState(initial = emptyList())
        val dl = dlInfos.lastOrNull()
        val dlRunning = dl != null && !dl.state.isFinished
        val dlMsg = dl?.progress?.getString("msg") ?: ""
        LaunchedEffect(dl?.state, dlMsg) {
            modelReady = ModelStore.llmReady(this@MainActivity); speechReady = SpeechModel.ready(this@MainActivity)
            embReady = Models.embedderReady(this@MainActivity); visionReady = VisionStore.wantedReady(this@MainActivity)
            if (dl?.state == androidx.work.WorkInfo.State.SUCCEEDED) onProgress()
        }

        Column(Modifier.padding(16.dp).verticalScroll(rememberScrollState()), verticalArrangement = Arrangement.spacedBy(14.dp)) {
            Text("Setup", style = MaterialTheme.typography.headlineMedium)
            Text(if (modelReady) "AI model: installed ✓" else "AI model missing — items go to “Unsorted” and ${Config.ASSISTANT} can't chat.")
            Button(onClick = { pickModel.launch(arrayOf("*/*")) }) { Text(if (modelReady) "Replace AI model file" else "Import AI model (.task file)") }
            Text("$count items in your library")
            Button(onClick = { ask.launch(perms) }) { Text("Grant media access") }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(camera, { camera = it; Config.setCamera(this@MainActivity, it) }); Spacer(Modifier.width(10.dp)); Text("Include camera roll")
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(mirror, { mirror = it; Config.setMirror(this@MainActivity, it) }); Spacer(Modifier.width(10.dp))
                Text("Also make real COPIES in the gallery folders (they show up as duplicates and change your gallery order). Keep this OFF to leave your gallery untouched.")
            }
            if (dlRunning) {
                Text(if (dl?.state == androidx.work.WorkInfo.State.ENQUEUED && dlMsg.isBlank()) "Waiting for a connection — will continue automatically…"
                     else "⬇ $dlMsg\nKeeps going if you leave this screen or close the app.")
                OutlinedButton(onClick = { Scheduler.stopDownload(this@MainActivity) }) { Text("Cancel download") }
            } else if (!(modelReady && speechReady && embReady && (!visionOn || visionReady))) {
                Button(enabled = !busy, onClick = {
                    if (Build.VERSION.SDK_INT >= 33) askNotif.launch(Manifest.permission.POST_NOTIFICATIONS)
                    Scheduler.startDownload(this@MainActivity)
                }) { Text(if (visionOn) "Download AI models (~0.8 GB, one time)" else "Download AI models (~670 MB, one time)") }
                Text("Partial downloads are kept, so tapping again resumes where it stopped.", style = MaterialTheme.typography.bodySmall)
            }
            Text(if (speechReady) "Speech model: installed ✓ (videos & audio get transcribed)" else "Speech model missing — reels and voice notes are sorted without what's said in them")
            Button(enabled = !busy && !running, onClick = {
                busy = true
                scope.launch {
                    val n = ItemOps.reanalyze(this@MainActivity); onProgress()
                    status = "Reset $n items — tap Organize now to sort them again"; busy = false
                }
            }) { Text("Re-sort everything (resets folders & manual edits)") }
            if (running) {
                Text("Organizing in the background… $doneN done. You can leave this screen or close the app.")
                OutlinedButton(onClick = { Scheduler.stopManual(this@MainActivity) }) { Text("Stop") }
            } else {
                Button(enabled = !busy && !running, onClick = {
                    if (Build.VERSION.SDK_INT >= 33) askNotif.launch(Manifest.permission.POST_NOTIFICATIONS)
                    Scheduler.startManual(this@MainActivity)
                }) { Text("Organize now") }
                if (job?.state == androidx.work.WorkInfo.State.SUCCEEDED) Text("Last run finished: $doneN items organized")
            }
            if (status.isNotBlank()) Text(status)
            if (off.isNotEmpty()) Text("⚠ Switched off after a crash: ${off.joinToString()}. The app keeps working without it.", color = Color(0xFFFFB347))
            Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OutlinedButton(onClick = { report = Diagnostics.report(this@MainActivity) }) { Text("Crash report") }
                OutlinedButton(onClick = { Guard.reenable(this@MainActivity); Vision.reset(); off = Guard.offList(this@MainActivity); report = null }) { Text("Re-enable AI") }
            }
            OutlinedButton(onClick = { report = "Testing the visual AI…"; scope.launch { report = Vision.selfTest(this@MainActivity) } }) { Text("Test visual AI") }
            report?.let { SelectionContainer { Text(it, fontFamily = FontFamily.Monospace, fontSize = 11.sp) } }
            val docsAllowed = remember(resumeTick) { Build.VERSION.SDK_INT < 30 || Environment.isExternalStorageManager() }
            if (!docsAllowed) {
                Button(onClick = {
                    startActivity(Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION, Uri.parse("package:$packageName")))
                }) { Text("Allow documents access (PDF, Word, ZIP, APK…)") }
                Text("Needed to sort files that aren't photos, videos or music.", style = MaterialTheme.typography.bodySmall)
            }
            Row(verticalAlignment = Alignment.CenterVertically) {
                Switch(visionOn, { visionOn = it; Config.setVision(this@MainActivity, it); visionReady = VisionStore.wantedReady(this@MainActivity) })
                Spacer(Modifier.width(10.dp))
                Text("Visual AI: recognizes what is IN a picture (selfie, gorilla, food…) even with no text, in ~0.2 s. Small download (~100-155 MB). It also learns from the pictures you file by hand.")
            }
            if (visionOn) {
                Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                    FilterChip(selected = clipModel == "mclip2", onClick = {
                        clipModel = "mclip2"; Config.setClipModel(this@MainActivity, "mclip2"); visionReady = VisionStore.wantedReady(this@MainActivity)
                        scope.launch { withContext(Dispatchers.IO) { VisionStore.deleteUnused(this@MainActivity) } }
                    }, label = { Text("Better: MobileCLIP (~100 MB)") })
                    FilterChip(selected = clipModel == "clip32", onClick = {
                        clipModel = "clip32"; Config.setClipModel(this@MainActivity, "clip32"); visionReady = VisionStore.wantedReady(this@MainActivity)
                        scope.launch { withContext(Dispatchers.IO) { VisionStore.deleteUnused(this@MainActivity) } }
                    }, label = { Text("Standard: CLIP B/32 (~155 MB)") })
                }
                Text(if (visionReady) "Visual AI installed ✓. Tap Re-sort everything, then Organize now." else "Vision model not downloaded yet — tap Download AI models.", style = MaterialTheme.typography.bodySmall)
                if (Vision.lastError.isNotBlank()) Text("Vision error: ${Vision.lastError}", color = Color(0xFFFFB347), style = MaterialTheme.typography.bodySmall)
            }
            OutlinedButton(enabled = !running, onClick = { confirmClean = true }) { Text("Remove Sift copies from my gallery") }
            if (confirmClean) AlertDialog(onDismissRequest = { confirmClean = false }, title = { Text("Remove copies from the gallery?") },
                text = { Text("Deletes the duplicate pictures, videos, music and documents Sift created in Pictures/Sift, Movies/Sift, Music/Sift and Documents/Sift. Your original files are NOT touched, and everything stays in the Sift library.") },
                confirmButton = { TextButton(onClick = {
                    confirmClean = false
                    scope.launch {
                        val n = ItemOps.removeMirroredCopies(this@MainActivity)
                        mirror = false; Config.setMirror(this@MainActivity, false)
                        status = "Removed $n copies from your gallery"; onProgress()
                    }
                }) { Text("Remove copies") } },
                dismissButton = { TextButton(onClick = { confirmClean = false }) { Text("Cancel") } })
            var taggedCount by remember { mutableStateOf(0) }
            var tagging by remember { mutableStateOf(false) }
            LaunchedEffect(count, tagging) { taggedCount = AppDb.get(this@MainActivity).dao().taggedCount() }
            Text("Extended tags (up to 150 per picture): $taggedCount of $count items", style = MaterialTheme.typography.bodyMedium)
            OutlinedButton(enabled = !tagging && !running, onClick = {
                tagging = true
                scope.launch {
                    val n = TagUpgrade.run(this@MainActivity)
                    status = if (n > 0) "Added extended tags to $n pictures" else "Nothing to add (if pictures lack tags, the tag vocabulary may not be built yet: run Organize once)"
                    tagging = false; onProgress()
                }
            }) { Text(if (tagging) "Adding tags…" else "Add extended tags to older pictures") }
            Text("Vision status: ${Vision.status(this@MainActivity)}", style = MaterialTheme.typography.bodyMedium, color = Color(0xFF8E6BFF))
            Text("Last run: ${RunStats.summary(this@MainActivity)}", style = MaterialTheme.typography.bodySmall)
            Text("Models on this phone: ${Models.sizesLabel(this@MainActivity)}", style = MaterialTheme.typography.bodySmall)
            OutlinedButton(enabled = !dlRunning && !running, onClick = { confirmDelete = true }) { Text("Delete downloaded models") }
            if (confirmDelete) AlertDialog(onDismissRequest = { confirmDelete = false }, title = { Text("Delete all models?") },
                text = { Text("Frees ${Models.sizesLabel(this@MainActivity)}. Your library stays. You can download the models again any time.") },
                confirmButton = { TextButton(onClick = {
                    confirmDelete = false
                    scope.launch {
                        val freed = Models.deleteAll(this@MainActivity)
                        modelReady = false; speechReady = false; embReady = false
                        status = "Deleted models, freed $freed MB"
                    }
                }) { Text("Delete") } },
                dismissButton = { TextButton(onClick = { confirmDelete = false }) { Text("Cancel") } })
            Text("Works fully offline: after the one-time model download, sorting, search, Echo and review need no internet.", style = MaterialTheme.typography.bodySmall)
            Text("Automatic organizing also runs in the background while the phone is charging and idle.",
                style = MaterialTheme.typography.bodySmall)
        }
    }
}
