package app.sift

import android.content.Context

object Config {
    const val ROOT = "Sift"        // folder name in shared storage; change with the app's new name
    const val ROUTE_MIN = 0.5f    // min embedding similarity to auto-route an item to a seed topic
    const val ASSISTANT = "Echo"   // the avatar's name
    private fun sp(c: Context) = c.getSharedPreferences("cfg", Context.MODE_PRIVATE)
    fun mirror(c: Context) = sp(c).getBoolean("mirror", false)
    fun setMirror(c: Context, v: Boolean) = sp(c).edit().putBoolean("mirror", v).apply()
    fun camera(c: Context) = sp(c).getBoolean("camera", true)
    fun setCamera(c: Context, v: Boolean) = sp(c).edit().putBoolean("camera", v).apply()
    fun vision(c: Context) = sp(c).getBoolean("vision", true)
    fun setVision(c: Context, v: Boolean) = sp(c).edit().putBoolean("vision", v).apply()
    fun visionChoice(c: Context): String = if (sp(c).getString("vchoice", "smol500") == "smol256") "smol256" else "smol500"
    fun setVisionChoice(c: Context, v: String) = sp(c).edit().putString("vchoice", v).apply()
    fun clipModel(c: Context): String = if (sp(c).getString("clip", "mclip2") == "clip32") "clip32" else "mclip2"
    fun setClipModel(c: Context, v: String) = sp(c).edit().putString("clip", v).apply()
    fun rootDir(type: String) = when (type) { "image" -> "Pictures"; "video" -> "Movies"; "doc" -> "Documents"; else -> "Music" }
}
