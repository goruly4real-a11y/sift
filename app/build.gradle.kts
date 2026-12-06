plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
    id("org.jetbrains.kotlin.plugin.compose")
    id("com.google.devtools.ksp")
}
android {
    namespace = "app.sift"
    compileSdk = 35
    defaultConfig { applicationId = "app.sift"; minSdk = 29; targetSdk = 35; versionCode = 1; versionName = "0.8.3"
        ndk { abiFilters += listOf("arm64-v8a") } }
    signingConfigs {
        // Fixed key committed on purpose (private repo, debug builds): every build is signed the same,
        // so a new APK installs OVER the old app instead of requiring an uninstall that wipes the models.
        getByName("debug") {
            storeFile = file("debug.keystore"); storePassword = "android"; keyAlias = "androiddebugkey"; keyPassword = "android"
        }
    }
    buildFeatures { compose = true }
    compileOptions { sourceCompatibility = JavaVersion.VERSION_17; targetCompatibility = JavaVersion.VERSION_17 }
    kotlinOptions { jvmTarget = "17"; freeCompilerArgs += "-Xskip-metadata-version-check" }   // llamacpp-kotlin is built with a newer Kotlin
    androidResources { noCompress += listOf("tflite", "task") }
    packaging { jniLibs { pickFirsts += listOf("**/libc++_shared.so") } }
}
dependencies {
    val room = "2.6.1"
    implementation(files("libs/sherpa-onnx-1.13.7.aar"))   // downloaded by the GitHub workflow
    implementation("org.apache.commons:commons-compress:1.27.1")
    implementation("io.github.ljcamargo:llamacpp-kotlin:0.4.0")   // llama.cpp for vision models (GGUF)
    implementation("androidx.room:room-runtime:$room")
    implementation("androidx.room:room-ktx:$room")
    ksp("androidx.room:room-compiler:$room")
    implementation("androidx.work:work-runtime-ktx:2.9.1")
    implementation("com.google.mlkit:text-recognition:16.0.1")
    implementation("com.google.mlkit:image-labeling:17.0.9")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-play-services:1.8.1")
    implementation("com.google.mediapipe:tasks-genai:0.10.24")   // on-device LLM
    implementation("com.google.mediapipe:tasks-text:0.10.21")     // on-device embeddings
    implementation(platform("androidx.compose:compose-bom:2024.10.01"))
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.ui:ui")
    implementation("androidx.activity:activity-compose:1.9.3")
}

// llamacpp-kotlin asks for androidx.core 1.18, which needs a newer Android Gradle Plugin and SDK 36.
// Pin the last version that builds with this project's toolchain (the library only uses basic APIs).
configurations.all {
    resolutionStrategy.eachDependency {
        if (requested.group == "androidx.core" && (requested.name == "core" || requested.name == "core-ktx")) useVersion("1.15.0")
    }
}
