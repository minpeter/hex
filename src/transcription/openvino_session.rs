//! Persistent OpenVINO GenAI worker bridge for `qwen3_asr` models.
//!
//! When a `qwen3_asr` model is selected and mapped to an exported OpenVINO IR
//! directory (via sidecar `<model>.openvino.json` / `<model>.openvino/`,
//! `HEX_OPENVINO_MODELS_DIR`, or `HEX_OPENVINO_QWEN3_DIR`), Hex spawns a single
//! warm Python worker running `openvino_genai.ASRPipeline` and keeps it alive
//! across utterances for the lifetime of the [`OpenVinoSession`].
//!
//! Non-`qwen3_asr` models (such as Parakeet / Nemotron streaming) never enter
//! this module and continue running on native ggml with zero overhead.

use std::collections::VecDeque;
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use color_eyre::eyre::{Result, WrapErr, eyre};
use serde::{Deserialize, Serialize};
use transcribe_cpp::RunOptions;

use crate::app_settings::TranscriptionDevice;
use crate::transcription::gguf_session::{
    OfflineGgufSession, chunk_may_hold_speech, chunk_ranges, job_cancel, sample_offset_ms,
};
use crate::transcription::models::{
    ModelDefinition, ModelRuntime, TranscriptionModelId, TranscriptionSelection, model_path,
};
use crate::transcription::transcript::Transcript;

const WORKER_SCRIPT: &str = include_str!("openvino_worker.py");
const RECENT_RUN: Duration = Duration::from_secs(60);
const SHUTDOWN_WAIT: Duration = Duration::from_secs(2);
const DEFAULT_MAX_NEW_TOKENS: usize = 300;
const WARMUP_MAX_NEW_TOKENS: usize = 16;
const MAX_STDERR_LINES: usize = 16;

const SUPPORT_OV_SUBDIR: &str = "openvino";

/// Resolved OpenVINO configuration for a `qwen3_asr` model.
#[derive(Clone, Debug)]
pub(crate) struct OpenVinoConfig {
    pub(crate) model_dir: PathBuf,
    pub(crate) device: String,
    pub(crate) kv_cache_precision: Option<String>,
    pub(crate) cache_dir: Option<PathBuf>,
    pub(crate) python: PathBuf,
    pub(crate) worker_script: Option<PathBuf>,
    pub(crate) genai_lib_dir: Option<PathBuf>,
    pub(crate) ov_lib_dir: Option<PathBuf>,
}

#[derive(Debug, Default, Deserialize)]
struct SidecarManifest {
    model_dir: PathBuf,
    #[serde(default)]
    device: Option<String>,
    #[serde(default)]
    kv_cache_precision: Option<String>,
    #[serde(default)]
    cache_dir: Option<PathBuf>,
    #[serde(default)]
    python: Option<PathBuf>,
    #[serde(default)]
    worker_script: Option<PathBuf>,
    #[serde(default)]
    genai_lib_dir: Option<PathBuf>,
    #[serde(default)]
    ov_lib_dir: Option<PathBuf>,
}

/// Returns OpenVINO backend configuration if `selection` is a `qwen3_asr` model
/// mapped to a valid OpenVINO IR directory; `None` for all other models or when
/// OpenVINO is disabled/unmapped.
pub(crate) fn resolve(
    definition: &ModelDefinition,
    selection: &TranscriptionSelection,
    preference: TranscriptionDevice,
) -> Option<OpenVinoConfig> {
    if is_disabled() {
        return None;
    }
    let ModelRuntime::Gguf(artifact) = &definition.runtime else {
        return None;
    };
    if artifact.architecture != "qwen3_asr" {
        return None;
    }

    let sidecar = resolve_mapping(definition, selection)?;
    if !is_valid_openvino_dir(&sidecar.model_dir) {
        tracing::warn!(
            model = selection.model.as_str(),
            model_dir = %sidecar.model_dir.display(),
            "mapped OpenVINO directory is missing expected IR files; falling back to ggml"
        );
        return None;
    }

    let device = resolve_device(preference, sidecar.device.as_deref());
    let kv_cache_precision = resolve_kv_cache_precision(&device, sidecar.kv_cache_precision);
    let cache_dir = resolve_cache_dir(sidecar.cache_dir);
    let python = resolve_python(sidecar.python);
    let worker_script = env_path("HEX_OPENVINO_WORKER").or(sidecar.worker_script);
    let genai_lib_dir = resolve_genai_lib_dir(sidecar.genai_lib_dir);
    let ov_lib_dir = resolve_ov_lib_dir(sidecar.ov_lib_dir);

    Some(OpenVinoConfig {
        model_dir: sidecar.model_dir,
        device,
        kv_cache_precision,
        cache_dir,
        python,
        worker_script,
        genai_lib_dir,
        ov_lib_dir,
    })
}

fn is_disabled() -> bool {
    matches!(
        std::env::var("HEX_OPENVINO_DISABLE")
            .ok()
            .as_deref()
            .map(str::trim),
        Some("1" | "true" | "TRUE" | "yes" | "YES")
    )
}

fn env_non_empty(key: &str) -> Option<String> {
    std::env::var(key)
        .ok()
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
}

fn env_path(key: &str) -> Option<PathBuf> {
    env_non_empty(key).map(PathBuf::from)
}

fn is_none_sentinel(value: &str) -> bool {
    matches!(
        value,
        "0" | "none" | "NONE" | "off" | "OFF" | "false" | "FALSE"
    )
}

fn is_valid_openvino_dir(dir: &Path) -> bool {
    dir.is_dir()
        && dir.join("openvino_audio_encoder_model.xml").is_file()
        && dir.join("openvino_language_model.xml").is_file()
}

fn resolve_mapping(
    definition: &ModelDefinition,
    selection: &TranscriptionSelection,
) -> Option<SidecarManifest> {
    // 1. Sidecar next to the GGUF file (most specific, per-model).
    if let Ok(gguf_path) = model_path(definition) {
        if let Some(manifest) = resolve_sidecar_near(&gguf_path, selection.model) {
            return Some(manifest);
        }
    }

    // 2. Central OpenVINO models mapping directory (`HEX_OPENVINO_MODELS_DIR`).
    if let Some(models_dir) = env_path("HEX_OPENVINO_MODELS_DIR") {
        if let Some(manifest) = resolve_in_mapping_dir(&models_dir, selection.model) {
            return Some(manifest);
        }
    }

    // 3. Direct env override (`HEX_OPENVINO_QWEN3_DIR`).
    if let Some(model_dir) = env_path("HEX_OPENVINO_QWEN3_DIR") {
        return Some(SidecarManifest {
            model_dir,
            ..Default::default()
        });
    }

    None
}

fn resolve_sidecar_near(
    gguf_path: &Path,
    model_id: TranscriptionModelId,
) -> Option<SidecarManifest> {
    let parent = gguf_path.parent()?;
    let stem = gguf_path.file_stem().and_then(|s| s.to_str());
    let file_name = gguf_path.file_name().and_then(|s| s.to_str());

    let mut json_candidates = Vec::new();
    let mut dir_candidates = Vec::new();

    if let Some(stem) = stem {
        json_candidates.push(parent.join(format!("{stem}.openvino.json")));
        dir_candidates.push(parent.join(format!("{stem}.openvino")));
    }
    if let Some(name) = file_name {
        json_candidates.push(parent.join(format!("{name}.openvino.json")));
    }
    let id_str = model_id.as_str();
    json_candidates.push(parent.join(format!("{id_str}.openvino.json")));
    dir_candidates.push(parent.join(format!("{id_str}.openvino")));

    for json_path in json_candidates {
        if let Some(manifest) = read_sidecar_json(&json_path) {
            return Some(manifest);
        }
    }
    for dir_path in dir_candidates {
        if dir_path.is_dir() {
            return Some(SidecarManifest {
                model_dir: dir_path,
                ..Default::default()
            });
        }
    }
    None
}

fn resolve_in_mapping_dir(
    mapping_dir: &Path,
    model_id: TranscriptionModelId,
) -> Option<SidecarManifest> {
    let mut keys = vec![model_id.as_str().to_owned()];
    if let Some(hex) = model_id.as_str().strip_prefix("custom-") {
        keys.push(hex.to_owned());
    }
    for key in keys {
        let json_path = mapping_dir.join(format!("{key}.json"));
        if let Some(manifest) = read_sidecar_json(&json_path) {
            return Some(manifest);
        }
        let ov_json_path = mapping_dir.join(format!("{key}.openvino.json"));
        if let Some(manifest) = read_sidecar_json(&ov_json_path) {
            return Some(manifest);
        }
        let dir_path = mapping_dir.join(&key);
        if dir_path.is_dir() {
            return Some(SidecarManifest {
                model_dir: dir_path,
                ..Default::default()
            });
        }
    }
    None
}

fn read_sidecar_json(path: &Path) -> Option<SidecarManifest> {
    if !path.is_file() {
        return None;
    }
    let bytes = std::fs::read(path).ok()?;
    match serde_json::from_slice::<SidecarManifest>(&bytes) {
        Ok(mut manifest) => {
            if manifest.model_dir.is_relative()
                && let Some(parent) = path.parent()
            {
                manifest.model_dir = parent.join(&manifest.model_dir);
            }
            Some(manifest)
        }
        Err(error) => {
            tracing::warn!(path = %path.display(), %error, "ignoring unreadable OpenVINO sidecar manifest");
            None
        }
    }
}

fn resolve_device(preference: TranscriptionDevice, sidecar_device: Option<&str>) -> String {
    if preference == TranscriptionDevice::Cpu {
        return "CPU".to_owned();
    }
    if let Some(env_dev) = env_non_empty("HEX_OPENVINO_DEVICE") {
        return env_dev;
    }
    if let Some(dev) = sidecar_device.map(str::trim).filter(|s| !s.is_empty()) {
        return dev.to_owned();
    }
    "GPU".to_owned()
}

fn resolve_kv_cache_precision(device: &str, sidecar_kv: Option<String>) -> Option<String> {
    if let Some(env_kv) = env_non_empty("HEX_OPENVINO_KV_CACHE_PRECISION") {
        return (!is_none_sentinel(&env_kv)).then_some(env_kv);
    }
    if let Some(kv) = sidecar_kv
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
    {
        return (!is_none_sentinel(&kv)).then_some(kv);
    }
    if device.to_ascii_uppercase().starts_with("GPU") {
        Some("f16".to_owned())
    } else {
        None
    }
}

fn resolve_cache_dir(sidecar_cache: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(env_cache) = env_non_empty("HEX_OPENVINO_CACHE_DIR") {
        return (!is_none_sentinel(&env_cache)).then(|| PathBuf::from(env_cache));
    }
    if let Some(cache) = sidecar_cache {
        return Some(cache);
    }
    crate::app_paths::support_dir()
        .ok()
        .map(|dir| dir.join("openvino-cache"))
}

fn resolve_python(sidecar_python: Option<PathBuf>) -> PathBuf {
    if let Some(py) = env_path("HEX_OPENVINO_PYTHON") {
        return py;
    }
    if let Some(py) = sidecar_python {
        return py;
    }
    if let Ok(dir) = crate::app_paths::support_dir() {
        let default_venv = dir.join(SUPPORT_OV_SUBDIR).join("venv/bin/python");
        if default_venv.is_file() {
            return default_venv;
        }
    }
    PathBuf::from("python3")
}

fn resolve_genai_lib_dir(sidecar_dir: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(env_dir) = env_non_empty("HEX_OPENVINO_GENAI_LIB_DIR") {
        if is_none_sentinel(&env_dir) {
            return None;
        }
        let path = PathBuf::from(env_dir);
        return path.is_dir().then_some(path);
    }
    if let Some(dir) = sidecar_dir {
        return dir.is_dir().then_some(dir);
    }
    if let Ok(dir) = crate::app_paths::support_dir() {
        let default_patched = dir.join(SUPPORT_OV_SUBDIR).join("genai");
        if default_patched.join("libopenvino_genai.so.2650").is_file()
            || default_patched.join("libopenvino_genai.so").is_file()
        {
            return Some(default_patched);
        }
    }
    None
}

fn resolve_ov_lib_dir(sidecar_dir: Option<PathBuf>) -> Option<PathBuf> {
    if let Some(env_dir) = env_non_empty("HEX_OPENVINO_OV_LIB_DIR") {
        if is_none_sentinel(&env_dir) {
            return None;
        }
        let path = PathBuf::from(env_dir);
        return path.is_dir().then_some(path);
    }
    if let Some(dir) = sidecar_dir {
        return dir.is_dir().then_some(dir);
    }
    if let Ok(dir) = crate::app_paths::support_dir() {
        let default_ov = dir.join(SUPPORT_OV_SUBDIR).join("gpu-plugin");
        if default_ov.join("libopenvino_intel_gpu_plugin.so").is_file()
            && default_ov.join("libopenvino.so.2650").is_file()
        {
            return Some(default_ov);
        }
    }
    None
}

/// Maps a Hex ISO language code (e.g. `"ko"`, `"en"`) to the full capitalized
/// language name that Qwen3-ASR's prompt expects (`"Korean"`, `"English"`).
pub(crate) fn qwen3_language_name(code: &str) -> Option<String> {
    let trimmed = code.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("auto") {
        return None;
    }
    let mapped = match trimmed.to_ascii_lowercase().as_str() {
        "zh" => "Chinese",
        "en" => "English",
        "yue" => "Cantonese",
        "ar" => "Arabic",
        "de" => "German",
        "fr" => "French",
        "es" => "Spanish",
        "pt" => "Portuguese",
        "id" => "Indonesian",
        "it" => "Italian",
        "ko" => "Korean",
        "ru" => "Russian",
        "th" => "Thai",
        "vi" => "Vietnamese",
        "ja" => "Japanese",
        "tr" => "Turkish",
        "hi" => "Hindi",
        "ms" => "Malay",
        "nl" => "Dutch",
        "sv" => "Swedish",
        "da" => "Danish",
        "fi" => "Finnish",
        "pl" => "Polish",
        "cs" => "Czech",
        "fil" | "tl" => "Filipino",
        "fa" => "Persian",
        "el" => "Greek",
        "ro" => "Romanian",
        "hu" => "Hungarian",
        "mk" => "Macedonian",
        _ => return Some(trimmed.to_owned()),
    };
    Some(mapped.to_owned())
}

#[derive(Serialize)]
struct LoadRequest<'a> {
    op: &'static str,
    model_dir: &'a str,
    device: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    kv_cache_precision: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_dir: Option<&'a str>,
}

#[derive(Serialize)]
struct TranscribeRequest<'a> {
    op: &'static str,
    n_samples: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    language: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    context: Option<&'a str>,
    max_new_tokens: usize,
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    warmup: bool,
}

#[derive(Serialize)]
struct SimpleRequest {
    op: &'static str,
}

#[derive(Debug, Deserialize)]
struct LoadResponse {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    device: String,
    #[serde(default)]
    device_name: String,
    #[serde(default)]
    ov_version: String,
    #[serde(default)]
    genai_version: String,
    #[serde(default)]
    genai_lib_path: String,
    #[serde(default)]
    patched_genai: bool,
    #[serde(default)]
    load_ms: f64,
    #[serde(default)]
    rss_mb: f64,
}

#[derive(Debug, Deserialize)]
struct TranscribeResponse {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    text: String,
    #[serde(default)]
    infer_ms: f64,
    #[serde(default)]
    tokens: usize,
    #[serde(default)]
    rss_mb: f64,
}

#[derive(Debug, Deserialize)]
struct SimpleResponse {
    ok: bool,
    #[serde(default)]
    error: Option<String>,
}

struct WorkerProcess {
    child: Child,
    stdin: BufWriter<ChildStdin>,
    stdout: BufReader<ChildStdout>,
    stderr_tail: Arc<Mutex<VecDeque<String>>>,
    _stderr_thread: Option<JoinHandle<()>>,
}

impl WorkerProcess {
    fn spawn(config: &OpenVinoConfig) -> Result<Self> {
        let mut cmd = Command::new(&config.python);
        cmd.arg("-u");
        if let Some(script_path) = &config.worker_script {
            cmd.arg(script_path);
        } else {
            cmd.arg("-c").arg(WORKER_SCRIPT);
        }

        if config.genai_lib_dir.is_some() || config.ov_lib_dir.is_some() {
            let ld_path = build_ld_library_path(
                config.genai_lib_dir.as_deref(),
                config.ov_lib_dir.as_deref(),
                &config.python,
            );
            cmd.env("LD_LIBRARY_PATH", ld_path);
        }

        if let Some(ov_dir) = &config.ov_lib_dir {
            let mut preload_parts: Vec<String> = Vec::new();
            let core_so = ov_dir.join("libopenvino.so.2650");
            let gpu_so = ov_dir.join("libopenvino_intel_gpu_plugin.so");
            if core_so.is_file() {
                preload_parts.push(core_so.display().to_string());
            }
            if gpu_so.is_file() {
                preload_parts.push(gpu_so.display().to_string());
            }
            if !preload_parts.is_empty() {
                if let Ok(existing) = std::env::var("LD_PRELOAD")
                    && !existing.is_empty()
                {
                    preload_parts.push(existing);
                }
                cmd.env("LD_PRELOAD", preload_parts.join(":"));
            }
        }

        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd.spawn().wrap_err_with(|| {
            format!(
                "could not spawn OpenVINO worker with python {}",
                config.python.display()
            )
        })?;

        let stdin = BufWriter::new(
            child
                .stdin
                .take()
                .ok_or_else(|| eyre!("OpenVINO worker stdin pipe missing"))?,
        );
        let stdout = BufReader::new(
            child
                .stdout
                .take()
                .ok_or_else(|| eyre!("OpenVINO worker stdout pipe missing"))?,
        );
        let stderr = child.stderr.take();
        let stderr_tail = Arc::new(Mutex::new(VecDeque::with_capacity(MAX_STDERR_LINES)));
        let tail_clone = Arc::clone(&stderr_tail);
        let stderr_thread = stderr.map(|pipe| {
            thread::Builder::new()
                .name("hex-openvino-stderr".into())
                .spawn(move || {
                    let reader = BufReader::new(pipe);
                    for line in reader.lines().map_while(std::result::Result::ok) {
                        tracing::debug!(target: "hex::openvino_worker", "{line}");
                        let mut tail = tail_clone.lock().unwrap_or_else(|e| e.into_inner());
                        if tail.len() >= MAX_STDERR_LINES {
                            tail.pop_front();
                        }
                        tail.push_back(line);
                    }
                })
                .ok()
        });

        Ok(Self {
            child,
            stdin,
            stdout,
            stderr_tail,
            _stderr_thread: stderr_thread.flatten(),
        })
    }

    fn stderr_summary(&self) -> String {
        let tail = self.stderr_tail.lock().unwrap_or_else(|e| e.into_inner());
        tail.iter().cloned().collect::<Vec<_>>().join(" | ")
    }

    fn send_json<T: Serialize>(&mut self, payload: &T) -> Result<()> {
        serde_json::to_writer(&mut self.stdin, payload)?;
        self.stdin.write_all(b"\n")?;
        self.stdin.flush()?;
        Ok(())
    }

    fn send_transcribe(&mut self, req: &TranscribeRequest<'_>, samples: &[f32]) -> Result<()> {
        serde_json::to_writer(&mut self.stdin, req)?;
        self.stdin.write_all(b"\n")?;
        if !samples.is_empty() {
            // Write raw little-endian f32 PCM bytes directly to the pipe.
            #[cfg(target_endian = "little")]
            {
                let byte_len = std::mem::size_of_val(samples);
                let bytes =
                    unsafe { std::slice::from_raw_parts(samples.as_ptr().cast::<u8>(), byte_len) };
                self.stdin.write_all(bytes)?;
            }
            #[cfg(target_endian = "big")]
            {
                for &sample in samples {
                    self.stdin.write_all(&sample.to_le_bytes())?;
                }
            }
        }
        self.stdin.flush()?;
        Ok(())
    }

    fn recv_json<T: for<'de> Deserialize<'de>>(&mut self) -> Result<T> {
        let mut line = String::new();
        let bytes = self
            .stdout
            .read_line(&mut line)
            .wrap_err("failed reading OpenVINO worker response")?;
        if bytes == 0 {
            let stderr = self.stderr_summary();
            if stderr.is_empty() {
                return Err(eyre!("OpenVINO worker exited unexpectedly"));
            }
            return Err(eyre!("OpenVINO worker exited unexpectedly: {stderr}"));
        }
        serde_json::from_str(&line)
            .wrap_err_with(|| format!("invalid JSON from OpenVINO worker: {:?}", line.trim_end()))
    }

    fn shutdown(&mut self) {
        let _ = self.send_json(&SimpleRequest { op: "shutdown" });
        let deadline = Instant::now() + SHUTDOWN_WAIT;
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                Ok(None) if Instant::now() < deadline => {
                    thread::sleep(Duration::from_millis(25));
                }
                _ => {
                    let _ = self.child.kill();
                    let _ = self.child.wait();
                    return;
                }
            }
        }
    }
}

fn build_ld_library_path(genai_dir: Option<&Path>, ov_dir: Option<&Path>, python: &Path) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(dir) = genai_dir {
        parts.push(dir.display().to_string());
    }
    if let Some(dir) = ov_dir {
        parts.push(dir.display().to_string());
    }

    // Also include the venv's openvino/libs directory so libopenvino.so and
    // libopenvino_gguf_frontend.so resolve reliably alongside patched genai.
    if let Some(venv_bin) = python.parent()
        && let Some(venv_root) = venv_bin.parent()
    {
        let lib_dir = venv_root.join("lib");
        if let Ok(entries) = std::fs::read_dir(&lib_dir) {
            for entry in entries.flatten() {
                let candidate = entry.path().join("site-packages/openvino/libs");
                if candidate.is_dir() {
                    parts.push(candidate.display().to_string());
                    break;
                }
            }
        }
    }

    if let Ok(existing) = std::env::var("LD_LIBRARY_PATH")
        && !existing.is_empty()
    {
        parts.push(existing);
    }
    parts.join(":")
}

/// Persistent warm OpenVINO GenAI session owned by a `LocalTranscriber`.
pub(crate) struct OpenVinoSession {
    config: OpenVinoConfig,
    language: Option<String>,
    worker: Option<WorkerProcess>,
    last_run: Option<Instant>,
    pub(crate) device: String,
    pub(crate) device_name: String,
    pub(crate) patched_genai: bool,
}

impl OpenVinoSession {
    pub(crate) fn load(config: OpenVinoConfig, language_code: Option<&str>) -> Result<Self> {
        let language = language_code.and_then(qwen3_language_name);
        let mut session = Self {
            config,
            language,
            worker: None,
            last_run: None,
            device: String::new(),
            device_name: String::new(),
            patched_genai: false,
        };
        session.spawn_and_load()?;
        Ok(session)
    }

    fn spawn_and_load(&mut self) -> Result<()> {
        if let Some(mut old) = self.worker.take() {
            old.shutdown();
        }
        let mut worker = WorkerProcess::spawn(&self.config)?;
        let model_dir = self.config.model_dir.to_string_lossy().into_owned();
        let cache_dir = self
            .config
            .cache_dir
            .as_ref()
            .map(|p| p.to_string_lossy().into_owned());
        worker.send_json(&LoadRequest {
            op: "load",
            model_dir: &model_dir,
            device: &self.config.device,
            kv_cache_precision: self.config.kv_cache_precision.as_deref(),
            cache_dir: cache_dir.as_deref(),
        })?;
        let resp: LoadResponse = worker.recv_json()?;
        if !resp.ok {
            let err = resp
                .error
                .unwrap_or_else(|| "unknown OpenVINO load error".to_owned());
            worker.shutdown();
            return Err(eyre!("{err}"));
        }
        self.device = if resp.device.is_empty() {
            self.config.device.clone()
        } else {
            resp.device
        };
        self.device_name = if resp.device_name.is_empty() {
            self.device.clone()
        } else {
            resp.device_name
        };
        self.patched_genai = resp.patched_genai;
        tracing::info!(
            backend = %self.backend_kind(),
            device = %self.device_name,
            model_dir = %self.config.model_dir.display(),
            ov_version = %resp.ov_version,
            genai_version = %resp.genai_version,
            genai_lib = %resp.genai_lib_path,
            patched_genai = resp.patched_genai,
            load_ms = resp.load_ms,
            rss_mb = resp.rss_mb,
            "loaded OpenVINO transcription model"
        );
        self.worker = Some(worker);
        Ok(())
    }

    pub(crate) fn backend_kind(&self) -> String {
        if self.device.to_ascii_uppercase().starts_with("GPU") {
            "openvino-gpu".to_owned()
        } else {
            format!("openvino-{}", self.device.to_ascii_lowercase())
        }
    }

    pub(crate) fn is_gpu(&self) -> bool {
        self.device.to_ascii_uppercase().starts_with("GPU")
    }

    pub(crate) fn ran_recently(&self) -> bool {
        self.last_run
            .is_some_and(|last| Instant::now().saturating_duration_since(last) < RECENT_RUN)
    }

    #[allow(dead_code)]
    pub(crate) fn health(&mut self) -> Result<()> {
        let worker = self
            .worker
            .as_mut()
            .ok_or_else(|| eyre!("OpenVINO worker is not running"))?;
        worker.send_json(&SimpleRequest { op: "health" })?;
        let resp: SimpleResponse = worker.recv_json()?;
        if !resp.ok {
            return Err(eyre!(
                "{}",
                resp.error
                    .unwrap_or_else(|| "OpenVINO health check failed".to_owned())
            ));
        }
        Ok(())
    }

    pub(crate) fn warm(&mut self, samples: &[f32]) -> Result<()> {
        let _ = self.infer_raw(samples, None, WARMUP_MAX_NEW_TOKENS, true)?;
        self.last_run = Some(Instant::now());
        Ok(())
    }

    fn infer_raw(
        &mut self,
        samples: &[f32],
        context: Option<&str>,
        max_new_tokens: usize,
        warmup: bool,
    ) -> Result<TranscribeResponse> {
        match self.infer_once(samples, context, max_new_tokens, warmup) {
            Ok(resp) => Ok(resp),
            Err(first_error) => {
                // If the worker died unexpectedly, try restarting & reloading once.
                let worker_dead = self
                    .worker
                    .as_mut()
                    .is_none_or(|w| !matches!(w.child.try_wait(), Ok(None)));
                if !worker_dead {
                    return Err(first_error);
                }
                tracing::warn!(
                    error = format!("{first_error:#}"),
                    "OpenVINO worker exited unexpectedly; restarting worker"
                );
                self.spawn_and_load()?;
                self.infer_once(samples, context, max_new_tokens, warmup)
            }
        }
    }

    fn infer_once(
        &mut self,
        samples: &[f32],
        context: Option<&str>,
        max_new_tokens: usize,
        warmup: bool,
    ) -> Result<TranscribeResponse> {
        let worker = self
            .worker
            .as_mut()
            .ok_or_else(|| eyre!("OpenVINO worker is not running"))?;
        let req = TranscribeRequest {
            op: "transcribe",
            n_samples: samples.len(),
            language: self.language.as_deref(),
            context,
            max_new_tokens,
            warmup,
        };
        worker.send_transcribe(&req, samples)?;
        let resp: TranscribeResponse = worker.recv_json()?;
        if !resp.ok {
            return Err(eyre!(
                "{}",
                resp.error
                    .unwrap_or_else(|| "OpenVINO transcription failed".to_owned())
            ));
        }
        tracing::debug!(
            audio_ms = samples.len() / 16,
            infer_ms = resp.infer_ms,
            tokens = resp.tokens,
            rss_mb = resp.rss_mb,
            "OpenVINO transcription complete"
        );
        Ok(resp)
    }

    pub(crate) fn run(&mut self, samples: &[f32]) -> Result<String> {
        // Mirror OfflineGgufSession's vocabulary handling for qwen3_asr:
        // skip speechless clips before sending vocabulary terms, and apply
        // echo-drop, subtitle credit stripping, CJK spacing, and sounds-like.
        let terms = crate::dictation::vocabulary::transcription_terms(
            crate::dictation::vocabulary::MAX_QWEN_TERMS,
            crate::dictation::vocabulary::QWEN_VOCABULARY_CHARS,
        );
        if crate::transcription::speech_detector::holds_no_speech(samples) {
            tracing::info!(
                audio_ms = samples.len() / 16,
                "skipped a whole-clip OpenVINO run with no speech"
            );
            return Ok(String::new());
        }
        let context = (!terms.is_empty()).then(|| terms.join(" "));
        let resp = self.infer_raw(samples, context.as_deref(), DEFAULT_MAX_NEW_TOKENS, false)?;
        self.last_run = Some(Instant::now());

        let mut transcript = transcribe_cpp::Transcript {
            text: resp.text,
            ..Default::default()
        };
        if !terms.is_empty() {
            crate::transcription::prompt_echo::drop_vocabulary_echo(&mut transcript, &terms);
        }
        if let Some((kept, _)) = crate::transcription::subtitle_credits::strip(&transcript.text) {
            transcript.text = kept;
        }
        transcript.text = crate::transcription::cjk_spacing::tidy(&transcript.text);
        crate::dictation::vocabulary::correct_sounds_like(&mut transcript);
        Ok(transcript.text)
    }

    pub(crate) fn transcribe_chunked(
        &mut self,
        samples: &[f32],
        max_audio_samples: Option<usize>,
    ) -> Result<String> {
        let Some(max_samples) =
            max_audio_samples.filter(|&max_samples| samples.len() > max_samples)
        else {
            return self.run(samples).wrap_err("transcription failed");
        };
        let mut output = Vec::new();
        for range in chunk_ranges(samples, max_samples) {
            let piece = &samples[range];
            if job_cancel().is_some_and(|cancel| cancel.is_cancelled()) {
                return Err(eyre!("transcription was cancelled"));
            }
            if !chunk_may_hold_speech(piece) {
                tracing::info!(
                    chunk_ms = piece.len() / 16,
                    "skipped a chunk of a long clip with no speech"
                );
                continue;
            }
            let mut chunk = piece.to_vec();
            crate::dictation::pad_for_parakeet(&mut chunk);
            let text = self.run(&chunk).wrap_err("transcription failed")?;
            let text = text.trim();
            if !text.is_empty() {
                output.push(text.to_owned());
            }
        }
        Ok(crate::transcription::cjk_spacing::tidy(
            &crate::transcription::cjk_spacing::join_pieces(output.iter().map(String::as_str)),
        ))
    }

    pub(crate) fn transcribe_chunked_timed(
        &mut self,
        samples: &[f32],
        max_audio_samples: Option<usize>,
    ) -> Result<Transcript> {
        let _ = sample_offset_ms;
        let text = self.transcribe_chunked(samples, max_audio_samples)?;
        Ok(Transcript {
            text,
            ..Default::default()
        })
    }
}

impl Drop for OpenVinoSession {
    fn drop(&mut self) {
        if let Some(mut worker) = self.worker.take() {
            tracing::debug!(
                model_dir = %self.config.model_dir.display(),
                "shutting down OpenVINO worker"
            );
            worker.shutdown();
        }
    }
}

/// The model session a [`LocalTranscriber`](super::local_transcriber::LocalTranscriber)
/// runs: native ggml, or the OpenVINO worker for `qwen3_asr`.
pub(crate) enum LocalSession {
    Gguf(OfflineGgufSession),
    OpenVino(OpenVinoSession),
}

impl LocalSession {
    pub(crate) fn is_openvino_gpu(&self) -> bool {
        matches!(self, Self::OpenVino(ov) if ov.is_gpu())
    }

    pub(crate) fn ran_recently(&self) -> bool {
        match self {
            Self::Gguf(session) => session.ran_recently(),
            Self::OpenVino(session) => session.ran_recently(),
        }
    }

    pub(crate) fn stream_options(&self) -> Option<&transcribe_cpp::StreamOptions> {
        match self {
            Self::Gguf(session) => session.stream_options(),
            Self::OpenVino(_) => None,
        }
    }

    pub(crate) fn supports_streaming(&self) -> bool {
        match self {
            Self::Gguf(session) => session.supports_streaming(),
            Self::OpenVino(_) => false,
        }
    }

    pub(crate) fn refresh_stream(&mut self, options: &RunOptions) {
        if let Self::Gguf(session) = self {
            session.refresh_stream(options);
        }
    }

    pub(crate) fn streams_buffered_parakeet(&mut self) -> bool {
        match self {
            Self::Gguf(session) => session.streams_buffered_parakeet(),
            Self::OpenVino(_) => false,
        }
    }

    pub(crate) fn with_stream<R>(
        &mut self,
        options: &RunOptions,
        stream_options: &transcribe_cpp::StreamOptions,
        cancel: &transcribe_cpp::CancelToken,
        drive: impl FnOnce(&mut transcribe_cpp::Stream<'_>) -> R,
    ) -> transcribe_cpp::Result<R> {
        match self {
            Self::Gguf(session) => session.with_stream(options, stream_options, cancel, drive),
            Self::OpenVino(_) => Err(transcribe_cpp::Error::Unsupported(
                "OpenVINO backend does not support live streaming".to_owned(),
            )),
        }
    }

    pub(crate) fn warm(&mut self, samples: &[f32], options: &RunOptions) -> Result<()> {
        match self {
            Self::Gguf(session) => session
                .warm(samples, options)
                .map(drop)
                .wrap_err("transcription failed"),
            Self::OpenVino(session) => session.warm(samples),
        }
    }

    pub(crate) fn run(
        &mut self,
        samples: &[f32],
        options: &RunOptions,
    ) -> Result<transcribe_cpp::Transcript> {
        match self {
            Self::Gguf(session) => session
                .run(samples, options)
                .wrap_err("transcription failed"),
            Self::OpenVino(session) => {
                session.run(samples).map(|text| transcribe_cpp::Transcript {
                    text,
                    ..Default::default()
                })
            }
        }
    }

    pub(crate) fn transcribe_chunked(
        &mut self,
        samples: &[f32],
        options: &RunOptions,
        max_audio_samples: Option<usize>,
    ) -> Result<String> {
        match self {
            Self::Gguf(session) => session.transcribe_chunked(samples, options, max_audio_samples),
            Self::OpenVino(session) => session.transcribe_chunked(samples, max_audio_samples),
        }
    }

    pub(crate) fn transcribe_chunked_timed(
        &mut self,
        samples: &[f32],
        options: &RunOptions,
        max_audio_samples: Option<usize>,
    ) -> Result<crate::transcription::transcript::Transcript> {
        match self {
            Self::Gguf(session) => {
                session.transcribe_chunked_timed(samples, options, max_audio_samples)
            }
            Self::OpenVino(session) => session.transcribe_chunked_timed(samples, max_audio_samples),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transcription::models::definition;

    #[test]
    fn maps_iso_codes_to_qwen3_language_names() {
        assert_eq!(qwen3_language_name("ko").as_deref(), Some("Korean"));
        assert_eq!(qwen3_language_name("en").as_deref(), Some("English"));
        assert_eq!(qwen3_language_name("ja").as_deref(), Some("Japanese"));
        assert_eq!(qwen3_language_name("zh").as_deref(), Some("Chinese"));
        assert_eq!(qwen3_language_name("auto"), None);
        assert_eq!(qwen3_language_name(""), None);
    }

    #[test]
    fn non_qwen3_models_never_resolve_to_openvino() {
        let parakeet = definition(TranscriptionModelId::ParakeetV3);
        let selection = TranscriptionSelection {
            model: TranscriptionModelId::ParakeetV3,
            language: "en".into(),
        };
        assert!(resolve(&parakeet, &selection, TranscriptionDevice::Auto).is_none());

        let whisper = definition(TranscriptionModelId::WhisperLargeV3Turbo);
        let selection = TranscriptionSelection {
            model: TranscriptionModelId::WhisperLargeV3Turbo,
            language: "ko".into(),
        };
        assert!(resolve(&whisper, &selection, TranscriptionDevice::Auto).is_none());
    }

    #[test]
    fn sidecar_json_resolves_relative_model_dir() {
        let tmp = std::env::temp_dir().join(format!("hex-ov-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let ov_dir = tmp.join("ov-ir");
        std::fs::create_dir_all(&ov_dir).unwrap();
        std::fs::write(ov_dir.join("openvino_audio_encoder_model.xml"), b"<net/>").unwrap();
        std::fs::write(ov_dir.join("openvino_language_model.xml"), b"<net/>").unwrap();
        let sidecar = tmp.join("9d776b555f822e91.openvino.json");
        std::fs::write(
            &sidecar,
            r#"{"model_dir":"ov-ir","device":"GPU","kv_cache_precision":"f16"}"#,
        )
        .unwrap();

        let gguf = tmp.join("9d776b555f822e91.gguf");
        let manifest =
            resolve_sidecar_near(&gguf, TranscriptionModelId::Qwen3Asr06B).expect("sidecar");
        assert_eq!(manifest.model_dir, ov_dir);
        assert!(is_valid_openvino_dir(&manifest.model_dir));

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn embedded_worker_includes_normalization_vad_gate_and_latency_hints() {
        assert!(WORKER_SCRIPT.contains("def normalize_text("));
        assert!(WORKER_SCRIPT.contains("def _should_skip_silent_audio("));
        assert!(WORKER_SCRIPT.contains("PERFORMANCE_HINT"));
        assert!(WORKER_SCRIPT.contains("NUM_STREAMS"));
        assert!(WORKER_SCRIPT.contains("HEX_OV_SPEC"));
    }

    #[test]
    fn transcribe_request_serializes_warmup_only_when_true() {
        let normal = serde_json::to_string(&TranscribeRequest {
            op: "transcribe",
            n_samples: 16000,
            language: Some("Korean"),
            context: None,
            max_new_tokens: 300,
            warmup: false,
        })
        .unwrap();
        assert!(!normal.contains("warmup"));

        let warm = serde_json::to_string(&TranscribeRequest {
            op: "transcribe",
            n_samples: 16000,
            language: Some("Korean"),
            context: None,
            max_new_tokens: 16,
            warmup: true,
        })
        .unwrap();
        assert!(warm.contains("\"warmup\":true"));
    }
}
