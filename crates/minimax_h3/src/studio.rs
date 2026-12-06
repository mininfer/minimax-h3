//! Native Slint desktop Studio UI controller for MiniMax H3 on Burn / Metal.
//!
//! Available when compiled with the default `ui` Cargo feature. Manages local workspace state
//! under `~/.local/share/minimax-h3-studio` (`models.json` and `jobs/<id>/job.json`), auto-discovers
//! checkpoints under `~/ComfyUI/models`, and runs generation
//! jobs in an isolated child process (`minimax_h3 generate <job>/request.json`) whose `H3_STAGE`
//! and `denoise` stderr markers drive live 6-stage progress and ETA updates.

use crate::{conditioning::Input, media, pipeline::Generate};
use anyhow::Result;
use rand::Rng;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use slint::{ComponentHandle, ModelRc, SharedString, Timer, TimerMode, VecModel};
use std::{
    cell::RefCell,
    fs,
    io::{BufRead, BufReader, Write},
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, Stdio},
    rc::Rc,
    sync::{Arc, Mutex},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

#[allow(missing_docs)]
mod slint_generated {
    slint::include_modules!();
}
use slint_generated::*;

const VIDEO_SIZES: [(&str, u32, u32); 5] = [
    ("Landscape · 320 × 192", 320, 192),
    ("Portrait · 192 × 320", 192, 320),
    ("Square · 256 × 256", 256, 256),
    ("Landscape · 512 × 288", 512, 288),
    ("Portrait · 288 × 512", 288, 512),
];

const IMAGE_SIZES: [(&str, u32, u32); 8] = [
    ("Square · 2048 × 2048", 2048, 2048),
    ("Landscape · 2048 × 1536", 2048, 1536),
    ("Portrait · 1536 × 2048", 1536, 2048),
    ("Square · 1024 × 1024", 1024, 1024),
    ("Landscape · 1344 × 768", 1344, 768),
    ("Portrait · 768 × 1344", 768, 1344),
    ("Square · 512 × 512", 512, 512),
    ("Fast Check · 256 × 256", 256, 256),
];

const VIDEO_FRAMES: [(&str, u32); 5] = [
    ("1.63s (39 frames)", 39),
    ("3.04s (73 frames)", 73),
    ("4.46s (107 frames)", 107),
    ("5.17s (124 frames)", 124),
    ("0.21s · Check (5 frames)", 5),
];

const VIDEO_EXAMPLES: [&str; 3] = [
    "A small red toy car drives slowly across a sunlit wooden table. The wheels make a soft rolling sound. Static camera, natural daylight.",
    "Warm amber lamp light inside a quiet rainy cafe at night, raindrops streaking down the window glass, gentle rain ambience and soft acoustic guitar.",
    "Golden sunset ocean waves rolling onto wet dark sand in slow motion, foam glistening, calm surf sound and distant seagulls.",
];

const IMAGE_EXAMPLES: [&str; 3] = [
    "Editorial studio portrait of a ceramic artisan holding a glazed celadon bowl by a tall north-facing window, natural film grain, crisp directional lighting.",
    "Architectural photograph of a minimalist timber pavilion beside a misty alpine lake at dawn, mirror reflection, crisp signage reading 'NORTH PAVILION'.",
    "Overhead flat-lay of freshly baked sourdough bread, linen napkin, olive oil carafe, and handwritten menu card on weathered oak, warm morning sunlight.",
];

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
struct Models {
    fl2va: String,
    ref2va: String,
    #[serde(default)]
    image_dit: String,
    text_encoder: String,
    tokenizer: String,
    video_vae: String,
    #[serde(default)]
    image_vae: String,
    audio_vae: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct MediaEntry {
    kind: String,
    path: String,
    #[serde(default)]
    use_soundtrack: bool,
    #[serde(default)]
    soundtrack: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    dimensions: Option<[usize; 2]>,
}

impl MediaEntry {
    fn from_condition(input: Input, run_dir: &Path) -> Self {
        let (kind, path, dimensions, soundtrack) = match input {
            Input::FirstFrame { path } => ("first_frame", path, None, None),
            Input::LastFrame { path } => ("last_frame", path, None, None),
            Input::Audio { path } => ("audio", path, None, None),
            Input::Image {
                path,
                width,
                height,
            } => ("image", path, Some([width, height]), None),
            Input::Video {
                path,
                width,
                height,
                soundtrack,
            } => ("video", path, Some([width, height]), soundtrack),
        };
        let path = run_dir.join(path);
        let use_soundtrack = soundtrack.is_some();
        let soundtrack = soundtrack.map(|p| run_dir.join(p)).filter(|p| *p != path);
        Self {
            kind: kind.into(),
            path: path.display().to_string(),
            use_soundtrack,
            soundtrack: soundtrack.map(|p| p.display().to_string()),
            dimensions,
        }
    }

    fn condition(&self, image_mode: bool) -> std::result::Result<Input, String> {
        let path = PathBuf::from(&self.path);
        if !path.is_file() {
            return Err(format!("Media file not found: {}", self.path));
        }
        let [width, height] =
            self.dimensions
                .unwrap_or(if image_mode { [0, 0] } else { [128, 128] });
        match self.kind.as_str() {
            "first_frame" => Ok(Input::FirstFrame { path }),
            "last_frame" => Ok(Input::LastFrame { path }),
            "audio" => Ok(Input::Audio { path }),
            "image" => Ok(Input::Image {
                path,
                width,
                height,
            }),
            "video" => {
                let soundtrack = if let Some(s) = &self.soundtrack {
                    Some(s.into())
                } else {
                    self.use_soundtrack.then(|| path.clone())
                };
                Ok(Input::Video {
                    path,
                    width,
                    height,
                    soundtrack,
                })
            }
            other => Err(format!("Unsupported media kind: {other}")),
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Draft {
    prompt: String,
    mode: String,
    width: u32,
    height: u32,
    frames: u32,
    iterations: u32,
    seed: u64,
    media: Vec<MediaEntry>,
}

impl Draft {
    fn is_image(&self) -> bool {
        self.mode == "image"
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Job {
    id: String,
    created: u64,
    draft: Draft,
    status: String,
    stage: String,
    step: u32,
    elapsed: f64,
    output: String,
    error: Option<String>,
    logs: Vec<String>,
    #[serde(default)]
    imported: bool,
    #[serde(default)]
    step_seconds: Vec<f64>,
}

fn now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

fn save_atomic(path: &Path, data: &impl Serialize) -> std::result::Result<(), String> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p).map_err(|e| e.to_string())?;
    }
    let tmp = path.with_extension("tmp");
    let bytes = serde_json::to_vec_pretty(data).map_err(|e| e.to_string())?;
    fs::write(&tmp, bytes).map_err(|e| e.to_string())?;
    fs::rename(tmp, path).map_err(|e| e.to_string())
}

fn first_existing(paths: &[PathBuf]) -> String {
    paths
        .iter()
        .find(|p| p.exists())
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default()
}

impl Models {
    fn discover(home: &Path) -> Self {
        let base = home.join("ComfyUI/models");
        Self {
            fl2va: first_existing(&[
                base.join("diffusion_models/minimax_h3_fl2va_pruned_bf16.safetensors"),
                base.join("diffusion_models/minimax_h3_fl2va_hyperflow_flash_14b-Q4_K_M.gguf"),
            ]),
            ref2va: first_existing(&[
                base.join("diffusion_models/minimax_h3_ref2va_pruned_bf16.safetensors"),
                base.join("diffusion_models/minimax_h3_ref2va_hyperflow_flash_14b-Q4_K_M.gguf"),
            ]),
            image_dit: first_existing(&[
                base.join("diffusion_models/minimax_h3_image_bf16.safetensors"),
                base.join("diffusion_models/minimax_h3_image_pruned_bf16.safetensors"),
                base.join("diffusion_models/minimax_h3_image_pruned-UD-Q4_K_XL.gguf"),
            ]),
            text_encoder: first_existing(&[
                base.join("text_encoders/qwen3vl_32b_minimax_h3-Q4_K_M.gguf"),
            ]),
            tokenizer: first_existing(&[
                base.join("text_encoders/qwen3vl_tokenizer/tokenizer.json"),
            ]),
            video_vae: first_existing(&[
                base.join("vae/minimax_h3_video_vae_fp16.safetensors"),
            ]),
            image_vae: first_existing(&[
                base.join("vae/minimax_h3_image_vae_fp16.safetensors"),
                base.join("vae/minimax_h3_video_vae_fp16.safetensors"),
            ]),
            audio_vae: first_existing(&[
                base.join("vae/minimax_h3_audio_vae_fp32.safetensors"),
            ]),
        }
    }

    fn missing_for_mode(&self, mode: &str) -> Vec<&'static str> {
        let ok = |s: &str| !s.is_empty() && Path::new(s).exists();
        if mode == "image" {
            let mut m = Vec::new();
            if !ok(&self.image_dit) {
                m.push("H3-Image DiT");
            }
            if !ok(&self.text_encoder) {
                m.push("Qwen3-VL GGUF");
            }
            if !ok(&self.tokenizer) {
                m.push("Tokenizer");
            }
            if !ok(&self.image_vae) && !ok(&self.video_vae) {
                m.push("Image VAE");
            }
            return m;
        }
        let mut m = Vec::new();
        if mode == "reference" {
            if !ok(&self.ref2va) {
                m.push("Ref2VA DiT");
            }
        } else if !ok(&self.fl2va) {
            m.push("FL2VA DiT");
        }
        if !ok(&self.text_encoder) {
            m.push("Qwen3-VL GGUF");
        }
        if !ok(&self.tokenizer) {
            m.push("Tokenizer");
        }
        if !ok(&self.video_vae) {
            m.push("Video VAE");
        }
        if !ok(&self.audio_vae) {
            m.push("Audio VAE");
        }
        m
    }
}

struct WorkerShared {
    models: Models,
    jobs: Vec<Job>,
    active_pid: Option<u32>,
    started: Option<Instant>,
}

struct WorkerStore {
    root: PathBuf,
    home: PathBuf,
    engine: PathBuf,
    workspace_lock: fs::File,
    inner: Mutex<WorkerShared>,
}

impl WorkerStore {
    fn open(home: PathBuf, engine: PathBuf) -> Result<Arc<Self>> {
        let root = home.join(".local/share/minimax-h3-studio");
        fs::create_dir_all(&root)?;
        let workspace_lock = fs::File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(root.join("studio.lock"))?;
        match workspace_lock.try_lock() {
            Ok(()) => {}
            Err(fs::TryLockError::WouldBlock) => {
                anyhow::bail!(
                    "Studio workspace {} is already in use by Studio or a generation job.",
                    root.display()
                );
            }
            Err(fs::TryLockError::Error(err)) => return Err(err.into()),
        }
        fs::create_dir_all(root.join("jobs"))?;

        let discovered = Models::discover(&home);
        let models_file = root.join("models.json");
        let models = if models_file.is_file() {
            let mut m: Models =
                serde_json::from_slice(&fs::read(&models_file)?).unwrap_or_else(|_| discovered.clone());
            if m.fl2va.is_empty() {
                m.fl2va = discovered.fl2va;
            }
            if m.ref2va.is_empty() {
                m.ref2va = discovered.ref2va;
            }
            if m.image_dit.is_empty() {
                m.image_dit = discovered.image_dit;
            }
            if m.image_vae.is_empty() {
                m.image_vae = discovered.image_vae;
            }
            m
        } else {
            discovered
        };

        let mut jobs = Vec::new();
        if let Ok(entries) = fs::read_dir(root.join("jobs")) {
            for entry in entries.flatten() {
                let job_file = entry.path().join("job.json");
                if let Ok(bytes) = fs::read(&job_file)
                    && let Ok(mut job) = serde_json::from_slice::<Job>(&bytes)
                {
                    if matches!(job.status.as_str(), "running" | "cancelling") {
                        job.status = "interrupted".into();
                        job.error = Some(
                            "Previous Studio session exited before generation finished.".into(),
                        );
                        let _ = save_atomic(&job_file, &job);
                    }
                    // Older imported drafts omitted the media even when request.json recorded it.
                    if job.imported && job.draft.mode != "text" && job.draft.media.is_empty() {
                        let dir = Path::new(&job.output);
                        if let Ok(req) = Generate::from_case(&dir.join("request.json"), dir.to_owned())
                            && !req.conditions.is_empty()
                        {
                            job.draft.media = req.conditions.into_iter()
                                .map(|item| MediaEntry::from_condition(item, dir))
                                .collect();
                            let _ = save_atomic(&job_file, &job);
                        }
                    }
                    jobs.push(job);
                }
            }
        }
        jobs.sort_by_key(|j| std::cmp::Reverse(j.created));

        Ok(Arc::new(Self {
            root,
            home,
            engine,
            workspace_lock,
            inner: Mutex::new(WorkerShared {
                models,
                jobs,
                active_pid: None,
                started: None,
            }),
        }))
    }

    fn persist_job(&self, job: &Job) {
        let _ = save_atomic(&self.root.join("jobs").join(&job.id).join("job.json"), job);
    }

    fn build_request(&self, d: &Draft, m: &Models, output_dir: &Path) -> std::result::Result<Generate, String> {
        if d.prompt.trim().is_empty() || d.prompt.chars().count() > 4000 {
            return Err("Please enter a prompt between 1 and 4000 characters.".into());
        }
        let missing = m.missing_for_mode(&d.mode);
        if !missing.is_empty() {
            return Err(format!("Missing model weights: {}", missing.join(", ")));
        }

        if d.is_image() && d.media.len() > 16 {
            return Err("Image mode accepts at most 16 reference images.".into());
        }
        if d.mode != "text" && !d.is_image() && d.media.is_empty() {
            return Err("Please add at least one media item for Keyframes / Reference mode.".into());
        }
        let conditions = d.media.iter()
            .map(|item| item.condition(d.is_image()))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let (family, dit) = match d.mode.as_str() {
            "image" => ("image", &m.image_dit),
            "reference" => ("ref2va", &m.ref2va),
            _ => ("fl2va", &m.fl2va),
        };
        let image_vae = d.is_image().then(|| {
            PathBuf::from(if m.image_vae.is_empty() { &m.video_vae } else { &m.image_vae })
        });
        Ok(Generate {
            dit: dit.into(),
            video_vae: if d.is_image() { PathBuf::new() } else { (&m.video_vae).into() },
            audio_vae: if d.is_image() { PathBuf::new() } else { (&m.audio_vae).into() },
            image_vae,
            text: None,
            text_encoder: Some((&m.text_encoder).into()),
            tokenizer: Some((&m.tokenizer).into()),
            prompt: Some(d.prompt.trim().into()),
            family: family.into(),
            conditions,
            width: d.width as usize,
            height: d.height as usize,
            frames: if d.is_image() { 1 } else { d.frames as usize },
            steps: d.iterations as usize + 1,
            seed: d.seed,
            output: output_dir.to_owned(),
            noise: None,
            stream_weights: true,
            trace_steps: false,
            save_intermediates: false,
            dtype: "f32".into(),
        })
    }

    fn start(self: &Arc<Self>, draft: Draft) -> std::result::Result<String, String> {
        let mut inner = self.inner.lock().unwrap();
        if inner.active_pid.is_some() {
            return Err("A generation job is already running.".into());
        }
        // The engine reads its request from a file. Give it the empty lock file
        // as stdin so the workspace stays locked if Studio exits before it does.
        let engine_lock = self.workspace_lock.try_clone().map_err(|e| e.to_string())?;
        let id = format!(
            "{}-{}",
            now_secs(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .subsec_millis()
        );
        let dir = self.root.join("jobs").join(&id);
        let req = self.build_request(&draft, &inner.models, &dir)?;
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        save_atomic(&dir.join("request.json"), &req)?;

        let job = Job {
            id: id.clone(),
            created: now_secs(),
            draft,
            status: "running".into(),
            stage: "preparing".into(),
            step: 0,
            elapsed: 0.0,
            output: dir.display().to_string(),
            error: None,
            logs: Vec::new(),
            imported: false,
            step_seconds: Vec::new(),
        };
        save_atomic(&dir.join("job.json"), &job)?;

        let log_out = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("engine.log"))
            .map_err(|e| e.to_string())?;

        let mut child = Command::new(&self.engine)
            .arg("generate")
            .arg(dir.join("request.json"))
            .current_dir(&dir)
            .stdin(Stdio::from(engine_lock))
            .stdout(log_out)
            .stderr(Stdio::piped())
            .process_group(0)
            .spawn()
            .map_err(|e| format!("Failed to spawn engine: {e}"))?;

        inner.active_pid = Some(child.id());
        inner.started = Some(Instant::now());
        inner.jobs.insert(0, job);

        let store = Arc::clone(self);
        let job_id = id.clone();
        std::thread::spawn(move || {
            let stderr = child.stderr.take().unwrap();
            let mut log_file = fs::OpenOptions::new()
                .append(true)
                .open(dir.join("engine.log"))
                .ok();
            for line in BufReader::new(stderr).lines().map_while(std::result::Result::ok) {
                if let Some(f) = log_file.as_mut() {
                    let _ = writeln!(f, "{line}");
                }
                let mut inner = store.inner.lock().unwrap();
                let elapsed = inner
                    .started
                    .map(|s| s.elapsed().as_secs_f64())
                    .unwrap_or(0.0);
                if let Some(j) = inner.jobs.iter_mut().find(|j| j.id == job_id) {
                    j.elapsed = elapsed;
                    if let Some(st) = line.strip_prefix("H3_STAGE ") {
                        j.stage = st.to_string();
                    } else if line.starts_with("Qwen layer ") {
                        j.stage = "conditioning".into();
                    } else if let Some(rest) = line.strip_prefix("denoise ")
                        && let Some(step_s) = rest.split('/').next()
                        && let Ok(step) = step_s.parse::<u32>()
                    {
                        j.stage = "denoise".into();
                        j.step = step;
                        if let Some(sec_s) = line.split(": ").nth(1).and_then(|s| s.strip_suffix('s'))
                            && let Ok(sec) = sec_s.parse::<f64>()
                        {
                            j.step_seconds.push(sec);
                        }
                    }
                    if j.logs.len() >= 200 {
                        j.logs.remove(0);
                    }
                    j.logs.push(line);
                }
            }

            let status = child.wait();
            let mut inner = store.inner.lock().unwrap();
            inner.active_pid = None;
            let elapsed = inner
                .started
                .take()
                .map(|s| s.elapsed().as_secs_f64())
                .unwrap_or(0.0);
            if let Some(j) = inner.jobs.iter_mut().find(|j| j.id == job_id) {
                j.elapsed = elapsed;
                let out_name = if j.draft.is_image() {
                    "output.png"
                } else {
                    "output.mp4"
                };
                if j.status == "cancelling" {
                    j.status = "cancelled".into();
                } else if status.is_ok_and(|s| s.success()) && dir.join(out_name).is_file() {
                    if !j.draft.is_image() && !dir.join("preview.png").is_file() {
                        let _ = media::extract_video_preview(
                            &dir.join("output.mp4"),
                            &dir.join("preview.png"),
                        );
                    }
                    j.status = "completed".into();
                    j.stage = "done".into();
                } else {
                    j.status = "failed".into();
                    let tail: Vec<String> =
                        j.logs.iter().rev().take(8).cloned().collect::<Vec<_>>();
                    let msg = tail.into_iter().rev().collect::<Vec<_>>().join("\n");
                    j.error = Some(if msg.is_empty() {
                        "Engine exited with an error.".into()
                    } else {
                        msg
                    });
                }
                let snapshot = j.clone();
                drop(inner);
                store.persist_job(&snapshot);
            }
        });

        Ok(id)
    }

    fn cancel(&self) -> std::result::Result<(), String> {
        let mut inner = self.inner.lock().unwrap();
        let pid = inner.active_pid.ok_or("No active job to cancel.")?;
        let mut snap = None;
        if let Some(j) = inner.jobs.iter_mut().find(|j| j.status == "running") {
            j.status = "cancelling".into();
            snap = Some(j.clone());
        }
        unsafe {
            libc::kill(-(pid as i32), libc::SIGKILL);
        }
        drop(inner);
        if let Some(j) = snap {
            self.persist_job(&j);
        }
        Ok(())
    }

    fn import_dir(&self, path: &Path) -> std::result::Result<String, String> {
        let has_out = path.join("output.mp4").is_file() || path.join("output.png").is_file();
        if !has_out || !path.join("request.json").is_file() {
            return Err("Selected folder must contain request.json and output.mp4 / output.png.".into());
        }
        let run: Value = fs::read(path.join("run.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or(Value::Null);

        let canon = path
            .canonicalize()
            .map_err(|e| e.to_string())?
            .display()
            .to_string();
        if !path.join("output.png").is_file()
            && path.join("output.mp4").is_file()
            && !path.join("preview.png").is_file()
        {
            let _ = media::extract_video_preview(&path.join("output.mp4"), &path.join("preview.png"));
        }

        let mut inner = self.inner.lock().unwrap();
        if let Some(existing) = inner.jobs.iter().find(|j| j.output == canon) {
            return Ok(existing.id.clone());
        }
        let request = Generate::from_case(&path.join("request.json"), path.to_owned())
            .map_err(|e| format!("Cannot read imported request: {e}"))?;
        let is_image = request.family == "image" || path.join("output.png").is_file();
        let mode = if is_image {
            "image"
        } else if request.family == "ref2va" {
            "reference"
        } else if !request.conditions.is_empty() {
            "keyframes"
        } else {
            "text"
        };
        let draft = Draft {
            prompt: request.prompt.unwrap_or_default(),
            mode: mode.into(),
            width: request.width as u32,
            height: request.height as u32,
            frames: request.frames as u32,
            iterations: request.steps.saturating_sub(1) as u32,
            seed: request.seed,
            media: request.conditions.into_iter()
                .map(|item| MediaEntry::from_condition(item, Path::new(&canon)))
                .collect(),
        };
        let id = format!("import-{}-{}", now_secs(), inner.jobs.len());
        let job = Job {
            id: id.clone(),
            created: now_secs(),
            draft,
            status: "completed".into(),
            stage: "done".into(),
            step: 0,
            elapsed: run["total_seconds"].as_f64().unwrap_or(0.0),
            output: canon,
            error: None,
            logs: Vec::new(),
            imported: true,
            step_seconds: Vec::new(),
        };
        inner.jobs.insert(0, job.clone());
        drop(inner);
        self.persist_job(&job);
        Ok(id)
    }
}

struct UiState {
    mode: String,
    media: Vec<MediaEntry>,
    editing_models: Models,
    selected_job_id: String,
    loaded_preview_for: String,
    history_page: usize,
}

fn format_duration(secs: f64) -> String {
    let s = secs.round().max(0.0) as u64;
    if s < 60 {
        format!("{s}s")
    } else if s < 3600 {
        format!("{}m {:02}s", s / 60, s % 60)
    } else {
        format!("{}h {:02}m", s / 3600, (s % 3600) / 60)
    }
}

fn show_toast(ui: &StudioWindow, msg: &str, is_error: bool) {
    ui.set_notice_text(msg.into());
    ui.set_notice_is_error(is_error);
    ui.set_notice_visible(true);
}

fn current_draft(ui: &StudioWindow, st: &UiState) -> Draft {
    let idx = ui.get_size_index().max(0) as usize;
    let (width, height) = if st.mode == "image" {
        let (_, w, h) = IMAGE_SIZES[idx.min(IMAGE_SIZES.len() - 1)];
        (w, h)
    } else {
        let (_, w, h) = VIDEO_SIZES[idx.min(VIDEO_SIZES.len() - 1)];
        (w, h)
    };
    let fidx = ui.get_frame_index().max(0) as usize;
    let frames = if st.mode == "image" {
        1
    } else {
        VIDEO_FRAMES[fidx.min(VIDEO_FRAMES.len() - 1)].1
    };
    let seed = ui.get_seed_text().trim().parse::<u64>().unwrap_or(42);
    Draft {
        prompt: ui.get_prompt().to_string(),
        mode: st.mode.clone(),
        width,
        height,
        frames,
        iterations: ui.get_iterations().clamp(1, 50) as u32,
        seed,
        media: st.media.clone(),
    }
}

fn refresh_model_slots_ui(ui: &StudioWindow, m: &Models) {
    let slots = [
        ("fl2va", "FL2VA DiT (Text / Keyframes)", &m.fl2va),
        ("ref2va", "Ref2VA DiT (Reference Media)", &m.ref2va),
        ("image_dit", "H3-Image DiT (Image Generation)", &m.image_dit),
        ("text_encoder", "Qwen3-VL 32B Encoder (.gguf)", &m.text_encoder),
        ("tokenizer", "Qwen3-VL Tokenizer (tokenizer.json)", &m.tokenizer),
        ("video_vae", "3D Video VAE (.safetensors)", &m.video_vae),
        ("image_vae", "2D H3-Image VAE (.safetensors)", &m.image_vae),
        ("audio_vae", "Stereo Audio VAE (.safetensors)", &m.audio_vae),
    ];
    let vec: Vec<ModelSlotData> = slots
        .into_iter()
        .map(|(k, label, path)| ModelSlotData {
            key: k.into(),
            label: label.into(),
            path: path.as_str().into(),
            ready: !path.is_empty() && Path::new(path).exists(),
        })
        .collect();
    ui.set_model_slots(ModelRc::new(VecModel::from(vec)));
}

fn refresh_media_ui(ui: &StudioWindow, st: &UiState) {
    let items: Vec<MediaItemData> = st
        .media
        .iter()
        .enumerate()
        .map(|(i, m)| {
            let kind_label = match m.kind.as_str() {
                "first_frame" => "First",
                "last_frame" => "Last",
                "image" => "Image",
                "audio" => "Audio",
                "video" => "Video",
                _ => "Media",
            };
            let name = Path::new(&m.path)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| m.path.clone());
            let soundtrack_label = match &m.soundtrack {
                Some(p) => {
                    let fname = Path::new(p)
                        .file_name()
                        .map(|s| s.to_string_lossy().into_owned())
                        .unwrap_or_else(|| p.clone());
                    format!("Audio: {fname}")
                }
                None => "Custom Audio...".to_string(),
            };
            MediaItemData {
                index: i as i32,
                kind_label: kind_label.into(),
                name: name.into(),
                path: m.path.clone().into(),
                is_video: m.kind == "video",
                use_soundtrack: m.use_soundtrack,
                soundtrack_label: soundtrack_label.into(),
            }
        })
        .collect();
    ui.set_media_items(ModelRc::new(VecModel::from(items)));
    ui.set_media_summary(format!("{} selected · Manage Media", st.media.len()).into());
    let hint = match st.mode.as_str() {
        "keyframes" => "Add up to 1 First Frame and/or 1 Last Frame image.",
        "reference" => "Add up to 9 images (<Picture N>), 3 audio clips (<Audio N>), or 3 videos (<Video N>).",
        "image" => "Optional: add up to 16 reference images and refer to them as Picture 1..16.",
        _ => "",
    };
    ui.set_media_hint(hint.into());
}

fn sync_ui(ui: &StudioWindow, store: &WorkerStore, st: &mut UiState) {
    let inner = store.inner.lock().unwrap();
    let elapsed_live = inner.started.map(|s| s.elapsed().as_secs_f64());
    let busy = inner.active_pid.is_some();
    let models = inner.models.clone();
    let mut jobs = inner.jobs.clone();
    drop(inner);

    if let Some(el) = elapsed_live
        && let Some(j) = jobs.iter_mut().find(|j| matches!(j.status.as_str(), "running" | "cancelling"))
    {
        j.elapsed = el;
    }

    ui.set_busy(busy);
    ui.set_storage_path(store.root.display().to_string().into());

    let missing = models.missing_for_mode(&st.mode);
    ui.set_models_ready(missing.is_empty());
    if missing.is_empty() {
        ui.set_model_status_text("All required model files are available for this mode.".into());
    } else {
        ui.set_model_status_text(format!("Missing for this mode: {}.", missing.join(", ")).into());
    }

    // Estimate for composer
    let draft = current_draft(ui, st);
    let completed_same: Vec<&Job> = jobs
        .iter()
        .filter(|j| j.status == "completed" && !j.imported && j.draft.mode == draft.mode && j.elapsed > 0.0)
        .collect();
    if let Some(last) = completed_same.first() {
        let step_ratio = draft.iterations as f64 / last.draft.iterations.max(1) as f64;
        let est = last.elapsed * step_ratio.clamp(0.25, 6.0);
        ui.set_estimate_time(format!("~{}", format_duration(est)).into());
        ui.set_estimate_basis(format!("Based on {} local run(s)", completed_same.len()).into());
    } else {
        ui.set_estimate_time("Measured on run".into());
        ui.set_estimate_basis("".into());
    }

    // Select active or latest job if none selected
    if st.selected_job_id.is_empty()
        && let Some(first) = jobs.first()
    {
        st.selected_job_id = first.id.clone();
    }

    // History pagination (4 cards per page)
    let per_page = 4usize;
    let total_pages = jobs.len().div_ceil(per_page).max(1);
    if st.history_page >= total_pages {
        st.history_page = total_pages - 1;
    }
    ui.set_history_count_text(if jobs.is_empty() {
        "".into()
    } else {
        format!("({})", jobs.len()).into()
    });
    ui.set_history_page_text(format!("{} / {}", st.history_page + 1, total_pages).into());
    ui.set_can_history_prev(st.history_page > 0);
    ui.set_can_history_next(st.history_page + 1 < total_pages);

    let start_idx = st.history_page * per_page;
    let cards: Vec<HistoryCardData> = jobs
        .iter()
        .skip(start_idx)
        .take(per_page)
        .map(|j| {
            let icon = match j.draft.mode.as_str() {
                "image" => "IMG",
                "keyframes" => "KEY",
                "reference" => "REF",
                _ => "VID",
            };
            let status_txt = match j.status.as_str() {
                "completed" => format_duration(j.elapsed),
                "running" => format!("Step {}/{}", j.step, j.draft.iterations),
                "cancelling" => "Stopping".into(),
                "cancelled" => "Cancelled".into(),
                "interrupted" => "Interrupted".into(),
                _ => "Failed".into(),
            };
            let meta = if j.draft.is_image() {
                format!("{}×{} · {} steps", j.draft.width, j.draft.height, j.draft.iterations)
            } else {
                format!(
                    "{}×{} · {}f · {} steps",
                    j.draft.width, j.draft.height, j.draft.frames, j.draft.iterations
                )
            };
            HistoryCardData {
                id: j.id.clone().into(),
                icon: icon.into(),
                status: status_txt.into(),
                prompt: j.draft.prompt.clone().into(),
                meta: meta.into(),
                selected: j.id == st.selected_job_id,
            }
        })
        .collect();
    ui.set_history_items(ModelRc::new(VecModel::from(cards)));

    // Preview panel for selected job
    let Some(sel) = jobs.iter().find(|j| j.id == st.selected_job_id) else {
        ui.set_preview_state("empty".into());
        ui.set_preview_badge("Idle".into());
        ui.set_show_progress(false);
        ui.set_show_result_info(false);
        ui.set_show_result_actions(false);
        return;
    };

    ui.set_selected_job_id(sel.id.clone().into());
    ui.set_preview_is_image(sel.draft.is_image());
    let has_log_file = Path::new(&sel.output).join("engine.log").is_file() || !sel.logs.is_empty();
    ui.set_has_logs(has_log_file);

    match sel.status.as_str() {
        "running" | "cancelling" => {
            ui.set_preview_state("running".into());
            ui.set_preview_badge("Running".into());
            ui.set_show_progress(true);
            ui.set_show_result_info(false);
            ui.set_show_result_actions(false);
            ui.set_cancelling(sel.status == "cancelling");
            ui.set_elapsed_text(format_duration(sel.elapsed).into());

            let (stage_idx, title) = match sel.stage.as_str() {
                "preparing" => (0usize, "1/6 · Preparing Workspace"),
                "conditioning" => (1, "2/6 · Encoding Multimodal Prompt (Qwen3-VL)"),
                "refiner" => (2, "3/6 · Refining Text Tokens"),
                "denoise" => (3, "4/6 · Denoising Latents (DiT)"),
                "video_decode" | "image_decode" => (4, "5/6 · Decoding Visual Latents (VAE)"),
                "audio_decode" | "mux" => (5, "6/6 · Decoding Audio & Muxing"),
                _ => (0, "Working..."),
            };
            ui.set_stage_title(title.into());
            let mut segs = [0i32; 6];
            for (k, v) in segs.iter_mut().enumerate() {
                *v = if k < stage_idx {
                    2
                } else if k == stage_idx {
                    1
                } else {
                    0
                };
            }
            ui.set_stage_segments(ModelRc::new(VecModel::from(segs.to_vec())));

            let total_iters = sel.draft.iterations.max(1) as f32;
            let ratio = match stage_idx {
                0 => 0.03,
                1 => 0.12,
                2 => 0.20,
                3 => 0.22 + 0.60 * (sel.step as f32 / total_iters).clamp(0.0, 1.0),
                4 => 0.88,
                _ => 0.96,
            };
            ui.set_progress_ratio(ratio);
            ui.set_progress_detail(
                if sel.stage == "denoise" {
                    format!("Denoising step {} / {}", sel.step, sel.draft.iterations)
                } else {
                    sel.logs.last().cloned().unwrap_or_default()
                }
                .into(),
            );

            if !sel.step_seconds.is_empty() && sel.step < sel.draft.iterations {
                let avg =
                    sel.step_seconds.iter().sum::<f64>() / sel.step_seconds.len() as f64;
                let rem = avg * (sel.draft.iterations - sel.step) as f64;
                ui.set_remaining_text(format!("~{} remaining in DiT", format_duration(rem)).into());
                ui.set_remaining_basis(format!("{avg:.1}s / step").into());
            } else {
                ui.set_remaining_text("".into());
                ui.set_remaining_basis("".into());
            }
        }
        "completed" => {
            ui.set_preview_state("completed".into());
            ui.set_preview_badge(if sel.imported {
                "Imported".into()
            } else {
                format!("Completed in {}", format_duration(sel.elapsed)).into()
            });
            ui.set_show_progress(false);
            ui.set_show_result_info(true);
            ui.set_show_result_actions(true);
            ui.set_export_label(if sel.draft.is_image() {
                "Save Image".into()
            } else {
                "Save Video".into()
            });
            ui.set_result_title(sel.draft.prompt.clone().into());
            ui.set_result_meta(
                if sel.draft.is_image() {
                    format!(
                        "{}×{} · {} steps · Seed {}",
                        sel.draft.width, sel.draft.height, sel.draft.iterations, sel.draft.seed
                    )
                } else {
                    format!(
                        "{}×{} · {} frames · {} steps · Seed {}",
                        sel.draft.width,
                        sel.draft.height,
                        sel.draft.frames,
                        sel.draft.iterations,
                        sel.draft.seed
                    )
                }
                .into(),
            );

            let preview_key = format!("{}:completed", sel.id);
            if st.loaded_preview_for != preview_key {
                let dir = Path::new(&sel.output);
                let img_path = if sel.draft.is_image() {
                    dir.join("output.png")
                } else {
                    let p = dir.join("preview.png");
                    if !p.is_file() && dir.join("output.mp4").is_file() {
                        let _ = media::extract_video_preview(&dir.join("output.mp4"), &p);
                    }
                    p
                };
                if let Ok(img) = slint::Image::load_from_path(&img_path) {
                    ui.set_preview_image(img);
                    ui.set_has_preview_image(true);
                } else {
                    ui.set_has_preview_image(false);
                }
                st.loaded_preview_for = preview_key;
            }
        }
        other => {
            ui.set_preview_state("error".into());
            ui.set_preview_badge(other.into());
            ui.set_show_progress(false);
            ui.set_show_result_info(false);
            ui.set_show_result_actions(true);
            ui.set_preview_error_title(match other {
                "cancelled" => "Generation Cancelled".into(),
                "interrupted" => "Generation Interrupted".into(),
                _ => "Generation Failed".into(),
            });
            ui.set_preview_error_detail(
                sel.error
                    .clone()
                    .unwrap_or_else(|| "See engine logs for details.".into())
                    .into(),
            );
        }
    }
}

fn apply_mode_to_ui(ui: &StudioWindow, st: &mut UiState, new_mode: &str) {
    let was_image = st.mode == "image";
    st.mode = new_mode.to_string();
    st.media.clear();
    ui.set_mode(new_mode.into());

    if new_mode == "image" && !was_image {
        let opts: Vec<SharedString> = IMAGE_SIZES.iter().map(|(l, _, _)| (*l).into()).collect();
        ui.set_size_options(ModelRc::new(VecModel::from(opts)));
        ui.set_size_index(0);
        ui.set_iterations(6);
    } else if new_mode != "image" && was_image {
        let opts: Vec<SharedString> = VIDEO_SIZES.iter().map(|(l, _, _)| (*l).into()).collect();
        ui.set_size_options(ModelRc::new(VecModel::from(opts)));
        ui.set_size_index(0);
        ui.set_iterations(9);
    }
    refresh_media_ui(ui, st);
}

/// Opens the `~/.local/share/minimax-h3-studio` workspace, initializes the Slint desktop Studio
/// window, and runs the native event loop until the window is closed.
///
/// # Errors
///
/// Returns an error if another Studio instance or its engine owns the workspace,
/// the workspace or executable is inaccessible, or the Slint window fails to run.
pub fn run() -> Result<()> {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let store = WorkerStore::open(home, std::env::current_exe()?)?;
    let ui = StudioWindow::new()?;

    let init_models = store.inner.lock().unwrap().models.clone();
    let state = Rc::new(RefCell::new(UiState {
        mode: "text".into(),
        media: Vec::new(),
        editing_models: init_models,
        selected_job_id: String::new(),
        loaded_preview_for: String::new(),
        history_page: 0,
    }));

    refresh_media_ui(&ui, &state.borrow());
    sync_ui(&ui, &store, &mut state.borrow_mut());

    // Mode selection
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_select_mode(move |m| {
            if let Some(ui) = ui_weak.upgrade() {
                let mut st = state.borrow_mut();
                apply_mode_to_ui(&ui, &mut st, m.as_str());
                sync_ui(&ui, &store, &mut st);
            }
        });
    }

    // Prompt edited
    {
        let ui_weak = ui.as_weak();
        ui.on_prompt_edited(move |val| {
            if let Some(ui) = ui_weak.upgrade() {
                let n = val.chars().count();
                ui.set_prompt_count(format!("{n} / 4000").into());
            }
        });
    }

    // Example prompt chips
    {
        let ui_weak = ui.as_weak();
        let state = Rc::clone(&state);
        ui.on_fill_example(move |idx| {
            if let Some(ui) = ui_weak.upgrade() {
                let i = (idx.max(0) as usize).min(2);
                let text = if state.borrow().mode == "image" {
                    IMAGE_EXAMPLES[i]
                } else {
                    VIDEO_EXAMPLES[i]
                };
                ui.set_prompt(text.into());
                ui.set_prompt_count(format!("{} / 4000", text.chars().count()).into());
            }
        });
    }

    // Params changed
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_params_changed(move || {
            if let Some(ui) = ui_weak.upgrade() {
                sync_ui(&ui, &store, &mut state.borrow_mut());
            }
        });
    }

    // Randomize seed
    {
        let ui_weak = ui.as_weak();
        ui.on_randomize_seed(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let seed: u32 = rand::rng().random_range(1..1_000_000_000);
                ui.set_seed_text(seed.to_string().into());
            }
        });
    }

    // Pick media
    {
        let ui_weak = ui.as_weak();
        let state = Rc::clone(&state);
        ui.on_pick_media(move |kind| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let k = kind.as_str();
            let mut dlg = rfd::FileDialog::new();
            dlg = match k {
                "audio" => dlg.add_filter("Audio", &["wav", "mp3", "m4a", "flac", "ogg"]),
                "video" => dlg.add_filter("Video", &["mp4", "mov", "mkv", "webm"]),
                _ => dlg.add_filter("Image", &["png", "jpg", "jpeg", "webp"]),
            };
            if let Some(path) = dlg.pick_file() {
                let mut st = state.borrow_mut();
                if matches!(k, "first_frame" | "last_frame") {
                    st.media.retain(|m| m.kind != k);
                }
                st.media.push(MediaEntry {
                    kind: k.to_string(),
                    path: path.display().to_string(),
                    use_soundtrack: k == "video",
                    soundtrack: None,
                    dimensions: None,
                });
                refresh_media_ui(&ui, &st);
            }
        });
    }

    // Remove media
    {
        let ui_weak = ui.as_weak();
        let state = Rc::clone(&state);
        ui.on_remove_media(move |idx| {
            if let Some(ui) = ui_weak.upgrade() {
                let mut st = state.borrow_mut();
                let i = idx as usize;
                if i < st.media.len() {
                    st.media.remove(i);
                    refresh_media_ui(&ui, &st);
                }
            }
        });
    }

    // Toggle video soundtrack
    {
        let ui_weak = ui.as_weak();
        let state = Rc::clone(&state);
        ui.on_toggle_soundtrack(move |idx| {
            if let Some(ui) = ui_weak.upgrade() {
                let mut st = state.borrow_mut();
                if let Some(m) = st.media.get_mut(idx as usize) {
                    m.use_soundtrack = !m.use_soundtrack;
                    if !m.use_soundtrack {
                        m.soundtrack = None;
                    }
                    refresh_media_ui(&ui, &st);
                }
            }
        });
    }

    // Pick external soundtrack for reference video
    {
        let ui_weak = ui.as_weak();
        let state = Rc::clone(&state);
        ui.on_pick_soundtrack(move |idx| {
            let Some(ui) = ui_weak.upgrade() else { return };
            if let Some(path) = rfd::FileDialog::new()
                .add_filter("Audio", &["wav", "mp3", "m4a", "flac", "ogg"])
                .pick_file()
            {
                let mut st = state.borrow_mut();
                if let Some(m) = st.media.get_mut(idx as usize) {
                    m.use_soundtrack = true;
                    m.soundtrack = Some(path.display().to_string());
                    refresh_media_ui(&ui, &st);
                }
            }
        });
    }

    // Generate clicked
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_generate_clicked(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let draft = current_draft(&ui, &state.borrow());
            match store.start(draft) {
                Ok(job_id) => {
                    let mut st = state.borrow_mut();
                    st.selected_job_id = job_id;
                    st.history_page = 0;
                    sync_ui(&ui, &store, &mut st);
                }
                Err(err) => show_toast(&ui, &err, true),
            }
        });
    }

    // Cancel clicked
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_cancel_clicked(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            if let Err(e) = store.cancel() {
                show_toast(&ui, &e, true);
            }
            sync_ui(&ui, &store, &mut state.borrow_mut());
        });
    }

    // Select history job
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_select_job(move |id| {
            if let Some(ui) = ui_weak.upgrade() {
                let mut st = state.borrow_mut();
                st.selected_job_id = id.to_string();
                st.loaded_preview_for.clear();
                sync_ui(&ui, &store, &mut st);
            }
        });
    }

    // History pagination
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_history_prev(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let mut st = state.borrow_mut();
                st.history_page = st.history_page.saturating_sub(1);
                sync_ui(&ui, &store, &mut st);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_history_next(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let mut st = state.borrow_mut();
                st.history_page += 1;
                sync_ui(&ui, &store, &mut st);
            }
        });
    }

    // Import completed run folder
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_import_clicked(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            if let Some(folder) = rfd::FileDialog::new().pick_folder() {
                match store.import_dir(&folder) {
                    Ok(id) => {
                        let mut st = state.borrow_mut();
                        st.selected_job_id = id;
                        st.history_page = 0;
                        st.loaded_preview_for.clear();
                        sync_ui(&ui, &store, &mut st);
                        show_toast(&ui, "Run imported.", false);
                    }
                    Err(e) => show_toast(&ui, &e, true),
                }
            }
        });
    }

    // Reuse parameters from selected job
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_reuse_selected(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let sel_id = state.borrow().selected_job_id.clone();
            let draft_opt = store
                .inner
                .lock()
                .unwrap()
                .jobs
                .iter()
                .find(|j| j.id == sel_id)
                .map(|j| j.draft.clone());
            if let Some(d) = draft_opt {
                let mut st = state.borrow_mut();
                apply_mode_to_ui(&ui, &mut st, &d.mode);
                st.media = d.media.clone();
                ui.set_prompt(d.prompt.clone().into());
                ui.set_prompt_count(format!("{} / 4000", d.prompt.chars().count()).into());
                ui.set_iterations(d.iterations as i32);
                ui.set_seed_text(d.seed.to_string().into());
                if d.is_image() {
                    if let Some(pos) = IMAGE_SIZES
                        .iter()
                        .position(|(_, w, h)| (*w, *h) == (d.width, d.height))
                    {
                        ui.set_size_index(pos as i32);
                    }
                } else {
                    if let Some(pos) = VIDEO_SIZES
                        .iter()
                        .position(|(_, w, h)| (*w, *h) == (d.width, d.height))
                    {
                        ui.set_size_index(pos as i32);
                    }
                    if let Some(fpos) = VIDEO_FRAMES.iter().position(|(_, f)| *f == d.frames) {
                        ui.set_frame_index(fpos as i32);
                    }
                }
                refresh_media_ui(&ui, &st);
                sync_ui(&ui, &store, &mut st);
                show_toast(&ui, "Parameters restored to composer.", false);
            }
        });
    }

    // Reveal in Finder
    {
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_reveal_selected(move || {
            let sel_id = state.borrow().selected_job_id.clone();
            let job_opt = store
                .inner
                .lock()
                .unwrap()
                .jobs
                .iter()
                .find(|j| j.id == sel_id)
                .cloned();
            if let Some(j) = job_opt {
                let dir = Path::new(&j.output);
                let out = dir.join(if j.draft.is_image() {
                    "output.png"
                } else {
                    "output.mp4"
                });
                if out.is_file() {
                    let _ = Command::new("open").arg("-R").arg(&out).spawn();
                } else {
                    let _ = Command::new("open").arg(dir).spawn();
                }
            }
        });
    }

    // Play video in macOS QuickTime / default player
    {
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_open_video_selected(move || {
            let sel_id = state.borrow().selected_job_id.clone();
            let job_opt = store
                .inner
                .lock()
                .unwrap()
                .jobs
                .iter()
                .find(|j| j.id == sel_id)
                .cloned();
            if let Some(j) = job_opt {
                let mp4 = Path::new(&j.output).join("output.mp4");
                if mp4.is_file() {
                    let _ = Command::new("open").arg(mp4).spawn();
                }
            }
        });
    }

    // Export / Save output copy
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_export_selected(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let sel_id = state.borrow().selected_job_id.clone();
            let job_opt = store
                .inner
                .lock()
                .unwrap()
                .jobs
                .iter()
                .find(|j| j.id == sel_id)
                .cloned();
            if let Some(j) = job_opt {
                let (src_name, default_name, ext) = if j.draft.is_image() {
                    ("output.png", format!("minimax-h3-{}.png", j.id), "png")
                } else {
                    ("output.mp4", format!("minimax-h3-{}.mp4", j.id), "mp4")
                };
                let src = Path::new(&j.output).join(src_name);
                if !src.is_file() {
                    show_toast(&ui, "Output file not available.", true);
                    return;
                }
                if let Some(dst) = rfd::FileDialog::new()
                    .set_file_name(&default_name)
                    .add_filter("Output", &[ext])
                    .save_file()
                {
                    match fs::copy(&src, &dst) {
                        Ok(_) => show_toast(&ui, "Saved successfully.", false),
                        Err(e) => show_toast(&ui, &format!("Save failed: {e}"), true),
                    }
                }
            }
        });
    }

    // Open logs modal
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_open_logs(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let sel_id = state.borrow().selected_job_id.clone();
            let job_opt = store
                .inner
                .lock()
                .unwrap()
                .jobs
                .iter()
                .find(|j| j.id == sel_id)
                .cloned();
            if let Some(j) = job_opt {
                let log_path = Path::new(&j.output).join("engine.log");
                let text = fs::read_to_string(&log_path).unwrap_or_else(|_| j.logs.join("\n"));
                ui.set_logs_text(text.into());
                ui.set_show_logs(true);
            }
        });
    }

    // Settings modal callbacks
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_open_settings(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let m = store.inner.lock().unwrap().models.clone();
                state.borrow_mut().editing_models = m.clone();
                refresh_model_slots_ui(&ui, &m);
                ui.set_show_settings(true);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = Rc::clone(&state);
        ui.on_edit_model_slot(move |key, val| {
            if let Some(ui) = ui_weak.upgrade() {
                let mut st = state.borrow_mut();
                let v = val.to_string();
                match key.as_str() {
                    "fl2va" => st.editing_models.fl2va = v,
                    "ref2va" => st.editing_models.ref2va = v,
                    "image_dit" => st.editing_models.image_dit = v,
                    "text_encoder" => st.editing_models.text_encoder = v,
                    "tokenizer" => st.editing_models.tokenizer = v,
                    "video_vae" => st.editing_models.video_vae = v,
                    "image_vae" => st.editing_models.image_vae = v,
                    "audio_vae" => st.editing_models.audio_vae = v,
                    _ => {}
                }
                refresh_model_slots_ui(&ui, &st.editing_models);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let state = Rc::clone(&state);
        ui.on_browse_model_slot(move |key| {
            let Some(ui) = ui_weak.upgrade() else { return };
            let mut dlg = rfd::FileDialog::new();
            dlg = match key.as_str() {
                "tokenizer" => dlg.add_filter("Tokenizer JSON", &["json"]),
                "text_encoder" => dlg.add_filter("Qwen3-VL Weights", &["gguf", "safetensors"]),
                "fl2va" | "ref2va" | "image_dit" => {
                    dlg.add_filter("DiT Weights", &["safetensors", "gguf", "json"])
                }
                _ => dlg.add_filter("SafeTensors Weights", &["safetensors"]),
            };
            if let Some(path) = dlg.pick_file() {
                let mut st = state.borrow_mut();
                let v = path.display().to_string();
                match key.as_str() {
                    "fl2va" => st.editing_models.fl2va = v,
                    "ref2va" => st.editing_models.ref2va = v,
                    "image_dit" => st.editing_models.image_dit = v,
                    "text_encoder" => st.editing_models.text_encoder = v,
                    "tokenizer" => st.editing_models.tokenizer = v,
                    "video_vae" => st.editing_models.video_vae = v,
                    "image_vae" => st.editing_models.image_vae = v,
                    "audio_vae" => st.editing_models.audio_vae = v,
                    _ => {}
                }
                refresh_model_slots_ui(&ui, &st.editing_models);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_auto_discover_models(move || {
            if let Some(ui) = ui_weak.upgrade() {
                let discovered = Models::discover(&store.home);
                state.borrow_mut().editing_models = discovered.clone();
                refresh_model_slots_ui(&ui, &discovered);
                show_toast(&ui, "Scanned ~/ComfyUI/models.", false);
            }
        });
    }
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        ui.on_save_settings(move || {
            let Some(ui) = ui_weak.upgrade() else { return };
            let edited = state.borrow().editing_models.clone();
            if let Err(e) = save_atomic(&store.root.join("models.json"), &edited) {
                show_toast(&ui, &format!("Failed to save settings: {e}"), true);
                return;
            }
            store.inner.lock().unwrap().models = edited;
            ui.set_show_settings(false);
            sync_ui(&ui, &store, &mut state.borrow_mut());
            show_toast(&ui, "Model settings saved.", false);
        });
    }

    // Periodic timer to refresh live worker progress
    let timer = Timer::default();
    {
        let ui_weak = ui.as_weak();
        let store = Arc::clone(&store);
        let state = Rc::clone(&state);
        timer.start(TimerMode::Repeated, Duration::from_millis(250), move || {
            if let Some(ui) = ui_weak.upgrade() {
                sync_ui(&ui, &store, &mut state.borrow_mut());
            }
        });
    }

    ui.run()?;
    Ok(())
}

#[cfg(test)]
mod tests;
