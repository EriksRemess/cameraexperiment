use adw::prelude::*;
use gtk::gdk;
use gtk::gio;
use gtk::glib;

use gst::prelude::*;
use ort::{ep, session::Session, value::Tensor};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::thread;
use std::time::{Duration, Instant};

mod preview_paintable;

use preview_paintable::{PreviewPaintable, PreviewUpdate};

const RVM_MODEL_PATH: &str = "models/rvm_mobilenetv3_fp32.onnx";
const APPLICATION_ID: &str = "lv.apps.CameraExperiment";
const INSTALL_DATA_DIR_NAME: &str = "cameraexperiment";
const VIDEO_ASPECT_RATIO: f64 = 16.0 / 9.0;
const DISPLAY_MASK_MAX_EDGE: usize = 384;
const DEFAULT_RVM_TARGET_LONGEST_SIDE: usize = 480;
const HIGH_RVM_TARGET_LONGEST_SIDE: usize = 960;
const MATTING_SUBMIT_INTERVAL: Duration = Duration::from_millis(60);
const MATTING_POLL_INTERVAL: Duration = Duration::from_millis(10);
const EFFECT_UPDATE_INTERVAL: Duration = PREVIEW_PRESENT_INTERVAL;
const PREVIEW_PRESENT_INTERVAL: Duration = Duration::from_millis(16);
const MODEL_MASK_TRANSITION_MIN_DURATION: Duration = Duration::from_millis(0);
const MODEL_MASK_TRANSITION_MAX_DURATION: Duration = Duration::from_millis(36);
const BLUR_BACKGROUND_DOWNSCALE: usize = 6;
const BLUR_BACKGROUND_RADIUS: usize = 4;
const BACKGROUND_LEARN_INTERVAL: Duration = Duration::from_millis(250);
const MODEL_MASK_DISPLAY_INSET_RADIUS: usize = 1;
const MODEL_MASK_DISPLAY_BLUR_RADIUS: usize = 2;
const MODEL_MASK_DISPLAY_EDGE_GAIN: f32 = 1.2;
const GREEN_MASK_EDGE_GAIN: f32 = 1.35;
const GREEN_MASK_LOW_CUTOFF: u8 = 18;
const MODEL_MASK_EDGE_STABILITY_LOW: u8 = 24;
const MODEL_MASK_EDGE_STABILITY_HIGH: u8 = 232;
const MODEL_MASK_EDGE_STABILITY_DELTA: u8 = 48;
const MODEL_MASK_EDGE_GROW_PREVIOUS_WEIGHT: u16 = 2;
const MODEL_MASK_EDGE_GROW_CURRENT_WEIGHT: u16 = 3;
const MODEL_MASK_EDGE_SHRINK_PREVIOUS_WEIGHT: u16 = 1;
const MODEL_MASK_EDGE_SHRINK_CURRENT_WEIGHT: u16 = 4;
const SLOW_RVM_INFERENCE_THRESHOLD: Duration = Duration::from_millis(40);
const SLOW_BLUR_BUILD_THRESHOLD: Duration = Duration::from_millis(20);
const SLOW_EFFECT_TICK_THRESHOLD: Duration = Duration::from_millis(12);
const SLOW_PRESENT_TICK_THRESHOLD: Duration = Duration::from_millis(12);
const WINDOW_RESIZE_MARGIN: f64 = 10.0;
const DEBUG_LOG_ENV: &str = "CAMERAEXPERIMENT_LOG";
#[derive(Clone, Default)]
struct PreviewFrame {
    data: Vec<u8>,
    width: i32,
    height: i32,
    stride: usize,
}

#[derive(Clone)]
struct MaskFrame {
    data: Vec<u8>,
    width: i32,
    height: i32,
    generation: u64,
}

struct BlurBackgroundRuntime {
    pending_frame: Arc<Mutex<Option<Arc<PreviewFrame>>>>,
    latest_background: Arc<Mutex<Option<PreviewFrame>>>,
}

struct RvmRuntime {
    pending_frame: Arc<Mutex<Option<Arc<PreviewFrame>>>>,
    latest_mask: Arc<Mutex<Option<Arc<MaskFrame>>>>,
    backend_label: &'static str,
}

struct RuntimeSettings {
    rvm_target_longest_side: AtomicUsize,
}

enum MattingRuntime {
    Rvm(RvmRuntime),
}

#[derive(Clone)]
struct RvmStateTensor {
    shape: Vec<usize>,
    data: Vec<f32>,
}

struct RvmRecurrentState {
    tensors: [RvmStateTensor; 4],
    frame_width: i32,
    frame_height: i32,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) enum EffectMode {
    #[default]
    Off,
    Blur,
    Green,
    Transparent,
    Image,
}

struct ProcessingState {
    mode: EffectMode,
    background: Option<PreviewFrame>,
    learned_frames: u32,
    last_background_update_at: Instant,
    displayed_model_mask: Option<Vec<u8>>,
    source_model_mask: Option<Vec<u8>>,
    target_model_mask: Option<Vec<u8>>,
    target_model_generation: Option<u64>,
    model_mask_transition_started_at: Option<Instant>,
    model_mask_transition_duration: Duration,
}

impl Default for ProcessingState {
    fn default() -> Self {
        Self {
            mode: EffectMode::Off,
            background: None,
            learned_frames: 0,
            last_background_update_at: Instant::now() - BACKGROUND_LEARN_INTERVAL,
            displayed_model_mask: None,
            source_model_mask: None,
            target_model_mask: None,
            target_model_generation: None,
            model_mask_transition_started_at: None,
            model_mask_transition_duration: MODEL_MASK_TRANSITION_MAX_DURATION,
        }
    }
}

struct CameraSession {
    widget: gtk::Widget,
    pipeline: gst::Pipeline,
    status: String,
    stats: Arc<PreviewStats>,
}

#[derive(Default)]
struct PreviewStats {
    input_frames: AtomicU32,
    output_frames: AtomicU32,
}

struct StatusState {
    base_message: String,
    latest_issue: Option<String>,
    stats_message: String,
}

struct WindowAspectState {
    last_width: i32,
    last_height: i32,
    applying_resize: bool,
}

impl Default for RuntimeSettings {
    fn default() -> Self {
        Self {
            rvm_target_longest_side: AtomicUsize::new(DEFAULT_RVM_TARGET_LONGEST_SIDE),
        }
    }
}

impl RuntimeSettings {
    fn rvm_target_longest_side(&self) -> usize {
        self.rvm_target_longest_side.load(Ordering::Relaxed)
    }

    fn set_rvm_target_longest_side(&self, value: usize) {
        self.rvm_target_longest_side.store(value, Ordering::Relaxed);
        debug_log(format_args!("rvm target longest side set to {value}"));
    }
}

enum CameraSource {
    PipeWire,
    V4l2(String),
    TestPattern,
}

impl CameraSource {
    fn label(&self) -> String {
        match self {
            Self::PipeWire => "PipeWire camera".to_string(),
            Self::V4l2(device) => format!("V4L2 camera at {device}"),
            Self::TestPattern => "Built-in test pattern".to_string(),
        }
    }

    fn status(&self) -> String {
        match self {
            Self::PipeWire => "Camera live via PipeWire.".to_string(),
            Self::V4l2(device) => format!("Camera live from {device}."),
            Self::TestPattern => "No usable camera source was available, so the app fell back to a built-in test pattern.".to_string(),
        }
    }
}

impl RvmStateTensor {
    fn zero() -> Self {
        Self {
            shape: vec![1, 1, 1, 1],
            data: vec![0.0],
        }
    }
}

impl Default for RvmRecurrentState {
    fn default() -> Self {
        Self {
            tensors: std::array::from_fn(|_| RvmStateTensor::zero()),
            frame_width: 0,
            frame_height: 0,
        }
    }
}

impl RvmRecurrentState {
    fn reset(&mut self) {
        self.tensors = std::array::from_fn(|_| RvmStateTensor::zero());
    }
}

impl RvmRuntime {
    fn spawn(model_path: &Path, settings: Arc<RuntimeSettings>) -> Result<Self, String> {
        if !model_path.exists() {
            return Err(format!("Missing RVM model at {}", model_path.display()));
        }

        let pending_frame = Arc::new(Mutex::new(None::<Arc<PreviewFrame>>));
        let latest_mask = Arc::new(Mutex::new(None::<Arc<MaskFrame>>));
        let worker_frames = pending_frame.clone();
        let worker_masks = latest_mask.clone();
        let model_path = model_path.to_path_buf();
        let (ready_tx, ready_rx) = mpsc::sync_channel(1);

        thread::Builder::new()
            .name("rvm-worker".into())
            .spawn(move || {
                let mut session = match build_ort_session(&model_path) {
                    Ok(session) => {
                        let _ = ready_tx.send(Ok(session.1));
                        session.0
                    }
                    Err(err) => {
                        let _ = ready_tx.send(Err(format!("Could not load RVM: {err}")));
                        return;
                    }
                };

                let mut generation = 1u64;
                let mut recurrent = RvmRecurrentState::default();

                loop {
                    let frame = worker_frames.lock().ok().and_then(|mut slot| slot.take());
                    if let Some(frame) = frame {
                        let target_longest_side = settings.rvm_target_longest_side();
                        let (input_width, input_height) = rvm_input_size(
                            frame.width as usize,
                            frame.height as usize,
                            target_longest_side,
                        );
                        let input_width = input_width as i32;
                        let input_height = input_height as i32;
                        if recurrent.frame_width != input_width
                            || recurrent.frame_height != input_height
                        {
                            recurrent.reset();
                            recurrent.frame_width = input_width;
                            recurrent.frame_height = input_height;
                        }

                        if let Some(mask) = run_rvm(
                            &mut session,
                            &mut recurrent,
                            &frame,
                            target_longest_side,
                        ) {
                            if let Ok(mut slot) = worker_masks.lock() {
                                *slot = Some(Arc::new(MaskFrame {
                                    generation,
                                    ..mask
                                }));
                            }
                            generation = generation.saturating_add(1);
                        }
                    } else {
                        thread::sleep(MATTING_POLL_INTERVAL);
                    }
                }
            })
            .map_err(|err| format!("Could not start RVM worker: {err}"))?;

        match ready_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(Ok(backend_label)) => Ok(Self {
                pending_frame,
                latest_mask,
                backend_label,
            }),
            Ok(Err(err)) => Err(err),
            Err(_) => Err("Timed out while starting the RVM worker.".to_string()),
        }
    }

    fn submit_frame(&self, frame: Arc<PreviewFrame>) {
        if let Ok(mut slot) = self.pending_frame.lock() {
            *slot = Some(frame);
        }
    }

    fn latest_mask(&self) -> Option<Arc<MaskFrame>> {
        self.latest_mask
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().cloned())
    }

    fn backend_label(&self) -> &'static str {
        self.backend_label
    }
}

impl MattingRuntime {
    fn submit_frame(&self, frame: Arc<PreviewFrame>) {
        match self {
            Self::Rvm(runtime) => runtime.submit_frame(frame),
        }
    }

    fn latest_mask(&self) -> Option<Arc<MaskFrame>> {
        match self {
            Self::Rvm(runtime) => runtime.latest_mask(),
        }
    }

    fn backend_label(&self) -> &'static str {
        match self {
            Self::Rvm(runtime) => runtime.backend_label(),
        }
    }

    fn model_label(&self) -> &'static str {
        match self {
            Self::Rvm(_) => "RVM",
        }
    }
}

impl BlurBackgroundRuntime {
    fn spawn() -> Self {
        let pending_frame = Arc::new(Mutex::new(None::<Arc<PreviewFrame>>));
        let latest_background = Arc::new(Mutex::new(None::<PreviewFrame>));
        let worker_frames = pending_frame.clone();
        let worker_backgrounds = latest_background.clone();

        let _ = thread::Builder::new()
            .name("blur-background-worker".into())
            .spawn(move || loop {
                let frame = worker_frames.lock().ok().and_then(|mut slot| slot.take());
                if let Some(frame) = frame {
                    let started_at = Instant::now();
                    let blurred = build_blur_background_frame(&frame);
                    log_if_slow(
                        "blur background build",
                        started_at.elapsed(),
                        SLOW_BLUR_BUILD_THRESHOLD,
                    );
                    if let Ok(mut slot) = worker_backgrounds.lock() {
                        *slot = Some(blurred);
                    }
                } else {
                    thread::sleep(MATTING_POLL_INTERVAL);
                }
            });

        Self {
            pending_frame,
            latest_background,
        }
    }

    fn submit_frame(&self, frame: Arc<PreviewFrame>) {
        if let Ok(mut slot) = self.pending_frame.lock() {
            *slot = Some(frame);
        }
    }

    fn latest_background(&self) -> Option<PreviewFrame> {
        self.latest_background
            .lock()
            .ok()
            .and_then(|slot| slot.as_ref().cloned())
    }
}

impl ProcessingState {
    fn set_mode(&mut self, mode: EffectMode) {
        if self.mode == EffectMode::Off && mode != EffectMode::Off {
            self.reset_background();
        }
        if self.mode != mode {
            debug_log(format_args!("effect mode: {:?} -> {:?}", self.mode, mode));
        }
        self.mode = mode;
    }

    fn mode(&self) -> EffectMode {
        self.mode
    }

    fn reset_background(&mut self) {
        self.background = None;
        self.learned_frames = 0;
        self.last_background_update_at = Instant::now() - BACKGROUND_LEARN_INTERVAL;
        self.displayed_model_mask = None;
        self.source_model_mask = None;
        self.target_model_mask = None;
        self.target_model_generation = None;
        self.model_mask_transition_started_at = None;
        self.model_mask_transition_duration = MODEL_MASK_TRANSITION_MAX_DURATION;
    }

    fn effect_mask(
        &mut self,
        frame: &PreviewFrame,
        model_mask: Option<&MaskFrame>,
        allow_fallback: bool,
    ) -> Option<MaskFrame> {
        self.ensure_background_shape(&frame);

        let mask = if let Some(mask) = model_mask {
            self.stabilize_model_mask(mask)
        } else {
            if !allow_fallback {
                return None;
            }

            if self.background.is_none() {
                self.background = Some(frame.clone());
                self.learned_frames = 1;
                return None;
            }

            let background = self.background.as_ref()?;
            MaskFrame {
                data: softened_foreground_mask(&frame, background),
                width: frame.width,
                height: frame.height,
                generation: 0,
            }
        };

        if model_mask.is_none() && self.last_background_update_at.elapsed() >= BACKGROUND_LEARN_INTERVAL {
            self.update_background(frame, Some(&mask));
            self.last_background_update_at = Instant::now();
        }

        Some(mask)
    }

    fn ensure_background_shape(&mut self, frame: &PreviewFrame) {
        let needs_reset = self.background.as_ref().is_none_or(|background| {
            background.width != frame.width
                || background.height != frame.height
                || background.stride != frame.stride
        });

        if needs_reset {
            self.background = Some(frame.clone());
            self.learned_frames = 1;
            self.last_background_update_at = Instant::now() - BACKGROUND_LEARN_INTERVAL;
            self.displayed_model_mask = None;
            self.source_model_mask = None;
            self.target_model_mask = None;
            self.target_model_generation = None;
            self.model_mask_transition_started_at = None;
            self.model_mask_transition_duration = MODEL_MASK_TRANSITION_MAX_DURATION;
        }
    }

    fn update_background(&mut self, frame: &PreviewFrame, foreground_mask: Option<&MaskFrame>) {
        let Some(background) = self.background.as_mut() else {
            self.background = Some(frame.clone());
            self.learned_frames = 1;
            return;
        };

        let width = frame.width as usize;
        let height = frame.height as usize;
        let fast_learn = self.learned_frames < 18;

        for y in 0..height {
            let row_start = y * frame.stride;
            for x in 0..width {
                let pixel = row_start + x * 3;
                let alpha = foreground_mask.map_or(0, |mask| {
                    sample_mask(mask, x, y, width, height)
                });
                let should_update = fast_learn || alpha < 64;
                if !should_update {
                    continue;
                }

                for channel in 0..3 {
                    let current = frame.data[pixel + channel] as u16;
                    let previous = background.data[pixel + channel] as u16;
                    background.data[pixel + channel] = ((previous * 15 + current) / 16) as u8;
                }
            }
        }

        self.learned_frames = self.learned_frames.saturating_add(1);
    }

    fn stabilize_model_mask(&mut self, mask: &MaskFrame) -> MaskFrame {
        let is_new_generation = self.target_model_generation != Some(mask.generation)
            || self.target_model_mask.as_ref().is_none_or(|current| {
                current.len() != mask.data.len()
            });

        if is_new_generation {
            let stabilized_target = self
                .displayed_model_mask
                .as_ref()
                .filter(|current| current.len() == mask.data.len())
                .map(|current| stabilize_display_edges(current, &mask.data))
                .unwrap_or_else(|| mask.data.clone());
            let finalized_target = match self.mode {
                EffectMode::Green => {
                    harden_green_mask(&stabilized_target, mask.width as usize, mask.height as usize)
                }
                _ => stabilized_target,
            };
            self.source_model_mask = None;
            self.target_model_mask = Some(finalized_target);
            self.target_model_generation = Some(mask.generation);
            self.model_mask_transition_started_at = None;
            self.model_mask_transition_duration = MODEL_MASK_TRANSITION_MIN_DURATION;
        }

        let blended = if let Some(target) = self.target_model_mask.as_ref() {
            target.clone()
        } else {
            mask.data.clone()
        };

        self.displayed_model_mask = Some(blended.clone());
        MaskFrame {
            data: blended,
            width: mask.width,
            height: mask.height,
            generation: mask.generation,
        }
    }
}

impl StatusState {
    fn new(base_message: impl Into<String>) -> Self {
        Self {
            base_message: base_message.into(),
            latest_issue: None,
            stats_message: String::new(),
        }
    }

    fn render(&self) -> String {
        let lead = self
            .latest_issue
            .as_ref()
            .unwrap_or(&self.base_message);
        if self.stats_message.is_empty() {
            lead.clone()
        } else {
            format!("{lead} {}", self.stats_message)
        }
    }
}

fn main() -> glib::ExitCode {
    ensure_default_renderer();
    gst::init().expect("failed to initialize GStreamer");
    adw::init().expect("failed to initialize libadwaita");

    let app = adw::Application::builder()
        .application_id(APPLICATION_ID)
        .build();

    app.connect_startup(|_| load_css());
    app.connect_activate(build_ui);

    app.run()
}

fn ensure_default_renderer() {
    if std::env::var_os("GSK_RENDERER").is_none() {
        unsafe {
            std::env::set_var("GSK_RENDERER", "gl");
        }
    }
}

fn build_ui(app: &adw::Application) {
    let window = adw::ApplicationWindow::builder()
        .application(app)
        .title("Photobooth MVP")
        .default_width(960)
        .default_height(540)
        .resizable(true)
        .decorated(false)
        .build();

    let processing_state = Arc::new(Mutex::new(ProcessingState::default()));
    let runtime_settings = Arc::new(RuntimeSettings::default());

    let status = gtk::Label::builder()
        .label("Starting camera preview...")
        .xalign(0.0)
        .wrap(true)
        .build();
    status.add_css_class("dim-label");
    let status_state = Arc::new(Mutex::new(StatusState::new("Starting camera preview...")));

    let stage = gtk::Box::builder()
        .orientation(gtk::Orientation::Vertical)
        .spacing(0)
        .hexpand(true)
        .vexpand(true)
        .build();

    match build_camera_preview(processing_state.clone(), runtime_settings.clone()) {
        Ok(session) => {
            stage.append(&session.widget);
            if let Ok(mut state) = status_state.lock() {
                state.base_message = session.status.clone();
                status.set_label(&state.render());
            } else {
                status.set_label(&session.status);
            }
            attach_bus_watch(&session.pipeline, &status, status_state.clone());
            attach_stats_watch(&status, status_state.clone(), session.stats.clone());

            let pipeline = session.pipeline;
            window.connect_close_request(move |_| {
                let _ = pipeline.set_state(gst::State::Null);
                glib::Propagation::Proceed
            });
        }
        Err(err) => {
            let fallback = gtk::Label::builder()
                .label(&err)
                .wrap(true)
                .justify(gtk::Justification::Center)
                .build();
            fallback.add_css_class("title-4");
            stage.append(&fallback);
            if let Ok(mut state) = status_state.lock() {
                state.base_message = "The preview could not be started.".to_string();
                status.set_label(&state.render());
            } else {
                status.set_label("The preview could not be started.");
            }
        }
    }

    let window_handle = gtk::WindowHandle::new();
    window_handle.set_child(Some(&stage));

    let popover = build_options_popover(&processing_state, &runtime_settings, &window);
    popover.set_parent(&window_handle);

    let context_click = gtk::GestureClick::builder().button(3).build();
    {
        let popover = popover.clone();
        context_click.connect_pressed(move |_, _, x, y| {
            let rect = gdk::Rectangle::new(x as i32, y as i32, 1, 1);
            popover.set_pointing_to(Some(&rect));
            popover.popup();
        });
    }
    window_handle.add_controller(context_click);

    let resize_click = gtk::GestureClick::builder().button(1).build();
    {
        let window = window.clone();
        let window_handle = window_handle.clone();
        resize_click.connect_pressed(move |gesture, _, x, y| {
            if let Some(edge) = resize_edge_for_point(&window_handle, x, y) {
                begin_window_resize(&window, gesture, edge);
            }
        });
    }
    window_handle.add_controller(resize_click);

    let resize_motion = gtk::EventControllerMotion::new();
    {
        let window_handle = window_handle.clone();
        resize_motion.connect_motion(move |_, x, y| {
            let cursor_name = resize_edge_for_point(&window_handle, x, y).map(resize_cursor_name);
            window_handle.set_cursor_from_name(cursor_name);
        });
    }
    {
        let window_handle = window_handle.clone();
        resize_motion.connect_leave(move |_| {
            window_handle.set_cursor_from_name(None);
        });
    }
    window_handle.add_controller(resize_motion);

    window.set_content(Some(&window_handle));
    enforce_window_aspect_ratio(&window);
    window.present();
}

fn build_options_popover(
    state: &Arc<Mutex<ProcessingState>>,
    settings: &Arc<RuntimeSettings>,
    window: &adw::ApplicationWindow,
) -> gtk::Popover {
    let popover = gtk::Popover::builder()
        .has_arrow(true)
        .autohide(true)
        .position(gtk::PositionType::Bottom)
        .build();

    let content = gtk::Box::builder()
        .orientation(gtk::Orientation::Vertical)
        .spacing(2)
        .margin_top(8)
        .margin_bottom(8)
        .margin_start(8)
        .margin_end(8)
        .build();
    content.add_css_class("context-menu");

    let current_mode = state.lock().ok().map(|state| state.mode()).unwrap_or_default();
    let off_button = gtk::CheckButton::builder().label("No effect").active(current_mode == EffectMode::Off).build();
    let blur_button = gtk::CheckButton::builder().label("Blur").active(current_mode == EffectMode::Blur).group(&off_button).build();
    let green_button = gtk::CheckButton::builder().label("Green").active(current_mode == EffectMode::Green).group(&off_button).build();
    let transparent_button = gtk::CheckButton::builder().label("Transparent").active(current_mode == EffectMode::Transparent).group(&off_button).build();
    let image_button = gtk::CheckButton::builder().label("Image background").active(current_mode == EffectMode::Image).group(&off_button).build();

    for button in [&off_button, &blur_button, &green_button, &transparent_button, &image_button] {
        button.set_halign(gtk::Align::Start);
    }

    {
        let state = state.clone();
        let popover = popover.clone();
        off_button.connect_toggled(move |button| {
            if button.is_active() {
                if let Ok(mut state) = state.lock() {
                    state.set_mode(EffectMode::Off);
                }
                popover.popdown();
            }
        });
    }
    {
        let state = state.clone();
        let popover = popover.clone();
        blur_button.connect_toggled(move |button| {
            if button.is_active() {
                if let Ok(mut state) = state.lock() {
                    state.set_mode(EffectMode::Blur);
                }
                popover.popdown();
            }
        });
    }
    {
        let state = state.clone();
        let popover = popover.clone();
        green_button.connect_toggled(move |button| {
            if button.is_active() {
                if let Ok(mut state) = state.lock() {
                    state.set_mode(EffectMode::Green);
                }
                popover.popdown();
            }
        });
    }
    {
        let state = state.clone();
        let popover = popover.clone();
        transparent_button.connect_toggled(move |button| {
            if button.is_active() {
                if let Ok(mut state) = state.lock() {
                    state.set_mode(EffectMode::Transparent);
                }
                popover.popdown();
            }
        });
    }
    {
        let state = state.clone();
        let popover = popover.clone();
        image_button.connect_toggled(move |button| {
            if button.is_active() {
                if let Ok(mut state) = state.lock() {
                    state.set_mode(EffectMode::Image);
                }
                popover.popdown();
            }
        });
    }

    let matte_480_button = gtk::CheckButton::builder()
        .label("Matte medium")
        .active(settings.rvm_target_longest_side() < HIGH_RVM_TARGET_LONGEST_SIDE)
        .build();
    let matte_960_button = gtk::CheckButton::builder()
        .label("Matte high")
        .active(settings.rvm_target_longest_side() >= HIGH_RVM_TARGET_LONGEST_SIDE)
        .group(&matte_480_button)
        .build();
    for button in [&matte_480_button, &matte_960_button] {
        button.set_halign(gtk::Align::Start);
    }
    {
        let settings = settings.clone();
        let popover = popover.clone();
        matte_480_button.connect_toggled(move |button| {
            if button.is_active() {
                settings.set_rvm_target_longest_side(DEFAULT_RVM_TARGET_LONGEST_SIDE);
                popover.popdown();
            }
        });
    }
    {
        let settings = settings.clone();
        let popover = popover.clone();
        matte_960_button.connect_toggled(move |button| {
            if button.is_active() {
                settings.set_rvm_target_longest_side(HIGH_RVM_TARGET_LONGEST_SIDE);
                popover.popdown();
            }
        });
    }

    let relearn_button = gtk::Button::builder().label("Relearn background").halign(gtk::Align::Fill).build();
    relearn_button.add_css_class("flat");
    {
        let state = state.clone();
        let popover = popover.clone();
        relearn_button.connect_clicked(move |_| {
            if let Ok(mut state) = state.lock() {
                state.reset_background();
            }
            popover.popdown();
        });
    }

    let window_menu_button = gtk::Button::builder().label("Window menu").halign(gtk::Align::Fill).build();
    window_menu_button.add_css_class("flat");
    let window_menu_gesture = gtk::GestureClick::builder().button(1).build();
    {
        let window = window.clone();
        let popover = popover.clone();
        window_menu_gesture.connect_pressed(move |gesture, _, _, _| {
            popover.popdown();
            if let Some(event) = gesture.current_event() {
                show_system_window_menu(&window, &event);
            }
        });
    }
    window_menu_button.add_controller(window_menu_gesture);

    let close_button = gtk::Button::builder().label("Close").halign(gtk::Align::Fill).build();
    close_button.add_css_class("flat");
    {
        let window = window.clone();
        let popover = popover.clone();
        close_button.connect_clicked(move |_| {
            popover.popdown();
            window.close();
        });
    }

    content.append(&off_button);
    content.append(&blur_button);
    content.append(&green_button);
    content.append(&transparent_button);
    content.append(&image_button);
    content.append(&gtk::Separator::new(gtk::Orientation::Horizontal));
    content.append(&matte_480_button);
    content.append(&matte_960_button);
    content.append(&gtk::Separator::new(gtk::Orientation::Horizontal));
    content.append(&relearn_button);
    content.append(&window_menu_button);
    content.append(&gtk::Separator::new(gtk::Orientation::Horizontal));
    content.append(&close_button);

    popover.set_child(Some(&content));
    popover
}

fn resize_edge_for_point(widget: &impl IsA<gtk::Widget>, x: f64, y: f64) -> Option<gdk::SurfaceEdge> {
    let width = widget.width() as f64;
    let height = widget.height() as f64;
    let near_left = x <= WINDOW_RESIZE_MARGIN;
    let near_right = x >= width - WINDOW_RESIZE_MARGIN;
    let near_top = y <= WINDOW_RESIZE_MARGIN;
    let near_bottom = y >= height - WINDOW_RESIZE_MARGIN;

    match (near_left, near_right, near_top, near_bottom) {
        (true, _, true, _) => Some(gdk::SurfaceEdge::NorthWest),
        (_, true, true, _) => Some(gdk::SurfaceEdge::NorthEast),
        (true, _, _, true) => Some(gdk::SurfaceEdge::SouthWest),
        (_, true, _, true) => Some(gdk::SurfaceEdge::SouthEast),
        (true, _, _, _) => Some(gdk::SurfaceEdge::West),
        (_, true, _, _) => Some(gdk::SurfaceEdge::East),
        (_, _, true, _) => Some(gdk::SurfaceEdge::North),
        (_, _, _, true) => Some(gdk::SurfaceEdge::South),
        _ => None,
    }
}

fn resize_cursor_name(edge: gdk::SurfaceEdge) -> &'static str {
    match edge {
        gdk::SurfaceEdge::NorthWest => "nw-resize",
        gdk::SurfaceEdge::North => "n-resize",
        gdk::SurfaceEdge::NorthEast => "ne-resize",
        gdk::SurfaceEdge::West => "w-resize",
        gdk::SurfaceEdge::East => "e-resize",
        gdk::SurfaceEdge::SouthWest => "sw-resize",
        gdk::SurfaceEdge::South => "s-resize",
        gdk::SurfaceEdge::SouthEast => "se-resize",
        _ => "default",
    }
}

fn begin_window_resize(
    window: &adw::ApplicationWindow,
    gesture: &gtk::GestureClick,
    edge: gdk::SurfaceEdge,
) {
    let Some(surface) = window.surface() else {
        return;
    };
    let Ok(toplevel) = surface.dynamic_cast::<gdk::Toplevel>() else {
        return;
    };
    let Some(device) = gesture.current_event_device() else {
        return;
    };
    let Some((x, y)) = gesture.current_event().and_then(|event| event.position()) else {
        return;
    };

    toplevel.begin_resize(
        edge,
        Some(&device),
        gesture.current_button() as i32,
        x,
        y,
        gesture.current_event_time(),
    );
}

fn enforce_window_aspect_ratio(window: &adw::ApplicationWindow) {
    let state = Arc::new(Mutex::new(WindowAspectState {
        last_width: window.default_width(),
        last_height: window.default_height(),
        applying_resize: false,
    }));

    let window = window.clone();
    glib::timeout_add_local(Duration::from_millis(16), move || {
        let width = window.width();
        let height = window.height();
        if width <= 0 || height <= 0 {
            return glib::ControlFlow::Continue;
        }

        let Ok(mut state) = state.lock() else {
            return glib::ControlFlow::Continue;
        };

        if state.applying_resize {
            state.applying_resize = false;
            state.last_width = width;
            state.last_height = height;
            return glib::ControlFlow::Continue;
        }

        if width == state.last_width && height == state.last_height {
            return glib::ControlFlow::Continue;
        }

        let width_delta = (width - state.last_width).abs();
        let height_delta = (height - state.last_height).abs();
        let (target_width, target_height) = if width_delta >= height_delta {
            (
                width.max(320),
                ((width as f64) / VIDEO_ASPECT_RATIO).round() as i32,
            )
        } else {
            (
                ((height as f64) * VIDEO_ASPECT_RATIO).round() as i32,
                height.max(180),
            )
        };

        if target_width != width || target_height != height {
            state.applying_resize = true;
            window.set_default_size(target_width.max(320), target_height.max(180));
        } else {
            state.last_width = width;
            state.last_height = height;
        }

        glib::ControlFlow::Continue
    });
}

fn show_system_window_menu(window: &adw::ApplicationWindow, event: &gdk::Event) {
    let Some(surface) = window.surface() else {
        return;
    };
    let Ok(toplevel) = surface.dynamic_cast::<gdk::Toplevel>() else {
        return;
    };
    let _ = toplevel.show_window_menu(event);
}

fn build_camera_preview(
    state: Arc<Mutex<ProcessingState>>,
    settings: Arc<RuntimeSettings>,
) -> Result<CameraSession, String> {
    let mut attempts = Vec::new();
    let rvm_model_path = resolve_required_asset_path(RVM_MODEL_PATH)?;
    let (matting_runtime, matting_status) = match RvmRuntime::spawn(&rvm_model_path, settings) {
        Ok(runtime) => {
            let runtime = Arc::new(MattingRuntime::Rvm(runtime));
            let backend = runtime.backend_label();
            let model = runtime.model_label();
            (Some(runtime), format!("{model} matting enabled on {backend}."))
        }
        Err(rvm_err) => (
            None,
            format!("Using motion-based fallback mask because RVM is unavailable ({rvm_err})."),
        ),
    };

    for source in camera_sources() {
        match build_preview_pipeline(&source, state.clone(), matting_runtime.clone()) {
            Ok((widget, pipeline, stats)) => match pipeline.set_state(gst::State::Playing) {
                Ok(_) => {
                    return Ok(CameraSession {
                        widget,
                        pipeline,
                        status: format!("{} {}", source.status(), matting_status),
                        stats,
                    });
                }
                Err(err) => {
                    attempts.push(describe_start_failure(&pipeline, &source, &err.to_string()));
                    let _ = pipeline.set_state(gst::State::Null);
                }
            },
            Err(err) => attempts.push(format!("{}: {err}", source.label())),
        }
    }

    Err(attempts.join("\n"))
}

fn camera_sources() -> Vec<CameraSource> {
    let mut sources = Vec::new();

    if let Ok(device) = std::env::var("CAMERA_DEVICE") {
        sources.push(CameraSource::V4l2(device));
    }

    sources.push(CameraSource::PipeWire);

    for device in discover_v4l2_devices() {
        if !sources
            .iter()
            .any(|source| matches!(source, CameraSource::V4l2(existing) if existing == &device))
        {
            sources.push(CameraSource::V4l2(device));
        }
    }

    sources.push(CameraSource::TestPattern);
    sources
}

fn discover_v4l2_devices() -> Vec<String> {
    (0..8)
        .map(|index| format!("/dev/video{index}"))
        .filter(|device| Path::new(device).exists())
        .collect()
}

fn build_preview_pipeline(
    source: &CameraSource,
    state: Arc<Mutex<ProcessingState>>,
    matting_runtime: Option<Arc<MattingRuntime>>,
) -> Result<(gtk::Widget, gst::Pipeline, Arc<PreviewStats>), String> {
    let source = build_source_element(source)?;
    let convert = gst::ElementFactory::make("videoconvert")
        .build()
        .map_err(|_| "Missing GStreamer element: videoconvert".to_string())?;
    let sink = gst::ElementFactory::make("appsink")
        .build()
        .map_err(|_| {
            "Missing GStreamer element: appsink. Install the GStreamer app plugin.".to_string()
        })?
        .downcast::<gst_app::AppSink>()
        .map_err(|_| "Could not create an AppSink preview element.".to_string())?;
    sink.set_caps(Some(
        &gst::Caps::builder("video/x-raw")
            .field("format", "RGB")
            .build(),
    ));
    sink.set_max_buffers(1);
    sink.set_drop(true);

    let pipeline = gst::Pipeline::new();
    pipeline
        .add_many([&source, &convert, sink.upcast_ref()])
        .map_err(|err| format!("Could not assemble pipeline: {err}"))?;
    gst::Element::link_many([&source, &convert, sink.upcast_ref()])
        .map_err(|err| format!("Could not link pipeline: {err}"))?;

    let preview = gtk::Picture::new();
    preview.set_hexpand(true);
    preview.set_vexpand(true);
    preview.set_can_shrink(true);
    preview.set_content_fit(gtk::ContentFit::Contain);
    preview.add_css_class("camera-preview");
    let paintable = PreviewPaintable::new();
    paintable.set_image_background(load_background_image_texture());
    preview.set_paintable(Some(&paintable));
    let stats = Arc::new(PreviewStats::default());

    let last_matting_submit = Arc::new(Mutex::new(Instant::now() - MATTING_SUBMIT_INTERVAL));
    let matting_submit_slot = last_matting_submit.clone();
    let blur_background_runtime = Arc::new(BlurBackgroundRuntime::spawn());
    let latest_effect_mask = Arc::new(Mutex::new(None::<MaskFrame>));
    let callback_matting_runtime = matting_runtime.clone();
    let input_stats = stats.clone();
    let latest_frame = Arc::new(Mutex::new(None::<Arc<PreviewFrame>>));
    let latest_frame_slot = latest_frame.clone();
    sink.set_callbacks(
        gst_app::AppSinkCallbacks::builder()
            .new_sample(move |sink| {
                let sample = sink.pull_sample().map_err(|_| gst::FlowError::Eos)?;
                if let Some(frame) = sample_to_frame(&sample) {
                    let frame = Arc::new(frame);
                    input_stats.input_frames.fetch_add(1, Ordering::Relaxed);
                    if let Ok(mut slot) = latest_frame_slot.lock() {
                        *slot = Some(frame.clone());
                    }

                    if let Some(runtime) = callback_matting_runtime.as_ref() {
                        if let Ok(mut submitted_at) = matting_submit_slot.lock() {
                            if submitted_at.elapsed() >= MATTING_SUBMIT_INTERVAL {
                                runtime.submit_frame(frame.clone());
                                *submitted_at = Instant::now();
                            }
                        }
                    }
                }

                Ok(gst::FlowSuccess::Ok)
            })
            .build(),
    );

    let effect_preview_weak = preview.downgrade();
    let effect_latest_frame_ref = latest_frame.clone();
    let effect_state_ref = state.clone();
    let effect_matting_ref = matting_runtime.clone();
    let effect_blur_runtime_ref = blur_background_runtime.clone();
    let effect_mask_ref = latest_effect_mask.clone();
    glib::timeout_add_local(EFFECT_UPDATE_INTERVAL, move || {
        let started_at = Instant::now();
        let Some(_preview) = effect_preview_weak.upgrade() else {
            return glib::ControlFlow::Break;
        };

        let Some(frame) = effect_latest_frame_ref
            .lock()
            .ok()
            .and_then(|slot| slot.clone())
        else {
            return glib::ControlFlow::Continue;
        };

        let mode = effect_state_ref
            .lock()
            .ok()
            .map(|state| state.mode())
            .unwrap_or(EffectMode::Off);

        if mode == EffectMode::Off {
            if let Ok(mut slot) = effect_mask_ref.lock() {
                *slot = None;
            }
            return glib::ControlFlow::Continue;
        }

        let latest_mask = effect_matting_ref
            .as_ref()
            .and_then(|runtime| runtime.latest_mask());
        let mask = effect_state_ref
            .lock()
            .ok()
            .map(|mut state| {
                state.effect_mask(
                    &frame,
                    latest_mask.as_deref(),
                    effect_matting_ref.is_none(),
                )
            })
            .unwrap_or(None);

        if let Ok(mut slot) = effect_mask_ref.lock() {
            *slot = mask;
        }

        if mode == EffectMode::Blur {
            effect_blur_runtime_ref.submit_frame(frame.clone());
        }

        log_if_slow(
            "effect tick",
            started_at.elapsed(),
            SLOW_EFFECT_TICK_THRESHOLD,
        );

        glib::ControlFlow::Continue
    });

    let present_preview_weak = preview.downgrade();
    let present_latest_frame_ref = latest_frame.clone();
    let present_blur_runtime_ref = blur_background_runtime.clone();
    let present_effect_mask_ref = latest_effect_mask.clone();
    let present_state_ref = state.clone();
    let paintable_ref = paintable.clone();
    let output_stats = stats.clone();
    glib::timeout_add_local(PREVIEW_PRESENT_INTERVAL, move || {
        let started_at = Instant::now();
        let Some(_preview) = present_preview_weak.upgrade() else {
            return glib::ControlFlow::Break;
        };

        let Some(frame) = present_latest_frame_ref
            .lock()
            .ok()
            .and_then(|slot| slot.clone())
        else {
            return glib::ControlFlow::Continue;
        };

        let mode = present_state_ref
            .lock()
            .ok()
            .map(|state| state.mode())
            .unwrap_or(EffectMode::Off);

        let (mask, background) = if mode == EffectMode::Off {
            (None, None)
        } else {
            let background = if mode == EffectMode::Blur {
                present_blur_runtime_ref.latest_background()
            } else {
                None
            };

            let mask = present_effect_mask_ref
                .lock()
                .ok()
                .and_then(|slot| slot.as_ref().cloned());

            (mask, background)
        };

            paintable_ref.update(PreviewUpdate {
                mode,
                frame_data: frame.data.clone(),
                width: frame.width,
                height: frame.height,
                stride: frame.stride,
                background_width: background.as_ref().map_or(0, |frame| frame.width),
                background_height: background.as_ref().map_or(0, |frame| frame.height),
                background_stride: background.as_ref().map_or(0, |frame| frame.stride),
                background_data: background.map(|frame| frame.data),
                mask_width: mask.as_ref().map_or(0, |mask| mask.width),
                mask_height: mask.as_ref().map_or(0, |mask| mask.height),
                mask_data: mask.map(|mask| mask.data),
            });
            output_stats.output_frames.fetch_add(1, Ordering::Relaxed);

        log_if_slow(
            "present tick",
            started_at.elapsed(),
            SLOW_PRESENT_TICK_THRESHOLD,
        );

        glib::ControlFlow::Continue
    });

    Ok((preview.upcast(), pipeline, stats))
}

fn build_source_element(source: &CameraSource) -> Result<gst::Element, String> {
    match source {
        CameraSource::PipeWire => gst::ElementFactory::make("pipewiresrc")
            .build()
            .map_err(|_| "Missing GStreamer element: pipewiresrc".to_string()),
        CameraSource::V4l2(device) => {
            let element = gst::ElementFactory::make("v4l2src")
                .build()
                .map_err(|_| "Missing GStreamer element: v4l2src".to_string())?;
            element.set_property("device", device);
            Ok(element)
        }
        CameraSource::TestPattern => {
            let element = gst::ElementFactory::make("videotestsrc")
                .build()
                .map_err(|_| "Missing GStreamer element: videotestsrc".to_string())?;
            element.set_property("is-live", true);
            Ok(element)
        }
    }
}

fn describe_start_failure(pipeline: &gst::Pipeline, source: &CameraSource, reason: &str) -> String {
    let Some(bus) = pipeline.bus() else {
        return format!("{} failed to start: {reason}", source.label());
    };

    let Some(message) = bus.timed_pop_filtered(
        gst::ClockTime::from_mseconds(200),
        &[gst::MessageType::Error, gst::MessageType::Warning],
    ) else {
        return format!("{} failed to start: {reason}", source.label());
    };

    match message.view() {
        gst::MessageView::Error(err) => {
            let source_name = err
                .src()
                .map(|src| src.path_string())
                .unwrap_or_else(|| "pipeline".into());
            format!(
                "{} failed to start: {} ({source_name})",
                source.label(),
                err.error()
            )
        }
        gst::MessageView::Warning(warn) => {
            let source_name = warn
                .src()
                .map(|src| src.path_string())
                .unwrap_or_else(|| "pipeline".into());
            format!(
                "{} warned during startup: {} ({source_name})",
                source.label(),
                warn.error()
            )
        }
        _ => format!("{} failed to start: {reason}", source.label()),
    }
}

fn sample_to_frame(sample: &gst::Sample) -> Option<PreviewFrame> {
    let caps = sample.caps()?;
    let info = gst_video::VideoInfo::from_caps(caps).ok()?;
    let buffer = sample.buffer()?;
    let map = buffer.map_readable().ok()?;
    let stride = usize::try_from(*info.stride().first()?).ok()?;

    Some(PreviewFrame {
        data: map.as_slice().to_vec(),
        width: i32::try_from(info.width()).ok()?,
        height: i32::try_from(info.height()).ok()?,
        stride,
    })
}

fn load_background_image_texture() -> Option<gdk::Texture> {
    let path = user_background_image_path()?;
    let file = gio::File::for_path(&path);
    match gdk::Texture::from_file(&file) {
        Ok(texture) => Some(texture),
        Err(err) => {
            debug_log(format_args!(
                "background image load failed for {}: {err}",
                path.display()
            ));
            None
        }
    }
}

fn user_background_image_path() -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join("Pictures")
            .join("CameraExperiment")
            .join("background.png"),
    )
}

fn resolve_asset_path(relative: &str) -> Option<PathBuf> {
    let relative = Path::new(relative);
    let mut candidates = Vec::new();

    if let Ok(current_dir) = std::env::current_dir() {
        candidates.push(current_dir.join(relative));
    }

    if let Ok(exe_path) = std::env::current_exe() {
        if let Some(exe_dir) = exe_path.parent() {
            candidates.push(exe_dir.join(relative));

            for ancestor in exe_dir.ancestors() {
                candidates.push(ancestor.join(relative));
                candidates.push(
                    ancestor
                        .join("share")
                        .join(INSTALL_DATA_DIR_NAME)
                        .join(relative),
                );
            }
        }
    }

    candidates.into_iter().find(|candidate| candidate.exists())
}

fn resolve_required_asset_path(relative: &str) -> Result<PathBuf, String> {
    resolve_asset_path(relative).ok_or_else(|| {
        format!(
            "Missing asset `{relative}`. Expected it either next to the project root or under `share/{INSTALL_DATA_DIR_NAME}` near the installed binary."
        )
    })
}

fn build_ort_session(model_path: &Path) -> Result<(Session, &'static str), String> {
    let builder = Session::builder().map_err(|err| err.to_string())?;
    let (mut builder, backend) = match builder.with_execution_providers([preferred_cuda_execution_provider()]) {
        Ok(builder) => (builder, "CUDA"),
        Err(err) => (err.recover(), "CPU"),
    };
    let session = builder
        .commit_from_file(model_path)
        .map_err(|err| err.to_string())?;
    Ok((session, backend))
}

fn preferred_cuda_execution_provider() -> ort::ep::ExecutionProviderDispatch {
    ep::CUDA::default()
        .with_device_id(0)
        .with_conv_algorithm_search(ep::cuda::ConvAlgorithmSearch::Heuristic)
        .with_conv_max_workspace(false)
        .build()
        .error_on_failure()
}

fn run_rvm(
    session: &mut Session,
    recurrent: &mut RvmRecurrentState,
    frame: &PreviewFrame,
    target_longest_side: usize,
) -> Option<MaskFrame> {
    let started_at = Instant::now();
    let (input_width, input_height) = rvm_input_size(
        frame.width as usize,
        frame.height as usize,
        target_longest_side,
    );
    let src = Tensor::<f32>::from_array((
        vec![1usize, 3usize, input_height, input_width],
        rvm_input_tensor(frame, input_width, input_height).into_boxed_slice(),
    ))
    .ok()?;
    let r1i = Tensor::<f32>::from_array((
        recurrent.tensors[0].shape.clone(),
        recurrent.tensors[0].data.clone().into_boxed_slice(),
    ))
    .ok()?;
    let r2i = Tensor::<f32>::from_array((
        recurrent.tensors[1].shape.clone(),
        recurrent.tensors[1].data.clone().into_boxed_slice(),
    ))
    .ok()?;
    let r3i = Tensor::<f32>::from_array((
        recurrent.tensors[2].shape.clone(),
        recurrent.tensors[2].data.clone().into_boxed_slice(),
    ))
    .ok()?;
    let r4i = Tensor::<f32>::from_array((
        recurrent.tensors[3].shape.clone(),
        recurrent.tensors[3].data.clone().into_boxed_slice(),
    ))
    .ok()?;
    let downsample_ratio = Tensor::<f32>::from_array((
        [1usize],
        vec![rvm_downsample_ratio(input_width, input_height, target_longest_side)].into_boxed_slice(),
    ))
    .ok()?;

    let outputs = session
        .run(ort::inputs![src, r1i, r2i, r3i, r4i, downsample_ratio])
        .ok()?;

    let (pha_shape, pha) = outputs["pha"].try_extract_tensor::<f32>().ok()?;
    let output_height = usize::try_from(*pha_shape.get(2)?).ok()?;
    let output_width = usize::try_from(*pha_shape.get(3)?).ok()?;
    let alpha = pha
        .iter()
        .copied()
        .map(|value| (value.clamp(0.0, 1.0) * 255.0).round() as u8)
        .collect::<Vec<_>>();
    let (mask_width, mask_height) = scaled_size_to_max_edge(output_width, output_height, DISPLAY_MASK_MAX_EDGE);
    let alpha = if mask_width == output_width && mask_height == output_height {
        alpha
    } else {
        resize_mask(&alpha, output_width, output_height, mask_width, mask_height)
    };

    recurrent.tensors[0] = extract_rvm_state(&outputs["r1o"])?;
    recurrent.tensors[1] = extract_rvm_state(&outputs["r2o"])?;
    recurrent.tensors[2] = extract_rvm_state(&outputs["r3o"])?;
    recurrent.tensors[3] = extract_rvm_state(&outputs["r4o"])?;

    log_if_slow(
        "rvm inference",
        started_at.elapsed(),
        SLOW_RVM_INFERENCE_THRESHOLD,
    );

    Some(MaskFrame {
        data: soften_display_mask(
            &soften_rvm_mask(&alpha, mask_width, mask_height),
            mask_width,
            mask_height,
        ),
        width: mask_width as i32,
        height: mask_height as i32,
        generation: 0,
    })
}

fn scaled_size_to_max_edge(frame_width: usize, frame_height: usize, max_edge: usize) -> (usize, usize) {
    let longest_edge = frame_width.max(frame_height).max(1) as f32;
    let scale = (max_edge as f32 / longest_edge).min(1.0);
    (
        ((frame_width as f32 * scale).round() as usize).max(1),
        ((frame_height as f32 * scale).round() as usize).max(1),
    )
}

fn rvm_input_size(
    frame_width: usize,
    frame_height: usize,
    target_longest_side: usize,
) -> (usize, usize) {
    scaled_size_to_max_edge(frame_width, frame_height, target_longest_side)
}

fn rvm_input_tensor(frame: &PreviewFrame, target_width: usize, target_height: usize) -> Vec<f32> {
    let source_width = frame.width as usize;
    let source_height = frame.height as usize;
    let plane = target_width * target_height;
    let mut tensor = vec![0.0; plane * 3];

    for y in 0..target_height {
        let source_y = y * source_height / target_height;
        let row_start = source_y * frame.stride;
        for x in 0..target_width {
            let source_x = x * source_width / target_width;
            let pixel = row_start + source_x * 3;
            for channel in 0..3 {
                tensor[channel * plane + y * target_width + x] =
                    frame.data[pixel + channel] as f32 / 255.0;
            }
        }
    }

    tensor
}

fn rvm_downsample_ratio(width: usize, height: usize, target_longest_side: usize) -> f32 {
    let longest_edge = width.max(height).max(1) as f32;
    (target_longest_side as f32 / longest_edge).clamp(0.125, 1.0)
}

fn extract_rvm_state(value: &ort::value::DynValue) -> Option<RvmStateTensor> {
    let (shape, data) = value.try_extract_tensor::<f32>().ok()?;
    Some(RvmStateTensor {
        shape: shape
            .iter()
            .map(|dim| usize::try_from(*dim).ok())
            .collect::<Option<Vec<_>>>()?,
        data: data.to_vec(),
    })
}

fn resize_mask(
    mask: &[u8],
    source_width: usize,
    source_height: usize,
    target_width: usize,
    target_height: usize,
) -> Vec<u8> {
    let mut out = vec![0; target_width * target_height];

    for y in 0..target_height {
        let source_y = y * source_height / target_height.max(1);
        for x in 0..target_width {
            let source_x = x * source_width / target_width.max(1);
            out[y * target_width + x] = mask[source_y * source_width + source_x];
        }
    }

    out
}

fn log_if_slow(label: &str, elapsed: Duration, threshold: Duration) {
    if elapsed >= threshold {
        debug_log(format_args!("{label}: {} ms", elapsed.as_millis()));
    }
}

fn debug_logging_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var(DEBUG_LOG_ENV)
            .ok()
            .map(|value| {
                let value = value.trim();
                !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
            })
            .unwrap_or(false)
    })
}

fn debug_log(args: std::fmt::Arguments<'_>) {
    if debug_logging_enabled() {
        eprintln!("{args}");
    }
}

fn softened_foreground_mask(frame: &PreviewFrame, background: &PreviewFrame) -> Vec<u8> {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let mut mask = vec![0; width * height];

    for y in 0..height {
        let row_start = y * frame.stride;
        for x in 0..width {
            let pixel = row_start + x * 3;
            let diff = color_distance(
                &frame.data[pixel..pixel + 3],
                &background.data[pixel..pixel + 3],
            );
            mask[y * width + x] = if diff > 42 { 255 } else { 0 };
        }
    }

    let softened = blur_mask(&mask, width, height, 3);
    blur_mask(&softened, width, height, 2)
}

fn color_distance(a: &[u8], b: &[u8]) -> u16 {
    a.iter()
        .zip(b.iter())
        .map(|(left, right)| left.abs_diff(*right) as u16)
        .sum()
}

fn blur_mask(mask: &[u8], width: usize, height: usize, radius: usize) -> Vec<u8> {
    let mut out = vec![0; mask.len()];

    for y in 0..height {
        for x in 0..width {
            let x0 = x.saturating_sub(radius);
            let y0 = y.saturating_sub(radius);
            let x1 = (x + radius).min(width - 1);
            let y1 = (y + radius).min(height - 1);

            let mut total = 0u32;
            let mut count = 0u32;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    total += mask[yy * width + xx] as u32;
                    count += 1;
                }
            }

            out[y * width + x] = (total / count) as u8;
        }
    }

    out
}

fn soften_rvm_mask(mask: &[u8], width: usize, height: usize) -> Vec<u8> {
    blur_mask(mask, width, height, 1)
}

fn soften_display_mask(mask: &[u8], width: usize, height: usize) -> Vec<u8> {
    let inset = min_mask(mask, width, height, MODEL_MASK_DISPLAY_INSET_RADIUS);
    let mut softened = blur_mask(&inset, width, height, MODEL_MASK_DISPLAY_BLUR_RADIUS);

    for value in &mut softened {
        let normalized = *value as f32 / 255.0;
        let boosted = normalized.powf(1.0 / MODEL_MASK_DISPLAY_EDGE_GAIN);
        *value = (boosted * 255.0).round().clamp(0.0, 255.0) as u8;
    }

    softened
}

fn harden_green_mask(mask: &[u8], width: usize, height: usize) -> Vec<u8> {
    let hardened = mask
        .iter()
        .map(|value| {
            if *value <= GREEN_MASK_LOW_CUTOFF {
                0
            } else {
                let normalized = *value as f32 / 255.0;
                let boosted = normalized.powf(1.0 / GREEN_MASK_EDGE_GAIN);
                (boosted * 255.0).round().clamp(0.0, 255.0) as u8
            }
        })
        .collect::<Vec<_>>();
    blur_mask(&hardened, width, height, 1)
}

fn stabilize_display_edges(previous: &[u8], current: &[u8]) -> Vec<u8> {
    previous
        .iter()
        .zip(current.iter())
        .map(|(previous, current)| {
            let current_value = *current;
            let current_is_edge = (MODEL_MASK_EDGE_STABILITY_LOW..=MODEL_MASK_EDGE_STABILITY_HIGH)
                .contains(&current_value);
            let previous_is_edge =
                (MODEL_MASK_EDGE_STABILITY_LOW..=MODEL_MASK_EDGE_STABILITY_HIGH).contains(previous);
            let small_change =
                previous.abs_diff(current_value) <= MODEL_MASK_EDGE_STABILITY_DELTA;
            let growing_foreground = current_value >= *previous;

            if (current_is_edge || previous_is_edge) && small_change {
                let (previous_weight, current_weight) = if growing_foreground {
                    (
                        MODEL_MASK_EDGE_GROW_PREVIOUS_WEIGHT,
                        MODEL_MASK_EDGE_GROW_CURRENT_WEIGHT,
                    )
                } else {
                    (
                        MODEL_MASK_EDGE_SHRINK_PREVIOUS_WEIGHT,
                        MODEL_MASK_EDGE_SHRINK_CURRENT_WEIGHT,
                    )
                };

                (((*previous as u16 * previous_weight) + (current_value as u16 * current_weight))
                    / (previous_weight + current_weight)) as u8
            } else {
                current_value
            }
        })
        .collect()
}

fn min_mask(mask: &[u8], width: usize, height: usize, radius: usize) -> Vec<u8> {
    let mut out = vec![0; mask.len()];

    for y in 0..height {
        for x in 0..width {
            let x0 = x.saturating_sub(radius);
            let y0 = y.saturating_sub(radius);
            let x1 = (x + radius).min(width - 1);
            let y1 = (y + radius).min(height - 1);

            let mut value = u8::MAX;
            for yy in y0..=y1 {
                for xx in x0..=x1 {
                    value = value.min(mask[yy * width + xx]);
                }
            }

            out[y * width + x] = value;
        }
    }

    out
}

fn sample_mask(
    mask: &MaskFrame,
    x: usize,
    y: usize,
    target_width: usize,
    target_height: usize,
) -> u8 {
    let mask_width = mask.width.max(1) as usize;
    let mask_height = mask.height.max(1) as usize;
    let source_x = x * mask_width / target_width.max(1);
    let source_y = y * mask_height / target_height.max(1);
    let source_x = source_x.min(mask_width - 1);
    let source_y = source_y.min(mask_height - 1);
    mask.data[source_y * mask_width + source_x]
}

fn build_blur_background_frame(frame: &PreviewFrame) -> PreviewFrame {
    let width = (frame.width as usize / BLUR_BACKGROUND_DOWNSCALE).max(1);
    let height = (frame.height as usize / BLUR_BACKGROUND_DOWNSCALE).max(1);
    let small = resize_rgb_frame(frame, width, height);
    blur_rgb(&small, BLUR_BACKGROUND_RADIUS)
}

fn blur_rgb(frame: &PreviewFrame, radius: usize) -> PreviewFrame {
    let width = frame.width as usize;
    let height = frame.height as usize;
    let summed_width = width + 1;
    let summed_height = height + 1;
    let mut integral = vec![0u32; summed_width * summed_height * 3];
    let mut out = frame.clone();

    for y in 0..height {
        let frame_row = y * frame.stride;
        for x in 0..width {
            let pixel = frame_row + x * 3;
            let summed_index = ((y + 1) * summed_width + (x + 1)) * 3;
            let left_index = ((y + 1) * summed_width + x) * 3;
            let top_index = (y * summed_width + (x + 1)) * 3;
            let top_left_index = (y * summed_width + x) * 3;

            for channel in 0..3 {
                integral[summed_index + channel] = frame.data[pixel + channel] as u32
                    + integral[left_index + channel]
                    + integral[top_index + channel]
                    - integral[top_left_index + channel];
            }
        }
    }

    for y in 0..height {
        let row_start = y * frame.stride;
        for x in 0..width {
            let x0 = x.saturating_sub(radius);
            let y0 = y.saturating_sub(radius);
            let x1 = (x + radius).min(width - 1);
            let y1 = (y + radius).min(height - 1);
            let pixel = row_start + x * 3;
            let count = ((x1 - x0 + 1) * (y1 - y0 + 1)) as u32;

            let top_left = (y0 * summed_width + x0) * 3;
            let top_right = (y0 * summed_width + (x1 + 1)) * 3;
            let bottom_left = ((y1 + 1) * summed_width + x0) * 3;
            let bottom_right = ((y1 + 1) * summed_width + (x1 + 1)) * 3;

            for channel in 0..3 {
                let sum = integral[bottom_right + channel]
                    + integral[top_left + channel]
                    - integral[top_right + channel]
                    - integral[bottom_left + channel];
                out.data[pixel + channel] = (sum / count) as u8;
            }
        }
    }

    out
}

fn resize_rgb_frame(frame: &PreviewFrame, target_width: usize, target_height: usize) -> PreviewFrame {
    let source_width = frame.width as usize;
    let source_height = frame.height as usize;
    let mut resized = PreviewFrame {
        data: vec![0; target_width * target_height * 3],
        width: target_width as i32,
        height: target_height as i32,
        stride: target_width * 3,
    };

    for y in 0..target_height {
        let source_y = y * source_height / target_height;
        let source_row = source_y * frame.stride;
        let target_row = y * resized.stride;
        for x in 0..target_width {
            let source_x = x * source_width / target_width;
            let source_pixel = source_row + source_x * 3;
            let target_pixel = target_row + x * 3;
            resized.data[target_pixel..target_pixel + 3]
                .copy_from_slice(&frame.data[source_pixel..source_pixel + 3]);
        }
    }

    resized
}

fn attach_bus_watch(
    pipeline: &gst::Pipeline,
    status: &gtk::Label,
    status_state: Arc<Mutex<StatusState>>,
) {
    let status = status.clone();
    let Some(bus) = pipeline.bus() else {
        if let Ok(mut state) = status_state.lock() {
            state.latest_issue = Some("Camera pipeline has no message bus.".to_string());
            status.set_label(&state.render());
        } else {
            status.set_label("Camera pipeline has no message bus.");
        }
        return;
    };

    let _watch = bus.add_watch_local(move |_, message| {
        match message.view() {
            gst::MessageView::Error(err) => {
                let source = err
                    .src()
                    .map(|src| src.path_string())
                    .unwrap_or_else(|| "pipeline".into());
                if let Ok(mut state) = status_state.lock() {
                    state.latest_issue = Some(format!("Camera error from {source}: {}", err.error()));
                    status.set_label(&state.render());
                } else {
                    status.set_label(&format!("Camera error from {source}: {}", err.error()));
                }
            }
            gst::MessageView::Warning(warn) => {
                let source = warn
                    .src()
                    .map(|src| src.path_string())
                    .unwrap_or_else(|| "pipeline".into());
                if let Ok(mut state) = status_state.lock() {
                    state.latest_issue =
                        Some(format!("Camera warning from {source}: {}", warn.error()));
                    status.set_label(&state.render());
                } else {
                    status.set_label(&format!("Camera warning from {source}: {}", warn.error()));
                }
            }
            _ => {}
        }

        glib::ControlFlow::Continue
    });
}

fn attach_stats_watch(
    status: &gtk::Label,
    status_state: Arc<Mutex<StatusState>>,
    stats: Arc<PreviewStats>,
) {
    let status = status.clone();
    glib::timeout_add_local(Duration::from_secs(1), move || {
        let input_fps = stats.input_frames.swap(0, Ordering::Relaxed);
        let output_fps = stats.output_frames.swap(0, Ordering::Relaxed);

        if let Ok(mut state) = status_state.lock() {
            state.stats_message = format!("Input {input_fps} fps, Output {output_fps} fps");
            status.set_label(&state.render());
        }

        glib::ControlFlow::Continue
    });
}

fn load_css() {
    let css = gtk::CssProvider::new();
    css.load_from_string(
        "
        window {
            background: transparent;
            box-shadow: none;
            outline: none;
            border: none;
        }

        .camera-preview {
            background: transparent;
            box-shadow: none;
            outline: none;
            border: none;
        }

        .context-menu button.flat {
            border-radius: 8px;
        }

        .context-menu checkbutton {
            padding: 4px 8px;
        }
        ",
    );

    if let Some(display) = gdk::Display::default() {
        gtk::style_context_add_provider_for_display(
            &display,
            &css,
            gtk::STYLE_PROVIDER_PRIORITY_APPLICATION,
        );
    }
}
