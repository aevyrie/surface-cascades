//! Shader sources and hot reload.
//!
//! Every pipeline takes its WGSL from [`src`], by file name. [`init`] names the directory the files are read from
//! (if any) and the copies embedded in the binary (if any); a file is read from the directory when it is there,
//! otherwise the embedded copy is used.
//!
//! A [`Pipe`] is a pipeline built from a source closure. While the closure runs, every file it reads through
//! [`src`] is recorded, so composed sources (prelude + pass) know all the files they depend on. Once [`watch`] is
//! called, [`reload`] polls the files' modification times and rebuilds exactly the pipes that read a changed file.
//! A build that fails (WGSL parse or validation error, caught with a wgpu error scope, or a panic while composing
//! the source) keeps the last good pipeline and reports the error on stderr and through [`error`]. At creation
//! there is no last good pipeline: a pipe whose files on disk don't build (a binary older or newer than the files)
//! is built from the embedded copies instead, with a warning; without embedded copies it stays empty (its pass is
//! skipped) until the files build.
//!
//! This is a crate of its own so that its state outlives Rust hot patches of the application: a patch gets fresh
//! copies of the statics of the crate being patched, while statics of its dependencies stay shared.

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

struct Config {
    dir: Option<PathBuf>,
    embedded: &'static [(&'static str, &'static str)],
}

static CONFIG: OnceLock<Config> = OnceLock::new();

/// Set where the files come from: `dir` (read when the file is there) and the `embedded` copies (name, text).
pub fn init(dir: Option<PathBuf>, embedded: &'static [(&'static str, &'static str)]) {
    if CONFIG.set(Config { dir, embedded }).is_err() {
        panic!("shader_registry::init called twice");
    }
}

fn config() -> &'static Config {
    CONFIG.get().expect("shader_registry::init not called")
}

/// Loaded text per file, with the modification time it was read at (None = embedded copy).
#[cfg_attr(target_arch = "wasm32", allow(dead_code))] // the web doesn't watch
struct Loaded {
    text: Arc<str>,
    mtime: Option<std::time::SystemTime>,
    /// newer modification time seen by the last poll, not read yet
    seen: Option<std::time::SystemTime>,
}

static LOADED: Mutex<Option<HashMap<&'static str, Loaded>>> = Mutex::new(None);

thread_local! {
    /// files read by the source closure being run on this thread
    static TRACK: std::cell::RefCell<Option<HashSet<&'static str>>> = const { std::cell::RefCell::new(None) };
    /// the source closure being run reads the embedded copies (fallback when the files on disk don't build)
    static EMBEDDED_ONLY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn embedded(name: &str) -> Option<&'static str> {
    config().embedded.iter().find(|(n, _)| *n == name).map(|e| e.1)
}

fn read(name: &'static str) -> Loaded {
    if let Some(path) = config().dir.as_ref().map(|d| d.join(name)) {
        let mtime = std::fs::metadata(&path).and_then(|m| m.modified()).ok();
        if let Ok(text) = std::fs::read_to_string(&path) {
            return Loaded { text: text.into(), mtime, seen: mtime };
        }
    }
    let text = embedded(name).unwrap_or_else(|| panic!("shader file {name} not found"));
    Loaded { text: text.into(), mtime: None, seen: None }
}

/// Current text of the file `name`, recorded as a dependency of the pipe being built.
pub fn src(name: &'static str) -> Arc<str> {
    TRACK.with(|t| {
        if let Some(t) = t.borrow_mut().as_mut() {
            t.insert(name);
        }
    });
    if EMBEDDED_ONLY.with(|e| e.get()) {
        return embedded(name).unwrap_or_else(|| panic!("shader file {name} is not embedded")).into();
    }
    let mut l = LOADED.lock().unwrap();
    l.get_or_insert_with(HashMap::new).entry(name).or_insert_with(|| read(name)).text.clone()
}

/// Run a source closure, returning its text and the files it read (Err: it panicked). `embedded`: [`src`] returns
/// the embedded copies.
fn compose(source: &(dyn Fn() -> String + Send + Sync), embedded: bool) -> (Result<String, String>, HashSet<&'static str>) {
    TRACK.with(|t| *t.borrow_mut() = Some(HashSet::new()));
    EMBEDDED_ONLY.with(|e| e.set(embedded));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(source)).map_err(|e| {
        e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string())).unwrap_or_else(|| "panic".into())
    });
    EMBEDDED_ONLY.with(|e| e.set(false));
    let deps = TRACK.with(|t| t.borrow_mut().take()).unwrap_or_default();
    (r, deps)
}

/// WGSL module without naga's runtime checks (bounds checks, forced loop bounding); env `WGSL_CHECKED=1` keeps
/// them.
pub fn shader_module(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    let desc = wgpu::ShaderModuleDescriptor { label: Some(label), source: wgpu::ShaderSource::Wgsl(source.into()) };
    if std::env::var("WGSL_CHECKED").as_deref() != Ok("1") {
        // SAFETY: our own shaders, all loops bounded; an out-of-bounds access would be a bug either way
        unsafe { device.create_shader_module_trusted(desc, wgpu::ShaderRuntimeChecks::unchecked()) }
    } else {
        device.create_shader_module(desc)
    }
}

type Build<T> = Box<dyn Fn(&wgpu::Device, &wgpu::ShaderModule) -> T + Send + Sync>;

struct Slot<T> {
    label: String,
    source: Box<dyn Fn() -> String + Send + Sync>,
    build: Build<T>,
    cur: Mutex<Option<T>>,
    /// successful builds so far
    version: AtomicU32,
    deps: Mutex<HashSet<&'static str>>,
    /// error of the last build (the pipeline in `cur` is then from an earlier one)
    err: Mutex<Option<String>>,
}

/// A pipeline (or several built from one module) that is rebuilt when a shader file it reads changes.
pub struct Pipe<T>(Arc<Slot<T>>);

impl<T: Clone> Pipe<T> {
    /// The last pipeline that built successfully (None if no build has succeeded yet).
    pub fn get(&self) -> Option<T> {
        self.0.cur.lock().unwrap().clone()
    }

    /// Number of successful builds: changes when the pipeline is rebuilt.
    pub fn version(&self) -> u32 {
        self.0.version.load(Ordering::Relaxed)
    }
}

impl<T: Clone + Send + 'static> Pipe<T> {
    /// Build from `source` with `build` (which receives the compiled module). If the files on disk don't build,
    /// the embedded copies are used (and an error in those panics).
    pub fn new(
        device: &wgpu::Device,
        label: &str,
        source: impl Fn() -> String + Send + Sync + 'static,
        build: impl Fn(&wgpu::Device, &wgpu::ShaderModule) -> T + Send + Sync + 'static,
    ) -> Self {
        let slot = Arc::new(Slot { label: label.into(), source: Box::new(source), build: Box::new(build), cur: Mutex::new(None), version: AtomicU32::new(0), deps: Mutex::new(HashSet::new()), err: Mutex::new(None) });
        if let Err(e) = slot.rebuild(device, false) {
            report(&e);
            // the files on disk may not match this binary (another branch checked out, a pull): use the copies
            // compiled into it; the disk error stays reported until the files build
            if !config().embedded.is_empty() {
                eprintln!("warning: shader '{label}' does not build from the files on disk; using the copy embedded in the binary");
                if let Err(e2) = slot.rebuild(device, true) {
                    panic!("{e2}");
                }
                *slot.err.lock().unwrap() = Some(e.clone());
            }
            *ERROR.lock().unwrap() = Some(e);
        }
        #[cfg(not(target_arch = "wasm32"))]
        if watching() {
            let weak: std::sync::Weak<dyn Reload> = Arc::downgrade(&slot) as _;
            PIPES.lock().unwrap().push(weak);
        }
        Self(slot)
    }
}

impl<T: Clone + Send + 'static> Slot<T> {
    /// `embedded`: compose from the embedded copies instead of the files on disk.
    fn rebuild(&self, device: &wgpu::Device, embedded: bool) -> Result<(), String> {
        let (text, deps) = compose(&*self.source, embedded);
        *self.deps.lock().unwrap() = deps;
        let r = text.and_then(|text| checked(device, || (self.build)(device, &shader_module(device, &self.label, &text))));
        let r = match r {
            Ok(pipe) => {
                *self.cur.lock().unwrap() = Some(pipe);
                self.version.fetch_add(1, Ordering::Relaxed);
                Ok(())
            }
            Err(e) => Err(format!("shader '{}': {e}", self.label)),
        };
        *self.err.lock().unwrap() = r.as_ref().err().cloned();
        r
    }
}

/// Run `f` inside a validation error scope (natively; the web reports errors through the device).
fn checked<R>(device: &wgpu::Device, f: impl FnOnce() -> R) -> Result<R, String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r = f();
        match futures_lite::future::block_on(scope.pop()) {
            None => Ok(r),
            Some(e) => Err(e.to_string()),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = device;
        Ok(f())
    }
}

// ---------------------------------------------------------------- watching (native)

static WATCH: AtomicBool = AtomicBool::new(false);
/// Current shader error: some pipe's last build failed.
static ERROR: Mutex<Option<String>> = Mutex::new(None);

#[cfg(not(target_arch = "wasm32"))]
trait Reload: Send + Sync {
    fn reload(&self, device: &wgpu::Device, changed: &HashSet<&'static str>) -> Option<Result<(), String>>;
    fn error(&self) -> Option<String>;
    fn label(&self) -> &str;
}

#[cfg(not(target_arch = "wasm32"))]
impl<T: Clone + Send + 'static> Reload for Slot<T> {
    fn reload(&self, device: &wgpu::Device, changed: &HashSet<&'static str>) -> Option<Result<(), String>> {
        if self.deps.lock().unwrap().is_disjoint(changed) {
            return None;
        }
        Some(self.rebuild(device, false))
    }
    fn error(&self) -> Option<String> {
        self.err.lock().unwrap().clone()
    }
    fn label(&self) -> &str {
        &self.label
    }
}

#[cfg(not(target_arch = "wasm32"))]
static PIPES: Mutex<Vec<std::sync::Weak<dyn Reload>>> = Mutex::new(Vec::new());

/// Watch the files (native, when [`init`] named a directory). Call before creating the pipes.
pub fn watch() {
    if let Some(d) = cfg!(not(target_arch = "wasm32")).then(|| config().dir.as_ref()).flatten() {
        println!("shader hot reload: watching {}", d.display());
        WATCH.store(true, Ordering::Relaxed);
    }
}

#[cfg_attr(target_arch = "wasm32", allow(dead_code))]
fn watching() -> bool {
    WATCH.load(Ordering::Relaxed)
}

/// The current shader error's first lines (for a HUD).
pub fn error() -> Option<String> {
    ERROR.lock().unwrap().as_ref().map(|e| e.lines().filter(|l| !l.trim().is_empty()).take(4).collect::<Vec<_>>().join("\n"))
}

fn report(e: &str) {
    eprintln!("\n==== shader error (keeping the last good pipeline) ====\n{e}\n========================================================\n");
}

/// Poll the files (at most every 250 ms) and rebuild the pipes that read a changed one. Call once per frame.
pub fn reload(device: &wgpu::Device) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::time::{Duration, Instant};
        static LAST: Mutex<Option<Instant>> = Mutex::new(None);
        if !watching() {
            return;
        }
        {
            let mut last = LAST.lock().unwrap();
            if last.is_some_and(|t| t.elapsed() < Duration::from_millis(250)) {
                return;
            }
            *last = Some(Instant::now());
        }
        let dir = config().dir.as_ref();
        let changed: HashSet<&'static str> = {
            let mut l = LOADED.lock().unwrap();
            let Some(l) = l.as_mut() else { return };
            let mut changed = HashSet::new();
            for (name, f) in l.iter_mut() {
                let mtime = dir.and_then(|d| std::fs::metadata(d.join(name)).and_then(|m| m.modified()).ok());
                if mtime.is_none() || mtime == f.mtime {
                    continue;
                }
                // read once the file has stopped changing for a poll (editors may write in several steps)
                if mtime != f.seen {
                    f.seen = mtime;
                    continue;
                }
                let new = read(name);
                if new.text != f.text {
                    changed.insert(*name);
                }
                *f = new;
            }
            changed
        };
        if changed.is_empty() {
            return;
        }
        let t0 = Instant::now();
        let pipes: Vec<_> = {
            let mut p = PIPES.lock().unwrap();
            p.retain(|w| w.strong_count() > 0);
            p.iter().filter_map(|w| w.upgrade()).collect()
        };
        let (mut ok, mut failed) = (0, vec![]);
        for p in &pipes {
            match p.reload(device, &changed) {
                Some(Ok(())) => ok += 1,
                Some(Err(e)) => {
                    // the first error in full; the others usually repeat it through a shared file
                    if failed.is_empty() {
                        report(&e);
                    }
                    failed.push(p.label().to_string());
                }
                None => {}
            }
        }
        let mut names: Vec<_> = changed.into_iter().collect();
        names.sort();
        let failed = if failed.is_empty() { "0 failed".to_string() } else { format!("{} failed ({})", failed.len(), failed.join(", ")) };
        println!("shader reload: {} -> {ok} pipeline(s) rebuilt, {failed} ({:.0} ms)", names.join(", "), t0.elapsed().as_secs_f64() * 1e3);
        *ERROR.lock().unwrap() = pipes.iter().find_map(|p| p.error());
    }
    #[cfg(target_arch = "wasm32")]
    let _ = device;
}
