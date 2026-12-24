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
//! A pipe made with [`Pipe::lazy`] compiles on its first [`Pipe::get`]: passes that only some settings use (debug
//! views, the path-traced reference) cost nothing until they are shown.
//!
//! Pipes are kept by label and composed source for the life of the process ([`CACHE`]): creating a pipe whose label
//! and source match an earlier one's returns that pipe, compiled once, so loading another scene in the same process
//! compiles only the sources it doesn't share with the scenes before it.
//!
//! Natively a module is handed to wgpu as naga IR with everything its entry points don't reach removed, so the
//! backend compiler sees only the code the pipeline runs (the browser's WGSL compiler does the same itself).
//!
//! Compiles are counted ([`progress`], [`on_progress`]): natively each finishes before its pipeline call returns,
//! on the web the browser compiles in its GPU process and a compile counts as finished when the error scope around
//! it resolves.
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

/// Shader module without naga's runtime checks (bounds checks, forced loop bounding); env `WGSL_CHECKED=1` keeps
/// them. Natively the WGSL is parsed and validated here and compacted to what its entry points reach (a source
/// with an error goes to wgpu as WGSL, which reports it against the source text). Env `COLD_SHADERS=1` (native)
/// renames the module's globals per process, so the driver's compiled-shader cache misses and the logged compile
/// times are those of a first run; `COLD_SHADERS=<tag>` renames them by the tag, so the first process with a new tag
/// compiles cold and later ones with the same tag find its compiles in the driver's cache (as a browser's shader cache
/// serves a page's later loads).
pub fn shader_module(device: &wgpu::Device, label: &str, source: &str) -> wgpu::ShaderModule {
    #[cfg(not(target_arch = "wasm32"))]
    let source = match naga::front::wgsl::parse_str(source).ok().filter(|m| {
        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all()).validate(m).is_ok()
    }) {
        Some(mut m) => {
            naga::compact::compact(&mut m, naga::compact::KeepUnused::No);
            if let Some(tag) = std::env::var("COLD_SHADERS").ok().map(|t| t.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>()).filter(|t| !t.is_empty()) {
                static SALT: OnceLock<String> = OnceLock::new();
                let salt = SALT.get_or_init(|| {
                    if tag != "1" {
                        return format!("_c{tag}");
                    }
                    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default();
                    format!("_c{}", t.as_nanos() % 1_000_000_007)
                });
                for (_, g) in m.global_variables.iter_mut() {
                    if let Some(n) = g.name.as_mut() {
                        n.push_str(salt);
                    }
                }
            }
            wgpu::ShaderSource::Naga(std::borrow::Cow::Owned(m))
        }
        None => wgpu::ShaderSource::Wgsl(source.into()),
    };
    #[cfg(target_arch = "wasm32")]
    let source = wgpu::ShaderSource::Wgsl(source.into());
    let desc = wgpu::ShaderModuleDescriptor { label: Some(label), source };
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
    /// a lazy pipe not built yet: the device its first `get` builds with
    pending: Mutex<Option<wgpu::Device>>,
    /// natively, the first build of a pipe that isn't lazy, running on a thread of its own
    #[cfg(not(target_arch = "wasm32"))]
    building: Mutex<Option<std::thread::JoinHandle<()>>>,
}

/// A pipeline (or several built from one module) that is rebuilt when a shader file it reads changes.
pub struct Pipe<T>(Arc<Slot<T>>);

/// Every pipe by its label and composed source, for the life of the process: a pipe created with the label and
/// source of one before it is that pipe, so a scene loaded later reuses the pipelines of the scenes before it
/// instead of compiling them again. A label therefore names one way of building a pipeline from its module (entry
/// points, layouts, targets): pipes built differently from the same source need labels of their own. Layouts are
/// matched by content (equal bind group layouts are compatible), so a pipe's later users create their own.
/// One device per process: the pipelines belong to the device of the pipe's first creation.
static CACHE: Mutex<Option<HashMap<(String, String), Arc<dyn std::any::Any + Send + Sync>>>> = Mutex::new(None);

impl<T: Clone + Send + 'static> Pipe<T> {
    /// The last pipeline that built successfully (None if no build has succeeded yet). A lazy pipe builds here
    /// the first time.
    pub fn get(&self) -> Option<T> {
        self.0.wait();
        let pending = self.0.pending.lock().unwrap().take();
        if let Some(device) = pending {
            self.0.first_build(&device);
        }
        self.0.cur.lock().unwrap().clone()
    }

    /// Number of successful builds: changes when the pipeline is rebuilt.
    pub fn version(&self) -> u32 {
        self.0.wait();
        self.0.version.load(Ordering::Relaxed)
    }

    /// Build from `source` with `build` (which receives the compiled module). If the files on disk don't build,
    /// the embedded copies are used (and an error in those panics). Natively the build runs on a thread of its own,
    /// so the pipes created together compile in parallel (and alongside the caller's other work); the pipe's first
    /// use waits for it. The web's pipelines compile in the browser, which returns at once.
    pub fn new(
        device: &wgpu::Device,
        label: &str,
        source: impl Fn() -> String + Send + Sync + 'static,
        build: impl Fn(&wgpu::Device, &wgpu::ShaderModule) -> T + Send + Sync + 'static,
    ) -> Self {
        Self::cached(device, label, source, build, false)
    }

    /// As [`Pipe::new`], built on the first [`Pipe::get`] instead of on creation.
    pub fn lazy(
        device: &wgpu::Device,
        label: &str,
        source: impl Fn() -> String + Send + Sync + 'static,
        build: impl Fn(&wgpu::Device, &wgpu::ShaderModule) -> T + Send + Sync + 'static,
    ) -> Self {
        Self::cached(device, label, source, build, true)
    }

    /// The pipe of this label and composed source from [`CACHE`], else a new one (built now, or on its first
    /// [`Pipe::get`] when `lazy`), which joins the cache.
    fn cached(
        device: &wgpu::Device,
        label: &str,
        source: impl Fn() -> String + Send + Sync + 'static,
        build: impl Fn(&wgpu::Device, &wgpu::ShaderModule) -> T + Send + Sync + 'static,
        lazy: bool,
    ) -> Self {
        // a source that doesn't compose (a panic) isn't cached: its build reports the error
        let key = compose(&source, false).0.ok().map(|text| (label.to_string(), text));
        if let Some(k) = &key {
            let hit = CACHE.lock().unwrap().as_ref().and_then(|c| c.get(k).cloned()).and_then(|s| s.downcast::<Slot<T>>().ok());
            if let Some(slot) = hit {
                #[cfg(not(target_arch = "wasm32"))]
                println!("shader '{label}' from the pipeline cache");
                return Self(slot);
            }
        }
        let pipe = Self::slot(label, source, build);
        if lazy {
            *pipe.0.pending.lock().unwrap() = Some(device.clone());
        } else {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let (slot, device) = (pipe.0.clone(), device.clone());
                let building = Building::new();
                *pipe.0.building.lock().unwrap() = Some(std::thread::spawn(move || {
                    let _building = building;
                    slot.first_build(&device)
                }));
            }
            #[cfg(target_arch = "wasm32")]
            pipe.0.first_build(device);
        }
        if let Some(k) = key {
            CACHE.lock().unwrap().get_or_insert_with(HashMap::new).insert(k, pipe.0.clone());
        }
        pipe
    }

    fn slot(
        label: &str,
        source: impl Fn() -> String + Send + Sync + 'static,
        build: impl Fn(&wgpu::Device, &wgpu::ShaderModule) -> T + Send + Sync + 'static,
    ) -> Self {
        let slot = Arc::new(Slot {
            label: label.into(),
            source: Box::new(source),
            build: Box::new(build),
            cur: Mutex::new(None),
            version: AtomicU32::new(0),
            deps: Mutex::new(HashSet::new()),
            err: Mutex::new(None),
            pending: Mutex::new(None),
            #[cfg(not(target_arch = "wasm32"))]
            building: Mutex::new(None),
        });
        // a pipe not built yet has no files recorded, so a reload passes it by
        #[cfg(not(target_arch = "wasm32"))]
        if watching() {
            let weak: std::sync::Weak<dyn Reload> = Arc::downgrade(&slot) as _;
            PIPES.lock().unwrap().push(weak);
        }
        Self(slot)
    }
}

impl<T: Clone + Send + 'static> Slot<T> {
    /// Waits for the first build's thread, if it is still running (its panic is this thread's).
    fn wait(&self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(h) = self.building.lock().unwrap().take() {
            if let Err(e) = h.join() {
                std::panic::resume_unwind(e);
            }
        }
    }

    /// The first build: from the files, else from the embedded copies.
    fn first_build(&self, device: &wgpu::Device) {
        if let Err(e) = self.rebuild(device, false) {
            report(&e);
            // the files on disk may not match this binary (another branch checked out, a pull): use the copies
            // compiled into it; the disk error stays reported until the files build
            if !config().embedded.is_empty() {
                eprintln!("warning: shader '{}' does not build from the files on disk; using the copy embedded in the binary", self.label);
                if let Err(e2) = self.rebuild(device, true) {
                    panic!("{e2}");
                }
                *self.err.lock().unwrap() = Some(e.clone());
            }
            *ERROR.lock().unwrap() = Some(e);
        }
    }

    /// `embedded`: compose from the embedded copies instead of the files on disk.
    fn rebuild(&self, device: &wgpu::Device, embedded: bool) -> Result<(), String> {
        let (text, deps) = compose(&*self.source, embedded);
        *self.deps.lock().unwrap() = deps;
        let r = text.and_then(|text| checked(device, &self.label, || (self.build)(device, &shader_module(device, &self.label, &text))));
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

/// Run the compile `f` inside a validation error scope, counted in [`progress`]. Natively the error (if any) is
/// returned and the compile time logged. The web can't wait for the scope: it resolves once the browser has
/// compiled, which counts the compile as finished; an error there panics (the page shows it).
fn checked<R>(device: &wgpu::Device, label: &str, f: impl FnOnce() -> R) -> Result<R, String> {
    compile_started();
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    #[cfg(not(target_arch = "wasm32"))]
    {
        let t0 = std::time::Instant::now();
        let r = f();
        let e = futures_lite::future::block_on(scope.pop());
        compile_finished();
        if e.is_none() {
            println!("shader '{label}' compiled in {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
        }
        e.map_or(Ok(r), |e| Err(e.to_string()))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let r = f();
        let pop = scope.pop();
        let label = label.to_string();
        wasm_bindgen_futures::spawn_local(async move {
            let e = pop.await;
            compile_finished();
            if let Some(e) = e {
                panic!("shader '{label}': {e}");
            }
        });
        Ok(r)
    }
}

// ---------------------------------------------------------------- compile progress

/// First builds on threads of their own that haven't ended yet, each counted from before its thread starts.
#[cfg(not(target_arch = "wasm32"))]
static BUILDING: AtomicU32 = AtomicU32::new(0);

/// One of them (its end counts also when it panics).
#[cfg(not(target_arch = "wasm32"))]
struct Building;
#[cfg(not(target_arch = "wasm32"))]
impl Building {
    fn new() -> Self {
        BUILDING.fetch_add(1, Ordering::Relaxed);
        Self
    }
}
#[cfg(not(target_arch = "wasm32"))]
impl Drop for Building {
    fn drop(&mut self) {
        BUILDING.fetch_sub(1, Ordering::Release);
    }
}

/// Whether a pipe created so far is still compiling in the background.
#[cfg(not(target_arch = "wasm32"))]
pub fn building() -> bool {
    BUILDING.load(Ordering::Acquire) > 0
}

/// Wait until none is.
#[cfg(not(target_arch = "wasm32"))]
pub fn wait_all() {
    while building() {
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

static STARTED: AtomicU32 = AtomicU32::new(0);
static FINISHED: AtomicU32 = AtomicU32::new(0);
static PROGRESS: OnceLock<fn(u32, u32)> = OnceLock::new();

/// Compiles (finished, started) so far.
pub fn progress() -> (u32, u32) {
    (FINISHED.load(Ordering::Relaxed), STARTED.load(Ordering::Relaxed))
}

/// Call `f(finished, started)` whenever a compile starts or finishes.
pub fn on_progress(f: fn(u32, u32)) {
    let _ = PROGRESS.set(f);
}

fn compile_started() {
    STARTED.fetch_add(1, Ordering::Relaxed);
    if let Some(f) = PROGRESS.get() {
        let (d, s) = progress();
        f(d, s);
    }
}

fn compile_finished() {
    FINISHED.fetch_add(1, Ordering::Relaxed);
    if let Some(f) = PROGRESS.get() {
        let (d, s) = progress();
        f(d, s);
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
        self.wait();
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
