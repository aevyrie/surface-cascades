//! Client of gpuq, the machine-wide GPU queue (its README documents the protocol): request a slot, wait in line,
//! acknowledge the grant at once, use the GPU for at most the slot's length (15 s), release. The daemon kills this
//! process if it holds a slot past its length or drops the connection mid-slot. Plain HTTP on 127.0.0.1 (`GPUQ_ADDR`,
//! default 127.0.0.1:47474); the daemon is started with `gpuq start` when none answers.

use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn addr() -> String {
    std::env::var("GPUQ_ADDR").ok().filter(|a| !a.is_empty()).unwrap_or_else(|| "127.0.0.1:47474".into())
}

/// The machine's state when a slot was granted (the daemon's `grant` event): work outside the queue (CPU load, other
/// apps on the GPU) or battery power slows timed work, so a timing taken then doesn't compare with one taken without.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Conditions {
    /// 1-minute load average
    pub load: f64,
    /// logical CPUs (the load at which every core is busy)
    pub cpus: u32,
    /// the GPU's mean device utilisation (%) over the few seconds before the grant (None if not sampled)
    pub gpu_busy: Option<f64>,
    /// more load than CPUs
    pub high: bool,
    /// on battery (None if not known): the GPU may run at a fraction of its speed
    pub on_battery: Option<bool>,
    /// battery charge in %
    pub battery_pct: Option<f64>,
}

impl Conditions {
    /// From the grant event's JSON (None without a load: a daemon that doesn't record conditions).
    fn from_json(j: &str) -> Option<Conditions> {
        Some(Conditions {
            load: json_f64_field(j, "load")?,
            cpus: json_f64_field(j, "cpus").unwrap_or(0.) as u32,
            gpu_busy: json_f64_field(j, "gpu_busy"),
            high: json_raw_field(j, "high") == Some("true"),
            on_battery: json_str_field(j, "power").map(|p| p == "battery"),
            battery_pct: json_f64_field(j, "battery_pct"),
        })
    }
    /// From the environment `gpuq run` gives its command (GPUQ_GRANT_LOAD, _CPUS, _GPU_BUSY, _POWER, _BATTERY).
    fn from_env() -> Option<Conditions> {
        let v = |k: &str| std::env::var(k).ok().and_then(|s| s.parse::<f64>().ok());
        let load = v("GPUQ_GRANT_LOAD")?;
        let cpus = v("GPUQ_GRANT_CPUS").unwrap_or(0.) as u32;
        let power = std::env::var("GPUQ_GRANT_POWER").ok().filter(|p| !p.is_empty());
        Some(Conditions { load, cpus, gpu_busy: v("GPUQ_GRANT_GPU_BUSY"), high: cpus > 0 && load > cpus as f64,
            on_battery: power.map(|p| p == "battery"), battery_pct: v("GPUQ_GRANT_BATTERY") })
    }
    /// The worse of two: the higher load and GPU use, high or on battery if either was, the lower charge.
    fn worst(self, o: Conditions) -> Conditions {
        let max = |a: Option<f64>, b: Option<f64>| match (a, b) { (Some(a), Some(b)) => Some(a.max(b)), (a, b) => a.or(b) };
        let min = |a: Option<f64>, b: Option<f64>| match (a, b) { (Some(a), Some(b)) => Some(a.min(b)), (a, b) => a.or(b) };
        Conditions {
            load: self.load.max(o.load),
            cpus: self.cpus.max(o.cpus),
            gpu_busy: max(self.gpu_busy, o.gpu_busy),
            high: self.high || o.high,
            on_battery: match (self.on_battery, o.on_battery) { (Some(a), Some(b)) => Some(a || b), (a, b) => a.or(b) },
            battery_pct: min(self.battery_pct, o.battery_pct),
        }
    }
    /// `load 4.1/10, GPU 12% busy, ac`, then `: NOT COMPARABLE (high load, on battery)` when either holds
    pub fn describe(&self) -> String {
        let mut s = format!("load {:.1}/{}", self.load, self.cpus);
        if let Some(g) = self.gpu_busy {
            s += &format!(", GPU {g:.0}% busy");
        }
        s += match self.on_battery {
            Some(true) => ", on battery",
            Some(false) => ", ac",
            None => ", power unknown",
        };
        if let (Some(true), Some(p)) = (self.on_battery, self.battery_pct) {
            s += &format!(" ({p:.0}%)");
        }
        let why: Vec<&str> = [(self.high, "high load"), (self.on_battery == Some(true), "on battery")].iter().filter(|w| w.0).map(|w| w.1).collect();
        if !why.is_empty() {
            s += &format!(": NOT COMPARABLE ({})", why.join(", "));
        }
        s
    }
}

/// the worst conditions over this run's slots (None: no slot recorded any)
static RUN_CONDITIONS: std::sync::Mutex<Option<Conditions>> = std::sync::Mutex::new(None);

fn record(c: Option<Conditions>) {
    if let Some(c) = c {
        let mut w = RUN_CONDITIONS.lock().unwrap();
        *w = Some(w.map_or(c, |w| w.worst(c)));
    }
}

/// The worst conditions over the slots this run was granted (None if no grant recorded any).
pub fn run_conditions() -> Option<Conditions> {
    *RUN_CONDITIONS.lock().unwrap()
}

/// A granted, acknowledged slot; dropping it releases it.
pub struct Slot {
    /// None inside an enclosing slot (`gpuq run` sets GPUQ_SLOT_DEADLINE): nothing to release
    token: Option<String>,
    /// the request's connection: holding it open holds the slot
    _stream: Option<TcpStream>,
    start: Instant,
    length: Duration,
}

impl Slot {
    pub fn elapsed(&self) -> Duration {
        self.start.elapsed()
    }
    pub fn length(&self) -> Duration {
        self.length
    }
    /// End the slot (the GPU work must be finished): the time it was held.
    pub fn release(mut self) -> io::Result<Duration> {
        self.finish()
    }
    fn finish(&mut self) -> io::Result<Duration> {
        let used = self.start.elapsed();
        if let Some(t) = self.token.take() {
            let (code, body) = call("POST", &format!("/done?token={t}"))?;
            self._stream = None;
            if code != 200 {
                return Err(io::Error::other(format!("gpuq /done: {code} {}", body.trim())));
            }
        }
        Ok(used)
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        let _ = self.finish();
    }
}

/// the run's short name for the queue's page and its class (GPUQ_NAME and GPUQ_CLASS override them)
static NAME: std::sync::OnceLock<(String, bool)> = std::sync::OnceLock::new();

/// Set the run's short name ("gallery timing", "tokyo render"), shown by gpuq instead of the command line, and its
/// class: exclusive (it runs alone: anything timed) or shared (renders judged by their images).
pub fn set_request(name: String, exclusive: bool) {
    let _ = NAME.set((name, exclusive));
}

/// Whether this process runs under a program holding a lock file directly (lockf / flock): its GPU turn is that
/// lock's, and asking gpuq too would wait on the lock its own parent holds.
pub fn under_lockf() -> bool {
    let Ok(o) = std::process::Command::new("ps").args(["-axo", "pid=,ppid=,comm="]).output() else { return false };
    let procs: std::collections::HashMap<u32, (u32, String)> = String::from_utf8_lossy(&o.stdout).lines().filter_map(|l| {
        let mut it = l.split_whitespace();
        let pid = it.next()?.parse().ok()?;
        let ppid = it.next()?.parse().ok()?;
        Some((pid, (ppid, it.collect::<Vec<_>>().join(" "))))
    }).collect();
    let mut p = std::os::unix::process::parent_id();
    for _ in 0..64 {
        let Some((pp, comm)) = procs.get(&p) else { return false };
        if matches!(comm.rsplit('/').next(), Some("lockf" | "flock")) {
            return true;
        }
        if *pp <= 1 {
            return false;
        }
        p = *pp;
    }
    false
}

/// the repository (or worktree) this runs in: the name of the nearest directory above the working directory that has
/// a .git entry
fn project() -> String {
    let cwd = std::env::current_dir().unwrap_or_default();
    cwd.ancestors().find(|d| d.join(".git").exists()).and_then(|d| d.file_name()).map_or(String::new(), |n| n.to_string_lossy().into_owned())
}

/// the daemon's notice on using the shared GPU, printed once per process
static NOTICE_SHOWN: AtomicBool = AtomicBool::new(false);

/// Wait for a slot (the daemon kills this process on overrun). Inside an enclosing slot, that slot's remaining time.
pub fn acquire(label: &str) -> io::Result<Slot> {
    if let Some(d) = std::env::var("GPUQ_SLOT_DEADLINE").ok().and_then(|v| v.parse::<u64>().ok()) {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |d| d.as_millis() as u64);
        if d <= now {
            return Err(io::Error::other("gpuq: the enclosing slot (GPUQ_SLOT_DEADLINE) has ended"));
        }
        record(Conditions::from_env());
        return Ok(Slot { token: None, _stream: None, start: Instant::now(), length: Duration::from_millis(d - now) });
    }
    for _ in 0..20 {
        if let Some(s) = request_once(label)? {
            return Ok(s);
        }
    }
    Err(io::Error::other("gpuq: no slot after 20 attempts"))
}

/// One request: the slot once acknowledged; None to request again (acknowledgement too late, daemon restarting).
fn request_once(label: &str) -> io::Result<Option<Slot>> {
    let a = addr();
    let mut s = connect(&a)?;
    // exclusive (runs alone) unless GPUQ_CLASS=shared: a run whose output is only images may ask to share the GPU
    let (name, exclusive) = NAME.get().cloned().unwrap_or((String::new(), true));
    let exclusive = std::env::var("GPUQ_CLASS").map_or(exclusive, |c| c != "shared") as u8;
    let name = std::env::var("GPUQ_NAME").ok().filter(|n| !n.is_empty()).unwrap_or(name);
    write!(s, "POST /request?pid={}&label={}&name={}&project={}&exclusive={exclusive} HTTP/1.1\r\nHost: {a}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        std::process::id(), url_encode(label), url_encode(&name), url_encode(&project()))?;
    let mut r = BufReader::new(s.try_clone()?);
    let code = read_status(&mut r)?;
    if code != 200 {
        let mut body = String::new();
        let _ = r.read_to_string(&mut body);
        return Err(io::Error::other(format!("gpuq /request: {code} {}", body.trim())));
    }
    let t0 = Instant::now();
    let mut waiting = false;
    while let Some((ev, data)) = read_event(&mut r)? {
        match ev.as_str() {
            "notice" if !NOTICE_SHOWN.swap(true, Ordering::Relaxed) => {
                let text = json_str_field(&data, "text").unwrap_or_default();
                eprintln!("gpuq: {}", text.replace('\n', "\ngpuq: "));
            }
            "queued" => {
                let ahead = json_num_field(&data, "position").unwrap_or(0);
                if ahead > 0 && !waiting {
                    eprintln!("gpuq: waiting for the GPU ({ahead} ahead)");
                }
                waiting |= ahead > 0;
            }
            "grant" => {
                let token = json_str_field(&data, "token").unwrap_or_default();
                let start = Instant::now();
                let (code, body) = call("POST", &format!("/ack?token={token}"))?;
                if code != 200 {
                    eprintln!("gpuq: the grant's acknowledgement was too late; requesting again");
                    return Ok(None);
                }
                if waiting {
                    eprintln!("gpuq: granted after {:.1} s", t0.elapsed().as_secs_f64());
                }
                let length = Duration::from_millis(json_num_field(&body, "slot_ms").unwrap_or(15_000));
                record(Conditions::from_json(&data));
                return Ok(Some(Slot { token: Some(token), _stream: Some(s), start, length }));
            }
            "missed" => return Ok(None),
            _ => {}
        }
    }
    Ok(None)
}

/// Tell the daemon about this process: `client` (it queues its GPU work), `interactive` (a person drives it, outside
/// the queue) or `unqueued` (outside the queue for the reason in `label`). `start`: start the daemon if none answers.
pub fn report(kind: &str, label: &str, start: bool) -> io::Result<()> {
    let a = addr();
    if start {
        drop(connect(&a)?);
    }
    let (code, body) = call("POST", &format!("/report?pid={}&kind={kind}&label={}", std::process::id(), url_encode(label)))?;
    if code != 200 {
        return Err(io::Error::other(format!("gpuq /report: {code} {}", body.trim())));
    }
    Ok(())
}

fn connect(a: &str) -> io::Result<TcpStream> {
    match TcpStream::connect(a) {
        Err(e) if e.kind() == io::ErrorKind::ConnectionRefused => {
            let bin = std::env::var_os("GPUQ_BIN").unwrap_or_else(|| "gpuq".into());
            let ok = std::process::Command::new(&bin).arg("start").status().map_err(|e| {
                io::Error::other(format!("gpuq is not running on {a} and `{}` can't be started ({e}): install gpuq", bin.to_string_lossy()))
            })?;
            if !ok.success() {
                return Err(io::Error::other("gpuq start failed"));
            }
            TcpStream::connect(a)
        }
        r => r,
    }
}

fn call(method: &str, path: &str) -> io::Result<(u16, String)> {
    let a = addr();
    let mut s = TcpStream::connect(&a)?;
    s.set_read_timeout(Some(Duration::from_secs(10)))?;
    write!(s, "{method} {path} HTTP/1.1\r\nHost: {a}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")?;
    let mut r = BufReader::new(s);
    let code = read_status(&mut r)?;
    let mut body = String::new();
    r.read_to_string(&mut body)?;
    Ok((code, body))
}

fn read_status(r: &mut impl BufRead) -> io::Result<u16> {
    let mut line = String::new();
    r.read_line(&mut line)?;
    let code = line.split_whitespace().nth(1).and_then(|c| c.parse().ok()).ok_or_else(|| io::Error::other(format!("gpuq: not an HTTP response: {line:?}")))?;
    loop {
        let mut h = String::new();
        if r.read_line(&mut h)? == 0 || h.trim_end().is_empty() {
            return Ok(code);
        }
    }
}

/// one server-sent event (event, data); None at the end of the stream
fn read_event(r: &mut impl BufRead) -> io::Result<Option<(String, String)>> {
    let (mut ev, mut data) = (String::new(), String::new());
    loop {
        let mut line = String::new();
        if r.read_line(&mut line)? == 0 {
            return Ok(None);
        }
        let line = line.trim_end_matches(['\r', '\n']);
        if line.is_empty() {
            if !ev.is_empty() {
                return Ok(Some((ev, data)));
            }
        } else if let Some(v) = line.strip_prefix("event:") {
            ev = v.trim().into();
        } else if let Some(v) = line.strip_prefix("data:") {
            data = v.trim().into();
        }
    }
}

fn url_encode(s: &str) -> String {
    s.bytes().map(|c| if c.is_ascii_alphanumeric() || b"-_.~".contains(&c) { (c as char).to_string() } else { format!("%{c:02X}") }).collect()
}

/// a string field of the daemon's flat JSON (escapes \" \\ \n)
fn json_str_field(json: &str, key: &str) -> Option<String> {
    let pat = format!("\"{key}\":\"");
    let rest = &json[json.find(&pat)? + pat.len()..];
    let (mut out, mut esc) = (String::new(), false);
    for c in rest.chars() {
        match (esc, c) {
            (true, c) => {
                out.push(if c == 'n' { '\n' } else { c });
                esc = false;
            }
            (false, '\\') => esc = true,
            (false, '"') => return Some(out),
            (false, c) => out.push(c),
        }
    }
    None
}

/// a field's raw value in the daemon's flat JSON (a number, true, false or null), up to the next `,` or `}`
fn json_raw_field<'a>(json: &'a str, key: &str) -> Option<&'a str> {
    let pat = format!("\"{key}\":");
    let rest = &json[json.find(&pat)? + pat.len()..];
    Some(rest[..rest.find([',', '}']).unwrap_or(rest.len())].trim())
}

/// a number field (None if absent or null)
fn json_f64_field(json: &str, key: &str) -> Option<f64> {
    json_raw_field(json, key)?.parse().ok()
}

fn json_num_field(json: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":");
    let rest = &json[json.find(&pat)? + pat.len()..];
    rest[..rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len())].parse().ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn conditions_from_the_grant() {
        let g = r#"{"token":"ab","class":"exclusive","ack_ms":100,"slot_ms":15000,"waited_ms":5310,"load":3.12,"cpus":10,"gpu_busy":12.0,"high":false,"power":"ac","battery_pct":80}"#;
        let c = Conditions::from_json(g).unwrap();
        assert_eq!(c, Conditions { load: 3.12, cpus: 10, gpu_busy: Some(12.), high: false, on_battery: Some(false), battery_pct: Some(80.) });
        assert_eq!(c.describe(), "load 3.1/10, GPU 12% busy, ac");
        let b = r#"{"token":"ab","load":12.5,"cpus":10,"gpu_busy":null,"high":true,"power":"battery","battery_pct":4}"#;
        let d = Conditions::from_json(b).unwrap();
        assert_eq!(d.gpu_busy, None);
        assert_eq!(d.describe(), "load 12.5/10, on battery (4%): NOT COMPARABLE (high load, on battery)");
        // the worst over slots
        let w = c.worst(d);
        assert!(w.high && w.on_battery == Some(true) && w.gpu_busy == Some(12.) && w.battery_pct == Some(4.) && w.load == 12.5);
        // a daemon without conditions
        assert_eq!(Conditions::from_json(r#"{"token":"ab","slot_ms":15000}"#), None);
        let n = r#"{"load":1.0,"cpus":10,"gpu_busy":null,"high":false,"power":null,"battery_pct":null}"#;
        assert_eq!(Conditions::from_json(n).unwrap().describe(), "load 1.0/10, power unknown");
    }
}
