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

fn json_num_field(json: &str, key: &str) -> Option<u64> {
    let pat = format!("\"{key}\":");
    let rest = &json[json.find(&pat)? + pat.len()..];
    rest[..rest.find(|c: char| !c.is_ascii_digit()).unwrap_or(rest.len())].parse().ok()
}
