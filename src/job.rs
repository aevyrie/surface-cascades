//! Work that takes longer than a frame may, off the frame: a job runs one async function at a time, which owns its state
//! and gives it back with its result. A frame starts it, looks at it (`poll`) and never waits for it.
//!
//! Natively each job has a thread of its own, at normal priority: below it, other programs that keep every core busy would
//! hold back the light for seconds. On the web, whose build has one thread, `poll` runs
//! the function for the ms it is given: the function awaits `Pace::tick` at its checkpoints, where it stops once that
//! time is used and goes on from at the next `poll`. A scripted run that must be the same every time waits for the
//! result (`finish`).

use bevy::platform::time::Instant;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

type Work<T> = Pin<Box<dyn Future<Output = T> + Send>>;

/// What a job's function awaits at its checkpoints.
#[derive(Clone)]
pub struct Pace {
    /// the end of the slice being run; None: on a thread of its own, which never stops
    until: Option<Arc<Mutex<Instant>>>,
}

impl Pace {
    /// Never stops: for running a job's function to its end in place.
    pub fn free() -> Self {
        Self { until: None }
    }
    /// Whether the function runs in slices. One that does never blocks its thread: it is the frame's.
    pub fn sliced(&self) -> bool {
        self.until.is_some()
    }
    /// A checkpoint: goes on at once while the slice has time left.
    pub async fn tick(&self) {
        let over = self.until.as_ref().is_some_and(|u| Instant::now() >= *u.lock().unwrap());
        if over {
            self.pause().await;
        }
    }
    /// Ends the slice (nothing to do until a later one).
    pub async fn pause(&self) {
        let mut stop = self.sliced();
        std::future::poll_fn(|_| if std::mem::take(&mut stop) { Poll::Pending } else { Poll::Ready(()) }).await
    }
}

/// Runs a job's function to its end in place, which with `Pace::free` it reaches without a stop.
pub fn now<T>(f: impl Future<Output = T>) -> T {
    match std::pin::pin!(f).poll(&mut Context::from_waker(Waker::noop())) {
        Poll::Ready(r) => r,
        Poll::Pending => panic!("a function run in place stopped"),
    }
}

/// How long the build of a scene may hold the page's thread at once, ms: with the page's own work, a frame under 50.
pub const SLICE_MS: u64 = 35;

/// Runs `f` to its end, on the web in slices of SLICE_MS with `between` awaited after each.
pub async fn in_slices<T>(between: &impl AsyncFn(), f: impl AsyncFnOnce(Pace) -> T) -> T {
    let until = cfg!(target_arch = "wasm32").then(|| Arc::new(Mutex::new(Instant::now())));
    let mut f = std::pin::pin!(f(Pace { until: until.clone() }));
    loop {
        if let Some(u) = &until {
            *u.lock().unwrap() = Instant::now() + std::time::Duration::from_millis(SLICE_MS);
        }
        if let Poll::Ready(r) = f.as_mut().poll(&mut Context::from_waker(Waker::noop())) {
            return r;
        }
        between().await;
    }
}

enum Runner<T> {
    #[cfg(not(target_arch = "wasm32"))]
    Thread { work: std::sync::mpsc::Sender<Work<T>>, done: Mutex<std::sync::mpsc::Receiver<T>> },
    /// the end of its slice, and the function being run
    Sliced(Arc<Mutex<Instant>>, Mutex<Option<Work<T>>>),
}

pub struct Job<T> {
    runner: Runner<T>,
    busy: bool,
}

impl<T: Send + 'static> Job<T> {
    /// On a thread of its own (named `name`), or in slices on the web.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn new(name: &str) -> Self {
        let (work, todo) = std::sync::mpsc::channel::<Work<T>>();
        let (put, done) = std::sync::mpsc::channel();
        // ends when the job is dropped, once the function it runs has returned
        std::thread::Builder::new()
            .name(name.into())
            .spawn(move || {
                while let Ok(f) = todo.recv() {
                    if put.send(bevy::tasks::block_on(f)).is_err() {
                        return;
                    }
                }
            })
            .expect("a job's thread");
        Self { runner: Runner::Thread { work, done: Mutex::new(done) }, busy: false }
    }
    #[cfg(target_arch = "wasm32")]
    pub fn new(_name: &str) -> Self {
        Self::sliced()
    }
    /// In slices on the thread that polls it.
    #[cfg_attr(not(target_arch = "wasm32"), allow(dead_code))]
    pub fn sliced() -> Self {
        Self { runner: Runner::Sliced(Arc::new(Mutex::new(Instant::now())), Mutex::new(None)), busy: false }
    }

    /// Whether a function was started whose result `poll` or `finish` has not returned.
    #[cfg(test)]
    pub fn busy(&self) -> bool {
        self.busy
    }

    /// Whether it runs on a thread of its own.
    pub fn on_thread(&self) -> bool {
        !matches!(self.runner, Runner::Sliced(..))
    }

    /// Starts a function (in slices: at the next poll). Only when the job is not `busy`.
    pub fn start<F: Future<Output = T> + Send + 'static>(&mut self, f: impl FnOnce(Pace) -> F) {
        assert!(!self.busy, "a job runs one function at a time");
        self.busy = true;
        match &mut self.runner {
            #[cfg(not(target_arch = "wasm32"))]
            Runner::Thread { work, .. } => work.send(Box::pin(f(Pace::free()))).expect("a job's thread ended"),
            Runner::Sliced(until, at) => *at.get_mut().unwrap() = Some(Box::pin(f(Pace { until: Some(until.clone()) }))),
        }
    }

    /// The function's result, once, if it has returned. Never waits; in slices, first runs it for `ms`.
    pub fn poll(&mut self, ms: f64) -> Option<T> {
        if !self.busy {
            return None;
        }
        let r = match &mut self.runner {
            #[cfg(not(target_arch = "wasm32"))]
            Runner::Thread { done, .. } => match done.get_mut().unwrap().try_recv() {
                Ok(r) => Some(r),
                Err(std::sync::mpsc::TryRecvError::Empty) => None,
                Err(_) => panic!("a job's thread panicked"),
            },
            Runner::Sliced(until, at) => {
                *until.lock().unwrap() = Instant::now() + std::time::Duration::from_secs_f64(ms.max(0.0) / 1e3);
                let at = at.get_mut().unwrap();
                match at.as_mut().unwrap().as_mut().poll(&mut Context::from_waker(Waker::noop())) {
                    Poll::Ready(r) => {
                        *at = None;
                        Some(r)
                    }
                    Poll::Pending => None,
                }
            }
        };
        self.busy = r.is_none();
        r
    }

    /// Waits for the function to return: its result, None if none was started.
    pub fn finish(&mut self) -> Option<T> {
        if !self.busy {
            return None;
        }
        #[cfg(not(target_arch = "wasm32"))]
        if let Runner::Thread { done, .. } = &mut self.runner {
            self.busy = false;
            return Some(done.get_mut().unwrap().recv().expect("a job's thread panicked"));
        }
        loop {
            if let Some(r) = self.poll(1e3) {
                return Some(r);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    async fn count(pace: Pace, n: u32) -> (Vec<u32>, u32) {
        let mut v = vec![];
        for i in 0..n {
            v.push(i);
            pace.tick().await;
        }
        (v, n)
    }

    /// The same function gives the same result on a thread and in slices of no time, which stop at every checkpoint.
    #[test]
    fn a_job_returns_its_result_once() {
        let mut t = Job::new("test job");
        t.start(|p| count(p, 100));
        assert!(t.busy());
        let r = t.finish().unwrap();
        assert!(!t.busy() && t.poll(1.0).is_none() && t.finish().is_none());
        let mut s = Job::sliced();
        s.start(|p| count(p, 100));
        let mut polls = 1;
        let q = loop {
            match s.poll(0.0) {
                Some(q) => break q,
                None => polls += 1,
            }
        };
        assert_eq!(r, q);
        assert_eq!(polls, 101);
        // and again, state and all
        t.start(|p| async move { count(p, r.1 + 1).await });
        assert_eq!(t.finish().unwrap().1, 101);
        s.start(|p| count(p, 5));
        assert_eq!(s.finish().unwrap().1, 5);
    }
}
