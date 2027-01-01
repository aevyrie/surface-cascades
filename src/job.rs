//! Work that takes longer than a frame may: an async function awaits `Pace::tick` at its checkpoints. Natively it runs to its
//! end in place; on the web, whose build has one thread, it runs in slices, and the page goes on between them.

use bevy::platform::time::Instant;
use std::future::Future;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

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
