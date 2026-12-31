//! Helpers that compute what a job hands them, elsewhere and side by side, where the job itself has no thread: on the web
//! workers, each with its own instance of the program and its own copy of what the jobs read (web/crew.js). Jobs and
//! answers are bytes. The job never counts on them: what gets no answer it computes itself.

pub enum Answer {
    Later,
    /// none will come
    Lost,
    Done(Vec<u8>),
}

/// What a crew's jobs are, by its number in web/crew.js.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
pub enum Kind {
    /// snapping cells (snap_work.rs), by as many as the machine has room for
    Snap = 0,
    /// the probes' lists (probe_job.rs), each job on what the one before left: by one
    Probes = 1,
}

pub trait Crew: Send + Sync {
    /// How many can take jobs.
    fn ready(&self) -> usize;
    /// Hands them a job; its ticket.
    fn ask(&mut self, job: &[u8]) -> u32;
    fn take(&mut self, ticket: u32) -> Answer;
}

#[cfg(target_arch = "wasm32")]
pub mod web {
    use super::{Answer, Crew, Kind};
    use wasm_bindgen::prelude::*;

    // (each throws where the page has no crew.js: `Workers::start` then has none)
    #[wasm_bindgen(js_namespace = rcCrew)]
    extern "C" {
        #[wasm_bindgen(catch)]
        fn start(kind: u32, data: &[u8], most: u32) -> Result<u32, JsValue>;
        fn ready(id: u32) -> u32;
        fn ask(id: u32, ticket: u32, job: &[u8]);
        fn take(id: u32, ticket: u32) -> JsValue;
        fn stop(id: u32);
    }

    /// The page's workers for one kind of job, ended when it drops.
    pub struct Workers {
        id: u32,
        asked: u32,
    }

    impl Workers {
        /// Workers whose jobs read `data` (web.rs `RcHelper`), at most `most` (0: as many as the machine has room for).
        pub fn start(kind: Kind, data: &[u8], most: u32) -> Option<Self> {
            start(kind as u32, data, most).ok().filter(|&id| id > 0).map(|id| Self { id, asked: 0 })
        }
    }

    impl Crew for Workers {
        fn ready(&self) -> usize {
            ready(self.id) as usize
        }
        fn ask(&mut self, job: &[u8]) -> u32 {
            self.asked += 1;
            ask(self.id, self.asked, job);
            self.asked
        }
        fn take(&mut self, ticket: u32) -> Answer {
            let a = take(self.id, ticket);
            match a.dyn_ref::<js_sys::Uint8Array>() {
                Some(b) => Answer::Done(b.to_vec()),
                None if a.is_null() => Answer::Lost,
                None => Answer::Later,
            }
        }
    }

    impl Drop for Workers {
        fn drop(&mut self) {
            stop(self.id);
        }
    }
}
