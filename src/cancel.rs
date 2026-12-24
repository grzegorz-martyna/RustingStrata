//! Shared cancellation: one process-wide token wired to `SIGINT`/`SIGTERM` (Docker Compose shutdown) and one
//! per-request token wired to an HTTP/SSE client disconnect. Generation loops stop at token boundaries (decode)
//! and chunk boundaries (prefill); the boundary and reason are reported in the log and in the stream-end metadata,
//! never silently.
//!
//! The signal handler only stores to an `AtomicBool` (async-signal-safe); loops poll [`CancellationToken::cancelled`].

use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Shared flag state. The process-wide one is leaked into a raw pointer the C signal handler writes to.
struct Inner {
    fired: AtomicBool,
    /// Set by the async-signal-safe handler (never locks); gives the shutdown token a reason even though the
    /// handler cannot touch the mutex.
    signal: AtomicBool,
    why: Mutex<Option<&'static str>>,
    /// Parent tokens (for a per-request token linked to the shutdown signal and a client-disconnect watcher).
    parents: Vec<CancellationToken>,
}

/// Raw pointer to the singleton's `Inner`, set by [`install_signals`] (leaked on purpose: the handler must
/// outlive every token). Null until signals are installed; the handler then no-ops safely.
static TARGET: AtomicPtr<Inner> = AtomicPtr::new(std::ptr::null_mut());
static SINGLE: OnceLock<Arc<Inner>> = OnceLock::new();

/// A cancellation flag any thread may check and any owner may fire. Cheap to clone: clones share one flag.
#[derive(Clone)]
pub struct CancellationToken {
    inner: Arc<Inner>,
}

impl CancellationToken {
    /// A fresh, independent token (per-request).
    pub fn new() -> Self {
        Self { inner: Arc::new(Inner { fired: AtomicBool::new(false), signal: AtomicBool::new(false), why: Mutex::new(None), parents: Vec::new() }) }
    }

    /// A token that fires when any of `parents` fires (or on its own [`cancel`](Self::cancel)). Clones share it.
    pub fn child(parents: &[CancellationToken]) -> Self {
        Self { inner: Arc::new(Inner { fired: AtomicBool::new(false), signal: AtomicBool::new(false), why: Mutex::new(None), parents: parents.to_vec() }) }
    }

    /// The process-wide shutdown token. `SIGINT`/`SIGTERM` fire it once [`install_signals`] ran.
    pub fn shutdown() -> Self {
        Self { inner: SINGLE.get_or_init(|| Arc::new(Inner { fired: AtomicBool::new(false), signal: AtomicBool::new(false), why: Mutex::new(None), parents: Vec::new() })).clone() }
    }

    pub fn cancel(&self, reason: &'static str) {
        self.inner.fired.store(true, Ordering::Release);
        if let Ok(mut w) = self.inner.why.lock() {
            if w.is_none() { *w = Some(reason); }
        }
    }

    pub fn cancelled(&self) -> bool {
        self.inner.fired.load(Ordering::Acquire) || self.inner.parents.iter().any(CancellationToken::cancelled)
    }

    /// Why the token (or a parent) fired, once. `None` while it has not fired or before a reason was set.
    pub fn reason(&self) -> Option<&'static str> {
        let why = self.inner.why.lock().ok().and_then(|w| w.as_ref().copied());
        if why.is_some() {
            why
        } else if let Some(r) = self.inner.parents.iter().find_map(CancellationToken::reason) {
            Some(r)
        } else if self.inner.signal.load(Ordering::Acquire) {
            Some("signal")
        } else {
            None
        }
    }
}

impl Default for CancellationToken {
    fn default() -> Self { Self::new() }
}

/// Where a cancelled run stopped. v1 stops at these boundaries only; every abort reports which one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Boundary {
    /// A decode token completed and the next one was not started.
    Token,
    /// A prefill chunk completed and the next chunk was not started.
    Chunk,
}

impl Boundary {
    pub fn name(self) -> &'static str {
        match self { Boundary::Token => "token", Boundary::Chunk => "chunk" }
    }
}

/// One line for the log and the SSE stream-end metadata: `abort: stopped at a token boundary (client disconnect)`.
pub fn disclosure(boundary: Boundary, token: &CancellationToken) -> String {
    match token.reason() {
        Some(r) => format!("abort: stopped at a {} boundary ({r})", boundary.name()),
        None => format!("abort: stopped at a {} boundary", boundary.name()),
    }
}


/// Error of a cancelled run: carries the boundary where generation stopped and the disclosure line so callers
/// can log it and put it in stream/response metadata without guessing where the stop happened.
#[derive(Debug, Clone)]
pub struct Cancelled {
    pub boundary: Boundary,
    pub reason: Option<&'static str>,
    pub disclosure: String,
}

impl std::fmt::Display for Cancelled {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.disclosure)
    }
}

impl std::error::Error for Cancelled {}

impl CancellationToken {
    /// Check cancellation at a generation boundary; returns a typed [`Cancelled`] error with the reason and
    /// disclosure line when the token fired.
    pub fn check(&self, boundary: Boundary) -> anyhow::Result<()> {
        if self.cancelled() {
            let reason = self.reason();
            Err(anyhow::Error::new(Cancelled { boundary, reason, disclosure: disclosure(boundary, self) }))
        } else {
            Ok(())
        }
    }
}

/// The typed cancellation error in an error chain, if the failure was a boundary abort.
pub fn is_cancelled(err: &anyhow::Error) -> Option<&Cancelled> {
    err.chain().find_map(|e| e.downcast_ref::<Cancelled>())
}

/// Guard that fires its token when dropped without being disarmed: a request handler that unwinds or whose
/// connection dies mid-stream cancels the generation that was feeding it.
pub struct RequestGuard {
    token: CancellationToken,
    armed: bool,
}

impl RequestGuard {
    /// Arm a guard on `token`: dropping the guard cancels unless [`disarm`] ran (the request completed cleanly).
    pub fn new(token: CancellationToken) -> Self {
        Self { token, armed: true }
    }

    /// Stop firing on drop: the request finished, the token lives on for whoever else holds it.
    pub fn disarm(&mut self) {
        self.armed = false;
    }

    pub fn token(&self) -> &CancellationToken {
        &self.token
    }
}

impl Drop for RequestGuard {
    fn drop(&mut self) {
        if self.armed { self.token.cancel("request handler dropped"); }
    }
}

/// Wire `SIGINT` and `SIGTERM` to the process-wide token. Call once at startup (server, bench, chat).
/// Idempotent; a no-op on Windows (console Ctrl-C already terminates the process).
#[cfg(unix)]
pub fn install_signals() {
    use std::sync::Once;
    static ONCE: Once = Once::new();
    ONCE.call_once(|| {
        // Leak the singleton's Inner as a raw pointer: the C handler writes to it for the life of the process.
        let arc = CancellationToken::shutdown().inner;
        TARGET.store(Arc::into_raw(arc) as *mut Inner, Ordering::Release);
        unsafe {
            signal(SIGINT, on_signal as *const () as usize);
            signal(SIGTERM, on_signal as *const () as usize);
        }
    });
}

#[cfg(not(unix))]
pub fn install_signals() {}

// Raw `signal(2)`: the libc crate's signature varies by platform; the C ABI (int, handler pointer) is stable.
#[cfg(unix)]
const SIGINT: std::ffi::c_int = 2;
#[cfg(unix)]
const SIGTERM: std::ffi::c_int = 15;

#[cfg(unix)]
unsafe extern "C" fn on_signal(_sig: std::ffi::c_int) {
    let p = TARGET.load(Ordering::Acquire);
    if !p.is_null() {
        unsafe {
            (*p).signal.store(true, Ordering::Release);
            (*p).fired.store(true, Ordering::Release);
        }
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn signal(signo: std::ffi::c_int, handler: usize) -> usize;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_fires_once_and_keeps_the_first_reason() {
        let t = CancellationToken::new();
        assert!(!t.cancelled());
        t.cancel("client disconnect");
        t.cancel("shutdown");
        assert!(t.cancelled());
        assert_eq!(t.reason(), Some("client disconnect"));
    }

    #[test]
    fn clones_share_the_flag() {
        let t = CancellationToken::new();
        let c = t.clone();
        t.cancel("x");
        assert!(c.cancelled());
    }

    #[test]
    fn child_token_follows_parent_and_keeps_parent_reason() {
        let parent = CancellationToken::new();
        let child = CancellationToken::child(&[parent.clone()]);
        assert!(!child.cancelled());
        parent.cancel("shutdown");
        assert!(child.cancelled());
        assert_eq!(child.reason(), Some("shutdown"));
    }

    #[test]
    fn check_returns_typed_cancelled_error() {
        let t = CancellationToken::new();
        assert!(t.check(Boundary::Chunk).is_ok());
        t.cancel("shutdown");
        let err = t.check(Boundary::Chunk).unwrap_err();
        let c = is_cancelled(&err).expect("typed cancelled error");
        assert_eq!(c.boundary, Boundary::Chunk);
        assert_eq!(c.reason, Some("shutdown"));
        assert_eq!(c.disclosure, "abort: stopped at a chunk boundary (shutdown)");
    }

    #[test]
    fn guard_fires_on_drop_unless_disarmed() {
        let t = CancellationToken::new();
        {
            let _g = RequestGuard::new(t.clone());
            assert!(!t.cancelled());
        }
        assert!(t.cancelled());
        assert_eq!(t.reason(), Some("request handler dropped"));

        let t2 = CancellationToken::new();
        {
            let mut g = RequestGuard::new(t2.clone());
            g.disarm();
        }
        assert!(!t2.cancelled());
    }

    #[test]
    fn disclosure_names_boundary_and_reason() {
        let t = CancellationToken::new();
        t.cancel("client disconnect");
        assert_eq!(disclosure(Boundary::Token, &t), "abort: stopped at a token boundary (client disconnect)");
        let t2 = CancellationToken::new();
        assert_eq!(disclosure(Boundary::Chunk, &t2), "abort: stopped at a chunk boundary");
    }

    #[test]
    fn install_signals_is_idempotent_and_leaves_the_token_clean() {
        install_signals();
        install_signals();
        // No signal is delivered here, so the shutdown token must read clean.
        assert!(!CancellationToken::shutdown().cancelled());
    }
}