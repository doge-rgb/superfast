//! Zero-dependency HTTP/1.1 & HTTP/1.0 TCP server, pre-warmed worker pool, and chunked SSE writer.

use std::collections::VecDeque;
use std::fmt::Write as _;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;

pub static SHUTDOWN_REQUESTED: AtomicBool = AtomicBool::new(false);

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 64 * 1024 * 1024; // 64 MiB (comfortably fits 61.3k+ token multi-turn docs)
const READ_TIMEOUT: Duration = Duration::from_secs(60);
const KEEPALIVE_IDLE_TIMEOUT: Duration = Duration::from_secs(15);
const WRITE_TIMEOUT: Duration = Duration::from_secs(60);
const BASE_WORKER_THREADS: usize = 96; // Pre-warmed for C=64+ concurrent streaming without spawn jitter
const MAX_ELASTIC_WORKERS: usize = 256;

#[cfg(unix)]
pub mod posix {
    use super::SHUTDOWN_REQUESTED;
    use std::os::unix::io::RawFd;
    use std::sync::atomic::Ordering;

    const SIGINT: i32 = 2;
    const SIGPIPE: i32 = 13;
    const SIGTERM: i32 = 15;
    const SIG_DFL: usize = 0;
    const SIG_IGN: usize = 1;
    const POLLIN: i16 = 0x0001;

    #[repr(C)]
    struct PollFd {
        fd: i32,
        events: i16,
        revents: i16,
    }

    #[cfg(target_os = "macos")]
    type NfdsT = u32;
    #[cfg(not(target_os = "macos"))]
    type NfdsT = usize;

    extern "C" {
        fn signal(sig: i32, handler: usize) -> usize;
        fn poll(fds: *mut PollFd, nfds: NfdsT, timeout: i32) -> i32;
    }

    extern "C" fn on_shutdown_signal(sig: i32) {
        SHUTDOWN_REQUESTED.store(true, Ordering::SeqCst);
        unsafe {
            signal(sig, SIG_DFL);
        }
    }

    pub fn install_signal_handlers() {
        unsafe {
            signal(SIGPIPE, SIG_IGN);
            let h = on_shutdown_signal as *const () as usize;
            signal(SIGINT, h);
            signal(SIGTERM, h);
        }
    }

    pub fn poll_readable(fd: RawFd, timeout_ms: i32) -> bool {
        let mut pfd = PollFd {
            fd,
            events: POLLIN,
            revents: 0,
        };
        let rc = unsafe { poll(&mut pfd as *mut PollFd, 1 as NfdsT, timeout_ms) };
        rc > 0
    }
}

#[cfg(not(unix))]
pub mod posix {
    pub fn install_signal_handlers() {}
}

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub http_11: bool,
    pub keep_alive: bool,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpRequest {
    #[allow(dead_code)]
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

pub enum ReadReqError {
    CleanEof,
    BadRequest(String),
    PayloadTooLarge,
    Io,
}

pub struct ConnReader {
    stream: TcpStream,
    buf: Vec<u8>,
    filled: usize,
    consumed: usize,
}

impl ConnReader {
    pub fn new(stream: TcpStream) -> Self {
        let _ = stream.set_nodelay(true);
        let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
        Self {
            stream,
            buf: vec![0u8; 16 * 1024],
            filled: 0,
            consumed: 0,
        }
    }

    pub fn stream_mut(&mut self) -> &mut TcpStream {
        &mut self.stream
    }

    fn available(&self) -> &[u8] {
        &self.buf[self.consumed..self.filled]
    }

    fn compact(&mut self) {
        if self.consumed > 0 {
            if self.consumed == self.filled {
                self.consumed = 0;
                self.filled = 0;
            } else {
                self.buf.copy_within(self.consumed..self.filled, 0);
                self.filled -= self.consumed;
                self.consumed = 0;
            }
        }
    }

    fn read_more(&mut self) -> io::Result<usize> {
        self.compact();
        if self.filled == self.buf.len() {
            if self.buf.len() >= MAX_HEADER_BYTES * 2 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "header buffer overflow",
                ));
            }
            self.buf.resize(self.buf.len() * 2, 0);
        }
        let n = self.stream.read(&mut self.buf[self.filled..])?;
        self.filled += n;
        Ok(n)
    }

    fn read_exact_bytes(&mut self, len: usize) -> Result<Vec<u8>, ReadReqError> {
        let mut out = vec![0u8; len];
        let avail = self.available().len().min(len);
        if avail > 0 {
            out[..avail].copy_from_slice(&self.buf[self.consumed..self.consumed + avail]);
            self.consumed += avail;
        }
        let mut pos = avail;
        while pos < len {
            match self.stream.read(&mut out[pos..]) {
                Ok(0) => {
                    return Err(ReadReqError::BadRequest(
                        "unexpected EOF reading request body".to_string(),
                    ))
                }
                Ok(n) => pos += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(ReadReqError::Io),
            }
        }
        Ok(out)
    }

    fn read_line_crlf(&mut self) -> Result<String, ReadReqError> {
        loop {
            if let Some(rel) = find_crlf(self.available()) {
                let line_bytes = &self.available()[..rel];
                let s = std::str::from_utf8(line_bytes)
                    .map_err(|_| ReadReqError::BadRequest("invalid UTF-8 in chunk header".into()))?
                    .to_string();
                self.consumed += rel + 2;
                return Ok(s);
            }
            if self.available().len() > 4096 {
                return Err(ReadReqError::BadRequest(
                    "chunk header line too long".into(),
                ));
            }
            match self.read_more() {
                Ok(0) => return Err(ReadReqError::BadRequest("EOF inside chunked body".into())),
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => return Err(ReadReqError::Io),
            }
        }
    }

    fn read_chunked_body(&mut self) -> Result<Vec<u8>, ReadReqError> {
        let mut body = Vec::new();
        loop {
            let line = self.read_line_crlf()?;
            let size_part = line.split(';').next().unwrap_or("").trim();
            let chunk_size = usize::from_str_radix(size_part, 16)
                .map_err(|_| ReadReqError::BadRequest("invalid chunk size hex".into()))?;
            if chunk_size == 0 {
                // Consume trailing headers until empty CRLF
                loop {
                    let trailer = self.read_line_crlf()?;
                    if trailer.is_empty() {
                        break;
                    }
                }
                return Ok(body);
            }
            if body.len().saturating_add(chunk_size) > MAX_BODY_BYTES {
                return Err(ReadReqError::PayloadTooLarge);
            }
            let chunk = self.read_exact_bytes(chunk_size)?;
            body.extend_from_slice(&chunk);
            let crlf = self.read_exact_bytes(2)?;
            if crlf != b"\r\n" {
                return Err(ReadReqError::BadRequest("missing CRLF after chunk".into()));
            }
        }
    }

    pub fn read_request(&mut self, first_on_conn: bool) -> Result<HttpRequest, ReadReqError> {
        let _ = self.stream.set_read_timeout(Some(if first_on_conn {
            READ_TIMEOUT
        } else {
            KEEPALIVE_IDLE_TIMEOUT
        }));

        let hdr_end = loop {
            if let Some(pos) = find_double_crlf(self.available()) {
                break pos;
            }
            if self.available().len() > MAX_HEADER_BYTES {
                return Err(ReadReqError::BadRequest(
                    "HTTP headers exceed 64 KiB".into(),
                ));
            }
            match self.read_more() {
                Ok(0) => {
                    if self.available().is_empty() {
                        return Err(ReadReqError::CleanEof);
                    }
                    return Err(ReadReqError::BadRequest(
                        "unexpected EOF inside HTTP headers".into(),
                    ));
                }
                Ok(_) => {}
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e)
                    if !first_on_conn
                        && self.available().is_empty()
                        && matches!(
                            e.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut
                        ) =>
                {
                    return Err(ReadReqError::CleanEof);
                }
                Err(_) => return Err(ReadReqError::Io),
            }
        };

        // Once headers arrive, give large bodies full READ_TIMEOUT
        if !first_on_conn {
            let _ = self.stream.set_read_timeout(Some(READ_TIMEOUT));
        }

        let raw_hdr = std::str::from_utf8(&self.available()[..hdr_end])
            .map_err(|_| ReadReqError::BadRequest("invalid UTF-8 in HTTP headers".into()))?
            .to_string();
        self.consumed += hdr_end + 4;

        let mut lines = raw_hdr.split("\r\n");
        let req_line = lines
            .next()
            .ok_or_else(|| ReadReqError::BadRequest("empty request line".into()))?;
        let mut parts = req_line.split_whitespace();
        let method = parts
            .next()
            .ok_or_else(|| ReadReqError::BadRequest("missing HTTP method".into()))?
            .to_string();
        let full_target = parts
            .next()
            .ok_or_else(|| ReadReqError::BadRequest("missing request target".into()))?;
        let version = parts.next().unwrap_or("HTTP/1.1");
        let http_11 = version.eq_ignore_ascii_case("HTTP/1.1");
        let path = full_target
            .split('?')
            .next()
            .unwrap_or(full_target)
            .to_string();

        let mut headers = Vec::with_capacity(12);
        let mut content_len: Option<usize> = None;
        let mut is_chunked = false;
        let mut conn_hdr: Option<String> = None;
        let mut expect_100 = false;

        for line in lines {
            if line.is_empty() {
                continue;
            }
            let Some((k, v)) = line.split_once(':') else {
                return Err(ReadReqError::BadRequest("malformed header line".into()));
            };
            let key = k.trim().to_string();
            let val = v.trim().to_string();
            if key.eq_ignore_ascii_case("content-length") {
                let parsed = val
                    .parse::<usize>()
                    .map_err(|_| ReadReqError::BadRequest("invalid Content-Length".into()))?;
                if parsed > MAX_BODY_BYTES {
                    return Err(ReadReqError::PayloadTooLarge);
                }
                content_len = Some(parsed);
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                is_chunked = true;
            } else if key.eq_ignore_ascii_case("connection") {
                conn_hdr = Some(val.to_ascii_lowercase());
            } else if key.eq_ignore_ascii_case("expect") && val.eq_ignore_ascii_case("100-continue")
            {
                expect_100 = true;
            }
            headers.push((key, val));
        }

        if expect_100 {
            let _ = self.stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
        }

        let keep_alive = match conn_hdr.as_deref() {
            Some(c) if c.contains("close") => false,
            Some(c) if c.contains("keep-alive") => true,
            _ => http_11,
        };

        let body = if is_chunked {
            self.read_chunked_body()?
        } else if let Some(n) = content_len {
            if n > 0 {
                self.read_exact_bytes(n)?
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        Ok(HttpRequest {
            method,
            path,
            http_11,
            keep_alive,
            headers,
            body,
        })
    }
}

fn find_double_crlf(buf: &[u8]) -> Option<usize> {
    if buf.len() < 4 {
        return None;
    }
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn find_crlf(buf: &[u8]) -> Option<usize> {
    if buf.len() < 2 {
        return None;
    }
    buf.windows(2).position(|w| w == b"\r\n")
}

pub fn write_json_response(
    stream: &mut TcpStream,
    status: &str,
    json_body: &str,
    keep_alive: bool,
) -> io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let mut pkt = String::with_capacity(json_body.len() + 256);
    let _ = write!(
        pkt,
        "HTTP/1.1 {status}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Connection: {conn}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         \r\n\
         {json_body}",
        json_body.len()
    );
    stream.write_all(pkt.as_bytes())?;
    stream.flush()
}

pub fn write_cors_preflight(stream: &mut TcpStream, keep_alive: bool) -> io::Result<()> {
    let conn = if keep_alive { "keep-alive" } else { "close" };
    let pkt = format!(
        "HTTP/1.1 204 No Content\r\n\
         Content-Length: 0\r\n\
         Connection: {conn}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, anthropic-version\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         \r\n"
    );
    stream.write_all(pkt.as_bytes())?;
    stream.flush()
}

/// Zero-syscall-stall Server-Sent Events writer (single `write_all` per step burst).
pub struct SseWriter<'a> {
    stream: &'a mut TcpStream,
    chunked: bool,
    scratch: String,
    finished: bool,
}

impl<'a> SseWriter<'a> {
    pub fn start(stream: &'a mut TcpStream, http_11: bool, keep_alive: bool) -> io::Result<Self> {
        let chunked = http_11;
        let conn = if chunked && keep_alive {
            "keep-alive"
        } else {
            "close"
        };
        let hdr = if chunked {
            format!(
                "HTTP/1.1 200 OK\r\n\
                 Content-Type: text/event-stream; charset=utf-8\r\n\
                 Cache-Control: no-cache\r\n\
                 Transfer-Encoding: chunked\r\n\
                 Connection: {conn}\r\n\
                 X-Accel-Buffering: no\r\n\
                 Access-Control-Allow-Origin: *\r\n\
                 \r\n"
            )
        } else {
            format!(
                "HTTP/1.0 200 OK\r\n\
                 Content-Type: text/event-stream; charset=utf-8\r\n\
                 Cache-Control: no-cache\r\n\
                 Connection: {conn}\r\n\
                 Access-Control-Allow-Origin: *\r\n\
                 \r\n"
            )
        };
        stream.write_all(hdr.as_bytes())?;
        stream.flush()?;
        Ok(Self {
            stream,
            chunked,
            scratch: String::with_capacity(1024),
            finished: false,
        })
    }

    /// Sends an already-formatted SSE payload (`data: ...\n\n` or multiple `event:/data:` frames)
    /// in a single TCP `write_all` syscall.
    pub fn send_raw_sse(&mut self, sse_payload: &str) -> io::Result<()> {
        if sse_payload.is_empty() {
            return Ok(());
        }
        if self.chunked {
            self.scratch.clear();
            let _ = write!(
                self.scratch,
                "{:x}\r\n{}\r\n",
                sse_payload.len(),
                sse_payload
            );
            self.stream.write_all(self.scratch.as_bytes())?;
        } else {
            self.stream.write_all(sse_payload.as_bytes())?;
        }
        self.stream.flush()
    }

    #[allow(dead_code)]
    pub fn send_data(&mut self, json_line: &str) -> io::Result<()> {
        let payload_len = 6 + json_line.len() + 2; // "data: " + json + "\n\n"
        self.scratch.clear();
        if self.chunked {
            let _ = write!(self.scratch, "{payload_len:x}\r\ndata: {json_line}\n\n\r\n");
        } else {
            let _ = write!(self.scratch, "data: {json_line}\n\n");
        }
        self.stream.write_all(self.scratch.as_bytes())?;
        self.stream.flush()
    }

    pub fn send_event(&mut self, event: &str, json_line: &str) -> io::Result<()> {
        let payload_len = 7 + event.len() + 7 + json_line.len() + 2; // "event: \ndata: \n\n"
        self.scratch.clear();
        if self.chunked {
            let _ = write!(
                self.scratch,
                "{payload_len:x}\r\nevent: {event}\ndata: {json_line}\n\n\r\n"
            );
        } else {
            let _ = write!(self.scratch, "event: {event}\ndata: {json_line}\n\n");
        }
        self.stream.write_all(self.scratch.as_bytes())?;
        self.stream.flush()
    }

    pub fn finish(mut self) -> io::Result<()> {
        self.finished = true;
        if self.chunked {
            self.stream.write_all(b"0\r\n\r\n")?;
            self.stream.flush()?;
        }
        Ok(())
    }
}

/// Pre-warmed + elastic connection worker pool for zero-jitter high-concurrency (`C=64+`) serving.
struct PoolQueue {
    conns: VecDeque<TcpStream>,
    shutdown: bool,
}

pub struct HttpWorkerPool<F>
where
    F: Fn(TcpStream) + Send + Sync + 'static,
{
    queue: Arc<(Mutex<PoolQueue>, Condvar)>,
    busy_workers: Arc<AtomicUsize>,
    total_workers: Arc<AtomicUsize>,
    handler: Arc<F>,
    joins: Vec<JoinHandle<()>>,
}

impl<F> HttpWorkerPool<F>
where
    F: Fn(TcpStream) + Send + Sync + 'static,
{
    pub fn new(handler: F) -> Self {
        let queue = Arc::new((
            Mutex::new(PoolQueue {
                conns: VecDeque::with_capacity(256),
                shutdown: false,
            }),
            Condvar::new(),
        ));
        let busy_workers = Arc::new(AtomicUsize::new(0));
        let total_workers = Arc::new(AtomicUsize::new(BASE_WORKER_THREADS));
        let handler = Arc::new(handler);
        let mut joins = Vec::with_capacity(BASE_WORKER_THREADS);

        for i in 0..BASE_WORKER_THREADS {
            let q = Arc::clone(&queue);
            let busy = Arc::clone(&busy_workers);
            let h = Arc::clone(&handler);
            let j = thread::Builder::new()
                .name(format!("sf-http-{i}"))
                .spawn(move || worker_loop(q, busy, h))
                .expect("failed to spawn HTTP worker thread");
            joins.push(j);
        }

        Self {
            queue,
            busy_workers,
            total_workers,
            handler,
            joins,
        }
    }

    pub fn dispatch(&self, stream: TcpStream) {
        let _ = stream.set_nodelay(true);
        let busy = self.busy_workers.load(Ordering::Relaxed);
        let total = self.total_workers.load(Ordering::Relaxed);
        if busy + 4 >= total && total < MAX_ELASTIC_WORKERS {
            // Elastic burst capacity beyond 96 concurrent sockets
            if self
                .total_workers
                .compare_exchange(total, total + 1, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
            {
                let h = Arc::clone(&self.handler);
                let b = Arc::clone(&self.busy_workers);
                let t = Arc::clone(&self.total_workers);
                let _ = thread::Builder::new()
                    .name("sf-http-elastic".to_string())
                    .spawn(move || {
                        b.fetch_add(1, Ordering::Relaxed);
                        h(stream);
                        b.fetch_sub(1, Ordering::Relaxed);
                        t.fetch_sub(1, Ordering::Relaxed);
                    });
                return;
            }
        }

        let (mu, cv) = &*self.queue;
        let mut g = mu.lock().unwrap();
        g.conns.push_back(stream);
        drop(g);
        cv.notify_one();
    }

    pub fn shutdown(&mut self) {
        let (mu, cv) = &*self.queue;
        {
            let mut g = mu.lock().unwrap();
            g.shutdown = true;
        }
        cv.notify_all();
        for j in self.joins.drain(..) {
            let _ = j.join();
        }
    }
}

impl<F> Drop for HttpWorkerPool<F>
where
    F: Fn(TcpStream) + Send + Sync + 'static,
{
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn worker_loop<F>(queue: Arc<(Mutex<PoolQueue>, Condvar)>, busy: Arc<AtomicUsize>, handler: Arc<F>)
where
    F: Fn(TcpStream) + Send + Sync + 'static,
{
    let (mu, cv) = &*queue;
    loop {
        let stream = {
            let mut g = mu.lock().unwrap();
            while g.conns.is_empty() && !g.shutdown {
                g = cv.wait(g).unwrap();
            }
            if g.shutdown && g.conns.is_empty() {
                return;
            }
            g.conns.pop_front()
        };
        if let Some(s) = stream {
            busy.fetch_add(1, Ordering::Relaxed);
            handler(s);
            busy.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

pub fn serve_listener<F>(
    listener: TcpListener,
    stop_flag: &AtomicBool,
    handler: F,
) -> io::Result<()>
where
    F: Fn(TcpStream) + Send + Sync + 'static,
{
    listener.set_nonblocking(true)?;
    let mut pool = HttpWorkerPool::new(handler);

    #[cfg(unix)]
    use std::os::unix::io::AsRawFd;

    while !stop_flag.load(Ordering::Relaxed) && !SHUTDOWN_REQUESTED.load(Ordering::Relaxed) {
        #[cfg(unix)]
        let ready = posix::poll_readable(listener.as_raw_fd(), 100);
        #[cfg(not(unix))]
        let ready = {
            thread::sleep(Duration::from_millis(10));
            true
        };

        if !ready {
            continue;
        }

        loop {
            match listener.accept() {
                Ok((stream, _peer)) => {
                    let _ = stream.set_nonblocking(false);
                    let _ = stream.set_nodelay(true);
                    pool.dispatch(stream);
                }
                Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(ref e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
        }
    }
    pool.shutdown();
    Ok(())
}
