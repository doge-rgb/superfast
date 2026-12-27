//! Dedicated single Engine Loop Thread driving `sf_engine_step` continuously when active,
//! with zero polling/sleep latency, coalesced multi-token step bursts, overflow slot admission,
//! and streaming UTF-8 multi-token byte reassembly.

use crate::ffi::{
    self, LoadedEngine, SfMetrics, SfReqParams, SfStepToken, QWEN4_TOK_ENDOFTEXT, QWEN4_TOK_IM_END,
    QWEN4_TOK_THINK_END, QWEN4_TOK_THINK_START, SF_ERR_ADMISSION_FULL, SF_FINISH_CANCELLED,
    SF_FINISH_FAULT, SF_FINISH_LENGTH, SF_FINISH_STOP,
};
use crate::tools::{self, CallBuffer};
use std::collections::{HashMap, VecDeque};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

static NEXT_REQ_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Debug)]
pub struct StepBurst {
    /// Emitted token IDs in this step for this request (excluding negative terminal stop markers).
    pub token_ids: Vec<i32>,
    /// Count of speculative draft tokens accepted in this burst (`draft_source != 0`).
    pub draft_accepted: u32,
    pub is_finished: bool,
    pub finish_reason: u8,
}

#[derive(Clone, Debug)]
pub enum StreamEvent {
    Admitted { cached_tokens: u32 },
    AdmitError { status: i32 },
    Burst(StepBurst),
}

pub struct SubmitJob {
    pub request_id: u64,
    pub seed: u64,
    pub cache_salt_hash: u64,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub max_tokens: i32,
    pub flags: u32,
    pub spec_mode_override: u32,
    pub prompt_tokens: Vec<i32>,
    pub prediction_tokens: Vec<i32>,
    pub event_tx: Sender<StreamEvent>,
}

enum EngineCmd {
    Submit(SubmitJob),
    Cancel(u64),
    ResetCache(SyncSender<i32>),
    Shutdown,
}

struct QueueInner {
    cmds: VecDeque<EngineCmd>,
    shutdown: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TelemetrySnapshot {
    pub raw: SfMetrics,
    pub runtime: Option<ffi::SfRuntimeMetrics>,
    pub waiting_queue_len: u32,
    pub uptime_s: f64,
}

pub struct EngineHandle {
    engine: Arc<LoadedEngine>,
    mu: Mutex<QueueInner>,
    cv: Condvar,
    has_pending: AtomicBool,
    telemetry: Mutex<TelemetrySnapshot>,
    pub http_requests_total: AtomicU64,
    pub http_active_streams: AtomicUsize,
}

pub struct RunningEngine {
    pub handle: Arc<EngineHandle>,
    join: Option<JoinHandle<()>>,
}

impl RunningEngine {
    pub fn start(engine: Arc<LoadedEngine>) -> Self {
        let initial_metrics = engine.metrics().unwrap_or_default();
        let started_at = Instant::now();
        let handle = Arc::new(EngineHandle {
            engine: Arc::clone(&engine),
            mu: Mutex::new(QueueInner {
                cmds: VecDeque::with_capacity(128),
                shutdown: false,
            }),
            cv: Condvar::new(),
            has_pending: AtomicBool::new(false),
            telemetry: Mutex::new(TelemetrySnapshot {
                raw: initial_metrics,
                runtime: engine.runtime_metrics(),
                waiting_queue_len: 0,
                uptime_s: 0.0,
            }),
            http_requests_total: AtomicU64::new(0),
            http_active_streams: AtomicUsize::new(0),
        });

        let loop_handle = Arc::clone(&handle);
        let join = thread::Builder::new()
            .name("sf-engine-loop".to_string())
            .spawn(move || run_engine_loop(loop_handle, started_at))
            .expect("failed to spawn sf-engine-loop thread");

        RunningEngine {
            handle,
            join: Some(join),
        }
    }

    pub fn shutdown(&mut self) {
        self.handle.push_cmd(EngineCmd::Shutdown);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

impl Drop for RunningEngine {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl EngineHandle {
    pub fn engine(&self) -> &LoadedEngine {
        &self.engine
    }

    pub fn next_request_id(&self) -> u64 {
        NEXT_REQ_ID.fetch_add(1, Ordering::Relaxed)
    }

    fn push_cmd(&self, cmd: EngineCmd) {
        let mut guard = self.mu.lock().unwrap();
        if matches!(cmd, EngineCmd::Shutdown) {
            guard.shutdown = true;
        }
        guard.cmds.push_back(cmd);
        self.has_pending.store(true, Ordering::Release);
        drop(guard);
        self.cv.notify_one();
    }

    pub fn submit(&self, job: SubmitJob) -> RequestGuard<'_> {
        let req_id = job.request_id;
        self.push_cmd(EngineCmd::Submit(job));
        RequestGuard {
            handle: self,
            request_id: req_id,
            completed: false,
        }
    }

    pub fn cancel(&self, request_id: u64) {
        self.push_cmd(EngineCmd::Cancel(request_id));
    }

    pub fn reset_cache(&self) -> i32 {
        let (tx, rx) = mpsc::sync_channel(1);
        self.push_cmd(EngineCmd::ResetCache(tx));
        rx.recv_timeout(Duration::from_secs(10))
            .unwrap_or(ffi::SF_ERR_INTERNAL)
    }

    pub fn telemetry_snapshot(&self) -> TelemetrySnapshot {
        *self.telemetry.lock().unwrap()
    }
}

/// RAII guard that automatically cancels an in-flight GPU slot if the HTTP socket drops early.
pub struct RequestGuard<'a> {
    handle: &'a EngineHandle,
    pub request_id: u64,
    completed: bool,
}

impl<'a> RequestGuard<'a> {
    pub fn mark_completed(&mut self) {
        self.completed = true;
    }
}

impl<'a> Drop for RequestGuard<'a> {
    fn drop(&mut self) {
        if !self.completed {
            self.handle.cancel(self.request_id);
        }
    }
}

struct ActiveSlot {
    event_tx: Sender<StreamEvent>,
    pending_burst: Option<StepBurst>,
}

fn try_admit_job(
    engine: &LoadedEngine,
    job: &SubmitJob,
    active: &mut HashMap<u64, ActiveSlot>,
) -> Result<(), i32> {
    let params = SfReqParams {
        request_id: job.request_id,
        seed: job.seed,
        cache_salt_hash: job.cache_salt_hash,
        temperature: job.temperature,
        top_p: job.top_p,
        top_k: job.top_k,
        max_tokens: job.max_tokens,
        flags: job.flags,
        spec_mode_override: job.spec_mode_override,
        prediction_tokens: if job.prediction_tokens.is_empty() {
            ptr::null()
        } else {
            job.prediction_tokens.as_ptr()
        },
        prediction_len: job.prediction_tokens.len() as u32,
        reserved: 0,
    };

    let res = unsafe { engine.submit_on_engine_thread(&params, &job.prompt_tokens) };
    match res {
        Ok(cached_tokens) => {
            if job
                .event_tx
                .send(StreamEvent::Admitted { cached_tokens })
                .is_ok()
            {
                active.insert(
                    job.request_id,
                    ActiveSlot {
                        event_tx: job.event_tx.clone(),
                        pending_burst: None,
                    },
                );
            } else {
                // Client already disconnected before admission completed
                unsafe {
                    let _ = engine.cancel_on_engine_thread(job.request_id);
                }
            }
            Ok(())
        }
        Err(rc) => Err(rc),
    }
}

fn drain_wait_queue(
    engine: &LoadedEngine,
    wait_queue: &mut VecDeque<SubmitJob>,
    active: &mut HashMap<u64, ActiveSlot>,
) {
    while let Some(front) = wait_queue.pop_front() {
        match try_admit_job(engine, &front, active) {
            Ok(()) => {}
            Err(SF_ERR_ADMISSION_FULL) => {
                wait_queue.push_front(front);
                break;
            }
            Err(rc) => {
                let _ = front.event_tx.send(StreamEvent::AdmitError { status: rc });
            }
        }
    }
}

fn refresh_telemetry(handle: &EngineHandle, started_at: Instant, waiting_len: usize) {
    if let Ok(raw) = handle.engine.metrics() {
        let runtime = handle.engine.runtime_metrics();
        if let Ok(mut g) = handle.telemetry.try_lock() {
            g.raw = raw;
            g.runtime = runtime;
            g.waiting_queue_len = waiting_len as u32;
            g.uptime_s = started_at.elapsed().as_secs_f64();
        }
    }
}

fn run_engine_loop(handle: Arc<EngineHandle>, started_at: Instant) {
    let engine = &handle.engine;
    let max_slots = engine.info().max_slots.max(1) as usize;
    // Up to 64 speculative/copy tree verify rows per slot in one step
    let mut step_buf = vec![SfStepToken::default(); (max_slots * 64).max(256)];
    let mut active: HashMap<u64, ActiveSlot> = HashMap::with_capacity(max_slots * 2);
    let mut wait_queue: VecDeque<SubmitJob> = VecDeque::with_capacity(128);
    let mut local_cmds: Vec<EngineCmd> = Vec::with_capacity(64);
    let mut touched_ids: Vec<u64> = Vec::with_capacity(max_slots);
    let mut disconnected_ids: Vec<u64> = Vec::new();
    let mut step_counter: u64 = 0;

    loop {
        // 1. Drain pending commands (blocking on Condvar ONLY when completely idle)
        if active.is_empty() && wait_queue.is_empty() {
            refresh_telemetry(&handle, started_at, 0);
            let mut guard = handle.mu.lock().unwrap();
            while guard.cmds.is_empty() && !guard.shutdown {
                let (g, _) = handle
                    .cv
                    .wait_timeout(guard, Duration::from_millis(250))
                    .unwrap();
                guard = g;
                refresh_telemetry(&handle, started_at, 0);
            }
            if guard.shutdown && guard.cmds.is_empty() {
                break;
            }
            local_cmds.extend(guard.cmds.drain(..));
            handle.has_pending.store(false, Ordering::Release);
            drop(guard);
        } else if handle.has_pending.load(Ordering::Acquire) {
            let mut guard = handle.mu.lock().unwrap();
            local_cmds.extend(guard.cmds.drain(..));
            handle.has_pending.store(false, Ordering::Release);
            let shutdown = guard.shutdown;
            drop(guard);
            if shutdown && local_cmds.is_empty() {
                break;
            }
        }

        // 2. Process drained commands
        let mut should_shutdown = false;
        for cmd in local_cmds.drain(..) {
            match cmd {
                EngineCmd::Submit(job) => {
                    if wait_queue.is_empty() {
                        match try_admit_job(engine, &job, &mut active) {
                            Ok(()) => {}
                            Err(SF_ERR_ADMISSION_FULL) => {
                                wait_queue.push_back(job);
                            }
                            Err(rc) => {
                                let _ = job.event_tx.send(StreamEvent::AdmitError { status: rc });
                            }
                        }
                    } else {
                        wait_queue.push_back(job);
                    }
                }
                EngineCmd::Cancel(req_id) => {
                    if active.remove(&req_id).is_some() {
                        unsafe {
                            let _ = engine.cancel_on_engine_thread(req_id);
                        }
                    } else {
                        wait_queue.retain(|j| j.request_id != req_id);
                    }
                }
                EngineCmd::ResetCache(reply) => {
                    let rc = unsafe { engine.reset_cache_on_engine_thread() };
                    refresh_telemetry(&handle, started_at, wait_queue.len());
                    let _ = reply.send(rc);
                }
                EngineCmd::Shutdown => {
                    should_shutdown = true;
                }
            }
        }
        if should_shutdown {
            break;
        }

        if !wait_queue.is_empty() {
            drain_wait_queue(engine, &mut wait_queue, &mut active);
        }

        if active.is_empty() {
            continue;
        }

        // 3. Execute one continuous-batch GPU engine step
        match unsafe { engine.step_on_engine_thread(&mut step_buf) } {
            Ok(count) => {
                step_counter += 1;
                touched_ids.clear();
                for tok in &step_buf[..count] {
                    if let Some(slot) = active.get_mut(&tok.request_id) {
                        let burst = slot.pending_burst.get_or_insert_with(|| {
                            touched_ids.push(tok.request_id);
                            StepBurst {
                                token_ids: Vec::with_capacity(16),
                                draft_accepted: 0,
                                is_finished: false,
                                finish_reason: ffi::SF_FINISH_NONE,
                            }
                        });
                        if tok.token_id >= 0 {
                            burst.token_ids.push(tok.token_id);
                            if tok.draft_source != 0 {
                                burst.draft_accepted += 1;
                            }
                        }
                        if tok.is_finished != 0 {
                            burst.is_finished = true;
                            burst.finish_reason = tok.finish_reason;
                        }
                    }
                }

                // Dispatch coalesced bursts (1 send per active request touched in this step)
                disconnected_ids.clear();
                let mut any_finished = false;
                for &req_id in &touched_ids {
                    let mut remove_slot = false;
                    let mut client_dropped = false;
                    if let Some(slot) = active.get_mut(&req_id) {
                        if let Some(burst) = slot.pending_burst.take() {
                            if burst.is_finished {
                                remove_slot = true;
                                any_finished = true;
                            }
                            if slot.event_tx.send(StreamEvent::Burst(burst)).is_err()
                                && !remove_slot
                            {
                                remove_slot = true;
                                client_dropped = true;
                            }
                        }
                    }
                    if remove_slot {
                        active.remove(&req_id);
                    }
                    if client_dropped {
                        disconnected_ids.push(req_id);
                    }
                }

                for req_id in disconnected_ids.drain(..) {
                    unsafe {
                        let _ = engine.cancel_on_engine_thread(req_id);
                    }
                    any_finished = true;
                }

                if any_finished && !wait_queue.is_empty() {
                    drain_wait_queue(engine, &mut wait_queue, &mut active);
                }

                // Periodically refresh telemetry snapshot without contention
                if (step_counter & 7) == 0 || active.is_empty() {
                    refresh_telemetry(&handle, started_at, wait_queue.len());
                }
            }
            Err(rc) => {
                // Propagate unrecoverable step error cleanly to active streams so no HTTP socket hangs.
                for (_, slot) in active.drain() {
                    let _ = slot.event_tx.send(StreamEvent::Burst(StepBurst {
                        token_ids: Vec::new(),
                        draft_accepted: 0,
                        is_finished: true,
                        finish_reason: SF_FINISH_FAULT,
                    }));
                }
                eprintln!(
                    "[superfast-serve] sf_engine_step returned error {} ({rc})",
                    ffi::status_name(rc)
                );
            }
        }
    }
}

/// Incremental UTF-8 + `<think>...</think>` + stop-sequence token stream assembler.
pub struct TokenTextAssembler<'a> {
    engine: &'a LoadedEngine,
    ignore_eos: bool,
    in_thinking: bool,
    utf8_pending: Vec<u8>,
    stop_sequences: Vec<String>,
    max_stop_len: usize,
    holdback_text: String,
    pub calls: CallBuffer,
    filter_tools: bool,
    thinking_markup: CallBuffer,
    pub completion_tokens: u32,
    pub reasoning_tokens: u32,
    pub draft_accepted_tokens: u32,
    pub matched_stop_sequence: Option<String>,
}

#[derive(Default, Debug)]
pub struct AssembledDelta {
    pub reasoning_delta: String,
    pub content_delta: String,
    pub hit_stop_sequence: bool,
}

impl<'a> TokenTextAssembler<'a> {
    pub fn new(
        engine: &'a LoadedEngine,
        enable_thinking: bool,
        ignore_eos: bool,
        stop_sequences: Vec<String>,
        filter_tools: bool,
    ) -> Self {
        let cleaned_stops: Vec<String> = stop_sequences
            .into_iter()
            .filter(|s| !s.is_empty())
            .collect();
        let max_stop_len = cleaned_stops.iter().map(|s| s.len()).max().unwrap_or(0);
        Self {
            engine,
            ignore_eos,
            in_thinking: enable_thinking,
            utf8_pending: Vec::with_capacity(64),
            stop_sequences: cleaned_stops,
            max_stop_len,
            holdback_text: String::new(),
            calls: CallBuffer::default(),
            thinking_markup: CallBuffer::default(),
            filter_tools,
            completion_tokens: 0,
            reasoning_tokens: 0,
            draft_accepted_tokens: 0,
            matched_stop_sequence: None,
        }
    }

    pub fn push_burst(&mut self, burst: &StepBurst) -> AssembledDelta {
        let mut out = AssembledDelta::default();
        self.draft_accepted_tokens += burst.draft_accepted;

        // One detokenization per ordinary run, including multi-token DFlash
        // bursts. Handle native tool boundaries here even with a detokenizer
        // that skips special IDs. Textual tags split across bursts use the
        // same holdback filter below.
        let was_thinking = self.in_thinking;
        let mut content = String::new();
        let mut start = 0;
        for (i, &tid) in burst.token_ids.iter().enumerate() {
            let eos = matches!(tid, QWEN4_TOK_IM_END | QWEN4_TOK_ENDOFTEXT);
            if !eos || self.ignore_eos {
                self.completion_tokens += 1;
                self.reasoning_tokens += u32::from(self.in_thinking);
            }
            if !eos
                && !matches!(
                    tid,
                    QWEN4_TOK_THINK_START
                        | QWEN4_TOK_THINK_END
                        | ffi::QWEN4_TOK_TOOL_START
                        | ffi::QWEN4_TOK_TOOL_END
                )
            {
                continue;
            }
            let dst = if self.in_thinking {
                &mut out.reasoning_delta
            } else {
                &mut content
            };
            self.decode_run(&burst.token_ids[start..i], dst, true);
            start = i + 1;
            match tid {
                QWEN4_TOK_THINK_START => self.in_thinking = true,
                QWEN4_TOK_THINK_END => self.in_thinking = false,
                ffi::QWEN4_TOK_TOOL_START => {
                    self.filter_tools = true;
                    dst.push_str(tools::OPEN);
                }
                ffi::QWEN4_TOK_TOOL_END => dst.push_str(tools::CLOSE),
                _ => {}
            }
        }
        let dst = if self.in_thinking {
            &mut out.reasoning_delta
        } else {
            &mut content
        };
        self.decode_run(&burst.token_ids[start..], dst, burst.is_finished);
        let visible = if was_thinking && !self.in_thinking {
            content.strip_prefix('\n').unwrap_or(&content)
        } else {
            &content
        };
        self.apply_stop_filter(visible, burst.is_finished, &mut out);
        if self.filter_tools {
            let done = burst.is_finished || out.hit_stop_sequence;
            self.calls.filter(&mut out.content_delta, done);
            // An example mentioned in reasoning must never become a real call.
            self.thinking_markup
                .filter(&mut out.reasoning_delta, done || !self.in_thinking);
        }
        out
    }

    fn decode_run(&mut self, ids: &[i32], dst: &mut String, flush: bool) {
        if !ids.is_empty() {
            if let Ok(bytes) = self.engine.detokenize_bytes(ids) {
                self.utf8_pending.extend_from_slice(&bytes);
            }
        }
        self.flush_valid_utf8_into(dst, flush);
    }

    fn flush_valid_utf8_into(&mut self, dst: &mut String, force_final: bool) {
        if self.utf8_pending.is_empty() {
            return;
        }
        match std::str::from_utf8(&self.utf8_pending) {
            Ok(valid) => {
                dst.push_str(valid);
                self.utf8_pending.clear();
            }
            Err(err) => {
                let valid_len = err.valid_up_to();
                if valid_len > 0 {
                    let valid =
                        unsafe { std::str::from_utf8_unchecked(&self.utf8_pending[..valid_len]) };
                    dst.push_str(valid);
                }
                match err.error_len() {
                    None if !force_final => {
                        // Incomplete trailing 1..3 UTF-8 bytes waiting for next BPE token!
                        self.utf8_pending.drain(..valid_len);
                    }
                    None => {
                        // Stream ended mid-codepoint
                        dst.push('\u{FFFD}');
                        self.utf8_pending.clear();
                    }
                    Some(bad_len) => {
                        dst.push('\u{FFFD}');
                        let consume = (valid_len + bad_len).min(self.utf8_pending.len());
                        self.utf8_pending.drain(..consume);
                        self.flush_valid_utf8_into(dst, force_final);
                    }
                }
            }
        }
    }

    fn apply_stop_filter(&mut self, incoming: &str, is_finished: bool, out: &mut AssembledDelta) {
        if self.max_stop_len == 0 {
            out.content_delta.push_str(incoming);
            return;
        }
        self.holdback_text.push_str(incoming);

        // Find earliest matching stop sequence
        let mut earliest: Option<(usize, usize)> = None;
        for (idx, stop) in self.stop_sequences.iter().enumerate() {
            if let Some(pos) = self.holdback_text.find(stop.as_str()) {
                if earliest.map_or(true, |(best_pos, _)| pos < best_pos) {
                    earliest = Some((pos, idx));
                }
            }
        }

        if let Some((pos, idx)) = earliest {
            out.content_delta.push_str(&self.holdback_text[..pos]);
            self.matched_stop_sequence = Some(self.stop_sequences[idx].clone());
            self.holdback_text.clear();
            out.hit_stop_sequence = true;
            return;
        }

        if is_finished {
            out.content_delta.push_str(&self.holdback_text);
            self.holdback_text.clear();
            return;
        }

        // Keep at most `max_stop_len - 1` trailing bytes on a valid UTF-8 char boundary
        if self.holdback_text.len() >= self.max_stop_len {
            let mut safe_cut = self.holdback_text.len() - (self.max_stop_len - 1);
            while safe_cut > 0 && !self.holdback_text.is_char_boundary(safe_cut) {
                safe_cut -= 1;
            }
            if safe_cut > 0 {
                out.content_delta.push_str(&self.holdback_text[..safe_cut]);
                self.holdback_text.drain(..safe_cut);
            }
        }
    }
}

pub fn openai_finish_reason(code: u8) -> &'static str {
    match code {
        SF_FINISH_LENGTH => "length",
        SF_FINISH_STOP | SF_FINISH_CANCELLED | SF_FINISH_FAULT | _ => "stop",
    }
}

pub fn anthropic_stop_reason(code: u8, hit_stop_seq: bool) -> &'static str {
    if hit_stop_seq {
        "stop_sequence"
    } else {
        match code {
            SF_FINISH_LENGTH => "max_tokens",
            SF_FINISH_STOP | SF_FINISH_CANCELLED | SF_FINISH_FAULT | _ => "end_turn",
        }
    }
}
