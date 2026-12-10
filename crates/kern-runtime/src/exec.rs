//! Execution: one program at one set of var values, onto the compute
//! stream.
//!
//! The names died at load (`compile`); what runs here is a flat launch
//! list whose slots are constants or var-indexed expressions, so a launch
//! is evaluation and `cuLaunchKernelEx`, no lookup and nothing left to
//! panic on. The caller's vars are densified once per call into manifest
//! var order, the index space every compiled expression uses; vars the
//! program does not read densify to the minimum, so a graph is keyed by
//! the values that shaped it.
//!
//! A `graph` program is captured into a CUDA graph the first time it is
//! issued at a var assignment and replayed with one launch after. Grid
//! dims and scalar args are baked in at capture, input buffer contents
//! are read at replay: one program holds one graph per var assignment (a
//! batched decode keeps one per bucket) and per-step H2D writes stay
//! outside the graph.
//!
//! Ranks whose kernels wait on each other (an EP dispatch, a group
//! collective) must all be issued before any is waited for: `enqueue` or
//! `issue` each, then [`Runtime::synchronize`] each.
//!
//! A caller that wants to know when the device got somewhere without
//! stopping the thread that issues takes a [`Mark`] and waits on it from
//! another thread.
//!
//! A program with lanes (manifest.md, Lanes) runs each side lane on a
//! stream of its own, with a cuBLASLt handle and workspaces of lane 0's sizes
//! so a GEMM picks the algorithm it would pick on lane 0. Before a call,
//! every lane it runs `after` records its event and the call's stream
//! waits on it: concurrent streams when issued eagerly, parallel branches
//! of the graph under capture. The program starts and ends on the compute
//! stream (verify), so everything around it is unchanged. Tracing runs
//! the same lanes: the tracer tags each call as it is issued and the
//! capture keys each kernel node to its call. Running a range
//! of calls (the harness, the profiler) stays on lane 0 in list order,
//! which verify made equal to any concurrent run.
//!
//! A run of calls on one flag (manifest.md, Branches) is a two-way branch.
//! Under capture it becomes an IF node with an else body: a runtime kernel
//! hands the node's handle the flag, then each arm is captured into its
//! body on a stream of its own, so the replayed graph runs one arm and
//! the host never waits. Issued eagerly, the host reads the flag and
//! issues the arm it names.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::CStr;
use std::ops::Range;
use std::os::raw::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::cublaslt::CudaBlasLT;
use cudarc::driver::{sys, CudaContext, CudaModule, CudaStream};

use crate::compile::{CompiledProgram, Dense, Launch, LaunchKind, RVal, Slot};
use crate::cublas::{gemm_bf16_tn, gemm_bf16_tn_f32, gemm_bf16_tn_pinned, gemm_fp8_tn, Workspace};
use crate::device::{copy_batch, Pinned};
use crate::error::{bail, cuda_check};
use crate::{trace, Error, Result, Runtime};
use kern_manifest::types::BufferKind;

/// A point on the compute stream: everything issued before
/// [`Runtime::mark`]. [`Mark::wait`] blocks until the device has passed
/// it, on any thread.
///
/// Passing is read off a word in page-locked memory that a kernel at the
/// mark writes, never off the driver: the thread that waits on a mark may
/// be one the issuing thread is waiting for (it reports items done to the
/// stage before, which pushes the next item, which opens the hold the
/// issuing thread's launches sit behind), and any driver call it made
/// could block on the context lock that thread holds inside a blocking
/// launch (lessons.md, 2026-10-08). So a mark carries no event and says
/// nothing about faults; the issuing thread asks [`Runtime::fault`].
#[derive(Clone)]
pub struct Mark {
    seq: u64,
    passed: Arc<Pinned>,
}

/// How long a mark is waited for before the device is given up on.
const TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

impl Mark {
    /// Whether the device has passed the mark.
    pub fn passed(&self) -> bool {
        unsafe { &*(self.passed.ptr() as *const AtomicU64) }.load(Ordering::Acquire) >= self.seq
    }

    /// Spins for the first moments, then sleeps in short steps.
    pub fn wait(self) -> Result<()> {
        let t = std::time::Instant::now();
        while !self.passed() {
            if t.elapsed() > TIMEOUT {
                bail!(Cuda, "the device has not passed mark {} in {TIMEOUT:?}", self.seq);
            }
            if t.elapsed() > std::time::Duration::from_millis(2) {
                std::thread::sleep(std::time::Duration::from_micros(20));
            } else {
                std::hint::spin_loop();
            }
        }
        Ok(())
    }
}

/// A count in page-locked host memory the compute stream can wait on
/// ([`Runtime::hold`]) and any thread can raise ([`Gate::open`]): the
/// mirror of a [`Mark`]. With it a caller issues work before the data it
/// reads is there and the device, not the host, holds the launches back.
pub struct Gate {
    host: Pinned,
    device: u64,
}

impl Gate {
    /// Raise the count to `n`; every hold for at most `n` lets go.
    pub fn open(&self, n: u64) {
        unsafe { &*(self.host.ptr() as *const AtomicU64) }.store(n, Ordering::Release);
    }
}

/// The two kernels the runtime signals with, a few lines of PTX loaded
/// once: `hold` spins on a gate's count, `flag` writes a mark's number.
/// The hold is a kernel and not a stream memory operation because
/// `cuStreamWaitValue` stalls the hardware channel its stream is
/// multiplexed onto, and cuBLAS's own streams share those channels: a
/// GEMM issued behind one deadlocked against the next hold (tray08,
/// 2026-10-08). A spinning kernel holds one SM and nothing else.
pub(crate) struct Signals {
    module: sys::CUmodule,
    hold: sys::CUfunction,
    flag: sys::CUfunction,
    passed: Arc<Pinned>,
    passed_device: u64,
    seq: AtomicU64,
    fetches: Arc<Mutex<Vec<Pinned>>>,
}

unsafe impl Send for Signals {}
unsafe impl Sync for Signals {}

const SIGNALS_PTX: &CStr = c"
.version 8.0
.target sm_80
.address_size 64
.visible .entry hold(.param .u64 gate, .param .u64 count)
{
    .reg .b64 %g, %c, %v;
    .reg .pred %p;
    ld.param.u64 %g, [gate];
    ld.param.u64 %c, [count];
    cvta.to.global.u64 %g, %g;
L:
    ld.acquire.sys.global.u64 %v, [%g];
    setp.ge.u64 %p, %v, %c;
    @%p bra D;
    nanosleep.u32 256;
    bra L;
D:
    ret;
}
.visible .entry flag(.param .u64 word, .param .u64 value)
{
    .reg .b64 %w, %v;
    ld.param.u64 %w, [word];
    ld.param.u64 %v, [value];
    cvta.to.global.u64 %w, %w;
    st.release.sys.global.u64 [%w], %v;
    ret;
}
";

impl Signals {
    pub(crate) fn load(ctx: &Arc<CudaContext>, gpu: usize) -> Result<Signals> {
        ctx.bind_to_thread()?;
        let mut module: sys::CUmodule = std::ptr::null_mut();
        cuda_check(
            unsafe { sys::cuModuleLoadData(&mut module, SIGNALS_PTX.as_ptr() as *const c_void) },
            "cuModuleLoadData(signals)",
        )?;
        let function = |name: &CStr| {
            let mut f: sys::CUfunction = std::ptr::null_mut();
            cuda_check(
                unsafe { sys::cuModuleGetFunction(&mut f, module, name.as_ptr()) },
                "cuModuleGetFunction(signals)",
            )
            .map(|()| f)
        };
        let loaded = function(c"hold").and_then(|hold| Ok((hold, function(c"flag")?)));
        let (hold, flag) = match loaded {
            Ok(fs) => fs,
            Err(e) => {
                unsafe { sys::cuModuleUnload(module) };
                return Err(e);
            }
        };
        let passed = Arc::new(Pinned::alloc_mapped(8, gpu as i32)?);
        unsafe { &*(passed.ptr() as *const AtomicU64) }.store(0, Ordering::Release);
        let passed_device = passed.device()?;
        Ok(Signals { module, hold, flag, passed, passed_device, seq: AtomicU64::new(0), fetches: Arc::default() })
    }
}

impl Drop for Signals {
    fn drop(&mut self) {
        unsafe { sys::cuModuleUnload(self.module) };
    }
}

/// A side lane's stream, its cuBLASLt handle and its explicit workspace.
struct Lane {
    stream: Arc<CudaStream>,
    blt: CudaBlasLT,
    workspace: Workspace,
}

/// The manifest's side lanes, and one event per lane, lane 0's first,
/// that a call running after the lane waits on.
pub(crate) struct Lanes {
    side: Vec<Lane>,
    events: Vec<sys::CUevent>,
}

impl Lanes {
    /// Wait for every side lane's stream.
    pub(crate) fn synchronize(&self) {
        for lane in &self.side {
            let _ = lane.stream.synchronize();
        }
    }

    /// Streams and handles for lanes `1..=count` and events for `0..=count`.
    /// A manifest without side lanes needs neither.
    pub(crate) fn new(ctx: &Arc<CudaContext>, count: usize) -> Result<Lanes> {
        let side = (0..count)
            .map(|_| {
                let stream = ctx.new_stream()?;
                Ok(Lane { blt: CudaBlasLT::new(stream.clone())?, workspace: Workspace::new(&stream)?, stream })
            })
            .collect::<Result<Vec<_>>>()?;
        let event = |_| {
            let mut ev = std::ptr::null_mut();
            cuda_check(
                unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) },
                "cuEventCreate(lane)",
            )
            .map(|()| ev)
        };
        let events = if count == 0 { Vec::new() } else { (0..=count).map(event).collect::<Result<Vec<_>>>()? };
        Ok(Lanes { side, events })
    }
}

impl Drop for Lanes {
    fn drop(&mut self) {
        for lane in &self.side {
            let _ = lane.stream.synchronize();
        }
        for &ev in &self.events {
            unsafe { sys::cuEventDestroy_v2(ev) };
        }
    }
}

/// What branches run on: the kernel that hands a conditional node its
/// flag, and the stream the arms are captured from.
pub(crate) struct Branching {
    _module: Arc<CudaModule>,
    set: sys::CUfunction,
    body: Arc<CudaStream>,
    blt: CudaBlasLT,
    workspace: Workspace,
}

unsafe impl Send for Branching {}
unsafe impl Sync for Branching {}

impl Branching {
    pub(crate) fn load(ctx: &Arc<CudaContext>) -> Result<Branching> {
        let module = ctx.load_module(cudarc::nvrtc::Ptx::from_src(include_str!("branch.ptx")))?;
        let set = module.load_function("kern_branch_set")?.cu_function();
        let body = ctx.new_stream()?;
        Ok(Branching {
            _module: module,
            set,
            blt: CudaBlasLT::new(body.clone())?,
            workspace: Workspace::new(&body)?,
            body,
        })
    }
}

/// An output's bytes on their way to the host: a copy the compute stream
/// makes into page-locked memory, complete once a [`Mark`] taken after it
/// has passed. The thread that issues never waits for it. Dropped, the
/// memory goes back to the runtime for the next fetch rather than to the
/// driver: freeing page-locked memory synchronizes the device, and the
/// thread reading a fetch is one that must not (lessons.md, 2026-10-08).
pub struct Fetch {
    pinned: Option<Pinned>,
    len: usize,
    pool: Arc<Mutex<Vec<Pinned>>>,
}

impl Fetch {
    /// The bytes; meaningful only after a mark taken after the fetch passed.
    pub fn bytes(&self) -> &[u8] {
        let p = self.pinned.as_ref().expect("taken only on drop");
        unsafe { std::slice::from_raw_parts(p.ptr() as *const u8, self.len) }
    }
}

impl Drop for Fetch {
    fn drop(&mut self) {
        if let Some(p) = self.pinned.take() {
            self.pool.lock().unwrap_or_else(|e| e.into_inner()).push(p);
        }
    }
}

/// The local ids of the kernel nodes in the capture graph not in `seen`,
/// which takes every node. Side lanes capture into lane 0's graph, so
/// their nodes are there too.
fn new_kernel_nodes(graph: sys::CUgraph, seen: &mut BTreeSet<usize>) -> Result<Vec<u32>> {
    let mut n = 0;
    cuda_check(unsafe { sys::cuGraphGetNodes(graph, std::ptr::null_mut(), &mut n) }, "cuGraphGetNodes")?;
    let mut nodes = vec![std::ptr::null_mut(); n];
    cuda_check(unsafe { sys::cuGraphGetNodes(graph, nodes.as_mut_ptr(), &mut n) }, "cuGraphGetNodes")?;
    let mut kernels = Vec::new();
    for node in nodes.into_iter().filter(|node| seen.insert(*node as usize)) {
        let mut t = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_EMPTY;
        cuda_check(unsafe { sys::cuGraphNodeGetType(node, &mut t) }, "cuGraphNodeGetType")?;
        if t == sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_KERNEL {
            kernels.push(trace::node(node)?);
        }
    }
    Ok(kernels)
}

impl Runtime {
    fn signal(&self, f: sys::CUfunction, word: u64, value: u64, what: &str) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let mut params = [&word as *const u64 as *mut c_void, &value as *const u64 as *mut c_void];
        let r = unsafe {
            sys::cuLaunchKernel(
                f,
                1,
                1,
                1,
                1,
                1,
                1,
                0,
                self.stream.cu_stream(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        cuda_check(r, what)
    }

    /// Start fetching `name`, an output buffer, as it is after everything
    /// issued so far.
    pub fn fetch(&self, name: &str) -> Result<Fetch> {
        self.ctx.bind_to_thread()?;
        let Some(b) = self.manifest.buffers.get(name) else {
            bail!(Api, "no buffer `{name}`");
        };
        if !matches!(b.kind, BufferKind::Output | BufferKind::Inout) {
            bail!(Api, "buffer `{name}` is {}, not output", b.kind);
        }
        let src = &self.buffers[name];
        let pool = &self.signals.fetches;
        let spare = {
            let mut v = pool.lock().unwrap_or_else(|e| e.into_inner());
            v.iter().position(|p| p.bytes() >= src.bytes).map(|i| v.swap_remove(i))
        };
        let pinned = match spare {
            Some(p) => p,
            None => Pinned::alloc(src.bytes, self.gpu as i32)?,
        };
        let r = unsafe {
            sys::cuMemcpyDtoHAsync_v2(pinned.ptr() as *mut c_void, src.ptr, src.bytes as usize, self.stream.cu_stream())
        };
        cuda_check(r, "cuMemcpyDtoHAsync")?;
        Ok(Fetch { pinned: Some(pinned), len: src.bytes as usize, pool: pool.clone() })
    }

    /// Mark the compute stream where it is now.
    pub fn mark(&self) -> Result<Mark> {
        let seq = self.signals.seq.fetch_add(1, Ordering::Relaxed) + 1;
        self.signal(self.signals.flag, self.signals.passed_device, seq, "cuLaunchKernel(flag)")?;
        Ok(Mark { seq, passed: self.signals.passed.clone() })
    }

    /// `bytes` of page-locked host memory on the NUMA node this runtime's
    /// device hangs off, for [`Runtime::copy_bytes`] to move through.
    pub fn pinned(&self, bytes: u64) -> Result<Pinned> {
        self.ctx.bind_to_thread()?;
        Pinned::alloc(bytes, self.gpu as i32)
    }

    /// Queue every `(dst, src, bytes)` run on the compute stream, behind
    /// everything issued so far, in one driver call.
    ///
    /// # Safety
    /// Every run lies within this runtime's states or a [`Runtime::pinned`]
    /// block, and the caller keeps that block alive and its range unused
    /// until the stream has passed the copy (a [`Runtime::mark`] after it).
    pub unsafe fn copy_bytes(&self, runs: &[(u64, u64, u64)]) -> Result<()> {
        self.ctx.bind_to_thread()?;
        copy_batch(self.stream.cu_stream(), runs)
    }

    /// The fault of any launch so far, without waiting for the rest: the
    /// issuing thread's way of hearing what a mark it never waits on would
    /// have said.
    pub fn fault(&self) -> Result<()> {
        self.ctx.bind_to_thread()?;
        match unsafe { sys::cuStreamQuery(self.stream.cu_stream()) } {
            sys::CUresult::CUDA_SUCCESS | sys::CUresult::CUDA_ERROR_NOT_READY => Ok(()),
            r => cuda_check(r, "cuStreamQuery"),
        }
    }

    /// A gate at count zero.
    pub fn gate(&self) -> Result<Gate> {
        let host = Pinned::alloc_mapped(8, self.gpu as i32)?;
        let device = host.device()?;
        let gate = Gate { host, device };
        gate.open(0);
        Ok(gate)
    }

    /// Hold the compute stream where it is now until `gate` reaches `n`.
    pub fn hold(&self, gate: &Gate, n: u64) -> Result<()> {
        self.signal(self.signals.hold, gate.device, n, "cuLaunchKernel(hold)")
    }

    fn require_ready(&self) -> Result<()> {
        if self.awaits_host() {
            bail!(Api, "the manifest's host states are not bound; bind_host before executing programs");
        }
        if !self.host_weights_ready {
            bail!(Api, "host weights must be bound with load_weights before executing programs");
        }
        Ok(())
    }

    /// Execute one program with the given var values, then synchronize.
    pub fn run(&self, program: &str, vars: &BTreeMap<String, u64>) -> Result<()> {
        self.enqueue(program, vars)?;
        self.ctx.bind_to_thread()?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Launch every program eagerly from now on, ignoring the manifest's
    /// `graph`: a debug switch for telling a graph problem from a kernel one.
    pub fn set_eager(&mut self, eager: bool) {
        self.eager = eager;
    }

    /// Issue one program the way its manifest says, without waiting: a
    /// `graph` program through its CUDA graph, captured at these var
    /// values on first use; any other launch by launch (see
    /// [`Runtime::enqueue`] for the ordering ranks need).
    pub fn issue(&mut self, program: &str, vars: &BTreeMap<String, u64>) -> Result<()> {
        self.require_ready()?;
        let Some(prog) = self.programs.get(program) else {
            bail!(Api, "no program `{program}`");
        };
        if !prog.graph || self.eager {
            return self.enqueue(program, vars);
        }
        if !self.is_captured(program, vars) {
            // One capture + instantiate at a time across ranks: CUPTI's
            // graph-node tracing (nsys --cuda-graph-trace=node) dereferences
            // null inside cuGraphInstantiate when several contexts instantiate
            // concurrently. Steady-state replay stays parallel.
            static CAPTURE: std::sync::Mutex<()> = std::sync::Mutex::new(());
            let _serial = CAPTURE.lock().unwrap_or_else(|e| e.into_inner());
            let t = std::time::Instant::now();
            let calls = prog.call_ranges.len();
            self.capture(program, vars)?;
            tracing::info!(program, vars = ?vars, calls, capture_ms = t.elapsed().as_millis() as u64, "graph captured");
        }
        self.enqueue_captured(program, vars)
    }

    /// Issue one program's launches onto the stream and return without
    /// waiting. Ranks whose kernels wait on each other (an EP dispatch, a
    /// group collective) must all be issued before any is waited for:
    /// `enqueue` each, then [`Runtime::synchronize`] each.
    pub(crate) fn enqueue(&self, program: &str, vars: &BTreeMap<String, u64>) -> Result<()> {
        self.require_ready()?;
        let Some(prog) = self.programs.get(program) else {
            bail!(Api, "no program `{program}`");
        };
        self.require_peers()?;
        self.require_nccl()?;
        let vars = Dense::check(&self.manifest, vars, &prog.vars, prog.batch_groups)?;
        self.ctx.bind_to_thread()?;
        if !trace::on() {
            return self.replay(prog, &vars);
        }
        let named = vars.named(&self.manifest, &prog.vars);
        if let Some((capture, graph)) = self.capturing()? {
            // The host is capturing: nothing runs now, and its graph holds
            // nodes already, so only what each call adds is the program's.
            let mut seen = BTreeSet::new();
            new_kernel_nodes(graph, &mut seen)?;
            let kernels = self.replay_counted(prog, &vars, seen)?;
            return self.keep((capture, graph), program, named, kernels);
        }
        let seq = trace::begin(vec![trace::Issue {
            program: program.to_string(),
            vars: named,
            graph: false,
            kv: self.take_kv(),
            kernels: Arc::default(),
        }]);
        self.replay_each(prog, &vars, |c, issue| trace::tagged(seq, Some(c), issue))
    }

    /// Capture one program into an instantiated CUDA graph. Grid dims and
    /// scalar args (var values included) are baked in at capture; input
    /// buffer *contents* are read at replay, so per-step H2D writes stay
    /// outside the graph and `run_captured` replays the whole call list
    /// with one launch.
    pub fn capture(&mut self, program: &str, vars: &BTreeMap<String, u64>) -> Result<()> {
        self.require_ready()?;
        let Some(prog) = self.programs.get(program) else {
            bail!(Api, "no program `{program}`");
        };
        let vars = Dense::check(&self.manifest, vars, &prog.vars, prog.batch_groups)?;
        let (exec, kernels) = self.record(prog, &vars)?;
        if trace::on() {
            self.traced.insert((program.to_string(), vars.clone()), kernels.into());
        }
        if let Some(old) = self.graphs.insert((program.to_string(), vars), exec) {
            unsafe { sys::cuGraphExecDestroy(old) };
        }
        Ok(())
    }

    /// Capture and instantiate `prog`; with the tracer on, also the call
    /// that added each kernel node, by its local id (empty when off). The
    /// caller owns the returned graph.
    pub(crate) fn record(
        &self,
        prog: &CompiledProgram,
        vars: &Dense,
    ) -> Result<(sys::CUgraphExec, BTreeMap<u32, u32>)> {
        self.require_peers()?;
        self.require_nccl()?;
        self.ctx.bind_to_thread()?;
        cuda_check(
            unsafe {
                sys::cuStreamBeginCapture_v2(
                    self.stream.cu_stream(),
                    sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                )
            },
            "cuStreamBeginCapture",
        )?;
        let replayed = match trace::on() {
            true => self.replay_counted(prog, vars, BTreeSet::new()),
            false => self.replay(prog, vars).map(|()| BTreeMap::new()),
        };
        // Always end the capture, even on error — a stream stuck in capture
        // mode poisons every later operation on it.
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        let end = unsafe { sys::cuStreamEndCapture(self.stream.cu_stream(), &mut graph) };
        let kernels = match replayed {
            Ok(k) => k,
            Err(e) => {
                if !graph.is_null() {
                    unsafe { sys::cuGraphDestroy(graph) };
                }
                return Err(e);
            }
        };
        cuda_check(end, "cuStreamEndCapture")?;
        let mut exec: sys::CUgraphExec = std::ptr::null_mut();
        let r = unsafe { sys::cuGraphInstantiateWithFlags(&mut exec, graph, 0) };
        unsafe { sys::cuGraphDestroy(graph) };
        cuda_check(r, "cuGraphInstantiateWithFlags")?;
        // Left to upload at launch, an IF node's arm that has never run
        // keeps every launch of the other arm on a slow path.
        if let Err(e) = cuda_check(unsafe { sys::cuGraphUpload(exec, self.stream.cu_stream()) }, "cuGraphUpload") {
            unsafe { sys::cuGraphExecDestroy(exec) };
            return Err(e);
        }
        Ok((exec, kernels))
    }

    fn take_kv(&self) -> Option<u64> {
        Some(self.kv.swap(trace::NO_KV, Ordering::Relaxed)).filter(|&v| v != trace::NO_KV)
    }

    /// Replay into the capture the compute stream is in, keeping per
    /// kernel node, by its local id, the call that added it. `seen` is the
    /// nodes the capture's graph held before. A branch's arms capture into
    /// the IF node's bodies, so their kernels are keyed to no call, nor is
    /// the kernel that sets the node's condition.
    fn replay_counted(
        &self,
        prog: &CompiledProgram,
        vars: &Dense,
        mut seen: BTreeSet<usize>,
    ) -> Result<BTreeMap<u32, u32>> {
        let mut calls = BTreeMap::new();
        self.replay_each(prog, vars, |c, issue| {
            issue()?;
            let Some((_, graph)) = self.capturing()? else {
                bail!(Cuda, "the compute stream left its capture while a program was replayed into it");
            };
            let added = new_kernel_nodes(graph, &mut seen)?;
            if prog.guards[c].is_none() {
                calls.extend(added.into_iter().map(|n| (n, c as u32)));
            }
            Ok(())
        })?;
        Ok(calls)
    }

    /// The capture the compute stream is in, its own or one it joined by
    /// waiting on a capturing stream's event: the capture's id, unique in
    /// the process, and its graph.
    fn capturing(&self) -> Result<Option<(u64, sys::CUgraph)>> {
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let mut id = 0;
        let mut graph: sys::CUgraph = std::ptr::null_mut();
        cuda_check(
            unsafe {
                sys::cuStreamGetCaptureInfo_v3(
                    self.stream.cu_stream(),
                    &mut status,
                    &mut id,
                    &mut graph,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                )
            },
            "cuStreamGetCaptureInfo",
        )?;
        Ok((status == sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_ACTIVE).then_some((id, graph)))
    }

    /// Whether `capture(program, vars)` has been done for exactly these var
    /// values.
    pub fn is_captured(&self, program: &str, vars: &BTreeMap<String, u64>) -> bool {
        self.programs
            .get(program)
            .and_then(|prog| Dense::check(&self.manifest, vars, &prog.vars, prog.batch_groups).ok())
            .is_some_and(|vars| self.graphs.contains_key(&(program.to_string(), vars)))
    }

    /// The graph captured for (program, vars), or an `Api` error naming the
    /// var values that were captured instead.
    pub(crate) fn graph(&self, program: &str, vars: &BTreeMap<String, u64>) -> Result<sys::CUgraphExec> {
        let Some(prog) = self.programs.get(program) else {
            bail!(Api, "no program `{program}`");
        };
        let dense = Dense::check(&self.manifest, vars, &prog.vars, prog.batch_groups)?;
        if let Some(exec) = self.graphs.get(&(program.to_string(), dense.clone())) {
            return Ok(*exec);
        }
        let others: Vec<String> = self
            .graphs
            .keys()
            .filter(|(p, _)| p == program)
            .map(|(_, e)| format!("{{{}}}", e.describe(&self.manifest)))
            .collect();
        if others.is_empty() {
            bail!(Api, "program `{program}` has not been captured");
        }
        bail!(
            Api,
            "program `{program}` called with {{{}}} but captured at {}",
            dense.describe(&self.manifest),
            others.join(", ")
        )
    }

    /// Replay a previously captured program, then synchronize.
    pub fn run_captured(&self, program: &str, vars: &BTreeMap<String, u64>) -> Result<()> {
        self.enqueue_captured(program, vars)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Launch a previously captured program's graph without waiting (see
    /// [`Runtime::enqueue`]).
    fn enqueue_captured(&self, program: &str, vars: &BTreeMap<String, u64>) -> Result<()> {
        self.require_ready()?;
        let exec = self.graph(program, vars)?;
        if !trace::on() {
            self.ctx.bind_to_thread()?;
            return cuda_check(unsafe { sys::cuGraphLaunch(exec, self.stream.cu_stream()) }, "cuGraphLaunch");
        }
        let prog = &self.programs[program];
        let dense = Dense::check(&self.manifest, vars, &prog.vars, prog.batch_groups)?;
        let kernels = self.traced.get(&(program.to_string(), dense.clone())).cloned().unwrap_or_default();
        self.launch_traced(exec, program, &dense, kernels).map(|_| ())
    }

    /// Launch `exec`, a graph of `program` at `vars`, without waiting, as
    /// a traced issue whose kernel nodes `kernels` names; its sequence
    /// number. The tracer is on.
    pub(crate) fn launch_traced(
        &self,
        exec: sys::CUgraphExec,
        program: &str,
        vars: &Dense,
        kernels: Arc<BTreeMap<u32, u32>>,
    ) -> Result<u64> {
        self.ctx.bind_to_thread()?;
        let seq = trace::begin(vec![trace::Issue {
            program: program.to_string(),
            vars: vars.named(&self.manifest, &self.programs[program].vars),
            graph: true,
            kv: self.take_kv(),
            kernels,
        }]);
        trace::tagged(seq, None, || {
            cuda_check(unsafe { sys::cuGraphLaunch(exec, self.stream.cu_stream()) }, "cuGraphLaunch")
        })?;
        Ok(seq)
    }

    /// Issue every launch of a compiled program, each call on its lane
    /// after the lanes it names (no sync).
    fn replay(&self, prog: &CompiledProgram, vars: &Dense) -> Result<()> {
        self.replay_each(prog, vars, |_, issue| issue())
    }

    /// [`Runtime::replay`], with each call's launches issued through
    /// `each(call index, issue)`: the tracer tags them, the capture counts
    /// the nodes they add.
    fn replay_each(
        &self,
        prog: &CompiledProgram,
        vars: &Dense,
        mut each: impl FnMut(usize, &dyn Fn() -> Result<()>) -> Result<()>,
    ) -> Result<()> {
        let n = prog.call_ranges.len();
        let mut c = 0;
        while c < n {
            if let Some(g) = prog.guards[c] {
                let end = (c..n).find(|&i| prog.guards[i].map(|h| h.flag) != Some(g.flag)).unwrap_or(n);
                self.branch(prog, c..end, g.flag, vars, &mut each)?;
                c = end;
                continue;
            }
            let (lane, after) = &prog.lanes[c];
            for &from in after {
                let ev = self.lanes.events[from];
                cuda_check(unsafe { sys::cuEventRecord(ev, self.stream_of(from).cu_stream()) }, "cuEventRecord(lane)")?;
                cuda_check(
                    unsafe { sys::cuStreamWaitEvent(self.stream_of(*lane).cu_stream(), ev, 0) },
                    "cuStreamWaitEvent(lane)",
                )?;
            }
            each(c, &|| self.issue_call(prog, c, self.lane(*lane), vars))?;
            c += 1;
        }
        Ok(())
    }

    fn issue_call(
        &self,
        prog: &CompiledProgram,
        c: usize,
        on: (&Arc<CudaStream>, &CudaBlasLT, &Workspace),
        vars: &Dense,
    ) -> Result<()> {
        let (lo, hi) = prog.call_ranges[c];
        prog.launches[lo..hi].iter().try_for_each(|l| {
            self.launch_with(on, l, vars).map_err(|e| Error::Call { context: l.ctx.clone(), source: Box::new(e) })
        })
    }

    /// The calls `calls`, all on the flag at `flag`: under capture an IF
    /// node whose bodies are the two arms, else the arm the flag names now.
    fn branch(
        &self,
        prog: &CompiledProgram,
        calls: Range<usize>,
        flag: u64,
        vars: &Dense,
        each: &mut impl FnMut(usize, &dyn Fn() -> Result<()>) -> Result<()>,
    ) -> Result<()> {
        let Some(br) = &self.branching else {
            bail!(Api, "a program branches but the runtime loaded no branching");
        };
        let arm = |set: bool| calls.clone().filter(move |&i| prog.guards[i].is_some_and(|g| g.set == set));
        let stream = self.stream.cu_stream();
        let Some((_, graph)) = self.capturing()? else {
            let set = self.flag(flag)?;
            return arm(set).try_for_each(|i| each(i, &|| self.issue_call(prog, i, self.lane(0), vars)));
        };
        let mut handle = 0;
        cuda_check(
            unsafe { sys::cuGraphConditionalHandleCreate(&mut handle, graph, self.ctx.cu_ctx(), 0, 0) },
            "cuGraphConditionalHandleCreate",
        )?;
        let mut args = [(&raw const handle).cast_mut().cast::<c_void>(), (&raw const flag).cast_mut().cast()];
        cuda_check(
            unsafe {
                sys::cuLaunchKernel(br.set, 1, 1, 1, 1, 1, 1, 0, stream, args.as_mut_ptr(), std::ptr::null_mut())
            },
            "cuLaunchKernel(branch flag)",
        )?;
        let mut status = sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE;
        let mut deps: *const sys::CUgraphNode = std::ptr::null();
        let mut edges: *const sys::CUgraphEdgeData = std::ptr::null();
        let mut ndeps = 0;
        cuda_check(
            unsafe {
                sys::cuStreamGetCaptureInfo_v3(
                    stream,
                    &mut status,
                    std::ptr::null_mut(),
                    std::ptr::null_mut(),
                    &mut deps,
                    &mut edges,
                    &mut ndeps,
                )
            },
            "cuStreamGetCaptureInfo",
        )?;
        let mut params: sys::CUgraphNodeParams = unsafe { std::mem::zeroed() };
        params.type_ = sys::CUgraphNodeType::CU_GRAPH_NODE_TYPE_CONDITIONAL;
        params.__bindgen_anon_1.conditional = sys::CUDA_CONDITIONAL_NODE_PARAMS {
            handle,
            type_: sys::CUgraphConditionalNodeType::CU_GRAPH_COND_TYPE_IF,
            size: 2,
            phGraph_out: std::ptr::null_mut(),
            ctx: self.ctx.cu_ctx(),
        };
        let mut node: sys::CUgraphNode = std::ptr::null_mut();
        cuda_check(
            unsafe { sys::cuGraphAddNode_v2(&mut node, graph, deps, edges, ndeps, &mut params) },
            "cuGraphAddNode(conditional)",
        )?;
        cuda_check(
            unsafe {
                sys::cuStreamUpdateCaptureDependencies_v2(
                    stream,
                    &mut node,
                    std::ptr::null(),
                    1,
                    sys::CUstreamUpdateCaptureDependencies_flags::CU_STREAM_SET_CAPTURE_DEPENDENCIES as u32,
                )
            },
            "cuStreamUpdateCaptureDependencies",
        )?;
        // The driver owns the bodies and points `phGraph_out` at them.
        let bodies = unsafe {
            let out = params.__bindgen_anon_1.conditional.phGraph_out;
            [*out, *out.add(1)]
        };
        let body = (&br.body, &br.blt, &br.workspace);
        for (g, set) in bodies.into_iter().zip([true, false]) {
            cuda_check(
                unsafe {
                    sys::cuStreamBeginCaptureToGraph(
                        br.body.cu_stream(),
                        g,
                        std::ptr::null(),
                        std::ptr::null(),
                        0,
                        sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
                    )
                },
                "cuStreamBeginCaptureToGraph",
            )?;
            let issued = arm(set).try_for_each(|i| each(i, &|| self.issue_call(prog, i, body, vars)));
            let mut out: sys::CUgraph = std::ptr::null_mut();
            let end = unsafe { sys::cuStreamEndCapture(br.body.cu_stream(), &mut out) };
            issued?;
            cuda_check(end, "cuStreamEndCapture(branch arm)")?;
        }
        Ok(())
    }

    /// Whether the flag at `flag` is set, once everything issued has run.
    fn flag(&self, flag: u64) -> Result<bool> {
        self.lanes.synchronize();
        self.stream.synchronize()?;
        let mut v = 0i32;
        cuda_check(unsafe { sys::cuMemcpyDtoH_v2((&raw mut v).cast(), flag, 4) }, "cuMemcpyDtoH(branch flag)")?;
        Ok(v != 0)
    }

    /// Whether call `c` of `prog` runs now, issued launch by launch: a
    /// call on a flag runs when the flag says so. `read` keeps the flag the
    /// branch `c` is in was read at, since no arm writes it: one read per
    /// branch, not per call.
    pub(crate) fn runs(&self, prog: &CompiledProgram, c: usize, read: &mut Option<(u64, bool)>) -> Result<bool> {
        let Some(g) = prog.guards[c] else {
            *read = None;
            return Ok(true);
        };
        let set = match *read {
            Some((f, set)) if f == g.flag => set,
            _ => self.flag(g.flag)?,
        };
        *read = Some((g.flag, set));
        Ok(set == g.set)
    }

    fn stream_of(&self, lane: usize) -> &Arc<CudaStream> {
        match lane {
            0 => &self.stream,
            l => &self.lanes.side[l - 1].stream,
        }
    }

    fn lane(&self, lane: usize) -> (&Arc<CudaStream>, &CudaBlasLT, &Workspace) {
        match lane {
            0 => (&self.stream, &self.blt, &self.workspace),
            l => {
                let s = &self.lanes.side[l - 1];
                (&s.stream, &s.blt, &s.workspace)
            }
        }
    }

    /// One launch on lane 0, the compute stream.
    pub(crate) fn launch(&self, l: &Launch, vars: &Dense) -> Result<()> {
        self.launch_with(self.lane(0), l, vars)
    }

    fn launch_with(
        &self,
        (stream, blt, workspace): (&Arc<CudaStream>, &CudaBlasLT, &Workspace),
        l: &Launch,
        vars: &Dense,
    ) -> Result<()> {
        if let Some((v, lo, hi)) = &l.when {
            if !(*lo..=*hi).contains(&v.eval(vars)?) {
                return Ok(());
            }
        }
        // Materialize the slots; only var-dependent scalars are left to
        // compute, everything else was finished at load. Packs (and the
        // tensor maps inside them) ride along as pointers to their images.
        let mut vals = Vec::with_capacity(l.slots.len());
        let mut images: Vec<Option<Vec<u8>>> = Vec::with_capacity(l.slots.len());
        for s in &l.slots {
            let (v, m) = match s {
                Slot::Const(rv) => (*rv, None),
                Slot::Expr(e) => (RVal { val: e.eval(vars)?, bytes: 0 }, None),
                Slot::Pack(p) => (RVal { val: 0, bytes: 0 }, Some(p.image(vars)?)),
            };
            vals.push(v);
            images.push(m);
        }
        match &l.kind {
            LaunchKind::Gemm { beta, algo: None } => gemm_bf16_tn(blt, stream, &vals, *beta),
            LaunchKind::Gemm { beta, algo: Some(algo) } => {
                gemm_bf16_tn_pinned(blt, workspace, stream, &vals, *beta, algo)
            }
            LaunchKind::GemmF32 => gemm_bf16_tn_f32(blt, workspace, stream, &vals),
            LaunchKind::GemmFp8 { f32_out, scale } => gemm_fp8_tn(blt, workspace, stream, &vals, *f32_out, *scale),
            // Verify keeps collectives on lane 0, the stream NCCL is issued on.
            LaunchKind::Nccl { coll, elem, group } => self.collective(*coll, *elem, group, &vals),
            LaunchKind::Cubin { func, block, grid, shared_mem, cluster, pdl } => {
                let grid = [grid[0].eval(vars)? as u32, grid[1].eval(vars)? as u32, grid[2].eval(vars)? as u32];
                // A tile past the call's rows: nothing to launch.
                if grid.contains(&0) {
                    return Ok(());
                }
                let smem = match shared_mem {
                    Some(e) => e.eval(vars)? as u32,
                    None => 0,
                };
                // Every scalar/pointer slot staged as a little-endian u64;
                // the launch ABI reads the low `size_bytes()` of each slot.
                // A pack slot points at its image instead.
                let raw: Vec<u64> = vals.iter().map(|r| r.val).collect();
                let mut params: Vec<*mut c_void> = raw
                    .iter()
                    .zip(&images)
                    .map(|(s, m)| match m {
                        Some(b) => b.as_ptr() as *mut c_void,
                        None => s as *const u64 as *mut c_void,
                    })
                    .collect();
                let blank = sys::CUlaunchAttribute {
                    id: sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
                    pad: [0; 4],
                    value: sys::CUlaunchAttributeValue { pad: [0; 64] },
                };
                let mut attrs = [blank; 2];
                let mut num_attrs = 0;
                if let Some(c) = cluster {
                    attrs[num_attrs].value.clusterDim =
                        sys::CUlaunchAttributeValue_union__bindgen_ty_1 { x: c[0], y: c[1], z: c[2] };
                    num_attrs += 1;
                }
                // Under stream capture this becomes a programmatic edge of
                // the graph: the kernel is launched as its predecessor
                // drains and does its own `griddepcontrol.wait`.
                if *pdl {
                    attrs[num_attrs].id =
                        sys::CUlaunchAttributeID::CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION;
                    attrs[num_attrs].value.programmaticStreamSerializationAllowed = 1;
                    num_attrs += 1;
                }
                let cfg = sys::CUlaunchConfig {
                    gridDimX: grid[0],
                    gridDimY: grid[1],
                    gridDimZ: grid[2],
                    blockDimX: block[0],
                    blockDimY: block[1],
                    blockDimZ: block[2],
                    sharedMemBytes: smem,
                    hStream: stream.cu_stream(),
                    attrs: attrs.as_mut_ptr(),
                    numAttrs: num_attrs as u32,
                };
                cuda_check(
                    unsafe { sys::cuLaunchKernelEx(&cfg, *func, params.as_mut_ptr(), std::ptr::null_mut()) },
                    "cuLaunchKernelEx",
                )
            }
        }
    }
}
