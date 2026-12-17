//! Thin verifier-driven executor for kern manifests.
//!
//! The runtime knows nothing about models. It loads a verified manifest,
//! resolves each declared kernel against the cubins in a directory, allocates
//! every buffer/state, assembles weight buffers out of a checkpoint's
//! [`Safetensors`] shards, and replays the program's call list. The only kernels it understands
//! natively are `extern:` ops (currently `extern:cublaslt_bf16_tn`).
//!
//! Names stop at load time: device pointers are static once buffers, states
//! and scratch are allocated, so [`Runtime::load`] lowers every program into
//! a flat launch list (see `compile`) whose slots are finished values or
//! var-indexed expressions. The name-keyed maps that remain exist only on
//! the caller API surface (`write_input("token_ids")`, `run("decode")`);
//! the execution path performs no name lookups.
//!
//! Same-name Triton kernels ship multiple constexpr instances with different
//! ABIs across modules; resolution picks the instance whose
//! `cuFuncGetParamInfo` layout matches the manifest's declared params — the
//! phase-2 ABI check doubles as instance selection.
//!
//! Every entry point binds the runtime's CUDA context to the calling
//! thread first, so one thread may drive several runtimes (a test's ranks) and a
//! runtime may be loaded on one thread and driven from another.
//!
//! [`trace`] times every kernel through CUPTI and names it by the program
//! issue and the call that launched it; off unless a caller starts it.
//! [`counters`] samples the device's own counters on the same clock.
//!

mod compare;
mod compile;
pub mod counters;
mod cubin;
mod cublas;
mod derive;
mod device;
mod error;
mod exec;
mod harness;
mod host;
mod host_weights;
mod lease;
mod load;
mod nccl;
mod peers;
pub mod profile;
mod push;
pub mod trace;
mod weights;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cudarc::cublaslt::CudaBlasLT;
use cudarc::driver::{sys, CudaContext, CudaStream, HostSlice, PinnedHostSlice};
use kern_manifest::types::{BufferKind, Manifest, Provision, State};
use kern_manifest::Verified;

pub use compare::{At, Cmp, Logit, TOP_MAX};
use compile::{CompiledProgram, Dense};
use cublas::Workspace;
use device::{alloc, DeviceBuf};
pub use device::{Mapped, PeerHandle, Pinned};
use error::{bail, cuda_check};
pub use error::{Error, Result};
pub use exec::{Fetch, Gate, Mark};
pub use harness::Scratch;
pub use host::{HostGraph, HostRegion};
pub use host_weights::HostWeights;
use kern_pool::{page_unit, row_tokens, Pool};
pub use load::Resident;
use nccl::NcclId;
use peers::PeerSlot;
pub use peers::{connect_local, Offer};
pub use push::{MappedPool, PoolHandle, Rows, Span, Split};
pub use weights::{Blob, Safetensors, Tensor};

/// The CUDA API this binary binds (`13000` is 13.0): fixed by the `cudarc`
/// feature at build time, so a driver older than it fails to load the
/// libraries rather than at a random symbol later.
pub const CUDA_API: u32 = sys::CUDA_VERSION;

/// What the caller will hold in the pooled states at once: pages for
/// `tokens` tokens of every paged state and `slots` sequence slots of every
/// per-sequence state (slot 0, the null line, comes on top). A number the
/// caller knows — its batch, its serving bound and the checkpoints it keeps
/// beside it — never the manifest's var bounds, which say what a step may
/// address, not how many sequences hold a slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Capacity {
    /// Tokens of paged state; `None` takes what the device has left.
    pub tokens: Option<u64>,
    pub slots: u64,
    /// Twins of every exported input buffer, taken before the states take
    /// what is left ([`Runtime::landing`]); 0 outside a pipeline stage.
    pub landings: usize,
}

/// The states' budget as load cut it: the pages of every paged state and
/// the slots of every per-sequence state. [`kern_pool::Pool::new`] is
/// pure, so the pool another process builds from a runtime's budget is
/// this runtime's pool and decides exactly as it would: that process holds
/// the accounting and this runtime runs its plans ([`Runtime::copy`],
/// [`Runtime::zero_slot`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Budget {
    pub pages: usize,
    pub slots: usize,
}

impl Budget {
    /// The pool of `m` over this budget.
    pub fn pool(&self, m: &Manifest) -> kern_pool::Result<Pool> {
        Pool::new(m, self.pages, self.slots)
    }
}

/// This rank's place in every group the manifest's `topology` declares.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Topology {
    pub groups: BTreeMap<String, GroupRank>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GroupRank {
    pub index: u64,
    pub size: u64,
}

impl Topology {
    /// A single group, e.g. `Topology::one("ep", 2, 4)`.
    pub fn one(group: &str, index: u64, size: u64) -> Topology {
        Topology { groups: BTreeMap::from([(group.to_string(), GroupRank { index, size })]) }
    }
}

pub struct Runtime {
    /// The manifest as loaded; verified, so nothing here checks it again.
    pub manifest: Verified,
    ctx: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    blt: CudaBlasLT,
    /// Explicit workspace for cuBLASLt launches on the main stream.
    workspace: Workspace,
    /// The side lanes the manifest's programs run calls on.
    lanes: exec::Lanes,
    /// What a manifest whose programs branch on a flag runs them with.
    branching: Option<exec::Branching>,
    /// What every `index_into` domain resolves against: the token slots a
    /// paged state holds, the sequence slots a per-sequence one.
    provision: Provision,
    /// Owner of the states' token slots: hands them out as leases.
    pool: Arc<Pool>,
    budget: Budget,
    /// Name-keyed because names are the caller API (`write_input`,
    /// `read_output`, weight binding); execution never looks these up —
    /// their device pointers are baked into `programs`.
    buffers: BTreeMap<String, DeviceBuf>,
    /// No kernels may read mapped host bytes before checkpoint binding completes.
    host_weights_ready: bool,
    signals: exec::Signals,
    gather: push::Gather,
    /// Weight buffers holding their checkpoint bytes: taken from a
    /// [`Resident`] at load, or copied by `load_weights`.
    filled: BTreeSet<String>,
    /// Bytes of them taken from a [`Resident`].
    kept: u64,
    states: BTreeMap<String, DeviceBuf>,
    /// Persistent pinned staging, one per input buffer: H2D from pageable
    /// memory degrades to a synchronous driver-staged copy (tens of µs per
    /// call); through page-locked staging it is a true async DMA. The pinned
    /// slice's event guards reuse across steps.
    staging: BTreeMap<String, PinnedHostSlice<u8>>,
    /// Programs lowered to flat launch lists at load, or at
    /// [`Runtime::bind_host`] for a manifest with host states.
    programs: BTreeMap<String, CompiledProgram>,
    /// The resolved ops `programs` were lowered from: they own the
    /// impl-private scratch whose pointers are baked in, and a manifest with
    /// host states lowers them again at every [`Runtime::bind_host`].
    ops: BTreeMap<String, compile::ResolvedOp>,
    /// Per kernel: the module each impl step resolved to (introspection).
    resolution: Vec<(String, Vec<String>)>,
    /// Loaded CUDA modules kept alive for `ops` and `graphs`, unloaded on drop.
    modules: Vec<sys::CUmodule>,
    /// (program, dense var values) -> instantiated CUDA graph. Grid dims
    /// and scalar args are baked in at capture, so one program holds one
    /// graph per var assignment it was captured at (a batched decode keeps
    /// one per batch bucket).
    graphs: BTreeMap<(String, Dense), sys::CUgraphExec>,
    /// Per graph captured while tracing: the call each kernel node came from.
    traced: BTreeMap<(String, Dense), Arc<BTreeMap<u32, u32>>>,
    /// While tracing, the sum of the `seq_len` fill last written or told
    /// ([`Runtime::tell_kv`]), which the next issue takes
    /// ([`trace::NO_KV`]: none since the last). Shared with every
    /// [`HostGraph`], whose launch is an issue the runtime does not make.
    kv: Arc<std::sync::atomic::AtomicU64>,
    /// While tracing, what the host's capture took, until
    /// [`Runtime::captured`] hands it over.
    hosted: std::sync::Mutex<host::Hosted>,
    /// Debug override: [`Runtime::issue`] launches every program eagerly,
    /// whatever its manifest says.
    eager: bool,
    /// CUDA device ordinal, for the virtual-memory calls.
    gpu: usize,
    /// This rank's index per group (empty without a topology).
    ranks: BTreeMap<String, u64>,
    /// Every `peer` buffer, by name.
    peers: BTreeMap<String, PeerSlot>,
    /// The communicator of every topology group joined so far.
    nccl: BTreeMap<String, nccl::Comm>,
    /// Peer mappings kept alive as long as the addresses in `peers`.
    #[allow(dead_code)]
    imports: Vec<DeviceBuf>,
    /// Exported twins of arriving buffers, by name and slot
    /// ([`Runtime::landing`]).
    landings: BTreeMap<(String, usize), DeviceBuf>,
    /// The harness's comparison kernels, loaded on first use.
    compare: compare::CompareCell,
    /// The two edges between a host's stream and this one
    /// ([`Runtime::enqueue_after`]): host work before the program, the
    /// program before host work after it.
    joins: [sys::CUevent; 2],
    /// The derive programs and their staging, until `load_weights` runs them.
    derivation: Option<derive::Derivation>,
}

impl Drop for Runtime {
    fn drop(&mut self) {
        let _ = self.ctx.bind_to_thread();
        for exec in self.graphs.values() {
            unsafe { sys::cuGraphExecDestroy(*exec) };
        }
        // Nothing on any lane may still touch a state or a module when it goes.
        let _ = self.stream.synchronize();
        self.lanes.synchronize();
        for ev in self.joins {
            unsafe { sys::cuEventDestroy_v2(ev) };
        }
        for module in self.modules.drain(..) {
            unsafe { sys::cuModuleUnload(module) };
        }
    }
}

impl Runtime {
    pub fn module_count(&self) -> usize {
        self.modules.len()
    }

    /// (name, class, allocated bytes) for every buffer device memory
    /// holds: the sources only until `load_weights` has derived from them.
    pub fn buffer_sizes(&self) -> Vec<(&str, BufferKind, u64)> {
        self.manifest
            .buffers
            .iter()
            .filter_map(|(n, b)| Some((n.as_str(), b.kind, self.buffers.get(n)?.bytes)))
            .collect()
    }

    /// (name, declaration, allocated bytes) for every state.
    pub fn state_sizes(&self) -> Vec<(&str, &State, u64)> {
        self.manifest.states.iter().map(|(n, s)| (n.as_str(), s, self.states[n].bytes)).collect()
    }

    /// Per kernel: the module each impl step resolved to, in step order.
    pub fn op_resolution(&self) -> Vec<(String, Vec<String>)> {
        self.resolution.clone()
    }

    /// Check `data` (a prefix of buffer `name`) against the buffer's declared
    /// domain, if any, at the given var values. Symbol-dependent bounds
    /// need `vars`; pass the values the next run will use.
    fn check_domain(&self, name: &str, data: &[u8], vars: &BTreeMap<String, u64>) -> Result<()> {
        let Some(b) = self.manifest.buffers.get(name) else {
            bail!(Api, "no buffer `{name}`");
        };
        let Some(d) = &b.domain else { return Ok(()) };
        let r = d
            .resolve(&self.manifest, vars, &self.provision)
            .map_err(|e| Error::Domain(format!("buffer `{name}`: {e}")))?;
        let vals = kern_manifest::values::to_f64(b.dtype, data);
        let fmt_bound = |v: Option<f64>| v.map_or("∞".to_string(), |x| format!("{x}"));
        for (i, &v) in vals.iter().enumerate() {
            if !r.contains(v) {
                bail!(Domain, "buffer `{name}`[{i}] = {v} outside declared [{}, {}]", fmt_bound(r.lo), fmt_bound(r.hi));
            }
            if r.monotone && i > 0 && v < vals[i - 1] {
                bail!(Domain, "buffer `{name}` is declared monotone but [{i}] = {v} < [{}] = {}", i - 1, vals[i - 1]);
            }
        }
        Ok(())
    }

    /// Write an input buffer. The domain check needs the var values the
    /// next run will use; `write_input` checks against var upper bounds
    /// (the loosest valid reading), `write_input_at` against exact values.
    pub fn write_input(&mut self, name: &str, data: &[u8]) -> Result<()> {
        let vars_max: BTreeMap<_, _> = self.manifest.vars.iter().map(|(s, v)| (s.clone(), v.max)).collect();
        self.write_input_at(name, data, &vars_max)
    }

    pub fn write_input_at(&mut self, name: &str, data: &[u8], vars: &BTreeMap<String, u64>) -> Result<()> {
        self.ctx.bind_to_thread()?;
        let Some(b) = self.manifest.buffers.get(name) else {
            bail!(Api, "no buffer `{name}`");
        };
        if !matches!(b.kind, BufferKind::Input | BufferKind::Inout) {
            bail!(Api, "buffer `{name}` is {}, not input", b.kind);
        }
        if data.len() as u64 > self.buffers[name].bytes {
            bail!(Api, "input `{name}`: got {} bytes, buffer is {}", data.len(), self.buffers[name].bytes);
        }
        self.check_domain(name, data, vars)?;
        if trace::on() && b.fill == Some(kern_manifest::types::Fill::SeqLen) {
            let rows = kern_manifest::values::to_f64(b.dtype, data).into_iter().sum::<f64>() as u64;
            self.kv.store(rows, std::sync::atomic::Ordering::Relaxed);
        }
        let dst = self.buffers.get_mut(name).unwrap();
        let pinned = self.staging.get_mut(name).unwrap();
        // The staging waits on its own event before the overwrite and the
        // guard records it after the copy; only the bytes written go over,
        // a page table sized for 256 sequences at 1M tokens is 8 MiB.
        pinned.as_mut_slice()?[..data.len()].copy_from_slice(data);
        let (src, _record) = unsafe { pinned.stream_synced_slice(&self.stream) };
        unsafe { cudarc::driver::result::memcpy_htod_async(dst.ptr, &src[..data.len()], self.stream.cu_stream()) }?;
        Ok(())
    }

    pub fn read_output(&self, name: &str) -> Result<Vec<u8>> {
        self.ctx.bind_to_thread()?;
        let Some(b) = self.manifest.buffers.get(name) else {
            bail!(Api, "no buffer `{name}`");
        };
        if !matches!(b.kind, BufferKind::Output | BufferKind::Inout) {
            bail!(Api, "buffer `{name}` is {}, not output", b.kind);
        }
        Ok(self.stream.clone_dtoh(&self.buffers[name])?)
    }

    /// Whether the manifest has per-sequence states (sequence slots at all).
    pub fn has_seq_state(&self) -> bool {
        self.pool.has_slots()
    }

    /// Sequence slots of every per-sequence state, slot 0 among them (0
    /// without one).
    pub fn seq_slots(&self) -> usize {
        self.pool.slots()
    }

    /// Sequence slots held by a lease or a checkpoint.
    pub fn seq_slots_used(&self) -> usize {
        self.pool.slots_used()
    }

    /// Pages the states hold in total.
    pub fn pages_total(&self) -> usize {
        self.pool.pages()
    }

    /// Pages currently leased.
    pub fn pages_used(&self) -> usize {
        self.pool.used()
    }

    /// Longest sequence one page-table row can address (whole pages).
    pub fn max_seq_tokens(&self) -> usize {
        self.pool.max_seq_tokens()
    }

    /// The states' budget, for a pool another process holds for this runtime.
    pub fn budget(&self) -> Budget {
        self.budget
    }

    /// Token slots the paged states hold (whole pages).
    pub fn capacity(&self) -> u64 {
        self.pool.pages() as u64 * self.pool.unit()
    }

    /// The bounds `index_into` domains resolve against.
    pub fn provision(&self) -> Provision {
        self.provision
    }

    /// Page unit in tokens (1 if no state is paged).
    pub fn page(&self) -> u64 {
        self.pool.unit()
    }

    /// Wait for everything enqueued on the stream.
    pub fn synchronize(&self) -> Result<()> {
        self.ctx.bind_to_thread()?;
        self.stream.synchronize()?;
        Ok(())
    }
}

/// Device memory left untouched when the states are fitted to the device:
/// the driver's own allocations after load (captured graphs, module
/// lazy-loading, cuBLASLt algorithm state) and a margin for a neighbour.
pub(crate) const HEADROOM: u64 = 1 << 30;

/// Tokens one sequence of `m` can reach — the narrowest page table's row,
/// in whole pages — or `None` when nothing is paged per token. What a
/// single-sequence caller wants as its state capacity.
pub fn seq_capacity(m: &Manifest) -> Option<u64> {
    row_tokens(m, page_unit(m))
}
