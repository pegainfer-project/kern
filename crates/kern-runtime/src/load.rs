//! Load: everything that turns a verified manifest, a kernel directory
//! and a checkpoint into a [`Runtime`] that can run. Names stop here:
//! ops resolve to functions, buffers and states to device addresses,
//! programs to flat launch lists (`compile`), weights to copies out of a
//! checkpoint (`load_weights`), and after `load` returns the execution
//! path performs no name lookups.
//!
//! The states' budget is decided here too. Buffers, scratch and fixed
//! states are allocated as declared, at var max; what the paged and
//! per-sequence states get is the caller's [`Capacity`] or, without one,
//! whatever the device has left less [`HEADROOM`], in whole pages.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use cudarc::cublaslt::CudaBlasLT;
use cudarc::driver::{sys, CudaContext, CudaStream};
use kern_manifest::types::{Buffer, BufferKind, DType, Dim, Placement, Provision, Segment};
use kern_manifest::Verified;

use crate::cublas::Workspace;
use crate::derive::Derivation;
use crate::device::{alloc, alloc_host, alloc_uninit, alloc_vmm, copy_1d, copy_2d, record, DeviceBuf, Pinned, Space};
use crate::error::{bail, cuda_check};
use crate::peers::PeerSlot;
use crate::weights::Safetensors;
use crate::{compile, cubin, derive, weights, Budget, Capacity, Error, Result, Runtime, Topology, HEADROOM};
use kern_pool::{page_unit, Pool};

impl Runtime {
    /// Load every `*.cubin` under `kernels_dirs` and every registry ref the
    /// manifest names (a manifest of registry refs needs no directory),
    /// resolve ops, allocate all buffers and states, and lower every program.
    /// `capacity` sizes the pooled states ([`Capacity`]; a fixed-`bytes`
    /// state is allocated as declared); `None` fits them to the device:
    /// whatever memory is free once everything else is allocated, less
    /// [`HEADROOM`], but never more than every sequence the manifest can
    /// run at once could reference, with a slot per row the manifest
    /// bounds.
    /// A manifest with a `topology` needs this rank's [`Topology`]: one
    /// entry per declared group, sizes matching; without one the argument
    /// is ignored.
    pub fn load(
        manifest: &Verified,
        kernels_dirs: &[impl AsRef<std::path::Path>],
        gpu: usize,
        capacity: Option<Capacity>,
        topology: Option<&Topology>,
    ) -> Result<Runtime> {
        Self::load_with_host_weights(manifest, kernels_dirs, gpu, capacity, topology, &crate::HostWeights::new())
    }

    /// Load a rank using host weights shared within one checkpoint snapshot.
    /// All participating ranks must bind their weights before serving begins.
    pub fn load_with_host_weights(
        manifest: &Verified,
        kernels_dirs: &[impl AsRef<std::path::Path>],
        gpu: usize,
        capacity: Option<Capacity>,
        topology: Option<&Topology>,
        host_weights: &crate::HostWeights,
    ) -> Result<Runtime> {
        let dirs: Vec<&std::path::Path> = kernels_dirs.iter().map(AsRef::as_ref).collect();
        Self::load_from(manifest, &dirs, gpu, capacity, topology, host_weights, None)
    }

    /// Load a rank over the weights a runtime on the same device left
    /// behind ([`Runtime::into_resident`]): every weight buffer declared
    /// as one of them is taken filled instead of allocated, and
    /// `load_weights` copies only what was not. The caller binds the same
    /// checkpoint to both runtimes, as the same rank.
    pub fn load_over(
        manifest: &Verified,
        kernels_dirs: &[impl AsRef<std::path::Path>],
        gpu: usize,
        capacity: Option<Capacity>,
        topology: Option<&Topology>,
        host_weights: &crate::HostWeights,
        resident: Resident,
    ) -> Result<Runtime> {
        let dirs: Vec<&std::path::Path> = kernels_dirs.iter().map(AsRef::as_ref).collect();
        Self::load_from(manifest, &dirs, gpu, capacity, topology, host_weights, Some(resident))
    }

    fn load_from(
        manifest: &Verified,
        kernels_dirs: &[&std::path::Path],
        gpu: usize,
        capacity: Option<Capacity>,
        topology: Option<&Topology>,
        host_weights: &crate::HostWeights,
        mut resident: Option<Resident>,
    ) -> Result<Runtime> {
        let manifest = manifest.clone();
        let mut ranks = BTreeMap::new();
        if let Some(t) = &manifest.topology {
            let Some(mine) = topology else {
                bail!(Api, "the manifest declares a topology ({}); load needs this rank's place in it", fmt_groups(t));
            };
            for (g, &size) in &t.groups {
                let Some(r) = mine.groups.get(g) else {
                    bail!(Api, "topology group `{g}`: no rank given");
                };
                if r.size != size {
                    bail!(Api, "topology group `{g}`: manifest declares {size} members, rank given for {}", r.size);
                }
                if r.index >= size {
                    bail!(Api, "topology group `{g}`: rank {} outside 0..{size}", r.index);
                }
                ranks.insert(g.clone(), r.index);
            }
        }
        if let Some(r) = &resident {
            if r.gpu != gpu {
                bail!(Api, "resident weights are on gpu {}; this runtime loads on gpu {gpu}", r.gpu);
            }
            if r.ranks != ranks {
                bail!(Api, "resident weights are rank {:?}'s; this runtime is rank {ranks:?}", r.ranks);
            }
        }
        let dev = gpu as i32;

        let ctx = CudaContext::new(gpu)?;
        // A created (non-legacy) stream: the NULL stream cannot be captured
        // into a CUDA graph.
        let stream = ctx.new_stream()?;
        let blt = CudaBlasLT::new(stream.clone())?;
        let workspace = Workspace::new(&stream)?;
        let side = manifest.programs.values().flat_map(|p| &p.calls).map(|c| c.lane as usize).max().unwrap_or(0);
        let lanes = crate::exec::Lanes::new(&ctx, side)?;
        ctx.bind_to_thread()?;

        let remote = cubin::fetch_registry_cubins(&manifest)?;
        let wanted: BTreeSet<String> = manifest.modules.values().map(|md| md.sha256.to_lowercase()).collect();
        let modules = cubin::load_pinned_modules(kernels_dirs, &remote, &wanted)?;

        // Paged states are paged: every `index_into` one comes in `stride`
        // tokens per index (the KV block table's page). A capacity that is
        // not a whole number of pages would provision a torn last page —
        // slots the domain says are valid but a page-major kernel writes
        // past the pool for. Round down; the caller asked for "about this
        // many tokens", not for that page. (A per-sequence state's stride
        // is bytes per line, not tokens: not a page.)
        let page = page_unit(&manifest);
        let vars_max: BTreeMap<_, _> = manifest.vars.iter().map(|(s, v)| (s.clone(), v.max)).collect();

        // Buffer sizes are static: shapes only reference vars, sized at max.
        // Exported buffers come from the virtual-memory API so peers can
        // map them; a peer array is an ordinary local buffer the runtime
        // fills; everything else is pool memory.
        let mut buffers = BTreeMap::new();
        let mut peers = BTreeMap::new();
        let (mut filled, mut kept) = (BTreeSet::new(), 0u64);
        let mut sources = BTreeMap::new();
        for (name, b) in &manifest.buffers {
            let bytes = compile::shaped_bytes(&format!("buffer `{name}`"), &b.shape, b.dtype.bytes(), &vars_max)?;
            if b.kind == BufferKind::Source {
                sources.insert(name.clone(), bytes);
                continue;
            }
            let buf = if let Some(r) = resident.as_mut().and_then(|r| r.take(name, b, bytes)) {
                filled.insert(name.clone());
                kept += bytes;
                r.on(&stream)
            } else if b.placement == Placement::Host {
                alloc_host(&stream, host_weights.acquire(name, b, bytes, &ctx)?)?
            } else if b.export {
                alloc_vmm(&stream, dev, bytes, &format!("buffer `{name}`"))?
            } else {
                alloc(&stream, bytes)?
            };
            if b.kind == BufferKind::Peer {
                // The verifier guarantees `of` and `group` are set.
                peers.insert(
                    name.clone(),
                    PeerSlot {
                        of: b.of.clone().unwrap_or_default(),
                        group: b.group.clone().unwrap_or_default(),
                        filled: false,
                    },
                );
            }
            buffers.insert(name.clone(), buf);
        }
        // Sources are windows of one staging allocation (`derive`); their
        // views are names for the compiler, the staging owns the bytes.
        let plan = derive::plan(&manifest, &sources);
        let stage = alloc_uninit(&stream, plan.bytes)?;
        for (name, at) in &plan.at {
            buffers.insert(name.clone(), DeviceBuf::borrowed(&stream, stage.ptr + at, sources[name]));
        }
        let mut staging = BTreeMap::new();
        for (name, b) in &manifest.buffers {
            if matches!(b.kind, BufferKind::Input | BufferKind::Inout) {
                let mut pinned = unsafe { ctx.alloc_pinned::<u8>(buffers[name].bytes.max(1) as usize)? };
                pinned.as_mut_slice()?.fill(0);
                staging.insert(name.clone(), pinned);
            }
        }

        let arriving = |b: &Buffer| b.export && matches!(b.kind, BufferKind::Input | BufferKind::Inout);
        let mut landings = BTreeMap::new();
        for (name, _) in manifest.buffers.iter().filter(|(_, b)| arriving(b)) {
            for slot in 0..capacity.map_or(0, |c| c.landings) {
                let twin = alloc_vmm(&stream, dev, buffers[name].bytes, &format!("landing {slot} of `{name}`"))?;
                landings.insert((name.clone(), slot), twin);
            }
        }

        // Op scratch is allocated here, at var max, like the buffers.
        let resolved = compile::resolve_ops(&manifest, &modules, kernels_dirs, &stream, &blt, &vars_max)?;

        // Everything but the states is on the device now: what is left is
        // the states' to take (weights are bound into buffers already
        // sized, so binding later costs nothing more). A fixed state is
        // allocated as declared; a paged state holds the pages the capacity
        // asks for or the device has left, a per-sequence state the slots
        // asked for, each one allocation.
        let token_bytes: u64 = manifest.states.values().map(|s| s.bytes_per_token).sum();
        let paged_bytes = token_bytes * page;
        let slot_bytes: u64 = manifest.states.values().map(|s| s.bytes_per_seq).sum();
        let fixed_bytes: u64 =
            manifest.states.values().filter(|s| s.bytes_per_token == 0 && s.bytes_per_seq == 0).map(|s| s.bytes).sum();
        let slots = match (slot_bytes > 0, capacity) {
            (false, _) => 0,
            (true, Some(c)) => c.slots + 1,
            (true, None) => manifest.seq_slots(),
        } as usize;
        let pages = match capacity.and_then(|c| c.tokens).filter(|_| paged_bytes > 0) {
            Some(asked) => {
                let pages = asked / page;
                if pages == 0 {
                    return Err(Error::Manifest(format!(
                        "state capacity {asked} tokens is smaller than one page ({page} tokens)"
                    )));
                }
                if pages * page != asked {
                    tracing::warn!(
                        "state capacity {asked} is not a multiple of the page unit {page}; using {}",
                        pages * page
                    );
                }
                pages as usize
            }
            // Nothing paged: no page to fit, whatever the capacity says.
            None if paged_bytes == 0 => 0,
            None => fit_budget(&ctx, fixed_bytes + slots as u64 * slot_bytes, paged_bytes)? as usize,
        };

        let mut states = BTreeMap::new();
        for (name, s) in &manifest.states {
            if s.is_owned() && s.bytes_per_token == 0 && s.bytes_per_seq == 0 {
                let buf = alloc_vmm(&stream, dev, s.bytes, &format!("state `{name}`"))?;
                states.insert(name.clone(), buf);
            }
        }
        let pool = Pool::new(&manifest, pages, slots)?;
        let t0 = std::time::Instant::now();
        for a in pool.pooled() {
            let buf = alloc_vmm(&stream, dev, a.objects as u64 * a.object, &format!("state `{}`", a.state))?;
            states.insert(a.state.clone(), buf);
        }
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        tracing::debug!(
            "states: {} pages of {page} tokens ({:.1} GiB), {} sequence slots ({:.1} GiB); allocated in {:?}",
            pool.pages(),
            gib(pool.pages() as u64 * paged_bytes),
            pool.slots(),
            gib(pool.slots() as u64 * slot_bytes),
            t0.elapsed(),
        );
        let resolution = resolved.iter().map(|(n, rk)| (n.clone(), rk.launch_modules())).collect();
        // A host state has no address until the host binds it, and every
        // program bakes addresses in: compiling waits for `bind_host`.
        let hosted = manifest.states.values().any(|s| !s.is_owned());
        let programs = if hosted {
            BTreeMap::new()
        } else {
            compile::compile(&manifest, &resolved, &buffers, &states, &ranks, &peers, &blt)?
        };
        let mut derived = compile::compile_derive(&manifest, &resolved, &buffers, &ranks, &blt)?;
        let derivation = Derivation {
            programs: derive::programs(&manifest).iter().filter_map(|p| derived.remove(*p)).collect(),
            arrivals: plan.arrivals,
            stage,
        };

        let branching = manifest
            .programs
            .values()
            .any(|p| p.calls.iter().any(|c| c.on.is_some()))
            .then(|| crate::exec::Branching::load(&ctx))
            .transpose()?;
        let joins = [join_event()?, join_event()?];
        let provision = Provision { tokens: pool.pages() as u64 * page, seq_slots: pool.slots() as u64 };
        let rt = Runtime {
            host_weights_ready: !manifest.buffers.values().any(|b| b.placement == Placement::Host),
            signals: crate::exec::Signals::load(&ctx, gpu)?,
            gather: crate::push::Gather::load(&ctx)?,
            manifest,
            filled,
            kept,
            ctx,
            stream,
            blt,
            workspace,
            lanes,
            branching,
            provision,
            budget: Budget { pages: pool.pages(), slots: pool.slots() },
            pool: Arc::new(pool),
            buffers,
            states,
            staging,
            programs,
            ops: resolved,
            resolution,
            modules: modules.into_iter().map(cubin::LoadedModule::into_raw).collect(),
            graphs: BTreeMap::new(),
            traced: BTreeMap::new(),
            kv: std::sync::atomic::AtomicU64::new(crate::trace::NO_KV),
            hosted: std::sync::Mutex::default(),
            eager: false,
            gpu,
            nccl: BTreeMap::new(),
            ranks,
            peers,
            imports: Vec::new(),
            landings,
            compare: Default::default(),
            joins,
            derivation: Some(derivation),
        };
        rt.stream.synchronize()?;
        Ok(rt)
    }

    /// Assemble every `weight` buffer from the checkpoint tensors its
    /// `bind` names, each segment one copy straight out of the
    /// [`Safetensors`] shards.
    ///
    /// Then the derive programs run, call by call, over the `source`
    /// tensors (see `derive`): a runtime with derive programs loads its
    /// weights once, since the sources are gone after.
    pub fn load_weights(&mut self, tensors: &Safetensors<'_>) -> Result<()> {
        if self.host_weights_ready && self.buffers.values().any(|b| b.host_weight().is_some()) {
            bail!(Api, "host weights are an immutable snapshot; use a new runtime and scope to reload");
        }
        let derivation = self.derivation.take();
        if derivation.is_none() && !derive::programs(&self.manifest).is_empty() {
            bail!(Api, "weights are derived once per runtime; load a new runtime to reload");
        }
        self.ctx.bind_to_thread()?;
        let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
        let stage = Lanes::new(&self.ctx, self.gpu as i32)?;
        let mut planned = Vec::new();
        for (name, b) in &self.manifest.buffers {
            if b.kind != BufferKind::Weight || self.filled.contains(name) {
                continue;
            }
            let dst = &self.buffers[name];
            let copies =
                weights::plan(name, b, dst.bytes, |t| tensors.find(t), |group| self.ranks.get(group).copied())?;
            planned.push((dst, copies));
        }
        let t0 = std::time::Instant::now();
        let (mut device, mut host, mut filled) = ((0u64, 0usize), (0u64, 0usize, 0f64), (0u64, 0f64));
        let mut staged = Vec::new();
        for (dst, copies) in planned.iter().filter(|(d, _)| d.host_weight().is_none()) {
            for c in copies {
                staged.push((dst.ptr, c));
                device.1 += 1;
            }
            device.0 += dst.bytes;
        }
        let t = std::time::Instant::now();
        let up = (upload(&self.ctx, &stage, &staged)?, t.elapsed().as_secs_f64());
        for (dst, copies) in planned.iter() {
            let Some(h) = dst.host_weight() else { continue };
            let t = std::time::Instant::now();
            let mine = h.initialize(|bytes| copy_to_host(bytes, copies))?;
            let secs = t.elapsed().as_secs_f64();
            host = (host.0 + dst.bytes, host.1 + copies.len(), host.2 + secs);
            if mine {
                filled = (filled.0 + dst.bytes, filled.1 + secs);
            }
        }
        let t = std::time::Instant::now();
        let derived = derivation.map(|d| self.derive(d, tensors, &stage)).transpose()?;
        let sources = (derived.unwrap_or(0), t.elapsed().as_secs_f64());
        tracing::info!(
            "gpu {} weights: device {:.1} GiB in {} copies ({:.1} GiB resident already; {:.1} GiB staged from host memory in {:.1}s, {:.0} GiB/s), host {:.1} GiB in {} copies of which this rank filled {:.1} GiB in {:.1}s ({:.0} GiB/s), {:.1} GiB of sources derived from in {:.1}s; {:.1}s in all",
            self.gpu,
            gib(device.0),
            device.1,
            gib(self.kept),
            gib(up.0),
            up.1,
            gib(up.0) / up.1.max(1e-9),
            gib(host.0),
            host.1,
            gib(filled.0),
            filled.1,
            gib(filled.0) / filled.1.max(1e-9),
            gib(sources.0),
            sources.1,
            t0.elapsed().as_secs_f64(),
        );
        self.host_weights_ready = true;
        self.filled
            .extend(self.manifest.buffers.iter().filter(|(_, b)| b.kind == BufferKind::Weight).map(|(n, _)| n.clone()));
        Ok(())
    }

    /// Bytes of weights this runtime took from a [`Resident`] instead of copying.
    pub fn kept_bytes(&self) -> u64 {
        self.kept
    }

    /// The device weight buffers, filled, out of a runtime that is otherwise
    /// dropped here: what [`Runtime::load_over`] on the same device takes
    /// instead of loading again. Buffers whose weights were never bound,
    /// and host-placed ones (shared through [`crate::HostWeights`]), stay
    /// behind.
    pub fn into_resident(mut self) -> Resident {
        let mut all = std::mem::take(&mut self.buffers);
        let buffers = self
            .filled
            .iter()
            .filter_map(|n| {
                let buf = all.remove(n)?;
                buf.host_weight().is_none().then(|| (n.clone(), (Identity::of(&self.manifest.buffers[n]), buf)))
            })
            .collect();
        Resident { gpu: self.gpu, ranks: self.ranks.clone(), buffers }
    }
}

impl Runtime {
    /// This runtime's device weights, lent to another runtime on the same
    /// device while this one lives on: what [`Runtime::load_over`] takes in
    /// place of loading them again. No program writes a weight (the
    /// verifier holds every manifest to that), so both read the same bytes
    /// at the same addresses: an A/B of two manifests then streams its
    /// weights from one placement. The borrower must be dropped first.
    pub fn lend(&self) -> Resident {
        let buffers = self
            .filled
            .iter()
            .filter_map(|n| {
                let buf = self.buffers.get(n).filter(|b| b.host_weight().is_none())?;
                let lent = DeviceBuf::borrowed(&self.stream, buf.ptr, buf.bytes);
                Some((n.clone(), (Identity::of(&self.manifest.buffers[n]), lent)))
            })
            .collect();
        Resident { gpu: self.gpu, ranks: self.ranks.clone(), buffers }
    }
}

/// Weight buffers that outlived their runtime, waiting for the next one
/// on the same device. A buffer is handed over when the next manifest
/// declares it the same way — type, shape, placement, export and the
/// tensors bound into it — under the same name; a kernel swap changes
/// none of that. What the next runtime does not take is freed with this.
pub struct Resident {
    gpu: usize,
    ranks: BTreeMap<String, u64>,
    buffers: BTreeMap<String, (Identity, DeviceBuf)>,
}

impl Resident {
    fn take(&mut self, name: &str, b: &Buffer, bytes: u64) -> Option<DeviceBuf> {
        let same = self.buffers.get(name).is_some_and(|(id, buf)| *id == Identity::of(b) && buf.bytes == bytes);
        same.then(|| self.buffers.remove(name)).flatten().map(|(_, buf)| buf)
    }
}

/// What decides that two manifests mean the same bytes by a buffer name.
#[derive(PartialEq, Eq)]
struct Identity {
    dtype: DType,
    shape: Vec<Dim>,
    kind: BufferKind,
    placement: Placement,
    export: bool,
    bind: Vec<Segment>,
}

impl Identity {
    fn of(b: &Buffer) -> Identity {
        Identity {
            dtype: b.dtype,
            shape: b.shape.clone(),
            kind: b.kind,
            placement: b.placement,
            export: b.export,
            bind: b.bind.clone(),
        }
    }
}

/// Bytes of one staging block, so one piece of a copy.
const STAGE: u64 = 16 << 20;
/// Threads staging host and file bytes, each on its own stream.
const STAGE_LANES: usize = 16;

/// The page-locked staging host and file bytes go up through: a stream
/// and two blocks per lane, made once per `load_weights` and reused by
/// every upload in it (the derive programs upload once per call).
/// Their threads run on the GPU's NUMA node, so the page cache they fill
/// and copy out of is local: a GB300 tray's four ranks loading at once
/// each stage ~15-22 GiB/s when it lands on either socket, ~35-40 local.
pub(crate) struct Lanes {
    lanes: Vec<(Arc<CudaStream>, [Pinned; 2])>,
    cpus: Option<libc::cpu_set_t>,
}

impl Lanes {
    fn new(ctx: &Arc<CudaContext>, dev: i32) -> Result<Lanes> {
        ctx.bind_to_thread()?;
        let lane = |_| Ok((ctx.new_stream()?, [Pinned::alloc(STAGE, dev)?, Pinned::alloc(STAGE, dev)?]));
        let lanes = (0..STAGE_LANES).map(lane).collect::<Result<_>>()?;
        Ok(Lanes { lanes, cpus: crate::device::local_cpus(dev) })
    }
}

/// One staging-sized piece of a copy: row-major source byte range `lo..hi`
/// (always `<= stage` bytes), landing at `dst_offset` from `dst + copy.dst`,
/// either as a contiguous 1D transfer (`rows_2d == None`) or a strided 2D
/// transfer of `rows` rows of `copy.width` bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Piece {
    copy: usize,
    lo: u64,
    hi: u64,
    dst_offset: u64,
    rows_2d: Option<u64>,
}

/// Slice planned copies into pieces of at most `stage` bytes: contiguous
/// copies in `stage`-byte 1D chunks, strided copies with `width <= stage`
/// in row-aligned 2D batches, and strided copies with `width > stage` in
/// intra-row 1D chunks so no piece ever overflows the staging block.
fn slice_pieces(copies: &[(u64, &weights::Copy)], stage: u64) -> Vec<Piece> {
    let mut out = Vec::new();
    for (copy, (_, c)) in copies.iter().enumerate() {
        let total = c.width * c.rows;
        if total == 0 {
            continue;
        }
        if c.dst_pitch == c.width {
            for lo in (0..total).step_by(stage as usize) {
                let hi = (lo + stage).min(total);
                out.push(Piece { copy, lo, hi, dst_offset: lo, rows_2d: None });
            }
        } else if c.width <= stage {
            let step = (stage / c.width) * c.width;
            for lo in (0..total).step_by(step as usize) {
                let hi = (lo + step).min(total);
                let dst_offset = lo / c.width * c.dst_pitch;
                out.push(Piece { copy, lo, hi, dst_offset, rows_2d: Some((hi - lo) / c.width) });
            }
        } else {
            for row in 0..c.rows {
                for col in (0..c.width).step_by(stage as usize) {
                    let lo = row * c.width + col;
                    let hi = row * c.width + (col + stage).min(c.width);
                    let dst_offset = row * c.dst_pitch + col;
                    out.push(Piece { copy, lo, hi, dst_offset, rows_2d: None });
                }
            }
        }
    }
    out
}

/// Host and file bytes go up through the [`Lanes`]: one thread per lane
/// gathers a piece of a copy into one block while the DMA out of the
/// other is in flight, and the threads share the pieces through a
/// counter. A pageable `cuMemcpyHtoD` stages the same way inside the
/// driver, on the calling thread alone. Returns the bytes uploaded, all
/// landed.
fn upload(ctx: &Arc<CudaContext>, lanes: &Lanes, copies: &[(u64, &weights::Copy)]) -> Result<u64> {
    let pieces = slice_pieces(copies, STAGE);
    let next = AtomicUsize::new(0);
    let lane = |(stream, blocks): &(Arc<CudaStream>, [Pinned; 2])| -> Result<()> {
        ctx.bind_to_thread()?;
        if let Some(cpus) = &lanes.cpus {
            crate::device::pin_thread(cpus);
        }
        let mut landed: [Option<sys::CUevent>; 2] = [None, None];
        let mut i = 0;
        let mut run = || -> Result<()> {
            loop {
                let k = next.fetch_add(1, Ordering::Relaxed);
                let Some(&p) = pieces.get(k) else { break };
                if let Some(ev) = landed[i].take() {
                    let r = cuda_check(unsafe { sys::cuEventSynchronize(ev) }, "cuEventSynchronize");
                    unsafe { sys::cuEventDestroy_v2(ev) };
                    r?;
                }
                let (dst, copy) = copies[p.copy];
                let block = unsafe { std::slice::from_raw_parts_mut(blocks[i].ptr() as *mut u8, STAGE as usize) };
                gather(copy, p.lo, p.hi, block)?;
                let at = dst + copy.dst + p.dst_offset;
                if let Some(rows) = p.rows_2d {
                    let src = (blocks[i].ptr(), copy.width, Space::Host);
                    copy_2d(stream.cu_stream(), (at, copy.dst_pitch, Space::Device), src, copy.width, rows)?;
                } else {
                    copy_1d(stream.cu_stream(), at, blocks[i].ptr(), p.hi - p.lo)?;
                }
                landed[i] = Some(record(stream)?);
                i ^= 1;
            }
            Ok(())
        };
        // Nothing may be in flight out of a block when the next upload
        // reuses it, and the bytes have landed when this returns.
        let r = run();
        stream.synchronize()?;
        for ev in landed.into_iter().flatten() {
            unsafe { sys::cuEventDestroy_v2(ev) };
        }
        r
    };
    std::thread::scope(|s| {
        let running: Vec<_> = lanes.lanes.iter().map(|l| s.spawn(move || lane(l))).collect();
        running.into_iter().try_for_each(|h| h.join().expect("an upload lane panicked"))
    })?;
    Ok(copies.iter().map(|(_, c)| c.width * c.rows).sum())
}

/// Bytes `lo..hi` of a copy, counted row-major over its rows, laid
/// contiguously into `out`: one read per row of a strided rectangle, one
/// read in all for full-width rows (a `pread` per 2 KiB row would be
/// tens of millions of syscalls for one rank of DSv4.1).
fn gather(c: &weights::Copy, lo: u64, hi: u64, out: &mut [u8]) -> Result<()> {
    let (width, pitch) = if c.pitch == c.width { (c.width * c.rows, c.pitch * c.rows) } else { (c.width, c.pitch) };
    let (mut i, mut o) = (lo, 0usize);
    while i < hi {
        let (row, col) = (i / width, i % width);
        let n = (width - col).min(hi - i) as usize;
        c.src.read(row * pitch + col, &mut out[o..o + n])?;
        i += n as u64;
        o += n;
    }
    Ok(())
}

impl Runtime {
    /// Sources' tensors into their staging windows, landed when this
    /// returns. Returns their bytes.
    pub(crate) fn fill_sources(&self, names: &[String], tensors: &Safetensors<'_>, stage: &Lanes) -> Result<u64> {
        let mut planned = Vec::new();
        for n in names {
            let dst = &self.buffers[n];
            let plan = |t: &str| tensors.find(t);
            let copies = weights::plan(n, &self.manifest.buffers[n], dst.bytes, plan, |g| self.ranks.get(g).copied())?;
            planned.push((dst, copies));
        }
        let staged: Vec<_> =
            planned.iter().flat_map(|(dst, copies)| copies.iter().map(move |c| (dst.ptr, c))).collect();
        upload(&self.ctx, stage, &staged)?;
        Ok(planned.iter().map(|(d, _)| d.bytes).sum())
    }
}

/// The planned copies into a host weight (registered host memory every
/// rank maps), copied by the CPU.
fn copy_to_host(dst: &mut [u8], copies: &[weights::Copy]) -> Result<()> {
    for c in copies {
        copy_rows(dst, c)?;
    }
    Ok(())
}

/// One copy of host or file bytes into a host buffer.
fn copy_rows(dst: &mut [u8], c: &weights::Copy) -> Result<()> {
    let (n, dest) = ((c.width * c.rows) as usize, c.dst as usize);
    if c.dst_pitch == c.width {
        return gather(c, 0, n as u64, &mut dst[dest..dest + n]);
    }
    let (width, pitch) = (c.width as usize, c.dst_pitch as usize);
    (0..c.rows as usize).try_for_each(|r| {
        let at = dest + r * pitch;
        gather(c, (r * width) as u64, ((r + 1) * width) as u64, &mut dst[at..at + width])
    })
}

/// An event that only orders two streams: no timing, so recording it is a
/// dependency edge and nothing more (also under stream capture).
fn join_event() -> Result<sys::CUevent> {
    let mut ev = std::ptr::null_mut();
    cuda_check(
        unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) },
        "cuEventCreate",
    )?;
    Ok(ev)
}

fn fmt_groups(t: &kern_manifest::types::Topology) -> String {
    t.groups.iter().map(|(g, n)| format!("{g}={n}")).collect::<Vec<_>>().join(", ")
}

/// Pages that fit the device: free memory less `fixed` (every buffer,
/// scratch, fixed state and the sequence slots) and [`HEADROOM`], in
/// whole pages of `page_bytes`; at least one.
fn fit_budget(ctx: &CudaContext, fixed: u64, page_bytes: u64) -> Result<u64> {
    let (free, total) = ctx.mem_get_info()?;
    let (free, total) = (free as u64, total as u64);
    let gib = |b: u64| b as f64 / (1u64 << 30) as f64;
    let pages = free.checked_sub(HEADROOM).and_then(|b| b.checked_sub(fixed)).map_or(0, |b| b / page_bytes);
    if pages == 0 {
        return Err(Error::Cuda(format!(
            "{:.2} GiB free of {:.1} on the device: no page of {:.2} GiB left after {:.2} GiB of fixed states and sequence slots and {:.1} GiB headroom",
            gib(free),
            gib(total),
            gib(page_bytes),
            gib(fixed),
            gib(HEADROOM)
        )));
    }
    tracing::info!(
        "paged states: {pages} pages, {:.1} GiB; device {:.1} GiB free of {:.1}, {:.1} GiB headroom",
        gib(pages * page_bytes),
        gib(free),
        gib(total),
        gib(HEADROOM)
    );
    Ok(pages)
}

#[cfg(test)]
mod host_copy_tests {
    use super::*;
    use crate::weights::Blob;

    fn copy(dst: &mut [u8], c: &weights::Copy) {
        copy_rows(dst, c).unwrap();
    }

    #[test]
    fn contiguous_and_strided_rectangles_preserve_destination_neighbors() {
        let contiguous = [90, 91, 1, 2, 3, 4, 5, 6, 92];
        let strided = [90, 1, 2, 80, 81, 3, 4, 82, 83, 5, 6, 84];
        for (src, pitch) in [(&contiguous[2..8], 2), (&strided[1..11], 4)] {
            let mut dst = [77; 12];
            copy(&mut dst, &weights::Copy { dst: 3, src: Blob::Host(src), width: 2, rows: 3, pitch, dst_pitch: 2 });
            assert_eq!(dst, [77, 77, 77, 1, 2, 3, 4, 5, 6, 77, 77, 77]);
        }
    }

    #[test]
    fn mixed_segments_assemble_in_order() {
        let (a, b) = ([90, 1, 2, 3, 4, 91], [80, 5, 6, 81, 82, 7, 8, 83]);
        let copies = [
            weights::Copy { dst: 0, src: Blob::Host(&a[1..5]), width: 2, rows: 2, pitch: 2, dst_pitch: 2 },
            weights::Copy { dst: 4, src: Blob::Host(&b[1..7]), width: 2, rows: 2, pitch: 4, dst_pitch: 2 },
        ];
        let mut dst = [0; 8];
        copies.iter().for_each(|c| copy(&mut dst, c));
        assert_eq!(dst, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn interleaved_halves_land_in_alternate_blocks() {
        let (a, b) = ([1, 2, 3, 4], [5, 6, 7, 8]);
        let copies = [
            weights::Copy { dst: 0, src: Blob::Host(&a), width: 2, rows: 2, pitch: 2, dst_pitch: 4 },
            weights::Copy { dst: 2, src: Blob::Host(&b), width: 2, rows: 2, pitch: 2, dst_pitch: 4 },
        ];
        let mut dst = [0; 8];
        copies.iter().for_each(|c| copy(&mut dst, c));
        assert_eq!(dst, [1, 2, 5, 6, 3, 4, 7, 8]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights::Blob;

    /// Every way of cutting a strided copy into pieces gathers the same
    /// bytes as reading its rows in order, out of memory or out of a file.
    #[test]
    fn gather_pieces_are_the_rows_in_order() {
        let (width, rows) = (5u64, 4u64);
        let src: Vec<u8> = (0..(rows * 8) as u8).collect();
        let path = std::env::temp_dir().join(format!("kern-gather-{}", std::process::id()));
        std::fs::write(&path, [&[7u8, 7][..], &src].concat()).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let blobs = [Blob::Host(&src), Blob::File { file: &file, at: 2, bytes: src.len() as u64 }];
        for (src, pitch) in blobs.iter().flat_map(|b| [(*b, 8u64), (*b, 5)]) {
            let row = |r: u64| {
                let mut out = vec![0u8; width as usize];
                src.read(r * pitch, &mut out).unwrap();
                out
            };
            let whole: Vec<u8> = (0..rows).flat_map(row).collect();
            let c = weights::Copy { dst: 0, src, width, rows, pitch, dst_pitch: width };
            for piece in 1..=width * rows {
                let mut got = Vec::new();
                for lo in (0..width * rows).step_by(piece as usize) {
                    let hi = (lo + piece).min(width * rows);
                    let mut out = vec![0u8; (hi - lo) as usize];
                    gather(&c, lo, hi, &mut out).unwrap();
                    got.extend(out);
                }
                assert_eq!((piece, &got), (piece, &whole));
            }
        }
        std::fs::remove_file(&path).unwrap();
    }

    #[test]
    fn slice_pieces_bounds_every_piece_and_lands_exact_bytes() {
        let stage = 8u64;
        let cases = [
            // Contiguous 1D (dst_pitch == width)
            (5u64, 4u64, 7u64, 5u64, false),
            // Strided 2D with width <= stage
            (3, 5, 4, 6, true),
            // Strided with width > stage: must chunk intra-row as 1D <= stage
            (11, 3, 13, 16, false),
        ];
        for (width, rows, pitch, dst_pitch, expect_2d) in cases {
            let src: Vec<u8> = (1..=(rows * pitch) as u8).collect();
            let c = weights::Copy { dst: 4, src: Blob::Host(&src), width, rows, pitch, dst_pitch };
            let pieces = slice_pieces(&[(0, &c)], stage);
            assert!(!pieces.is_empty());
            let mut got = vec![0u8; (c.dst + rows * dst_pitch) as usize];
            let mut block = vec![0u8; stage as usize];
            for p in &pieces {
                let len = p.hi - p.lo;
                assert!((1..=stage).contains(&len), "piece {p:?} exceeds stage {stage}");
                assert_eq!(p.rows_2d.is_some(), expect_2d, "piece {p:?}");
                gather(&c, p.lo, p.hi, &mut block[..len as usize]).unwrap();
                let base = (c.dst + p.dst_offset) as usize;
                if let Some(r) = p.rows_2d {
                    assert_eq!(r * width, len);
                    for row in 0..r as usize {
                        let d = base + row * dst_pitch as usize;
                        let s = row * width as usize;
                        got[d..d + width as usize].copy_from_slice(&block[s..s + width as usize]);
                    }
                } else {
                    got[base..base + len as usize].copy_from_slice(&block[..len as usize]);
                }
            }
            let mut expected = vec![0u8; got.len()];
            copy_rows(&mut expected, &c).unwrap();
            assert_eq!(got, expected, "width={width} rows={rows} pitch={pitch} dst_pitch={dst_pitch}");
        }
    }
}
