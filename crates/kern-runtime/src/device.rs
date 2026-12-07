//! Device allocations: pool allocations, virtual-memory mappings that
//! other ranks can import, and the pinned host blocks and timing events
//! the streams work with.

use std::os::raw::c_void;
use std::sync::Arc;

use cudarc::driver::{sys, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, DeviceSlice, SyncOnDrop};

use crate::error::{bail, cuda_check, Error, Result};
use crate::host_weights::HostWeight;

/// What a peer maps to reach one of this rank's allocations. A rank in
/// another process — on this tray or across the NVL72 fabric — gets a
/// fabric handle; a rank in this process gets the allocation handle
/// itself, which `cuMemMap` takes directly, so a device without fabric
/// support (an HGX B300, a tray without an IMEX channel) still shares
/// every buffer with the ranks it loads beside. Which one a device hands
/// out is decided at allocation ([`alloc_vmm`]). `bytes` is the mapped
/// size (the requested size rounded up to the allocation granularity),
/// which the importer must map in full.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PeerHandle {
    Fabric {
        fabric: [u8; 64],
        bytes: u64,
    },
    /// Meaningful in the exporting process only.
    Local {
        handle: sys::CUmemGenericAllocationHandle,
        bytes: u64,
    },
}

impl PeerHandle {
    pub const BYTES: usize = 72;

    pub(crate) fn bytes(&self) -> u64 {
        match self {
            Self::Fabric { bytes, .. } | Self::Local { bytes, .. } => *bytes,
        }
    }

    /// Wire form of a fabric handle, what a caller carries to another
    /// process: 64 bytes of handle, then the mapped size, little-endian.
    /// `None` for a local handle, which no other process can map.
    pub fn to_bytes(&self) -> Option<[u8; Self::BYTES]> {
        let Self::Fabric { fabric, bytes } = self else { return None };
        let mut out = [0u8; Self::BYTES];
        out[..64].copy_from_slice(fabric);
        out[64..].copy_from_slice(&bytes.to_le_bytes());
        Some(out)
    }

    pub fn from_bytes(b: &[u8]) -> Option<PeerHandle> {
        if b.len() != Self::BYTES {
            return None;
        }
        Some(Self::Fabric { fabric: b[..64].try_into().ok()?, bytes: u64::from_le_bytes(b[64..].try_into().ok()?) })
    }
}

impl std::fmt::Debug for PeerHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Fabric { fabric, bytes } => write!(
                f,
                "PeerHandle::Fabric({bytes} bytes, {:02x}{:02x}{:02x}{:02x}…)",
                fabric[0], fabric[1], fabric[2], fabric[3]
            ),
            Self::Local { handle, bytes } => write!(f, "PeerHandle::Local({bytes} bytes, handle {handle:#x})"),
        }
    }
}

/// One device allocation. `ptr`/`bytes` are what the compiled programs
/// bake in; the backing decides whether a peer can map it.
pub(crate) struct DeviceBuf {
    pub(crate) ptr: u64,
    pub(crate) bytes: u64,
    stream: Arc<CudaStream>,
    backing: Backing,
}

enum Backing {
    /// Immutable portable host weight, shared across local runtimes.
    Host(Arc<HostWeight>),
    /// `cuMemAlloc` through cudarc: local only.
    Pool(#[allow(dead_code)] CudaSlice<u8>),
    /// `cuMemCreate` + reserve + map: every rank can map it, or a peer's
    /// allocation mapped into this address space.
    Vmm(Vmm),
    /// A host state: the host allocated it and frees it, after this runtime.
    Borrowed,
}

/// A physical allocation mapped at a reserved address; unmapped, freed and
/// released in that order on drop. A mapping of a peer's local handle does
/// not own it: the peer's own `Vmm` releases it.
struct Vmm {
    handle: sys::CUmemGenericAllocationHandle,
    va: sys::CUdeviceptr,
    size: usize,
    /// Created with a fabric handle, so it exports as one.
    fabric: bool,
    owns_handle: bool,
}

/// Serializes VMM teardown in the process: ranks that mapped each other's
/// local handles and unmap at the same moment corrupt the driver's heap
/// inside `cuMemUnmap` (kern#183).
static TEARDOWN: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl Drop for Vmm {
    fn drop(&mut self) {
        let _serial = TEARDOWN.lock().unwrap_or_else(|e| e.into_inner());
        unsafe {
            sys::cuMemUnmap(self.va, self.size);
            sys::cuMemAddressFree(self.va, self.size);
            if self.owns_handle {
                sys::cuMemRelease(self.handle);
            }
        }
    }
}

/// Pool allocation, zeroed on the stream.
pub(crate) fn alloc(stream: &Arc<CudaStream>, bytes: u64) -> Result<DeviceBuf> {
    let slice = stream.alloc_zeros::<u8>(bytes.max(1) as usize)?;
    let ptr = {
        let (p, _sync) = slice.device_ptr(stream);
        p
    };
    Ok(DeviceBuf { ptr, bytes, stream: stream.clone(), backing: Backing::Pool(slice) })
}

/// A pool allocation nobody has written: for scratch that is filled
/// before it is read, so the zeroing pass is not paid.
pub(crate) fn alloc_uninit(stream: &Arc<CudaStream>, bytes: u64) -> Result<DeviceBuf> {
    let slice = unsafe { stream.alloc::<u8>(bytes.max(1) as usize) }?;
    let ptr = {
        let (p, _sync) = slice.device_ptr(stream);
        p
    };
    Ok(DeviceBuf { ptr, bytes, stream: stream.clone(), backing: Backing::Pool(slice) })
}

/// Stable alias of an immutable host weight in this stream's CUDA context.
pub(crate) fn alloc_host(stream: &Arc<CudaStream>, weight: Arc<HostWeight>) -> Result<DeviceBuf> {
    stream.context().bind_to_thread()?;
    let ptr = weight.device_pointer()?;
    let bytes = weight.bytes;
    Ok(DeviceBuf { ptr, bytes, stream: stream.clone(), backing: Backing::Host(weight) })
}

fn fabric_handle_type() -> sys::CUmemAllocationHandleType {
    sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_FABRIC
}

fn none_handle_type() -> sys::CUmemAllocationHandleType {
    sys::CUmemAllocationHandleType::CU_MEM_HANDLE_TYPE_NONE
}

/// Whether the device hands out fabric handles (`cuMemCreate` with
/// `CU_MEM_HANDLE_TYPE_FABRIC`): the attribute says so, and
/// `KERN_NO_FABRIC` is unset. The variable is a gate's way of running the
/// local-handle path on a tray that has fabric support.
fn fabric_supported(dev: i32) -> Result<bool> {
    if std::env::var_os("KERN_NO_FABRIC").is_some() {
        return Ok(false);
    }
    let mut v: i32 = 0;
    cuda_check(
        unsafe {
            sys::cuDeviceGetAttribute(
                &mut v,
                sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED,
                dev,
            )
        },
        "cuDeviceGetAttribute(HANDLE_TYPE_FABRIC_SUPPORTED)",
    )?;
    Ok(v != 0)
}

fn alloc_prop(dev: i32, handle_type: sys::CUmemAllocationHandleType) -> sys::CUmemAllocationProp {
    // Zeroed, then the fields that matter: the struct grows across CUDA
    // versions and cudarc's bindings follow the one it was built against.
    let mut prop: sys::CUmemAllocationProp = unsafe { std::mem::zeroed() };
    prop.type_ = sys::CUmemAllocationType::CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.requestedHandleTypes = handle_type;
    prop.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    prop.location.__bindgen_anon_1.id = dev;
    prop
}

fn granularity(prop: &sys::CUmemAllocationProp) -> Result<usize> {
    let mut g: usize = 0;
    cuda_check(
        unsafe {
            sys::cuMemGetAllocationGranularity(
                &mut g,
                prop,
                sys::CUmemAllocationGranularity_flags::CU_MEM_ALLOC_GRANULARITY_MINIMUM,
            )
        },
        "cuMemGetAllocationGranularity",
    )?;
    Ok(g.max(1))
}

/// Reserve `size` bytes of address space, map `handle` there and grant
/// this device read/write access. On failure nothing leaks: the handle is
/// the caller's to release.
fn map_handle(
    dev: i32,
    handle: sys::CUmemGenericAllocationHandle,
    size: usize,
    align: usize,
) -> Result<sys::CUdeviceptr> {
    let mut va: sys::CUdeviceptr = 0;
    cuda_check(unsafe { sys::cuMemAddressReserve(&mut va, size, align, 0, 0) }, "cuMemAddressReserve")?;
    if let Err(e) = cuda_check(unsafe { sys::cuMemMap(va, size, 0, handle, 0) }, "cuMemMap") {
        unsafe { sys::cuMemAddressFree(va, size) };
        return Err(e);
    }
    let mut access: sys::CUmemAccessDesc = unsafe { std::mem::zeroed() };
    access.location.type_ = sys::CUmemLocationType::CU_MEM_LOCATION_TYPE_DEVICE;
    access.location.__bindgen_anon_1.id = dev;
    access.flags = sys::CUmemAccess_flags::CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if let Err(e) = cuda_check(unsafe { sys::cuMemSetAccess(va, size, &access, 1) }, "cuMemSetAccess") {
        unsafe {
            sys::cuMemUnmap(va, size);
            sys::cuMemAddressFree(va, size);
        }
        return Err(e);
    }
    Ok(va)
}

/// Virtual-memory allocation on `dev`, zeroed on the stream. Every rank
/// can map it: with a fabric handle when the device offers one, through
/// the allocation handle itself otherwise (see [`PeerHandle`]).
pub(crate) fn alloc_vmm(stream: &Arc<CudaStream>, dev: i32, bytes: u64, what: &str) -> Result<DeviceBuf> {
    let fabric = fabric_supported(dev)?;
    let prop = alloc_prop(dev, if fabric { fabric_handle_type() } else { none_handle_type() });
    let g = granularity(&prop)?;
    let size = (bytes.max(1) as usize).div_ceil(g) * g;
    let mut handle: sys::CUmemGenericAllocationHandle = 0;
    let created = unsafe { sys::cuMemCreate(&mut handle, size, &prop, 0) };
    let fabric = match (created, fabric) {
        (sys::CUresult::CUDA_SUCCESS, fabric) => fabric,
        // The attribute says fabric, the driver says no (no IMEX channel,
        // say): the ranks in this process map the handle itself.
        (r, true) => {
            tracing::warn!("{what}: cuMemCreate with a fabric handle failed ({r:?}); allocating without one");
            let prop = alloc_prop(dev, none_handle_type());
            cuda_check(unsafe { sys::cuMemCreate(&mut handle, size, &prop, 0) }, "cuMemCreate")?;
            false
        }
        (r, false) => return Err(Error::Cuda(format!("{what}: cuMemCreate({size} bytes): {r:?}"))),
    };
    let va = match map_handle(dev, handle, size, g) {
        Ok(va) => va,
        Err(e) => {
            unsafe { sys::cuMemRelease(handle) };
            return Err(e);
        }
    };
    let vmm = Vmm { handle, va, size, fabric, owns_handle: true };
    cuda_check(unsafe { sys::cuMemsetD8Async(va, 0, size, stream.cu_stream()) }, "cuMemsetD8Async")?;
    Ok(DeviceBuf { ptr: va, bytes, stream: stream.clone(), backing: Backing::Vmm(vmm) })
}

/// Map a peer's allocation into this device's address space. The mapping
/// is a [`DeviceBuf`] so it lives exactly as long as the pointers derived
/// from it.
pub(crate) fn import(stream: &Arc<CudaStream>, dev: i32, h: &PeerHandle, what: &str) -> Result<DeviceBuf> {
    let t0 = std::time::Instant::now();
    let (handle, owns_handle) = match h {
        PeerHandle::Fabric { fabric, .. } => {
            let mut fh = sys::CUmemFabricHandle { data: *fabric };
            let mut handle: sys::CUmemGenericAllocationHandle = 0;
            cuda_check(
                unsafe {
                    sys::cuMemImportFromShareableHandle(
                        &mut handle,
                        &mut fh as *mut _ as *mut c_void,
                        fabric_handle_type(),
                    )
                },
                &format!("{what}: cuMemImportFromShareableHandle"),
            )?;
            (handle, true)
        }
        PeerHandle::Local { handle, .. } => (*handle, false),
    };
    let release = |handle| {
        if owns_handle {
            unsafe { sys::cuMemRelease(handle) };
        }
    };
    let g = granularity(&alloc_prop(dev, none_handle_type()))?;
    let size = h.bytes() as usize;
    if size == 0 || !size.is_multiple_of(g) {
        release(handle);
        bail!(Cuda, "{what}: peer handle maps {size} bytes, not a multiple of the {g}-byte granularity");
    }
    let imported = t0.elapsed();
    let va = match map_handle(dev, handle, size, g) {
        Ok(va) => va,
        Err(e) => {
            release(handle);
            return Err(Error::Cuda(format!("{what}: {e}")));
        }
    };
    tracing::debug!("{what}: {} GiB imported in {imported:?}, mapped in {:?}", size >> 30, t0.elapsed() - imported);
    let vmm = Vmm { handle, va, size, fabric: false, owns_handle };
    Ok(DeviceBuf { ptr: va, bytes: h.bytes(), stream: stream.clone(), backing: Backing::Vmm(vmm) })
}

impl DeviceBuf {
    pub(crate) fn host_weight(&self) -> Option<&Arc<HostWeight>> {
        match &self.backing {
            Backing::Host(weight) => Some(weight),
            _ => None,
        }
    }

    /// The same allocation, its views ordered on `stream` from now on.
    pub(crate) fn on(mut self, stream: &Arc<CudaStream>) -> DeviceBuf {
        self.stream = stream.clone();
        self
    }

    /// A host state's memory at `ptr`, `bytes` long.
    pub(crate) fn borrowed(stream: &Arc<CudaStream>, ptr: u64, bytes: u64) -> DeviceBuf {
        DeviceBuf { ptr, bytes, stream: stream.clone(), backing: Backing::Borrowed }
    }

    /// What a peer maps to reach this allocation: a fabric handle when it
    /// was created with one, the allocation handle otherwise; nothing for
    /// pool memory and host memory.
    pub(crate) fn export(&self) -> Result<Option<PeerHandle>> {
        let Backing::Vmm(v) = &self.backing else { return Ok(None) };
        let bytes = v.size as u64;
        if !v.fabric {
            return Ok(Some(PeerHandle::Local { handle: v.handle, bytes }));
        }
        let mut fh = sys::CUmemFabricHandle { data: [0; 64] };
        cuda_check(
            unsafe {
                sys::cuMemExportToShareableHandle(&mut fh as *mut _ as *mut c_void, v.handle, fabric_handle_type(), 0)
            },
            "cuMemExportToShareableHandle",
        )?;
        Ok(Some(PeerHandle::Fabric { fabric: fh.data, bytes }))
    }

    /// A byte range of the allocation, for the cudarc copy/memset entry
    /// points.
    pub(crate) fn view(&self, range: std::ops::Range<usize>) -> Result<BufView> {
        if range.start > range.end || range.end as u64 > self.bytes {
            bail!(Api, "byte range [{}, {}) outside the {}-byte allocation", range.start, range.end, self.bytes);
        }
        Ok(BufView { ptr: self.ptr + range.start as u64, len: range.end - range.start, stream: self.stream.clone() })
    }
}

/// Page-locked host memory, allocated once: page-aligned, so a disk read
/// with `O_DIRECT` lands in it as well as a copy engine does.
pub struct Pinned {
    ptr: *mut c_void,
    bytes: u64,
}

// Freed only by its owner; the bytes are touched by copies the runtime's
// thread enqueues and by whoever the owner hands the address to.
unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl Pinned {
    /// `bytes` of pinned memory on the NUMA node `dev` hangs off (a GB300
    /// tray has two Grace CPUs, two GPUs each: local DRAM copies at ~180
    /// GiB/s per direction, the other socket's at ~115); anywhere when the
    /// node cannot be told.
    pub(crate) fn alloc(bytes: u64, dev: i32) -> Result<Pinned> {
        let node = numa_node(dev);
        if let Some(n) = node {
            mempolicy(libc::MPOL_BIND, Some(n));
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let r = cuda_check(unsafe { sys::cuMemHostAlloc(&mut ptr, bytes.max(1) as usize, 0) }, "cuMemHostAlloc");
        if node.is_some() {
            mempolicy(libc::MPOL_DEFAULT, None);
        }
        r?;
        Ok(Pinned { ptr, bytes })
    }

    /// `bytes` of pinned memory the device can address too, for words the
    /// host and a kernel share.
    pub(crate) fn alloc_mapped(bytes: u64, dev: i32) -> Result<Pinned> {
        let node = numa_node(dev);
        if let Some(n) = node {
            mempolicy(libc::MPOL_BIND, Some(n));
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let flags = sys::CU_MEMHOSTALLOC_DEVICEMAP;
        let r = cuda_check(
            unsafe { sys::cuMemHostAlloc(&mut ptr, bytes.max(1) as usize, flags) },
            "cuMemHostAlloc(mapped)",
        );
        if node.is_some() {
            mempolicy(libc::MPOL_DEFAULT, None);
        }
        r?;
        Ok(Pinned { ptr, bytes })
    }

    pub fn ptr(&self) -> u64 {
        self.ptr as u64
    }

    /// The address a kernel reads this memory at (an `alloc_mapped` one).
    pub(crate) fn device(&self) -> Result<u64> {
        let mut device = 0;
        cuda_check(
            unsafe { sys::cuMemHostGetDevicePointer_v2(&mut device, self.ptr, 0) },
            "cuMemHostGetDevicePointer",
        )?;
        Ok(device)
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        unsafe { sys::cuMemFreeHost(self.ptr) };
    }
}

/// The NUMA node of `dev`'s PCI slot, as sysfs reports it.
fn numa_node(dev: i32) -> Option<u32> {
    let mut id = [0u8; 32];
    let r = unsafe { sys::cuDeviceGetPCIBusId(id.as_mut_ptr() as *mut std::ffi::c_char, id.len() as i32, dev) };
    if r != sys::CUresult::CUDA_SUCCESS {
        return None;
    }
    let id = std::ffi::CStr::from_bytes_until_nul(&id).ok()?.to_str().ok()?.to_ascii_lowercase();
    let node = std::fs::read_to_string(format!("/sys/bus/pci/devices/{id}/numa_node")).ok()?;
    node.trim().parse::<i32>().ok().filter(|&n| n >= 0).map(|n| n as u32)
}

/// The CPUs on `dev`'s NUMA node this thread may run on: none when the
/// node cannot be told or the process is confined elsewhere.
pub(crate) fn local_cpus(dev: i32) -> Option<libc::cpu_set_t> {
    let node = numa_node(dev)?;
    let list = std::fs::read_to_string(format!("/sys/devices/system/node/node{node}/cpulist")).ok()?;
    let size = std::mem::size_of::<libc::cpu_set_t>();
    let mut allowed: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    if unsafe { libc::sched_getaffinity(0, size, &mut allowed) } != 0 {
        return None;
    }
    let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
    parse_cpulist(&list)
        .into_iter()
        .filter(|&c| c < libc::CPU_SETSIZE as usize && unsafe { libc::CPU_ISSET(c, &allowed) })
        .for_each(|c| unsafe { libc::CPU_SET(c, &mut set) });
    (unsafe { libc::CPU_COUNT(&set) } > 0).then_some(set)
}

/// A sysfs CPU list, `0-71,144-215`, as CPU numbers.
fn parse_cpulist(list: &str) -> Vec<usize> {
    let range = |r: &str| -> Option<std::ops::RangeInclusive<usize>> {
        let (lo, hi) = r.split_once('-').unwrap_or((r, r));
        Some(lo.parse().ok()?..=hi.parse().ok()?)
    };
    list.trim().split(',').filter(|r| !r.is_empty()).filter_map(range).flatten().collect()
}

/// Keep the calling thread on `cpus`, so the page cache it reads into and
/// out of stays on their node; best effort.
pub(crate) fn pin_thread(cpus: &libc::cpu_set_t) {
    unsafe { libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), cpus) };
}

/// This thread's memory policy: bound to one node, or the default.
fn mempolicy(mode: i32, node: Option<u32>) {
    let mask: [u64; 16] = node.map_or([0; 16], |n| {
        let mut m = [0u64; 16];
        m[(n / 64) as usize] |= 1 << (n % 64);
        m
    });
    let (ptr, bits) = match node {
        Some(_) => (mask.as_ptr(), mask.len() * 64),
        None => (std::ptr::null(), 0),
    };
    // Best effort: a refused policy only costs bandwidth.
    unsafe { libc::syscall(libc::SYS_set_mempolicy, mode, ptr, bits) };
}

/// `rows` rows of `width` bytes between device address `dev.0` (rows
/// `dev.1` apart) and host address `host.0` (rows `host.1` apart), on
/// `stream`, towards the host or the device: one copy-engine transfer
/// either way.
/// Which side of the bus an address is on, for the driver's 2D copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Space {
    Host,
    Device,
}

impl Space {
    fn memory_type(self) -> sys::CUmemorytype {
        match self {
            Self::Host => sys::CUmemorytype::CU_MEMORYTYPE_HOST,
            Self::Device => sys::CUmemorytype::CU_MEMORYTYPE_DEVICE,
        }
    }
}

/// `rows` rows of `width` bytes, `src.1` apart at `src.0`, landing `dst.1`
/// apart at `dst.0`; each side says which space it is in.
pub(crate) fn copy_2d(
    stream: sys::CUstream,
    dst: (u64, u64, Space),
    src: (u64, u64, Space),
    width: u64,
    rows: u64,
) -> Result<()> {
    let host = |ptr: u64, space: Space| if space == Space::Host { ptr as *mut c_void } else { std::ptr::null_mut() };
    let device = |ptr: u64, space: Space| if space == Space::Device { ptr } else { 0 };
    let c = sys::CUDA_MEMCPY2D {
        srcXInBytes: 0,
        srcY: 0,
        srcMemoryType: src.2.memory_type(),
        srcHost: host(src.0, src.2),
        srcDevice: device(src.0, src.2),
        srcArray: std::ptr::null_mut(),
        srcPitch: src.1 as usize,
        dstXInBytes: 0,
        dstY: 0,
        dstMemoryType: dst.2.memory_type(),
        dstHost: host(dst.0, dst.2),
        dstDevice: device(dst.0, dst.2),
        dstArray: std::ptr::null_mut(),
        dstPitch: dst.1 as usize,
        WidthInBytes: width as usize,
        Height: rows as usize,
    };
    cuda_check(unsafe { sys::cuMemcpy2DAsync_v2(&c, stream) }, "cuMemcpy2DAsync")
}

/// Every `(dst, src, bytes)` run in one batch on the stream, in stream
/// order: device or page-locked host addresses on either side.
pub(crate) fn copy_batch(stream: sys::CUstream, runs: &[(u64, u64, u64)]) -> Result<()> {
    if runs.is_empty() {
        return Ok(());
    }
    let mut dsts: Vec<sys::CUdeviceptr> = runs.iter().map(|r| r.0).collect();
    let mut srcs: Vec<sys::CUdeviceptr> = runs.iter().map(|r| r.1).collect();
    let mut sizes: Vec<usize> = runs.iter().map(|r| r.2 as usize).collect();
    let mut attrs: sys::CUmemcpyAttributes = unsafe { std::mem::zeroed() };
    attrs.srcAccessOrder = sys::CUmemcpySrcAccessOrder::CU_MEMCPY_SRC_ACCESS_ORDER_STREAM;
    // Every run takes the one attribute set.
    let mut attr_of = 0usize;
    let r = unsafe {
        sys::cuMemcpyBatchAsync_v2(
            dsts.as_mut_ptr(),
            srcs.as_mut_ptr(),
            sizes.as_mut_ptr(),
            runs.len(),
            &mut attrs,
            &mut attr_of,
            1,
            stream,
        )
    };
    cuda_check(r, "cuMemcpyBatchAsync")
}

/// One contiguous device-to-device copy on the stream.
pub(crate) fn copy_1d(stream: sys::CUstream, dst: u64, src: u64, bytes: u64) -> Result<()> {
    cuda_check(unsafe { sys::cuMemcpyAsync(dst, src, bytes as usize, stream) }, "cuMemcpyAsync")
}

/// Another process's exported allocation mapped into this context via
/// [`crate::Runtime::map`]. Unmapped and released on drop; the owner's
/// allocation outlives it.
pub struct Mapped(DeviceBuf);

impl Mapped {
    pub(crate) fn new(buf: DeviceBuf) -> Self {
        Self(buf)
    }

    pub fn ptr(&self) -> u64 {
        self.0.ptr
    }

    pub fn bytes(&self) -> u64 {
        self.0.bytes
    }
}

/// Synchronization is trivially correct for these raw views: the whole
/// runtime is single-stream.
impl DeviceSlice<u8> for DeviceBuf {
    fn len(&self) -> usize {
        self.bytes as usize
    }
    fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
}

impl DevicePtr<u8> for DeviceBuf {
    fn device_ptr<'a>(&'a self, _: &'a CudaStream) -> (sys::CUdeviceptr, SyncOnDrop<'a>) {
        (self.ptr, SyncOnDrop::Record(None))
    }
}

impl DevicePtrMut<u8> for DeviceBuf {
    fn device_ptr_mut<'a>(&'a mut self, _: &'a CudaStream) -> (sys::CUdeviceptr, SyncOnDrop<'a>) {
        (self.ptr, SyncOnDrop::Record(None))
    }
}

/// A byte range of a [`DeviceBuf`].
pub(crate) struct BufView {
    ptr: u64,
    len: usize,
    stream: Arc<CudaStream>,
}

impl BufView {
    pub(crate) fn ptr(&self) -> u64 {
        self.ptr
    }
}

impl DeviceSlice<u8> for BufView {
    fn len(&self) -> usize {
        self.len
    }
    fn stream(&self) -> &Arc<CudaStream> {
        &self.stream
    }
}

impl DevicePtr<u8> for BufView {
    fn device_ptr<'a>(&'a self, _: &'a CudaStream) -> (sys::CUdeviceptr, SyncOnDrop<'a>) {
        (self.ptr, SyncOnDrop::Record(None))
    }
}

impl DevicePtrMut<u8> for BufView {
    fn device_ptr_mut<'a>(&'a mut self, _: &'a CudaStream) -> (sys::CUdeviceptr, SyncOnDrop<'a>) {
        (self.ptr, SyncOnDrop::Record(None))
    }
}

/// A pool of timing events, for `kern test`.
pub(crate) struct Events(pub(crate) Vec<sys::CUevent>);

impl Events {
    pub(crate) fn new(n: usize) -> Result<Events> {
        let mut evs = Vec::with_capacity(n);
        for _ in 0..n {
            let mut ev: sys::CUevent = std::ptr::null_mut();
            cuda_check(unsafe { sys::cuEventCreate(&mut ev, 0) }, "cuEventCreate")?;
            evs.push(ev);
        }
        Ok(Events(evs))
    }

    pub(crate) fn record(&self, i: usize, stream: &CudaStream) -> Result<()> {
        cuda_check(unsafe { sys::cuEventRecord(self.0[i], stream.cu_stream()) }, "cuEventRecord")
    }

    pub(crate) fn elapsed_ms(&self, a: usize, b: usize) -> Result<f32> {
        let mut ms = 0f32;
        cuda_check(unsafe { sys::cuEventElapsedTime_v2(&mut ms, self.0[a], self.0[b]) }, "cuEventElapsedTime")?;
        Ok(ms)
    }
}

impl Drop for Events {
    fn drop(&mut self) {
        for ev in &self.0 {
            unsafe { sys::cuEventDestroy_v2(*ev) };
        }
    }
}

/// A fresh event recorded on `stream`; the caller destroys it.
pub(crate) fn record(stream: &CudaStream) -> Result<sys::CUevent> {
    let mut ev: sys::CUevent = std::ptr::null_mut();
    cuda_check(
        unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) },
        "cuEventCreate",
    )?;
    cuda_check(unsafe { sys::cuEventRecord(ev, stream.cu_stream()) }, "cuEventRecord")?;
    Ok(ev)
}

#[cfg(test)]
mod tests {
    use super::parse_cpulist;

    #[test]
    fn cpulists() {
        assert_eq!(parse_cpulist("0-3,8,10-11\n"), [0, 1, 2, 3, 8, 10, 11]);
        assert_eq!(parse_cpulist("72-74"), [72, 73, 74]);
        assert!(parse_cpulist("\n").is_empty());
    }
}
