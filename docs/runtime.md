# Runtime：`kern-runtime` + `kern run`

> Qwen3-4B commands and measurements below are historical. The old fixtures
> and capture scripts are available at [the last core revision](https://github.com/pegainfer-project/kern/tree/8b25c07).
> Current dense Qwen3 development lives in [kern-qwen3](https://github.com/pegainfer-project/kern-qwen3);
> the legacy DSpark path is not part of that repository.


## MVP 范围（已定）

- **只做 `decode` 一个 program**：prefill 视为特殊的 decode——prompt 逐 token
  过 decode 路径（tokens=1）。慢但正确，先让端到端闭环；真 prefill program
  之后加。
- **bs=1**，不考虑 batching。（已扩展：`kern-serve` 的 continuous batching 见 [serve.md](serve.md)——decode 多序列，prefill 仍 bs=1。）
- GEMM 走 runtime 特判（cublasLt extern op）；attention 与 reshape_and_cache
  收编 vLLM TRITON_ATTN backend 的 Triton 核；norm/rope/silu 收编 vLLM CUDA
  cubin。自己写的核只有两个（`tools/kernels-src/`）：embedding（trivial
  gather）和 argmax（greedy 采样）。

## 执行器（`crates/kern-runtime`）

`kern-runtime` 是模型无关的执行器（依赖只有 crates.io：cudarc/half/
safetensors/thiserror，可开源）：verify manifest → `kernels/` 下每个
cubin 算 sha256，**只装载 manifest `modules` 表点名的哈希**（其余文件不碰；
`tools/extract_kernels.sh` 按这些哈希从 dump / 手写核 build 里凑齐，落地名
`<module>-<sha12>.cubin`）→ 逐 op 逐 launch 在自己钉的模块里解析 entry
（文件名不参与），**同一模块里同名的 Triton 多 constexpr 实例靠
`cuFuncGetParamInfo` 参数布局与 manifest params 比对来消歧**（phase-2
ABI 校验兼做实例选择，绕开了 capture 缺 launch→module 映射的坑）→ 按
var max 分配全部 buffer / 分配 state（分页与 per-seq 的各一块定长的 VMM 分配，见下）→
按每个 weight buffer 的 `bind` 从 checkpoint 里拷张量段拼出 buffer
（张量来自一个 `Tensors`，见下「权重来源」；scratch 按 impl 声明另行私有分配）
→ 同一次 `load_weights` 里逐 call 跑 `derive` program，`source` 张量随用随传、
共用一块暂存（manifest.md「权重」）→ 跑 `once` program 算派生表 → 顺序重放
call 表：接口实参解析一次，逐 launch 按 `args` 连线转发/接 scratch/
填字面量后 raw `cuLaunchKernel`（实参 staging 成小端 u64 slot；>48KB
动态 shmem 自动 `cuFuncSetAttribute`）。

**state 内存（K1b，2026-10-27 起静态）**：定长 state 按声明分配；分页 state（`bytes_per_token`）与
per-seq state（`bytes_per_seq`）各是一块 `alloc_vmm`（设备支持就带 fabric handle，另一个进程可以镜像
整个池、往持有的页和 slot 里推，见 multi-gpu.md「prefill → decode」），大小在装载时定死：
`kern-pool` 的 `Pool::new(m, pages, slots)` 只记页与 slot 的空闲表，不知道字节。租不到时两种拒绝：
`Busy`（空池放得下、现在被持有的对象挡路，淘汰点什么再问）、`ExceedsPool`（怎么摆都放不下）。
`seqs.max` 只限一步 batch 的行数；`index_into` per-seq state 的域上界是运行时的 slot 数（`Provision`）。
预算：调用方以 `Capacity { tokens, slots }` 报自己的数——`slots` 是它要同时持有 state 的序列数，
runtime 再加 slot 0（kern-serve：每 rank `(max_seqs + 1) × t`，pad 也算一条；slot 是在跑的请求的资源，
请求结束后留给下一轮命中的 checkpoint 只在没有请求要 slot 时占着；`lib.rs` 的 `slots_for`），**不是 manifest 的 `seqs.max`**
（那是一步能寻址的行数；93 层 K3 的 slot 449 MB，按 `rows.max` 256 预留就是 115 GB，EP4 直接 OOM）；
`tokens` 给则页数 = tokens / 页单位（manifest 里 `index_into` 该 state 的最大页单位，block table 的
`stride`），不会出现半页；`tokens: None`（kern-serve 不给 `--capacity` 时的默认）则在 buffer、scratch、
定长 state 和 slot 都分完之后 `cuMemGetInfo`，剩余显存减 `HEADROOM`（1 GiB）全给页。
之前的做法（2026-09-02 至 2026-10-27）是页与 slot 共用一份物理块预算、一类用光时从另一类的空闲对象上
拆块 remap（后台线程、`Remapping` 拒绝、`Placement` epoch 随 P/D 协议传播）；删掉它是因为 prefill
将池化、GPU 上的 per-seq state 只是在跑的请求的运行时资源，而 remap 让每个 state 的地址随时间变、
镜像要跟 epoch、`kern test` 的整块读写只在第一次 remap 之前有效——一套机制换回的只是 slot 数不用
事先给。整块读写 state（`read_state_at` / `write_state_at` / `zero_states`，kern test 用）现在总是有效。
`Runtime::lease(tokens)` 一次租下 KV 页和每个 per-seq state 的一个 slot
（租时在 stream 上清零），`Lease::seq_line(table, r)` 给出 line 表的项（宽表
`[lines, seqs, w]` 的格宽由 `seq_width` 给出，caller 决定 line 落在哪一项）；
租约 drop 时一起归还。`Runtime::lease_slot()` 只租 slot 不租页：TP 下一行的
KDA state 按头分在组里每张卡上、MLA 页只在 owner 卡，peer 卡上这一行就是一个
slot-only 的 `Lease`（`paged() == false`，不能 `slot(pos)`），它的 checkpoint /
retire / fork / restore 只搬 slot、长度由调用方说（E5 tray 级）。

**checkpoint（K1）**：`Runtime::checkpoint(&mut lease, len)` 把序列前 `len` 个
token 留成 `Checkpoint`——页进共享链（一页一个引用计数节点，一条序列每页一个
checkpoint 共用一条链，所以 checkpoint 深度再大也只是一个节点），有 per-seq
state 时把 state 拷进一个新 slot（没有空 slot 报 `Denied::Busy`）；
`Runtime::retire(lease, len)` 是请求结束时的零拷贝形式：`len` 之外的页归还，
slot 原样移交。`Runtime::lease_from(&checkpoint, tokens)` 从 checkpoint 起一条
新序列：整页共享，`len` 落在页中间时把那一页拷一份（新序列往里追加，
checkpoint 自己那页不动），state 拷进新 slot；租约的 `prefix()` = `len`，
`slot(pos)` 拒绝 `pos < prefix`，也拒绝落在已封进链的页里的位置（`checkpoint` 之后
那些整页有了 `Node`，封它们的租约也不能再写；harness 读字节走 `page_ids()`）。谁拿着句柄谁持有：页在最后一个 lease /
checkpoint drop 时回池，checkpoint 本身不会被 runtime 淘汰。
纯 host 的 `Prefix` 索引（`kern-pool/prefix.rs`，设计见 `pool.md`）是 token 键的 radix
tree：`insert(&tokens, cp)` 把 checkpoint 挂在它的 token 路径上（同样的 token 是同一个
条目），`lookup(tokens)` 给出覆盖 prompt 真前缀（不含最后一个 token）的最长可用条目，
`Hit` 持有条目的一个 clone；`evict()` 丢掉最不值钱的条目（分档见 `pool.md`；同一条路径
叶子先走，drop 叶子才真正还页）；逻辑时钟计数，不读钟，同样的
token 序列给同样的判定。决策（共享哪些页、拷哪一页、
拷哪个 slot）由 `Pool` 在 host 上算成 `Copies`，runtime 只在 stream 上执行拷贝。
kern run / kern test 仍默认 4096（test 的 workload 抽样以 capacity 为界）。

**fork（K2）**：`Runtime::fork(&mut parent, len, tokens)` 从一条活着的序列的前 `len`
个 token 分出一条新序列：整页共享（引用计数 +1），`len` 落在页中间时把那一页拷一份
给孩子（父序列继续往自己那页写，孩子往拷贝写，各写各的），有 per-seq state 时把父
的 slot 拷进新 slot——所以带循环状态的模型只能在父的当前位置分叉（state 就是此刻的
state），纯 KV 模型可以分在任何位置。和 `lease_from` 是同一套 `Pool` 决策（`Copies`），
区别只在源头是 `Lease` 还是 `Checkpoint`，父序列不用先 checkpoint。`lease_from`
现在也接受 `len < checkpoint.len`（只对纯 KV 的 checkpoint，整页处起步）。

**host 层（K3，2026-10-27 删除）**：曾经的 pinned-DRAM 一层（`reserve_host` / `room` / `park` /
`wake` / `Waking` / `awake`、`park_now` / `wake_now` / `copy_out` / `copy_in`、transfer stream、
`park.rs`、`kern-pool/host.rs`、`Prefix` 的 `Tier::{Resident, Parked}`）让位给 Mooncake 池化层
（roadmap）；runtime 只剩 compute stream，`Prefix<R>` 一层，`evict()` 只丢。当时的实测留作参考
（tray08 GB300 单卡，2026-09-03）：qwen3.8-27b 形状 98k token = 6.12 GiB，D2H 34 ms（180 GiB/s）、
H2D 31 ms（197 GiB/s），pinned 块落在另一颗 Grace 上时 53 / 52 ms（所以 pinned 分配要绑卡所在的
NUMA 节点）；C2C 单向 memcpy 116–119 GiB/s（D2H）/ 85–117（H2D），多 stream 不涨、双向叠加
208 GiB/s；2-D 拷贝比逐页 memcpy 快得多，每次 memcpy 发起约 12 µs。
`extern:cublaslt_bf16_tn` 特判：行主序 `C[m,n]=A[m,k]@W[n,k]^T` 映射成列
主序 `C'=W_cm^T×A_cm`（transa=T、lda=ldb=k、m'=n、ldc=n）；
`extern:cublaslt_bf16_tn_acc` 是同一条路径 β=1（`C += A@W^T`，c 参
`inout`），投机解码的 fc 分块累加与 markov 偏置都靠它，省掉 concat
缓冲和拷贝核。
这两个 BF16 输出入口接受 `[a,w,c,m,n,k]`，可追加第 7 参 C 行步长
（默认 n），再追加第 8 参 A 行步长（默认 k），单位都是元素。
配合 buffer 字节 offset，可直接读取交错存储的组并写入输出列带，
无需先转置或复制输入。
这两个入口的 launch 可写 `algo` 钉住 cublasLt 算法（`cublasLtMatmulAlgoConfigAttributes_t`
的全部取值：`id` / `tile` / `stages` / `split_k` / `reduction` / `swizzle` / `custom` /
`inner_shape` / `cluster_shape`），不写时照旧取启发式第一名。装载时 `cublasLtMatmulAlgoInit`
建算法、逐项设属性，再在该 launch 会遇到的形状两端（所有 var 取下界、取上界，`when` 的 var
夹在自己的区间里）跑 `cublasLtMatmulAlgoCheck`，并要求 workspace 不超过 `Workspace` 的 32 MiB；
设不上或查不过就是 kernel artifact 错误，绝不静默退回启发式。发射时不查启发式、不同步、
不回读，workspace 用 `Workspace` 的。按形状换算法用 `when`：一个 op 每段 m 区间一个 launch，
各带自己的 `algo`。算法怎么选不归 kern：调用方在自己的真实负载里计时，把赢家写进
manifest，输出照常由 `kern test` 对参考把关。不切 K 不等于逐位相同：sm_89 上 `sliced`
的核（algo 30/31/16）在块内按 warp 切 k，`SPLITK_NUM` 却报 1，结果与 algo 5/6/21 不同；
cuBLAS 只承诺同一算法在同架构、同库版本上可复现，所以换 `algo` 前要对输出重新把关。
`extern:cublas_bf16_tn_f32` uses the same mapping with an **f32** output.
It uses the stream's cuBLASLt handle, `CUDA_R_32F` layouts for C and D,
`CUBLAS_COMPUTE_32F`, and a 32 MiB workspace for eager execution and graph
capture. This removes kern's classic cuBLAS handle, whose destruction could
fail with mismatched cuBLAS and cuBLASLt builds in a host process. On L20,
the 32 MiB budget matched `cublasGemmEx` bit for bit for the tested shapes
on cuBLAS 13.0 and 13.1. A zero budget changed the heuristic's selection.
K3 writes f32 partials for `k3_land` to round to bf16. Express weight row
bands and output column bands with argument byte offsets and the optional
seventh argument `ldc`.
`extern:cublaslt_fp8_tn` / `extern:cublaslt_fp8_tn_f32`：e4m3 操作数、f32 累加、
bf16 / f32 结果，参数 `[a, w, c, a_scale, w_scale, m, n, k]`，可追加第 9 参 C 行步长；
两个 scale 是 device 上的单个 f32（cublasLt 的 per-tensor `A/B_SCALE_POINTER`），
所以激活的 amax+量化可以在图内做，GEMM 不看任何 host 值。列主序映射与 bf16 路径
相同，正好就是 cublasLt 对 fp8 的要求（A 转置、B 不转置）；k 必须是 16 的倍数。
`extern:cublaslt_mxfp8_tn`：同样的映射和参数，操作数是 MXFP8，结果 bf16：`a_scale` / `w_scale`
换成每行 K 方向每 32 个元素一个 e8m0 字节（cublasLt 的 `VEC32_UE8M0` scale mode），按 cuBLAS 的
128x4 分块布局（即 FlashInfer 的 `F8_128x4`）：行补齐到 128、K 块补齐到 4，块 (r / 128, b / 4)
起始于 `512 (r / 128 · ⌈K/128⌉ + b / 4)`，(r, b) 在块内偏移 `(r % 32) 16 + (r % 128 / 32) 4 + b % 4`；
k 必须是 32 的倍数。
`extern:nccl_allreduce_{f32,bf16}` / `extern:nccl_allgather_{f32,bf16}` /
`extern:nccl_reducescatter_{f32,bf16}` / `extern:nccl_alltoall_{f32,bf16}`：组 collective 走 NCCL（`nccl.rs`），
launch 连线 `[send, recv, count, {"rank": g}]`，rank 参点名 topology 组，count 是
每 rank 的元素数（allgather 的 recv 是 `count × 组大小`，按 rank 序排列；
reducescatter 反过来，send 是 `count × 组大小`，rank r 收到求和后的第 r 块；alltoall 的 count
是每个 peer 的元素数，send / recv 都是 `count × 组大小`，rank r 的第 p 块落到 rank p 的第 r 块，
一个 NCCL group 里每个 peer 一对 send / recv，可被图捕获）。每组一个 communicator，id 由组的
0 号成员在它的 `Offer` 里带出（见下文的握手），`connect` 时各自 `join_nccl`；单进程持有全组时
`connect_local(&mut [Runtime])` 把所有 join 放进一个 NCCL group call；
没有 join 的组一律拒绝 issue（`require_nccl`，与 `require_peers` 并列）。
NCCL 版本钉在 cudarc 的 `nccl` 绑定（2.30），运行时 dlopen 无版本号的
`libnccl.so`。`join_nccl` 在 init 前钉两个 NCCL 变量（调用者已设则不动）：
`NCCL_RUNTIME_CONNECT=0`，否则懒连接会落进图捕获里被拒；`NCCL_PROTO=LL,LL128`（不许 Simple），
因为 Simple 协议在 runtime 的进程里给出错的结果而 NCCL 自测无恙（lessons.md
2026-09-18，根因开在 roadmap P5）。

**多卡（E0/K0）**：state 一律 VMM 分配（`cuMemCreate` + `cuMemAddressReserve`
+ `cuMemMap` + `cuMemSetAccess`），`export: true` 的 buffer 同样。设备报
`HANDLE_TYPE_FABRIC_SUPPORTED` 就带 fabric handle（GB300/NVL72；driver
拒绝则退回并 warn），否则（HGX B300、没有 IMEX channel 的 tray）不带：
`PeerHandle` 是 `Fabric`（64 B handle）或 `Local`（allocation handle 本
身，只在导出进程内有意义，`cuMemMap` 直接收），两条路对 kernel 完全一样
——peer buffer 里都是本 rank 可寻址的 VA。`KERN_NO_FABRIC=1` 强制走
`Local`，是在有 fabric 的 tray 上跑 B300 路径门禁的钩子。manifest 带 `topology` 时
`Runtime::load(.., Some(&Topology))` 给出本 rank 在每个组的下标（大小
必须与 manifest 一致），`{"rank": g}` 实参在 compile 时烧成常量。
`export_handles()` 返回每个 export buffer / 每个 state 的 `PeerHandle`
（handle + 映射字节数；`Fabric` 有 `to_bytes()` 72 B 一行的线格式；`Local`
没有线格式，只在同一进程里传）；`import_peers(group, members)`
收全组每个成员的 handle 表（自己那份随意，用本地地址），
`Fabric` 经 `cuMemImportFromShareableHandle`、`Local` 直接 reserve + map
后把 `u64[组大小]` 写进
该组的每个 `peer` buffer（同一目标只映射一次），映射与 runtime 同寿命。
调用者走的是包在这两个之上的一次握手：`offer()` 给出本 rank 的 `Offer`（manifest 摘要、
全部 handle、本 rank 当 0 号成员的每个 NCCL 组的 id），`Offer::to_bytes()` 是线格式
（有 `Local` handle 时报错，并指向 `KERN_NO_FABRIC` / 容器没挂 IMEX channel），
传输是 caller 的事（kern-serve 的 TCP head、引擎的 gloo 组、`cross_collective` 的
rendezvous）；`connect({组: 成员序的 offers})` 检查全员 manifest 摘要一致、逐组
`import_peers`、确认没有 peer buffer 漏填、再 join 每个 NCCL 组。`once` 程序和其后的
跨 rank barrier 留给 caller：只有它知道全组什么时候都跑完了。
所有 peer buffer 填满之前 `run`/`run_range`/`capture`/`time_*` 一律
`Api` 错误。装载时收到 peer buffer 的每个 kernel launch 都过
`cuobjdump -sass` 扫描，见 manifest.md 信任边界一节。门禁
`crates/kern-runtime/examples/peer_barrier.rs`：同进程 4 个 Runtime 各占一
卡，一份 SPMD manifest（`tools/kernels-src/peer_barrier.cu`：release 存到
每个成员的 flags、acquire 自旋 + globaltimer 超时、错误码落 output），
tray03 4×GB300 实测 captured burst **3.75 µs/barrier**、eager run+sync
15.8 µs；`--drop r` 让 r 缺席，其余 rank 2 s 内报"等 r 超时"而不是挂住；
换成 multicast bulk copy 的同名 kernel 装载即被拒。

**TMA 描述符与簇 launch**：pack 里的 `tensormap` 字段在装载时对
finished 指针（buffer 基址 + call offset）`cuTensorMapEncodeTiled` 成
128 字节镜像，拷进 pack 镜像的字段偏移处，launch 时整个 pack 按值塞进参数
槽（ABI 校验里它就是一个 `bytes<n>` 参数）；`cluster` 走 `cuLaunchKernelEx` +
`CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION`（无 cluster 的 launch 也走同一
条路，attrs 为空）。E1 门禁 `crates/kern-runtime/examples/k3_moe_ep.rs`：
K3 pruned 第 1 层 MoE（224 expert，top-16，mxfp4 权重）作为三个 op 的
program（`tools/kernels-src/k3_mega_stage.cu` 的 quant_x / write_routing
往 slab 里写，然后 DeepGEMM MegaMoE 一个 launch：dispatch → L1 → situ →
L2 → combine），slab 是一个 `export` 的 carry buffer，peer 数组由 kernel
在设备上读（`tools/k3-mega/`：fork 只改签名，`SymBuffer` 的偏移表从
`__grid_constant__` 换成 `const int64_t*`）。权重直接 bind HF
checkpoint（专家按 rank 选张量、gate/up 用 `interleave` 段、scale 由 `load`
program 打包），测试向量与 host 参考由 `tools/k3_moe_reference.py` 生成，manifest 由
`tools/gen_k3_moe.py` 生成（几何与 slab 偏移来自 `k3_mega_layout_dump`）。
tray04 4×GB300 实测（2026-09-02）：EP4 每 rank 64 token **227 µs/层**
（captured），四个 rank 的输出与 EP1（256 token 单卡，733 µs/层）对应行
**逐字节一致**；EP1 对 host 参考 max |err| 0.015、相对 RMS 1.7e-3，
917504 个元素无一超 5%+0.05。

**Weight sources (`Tensors`).** `load_weights` takes a `Tensors`: a
checkpoint's artifacts with their headers parsed and every tensor name
indexed, answering a name with the tensor's dtype, shape and bytes (a `Blob`:
a slice of this process's memory or a span of a file). An artifact is a
safetensors file or a GGUF file, told apart by how it opens, and one
checkpoint may hold both; `open` takes paths, `parse` takes bytes already in
memory, and a name that appears in two artifacts is refused. `plan` is the
pure part: it turns one buffer's `bind` segments into copies and checks that
they tile the buffer, so the shell has nothing left to decide. Host and file
bytes reach the device through pinned staging (below); a host-placed buffer
is filled from the same plan on the CPU.

A GGUF file differs from a safetensors one in two ways the reader absorbs.
Its dimensions are stored innermost axis first and padded with ones, so a
`[rows, cols]` matrix arrives as `[cols, rows, 1, 1]`; shapes leave the
reader row-major. And most of its tensor types are block-quantized (Q4_K,
IQ3_S, …): a row of values is a row of fixed-size records holding scales and
codes. Those are sized, so the file opens and its other tensors bind, but
binding one is refused by name. Record sizes repeat across encodings (a
256-value block is 144 bytes in Q4_0, Q4_K, IQ4_NL and NVFP4), so bytes alone
cannot say that a kernel is reading the encoding it was written for; a bind
needs to name the encoding before a packed tensor can reach a kernel. A GGUF
file is always named itself, never by its directory: a directory of them is
as often a model, its draft and its projector, which reuse tensor names.

文件不 mmap 而是 `pread`：mmap 后 memcpy 每页付一次缺页，缺页在 mm 的锁上串行，
读者再多也没用；`pread` 是 page cache 自己的拷贝，随读者数线性涨（GB300 读 Ceph
上的 shard，warm：mmap+memcpy 1/8/32 读者 7/25/28 GiB/s，pread 11/76/109 GiB/s；
`bench_results/2026-09-15-dsv41-e2e-swap/scripts/readbench.py`）。上卡走 pinned
双缓冲：16 条线程各持两块 16 MiB 的 page-locked 块和一条 stream，把一段拷贝
`pread` 进一块的同时另一块在 DMA，段按计数器分给线程；一个连续拷贝不论多少行
一次读完（按行 `pread` 在 DSV4.1 是每 rank 六千万次 syscall，300 s）。以前是
mmap 后 pageable `cuMemcpyHtoD`，驱动在调用线程上做同样的 staging，缺页也在那
条线程上。DSV4.1 EP4 每 rank 126 GiB、4 rank 同时装、page cache warm
（2026-09-15）：Ceph 上 pageable 5.8–16.3 s/rank，pread staging 8 线程 7.2–8.5 s、
16 线程 4.4–5.4 s（24–29 GiB/s，四 rank 合计 ~105 GiB/s，就是 readbench 的上限）；
本地 ext4（tray07）pageable 15.4–16.7 s，pread 8 线程 4.8–6.0 s、16 线程 4.4–5.8 s。进程也不再挂着
500 GB 的映射（RSS 490 GB → 3 GB）。
连续的设备侧拷贝走 `cuMemcpyAsync`，按 8 条 stream 轮流发：`cuMemcpy2DAsync` 在
fabric 映射的源上每次约 90 µs 固定开销，DSV4.1 每 rank 24923 次 78.8 GiB 单 stream
2.3 s、8 条 2D 1.2–2.2 s、8 条 1D 0.5–0.7 s（111–148 GiB/s）；先发完设备拷贝再填
host placement 的 buffer（第一个到的 rank 填，其余等），engram 一张 94 GiB 表 DtoH
约 1 s，整段 2.2 s（tray18，2026-09-14）。
同一张卡上接连装两份只差 kernel 的 manifest（`kern test` 的 A 与 B）时权重不必
装两次：`Runtime::into_resident` 把已绑定的设备权重 buffer 从要丢弃的 runtime
里拿出来（`Resident`，其余 state、workspace、program 随 runtime 释放），
`Runtime::load_over` 在分配时按名字认领声明相同的 buffer——dtype、shape、
placement、export、`bind` 的张量都相同——直接当作已填，`load_weights` 只拷没
认领的；没被认领的随 `Resident` 释放。调用方保证两边绑的是同一份 checkpoint 的
同一个 rank（gpu 和 rank 不同时 `load_over` 拒绝）。host placement 的权重不走
这条路，它们本来就经 `HostWeights` 在同一 scope 内共享。

**Tracing (`kern_runtime::trace`)**: `trace::start()` subscribes the process to CUPTI's
hardware event system (HES) and must run before any CUDA context exists (HES is chosen once per
process); off, the runtime touches nothing of it. It speaks CUPTI's subscriber-scoped (V2) API, so it
needs libcupti 13.3 or newer at run time and refuses an older one; a process that already holds a V1
CUPTI subscription (kineto, nsys) cannot also trace. While on, every program `issue` registers an `Issue`
(program, the var values it reads, graph or eager, `kv` = the sum of the last `Fill::SeqLen` input
written since the previous issue, and for a graph the call each kernel node came from, recorded at
capture: a program captured off one stream is a chain, so its kernels run in node order) and runs under
a CUPTI external correlation id: the issue's sequence number, plus the call for an eager program.
A graph the host captured (`enqueue_after` under the host's capture) is launched by the host, with no
call into the runtime: while tracing, each program enqueued into a capture keeps the call that added
each of its kernel nodes, `Runtime::captured(graph)`, called as a capture ends with the address of its
`CUgraph`, hands the host what that graph took as a `HostGraph`, and the host brackets every launch of
that graph with `HostGraph::launching()` / `launched()` on the launching thread. The graph is named
because a capture the host never reports (another library's, or one that failed) leaves its programs
untaken, and the next graph to end, which holds none of them, must get none. A launch then registers
one issue per program, numbered in a row, under one id that says how many, and a kernel record goes to
the issue whose nodes name it; a node none of them added is the host's own kernel and stays unclaimed.
A `launched()` with no `launching()` before it on its thread does nothing, and a `launching()` ends one
that never reached its `launched()`: a host whose hooks fail must not leave an id on the thread.
`trace::collect()` flushes CUPTI twice and returns `Collected { steps, unclaimed }`: each `Step` is an issue
with its kernels as `Span`s (call, kernel name, start, end in CUPTI's clock, `trace::now()`), complete
once a graph has a record for every node, a later launch on its device has kernels, or a few collects
brought it nothing; `unclaimed` are the kernels no issue claims (the runtime's own copies and fills,
everything a host runs itself). CUPTI delivers a graph launch's correlation record behind its kernel
records, so a launch that stalls midway (a kernel waiting on a peer that is late) has its first kernels
arrive long before their id: a graph's kernel with no id yet waits while a graph issued has none, and
counts as unclaimed after a few collects otherwise. An issue waits as long for its first record (its
launch may have stalled on its first kernel); one nothing ever arrives for, because the launch failed
or CUPTI dropped its records, is then forgotten and holds no kernel back.
The joining is a pure fold over the records; the CUPTI callbacks only copy records out.
CUPTI hands a buffer over only when asked: a periodic flush (`cuptiActivityFlushPeriod`) hands over only
full ones, and an 8 MiB buffer holds 20–30 thousand kernels, seconds of serving. Under HES a flush seals
the buffer eager launches are filling while its newest records still wait for their timestamps and
gives it to the next flush, so one flush per collect leaves an eager kernel a whole collect behind and
the second takes it now. Measured on GB300 at kern-serve's 200 ms collect, p50 delivery eager / graph:
one flush 300 / 98 ms, one flush and a 100 ms period 193 / 54 ms, two flushes 104 / 98 ms; p99 stays
near one collect in all three, well inside the 2 s the counters settle behind. `trace::finish()` is the
last collect: a forced flush on top, kernel records with no end yet dropped, and every issue still
waiting returned with the kernels it has. `trace::dropped()` counts records CUPTI dropped or handed
over unfinished, `trace::hes()` says whether HES is what CUPTI ended
up using (it falls back to software timestamps silently). No kernel is inserted; the consumers are
kern-serve's `--trace` (serve.md "Tracing"), a manifest hosted in another engine (`kern.trace`,
sglang.md "Tracing"), both writing kern-trace's files, and `kern bench`, whose samples are traced
replays of a program's graph, any of its calls left out (`profile::Graph`, bench.md).

**Counters (`kern_runtime::counters`)**: `Sampler::start(device, interval)` turns on CUPTI's PM
sampling beside the trace (HES still stamps every kernel): every `interval` the GPU writes its
performance-monitor counters into a 512 MiB host buffer itself, so no kernel is replayed or inserted.
`collect()` decodes the buffer into back-to-back `Sample`s on the kernels' clock: SM clock, SM and
tensor-pipe active (percent of elapsed cycles, averaged over SMs), DRAM bytes read and written per
second. A sample is the whole device; steps and calls get theirs by a join on time where samples are
read. CUPTI pitfalls the sampler handles:

- the buffer must keep the latest records: the default keeps the oldest, and once full every decode
  fails (`overflows()` counts decodes that found records overwritten);
- `DecodeData`'s `size_of` includes tail padding, which CUPTI refuses; it gets CUPTI's size;
- CUPTI reads the config and counter-availability images through their pointers while it samples, so
  the sampler owns them;
- a decode that fills the counter data image is followed by decodes that return nothing, and a decode
  costs more the larger the image (at 100 µs: 22 µs a sample with room for 0.3 s, 36 µs with 2 s), so
  the image holds 0.5 s and each collect decodes once;
- the first sample's start is not a timestamp; it is dropped.

Measured on GB300 (2026-11-16): ~24 µs of host time a sample (0.24 core at 100 µs), so `start`
refuses intervals under 50 µs (`FLOOR`); the hardware samples no faster than ~20 µs anyway. Sampling
draws ~35 W more at any interval and does not change kernel durations.

**错误分类**（`kern_runtime::Error`，按"谁需要行动"分变体）：
`ManifestParse`/`ManifestVerify`/`Manifest`（provider 修生成器）、
`KernelArtifact`（cubin 缺失/哈希不符/ABI 不匹配/peer launch 含 multicast
指令，重新抽核）、
`WeightArtifact`（权重与 manifest 不符，重新导出）、`Api`（caller 用法
错误：未知 buffer/program、kind 不符、var 越界、graph vars 不一致）、
`Call`（定位 call 表位置并包住底层错误）、`Cuda`/`Driver`/`Blas`
（执行期 CUDA 失败）。

## Caller 契约（`crates/kern-run`）

`kern run` 是 qwen3-4b 的 caller 契约（CLI 用 clap，日志走 tracing 到
stderr，`RUST_LOG` 控制级别，stdout 只出生成文本）：**chunked prefill**——
前 n-1 个 prompt token 按 `--chunk`（默认 512，clamp 到 tokens 上界）切块
连调 `prefill`（每块填 token_ids/positions/slot_mapping 前缀 + seq_lens=
已见数 + cu_seqlens_q=[0,块长]；`write_input` 支持前缀写，尾部 stale 字节
grid 界内永不被读），最后一个 prompt token 走 decode 出首个 logits；此后
每 step 填四个小 input（=pos），block_table 恒等；greedy argmax。权重就是
HF checkpoint（`--weights` 给 snapshot 目录或若干 .safetensors）：qkv /
gate_up 的拼接写在 buffer 的 `bind` 里，rope 表 / kv_scales / tied lm_head
这类派生物由 manifest 的 `load` once program 在设备上算（manifest.md「权重」）。

**CUDA graph（manifest 的 program 声明 `graph`，`--eager` 是调试回退）**：tokens=1 下 436 个 call 的
grid/标量实参全是常量，每步只有 4 个小 input buffer 的**内容**变、指针不变
→ 整个 call 表 stream-capture 成一张静态图，H2D 写留在图外，每步一次
`cuGraphLaunch`。`Runtime::issue` 按 program 的 `graph` 决定走图还是逐 launch；
graph 按 (program, vars) 键控——vars 只需给这个 program 的 launch 真正读到的 var（grid、
shared_mem、标量实参、pack 字段），其余 var 不属于它，caller 给不给、给多少都归一成最小值（K3 的 `decode` 不读
`span`，`decode_span` 读）：decode 捕在 tokens=1；prefill 不声明 `graph`，
每块按实际长度逐 launch 跑（走图不快，见 manifest.md）。要点：capture
不能用 legacy NULL stream（runtime 已改 `new_stream()`）；cublasLt 可被
捕获（workspace 预分配，算法启发式在捕获时定死，顺带省了每步的 CPU
开销）；`run_captured` 校验 vars 与捕获时一致（var 值烧死在图里）。

**Lanes (2026-11-05).** When a manifest's calls carry `lane` / `after` (manifest.md, Lanes), loading
makes each side lane a non-blocking stream with its own cublasLt handle + workspace and cuBLAS handle +
workspace (of lane 0's sizes, so the heuristics pick the same algorithm and the output stays
byte-identical; two GEMMs side by side never share a workspace), and one event per lane, lane 0
included. Replaying a whole program (eager `enqueue` and graph `capture` take the same path, traced or
not) records, before a call, an event on the stream of each lane in `after` and makes the call's stream
wait on it; the call's launches then go to its own lane's stream with its own lane's BLAS handles.
Eagerly these are concurrent streams; under capture, parallel branches of the graph. A program starts
and ends on lane 0 (verifier), so fetch / mark / the next program / the host stream of `enqueue_after`
are unchanged; collectives are on lane 0 only (verifier) and still go to the compute stream. Running a
range of calls (the harness, `kern test`) stays serial on lane 0 in list order: the list
order is a valid serial order, and the verifier's no-race rule makes it equal to any concurrent one.

**Branches (2026-12-09).** A manifest whose calls run on a flag (manifest.md, Branches) loads a runtime
kernel (`branch.ptx`) and one more stream. Under capture, at a branch the runtime creates a conditional
handle on the capture's graph, launches the kernel that copies the flag into it, adds an IF node with two
bodies after the stream's current dependencies and moves the stream onto it, then captures each arm into
its body on the extra stream (lane 0's BLAS handles' sizes, a workspace of its own). Launch by launch
(eager `enqueue`, the harness's ranges) the host waits for the stream, reads the flag and issues only
the calls it names. Under the tracer, the kernels inside an arm are not keyed to their calls.

Tracing runs the same lanes. Eagerly the tracer tags each call as it is issued. Under capture each
kernel node is keyed to the call that added it by the node's local id, which a kernel record of the
graph exec carries (the low half of CUPTI's graph node id; instantiation keeps local ids), so a
record names its call whatever order the branches ran in.

PDL: capture records **every** incoming edge of a launch with programmatic stream serialization as a
programmatic edge, the one waited for through a cross-stream event included (`cuGraphGetEdges_v2` reads
type 1). Whether a dependent reaches an SM before a predecessor on another lane finishes is the
driver's choice, and GB300 / CUDA 13.0 shows both: when a side lane forks from the graph's root the
join waits for both sides to finish; when it forks from an inner node the join launches early and
waits in `griddepcontrol.wait`. Eagerly the attribute only relaxes the same-stream edge, and an event
wait is a full dependency. Either way the manifest's `pdl` promise holds, so the runtime keeps each
launch's `pdl` as written. A lane replaces a call's same-lane predecessor, which tests that promise: K3.1
D's attention followed the non-PDL absorb; with absorb moved to lane 1 it followed the select, which
releases its dependents at entry, and that exposed its false `pdl` reading `lens` before the wait
(lessons.md 2026-11-05).

The gate is `crates/kern-runtime/examples/lanes.rs` (`tools/kernels-src/lanes.cu`): one program written
on one lane and on two (lane 0 two 500 µs steps, lane 1 two 1 ms steps, a cuBLAS GEMM on each, a PDL
join; a step releases its dependents at once). Every checked run takes a new input and checks the
join's result; the four runs (eager / graph x one lane / two lanes) give byte-identical outputs, and the
two lanes' GEMMs are byte-identical. One GB300 (tray03): serial 3.02 ms, two lanes 2.02 ms (the longest
lane). With `--trace` the same runs go through CUPTI: the laned program stays at 2.02 ms and every one of
its kernels is named by the call that launched it. Negative control: without the join's
`griddepcontrol.wait`, the one-lane program (the join's PDL edge to its predecessor on the same stream)
reads a stale value and the gate fails.

**greedy 采样已下沉 GPU**：`tools/kernels-src/argmax.cu` 两段式行 argmax（64 block
分部归约 + 1 block 收尾；单 block 版 nsys 实测 55.7µs/步——单 SM 读 300KB
只有 5.5GB/s，两段式 5.5µs），平局取最小下标与 CPU 扫描语义一致，折叠成
一个两 launch 的 `argmax` op impl（partial 缓冲是私有 scratch）进
manifest 进 graph；`logits` 降级为 workspace，新增 output `next_token`
i64["tokens"]，每步回读从 300KB 变 8B。input 侧 H2D 走常驻 pinned
staging（pageable 会退化成驱动同步拷贝）。

## 实测（GB300）

输出连贯（"The capital of France is Paris. The capital of Germany is
Berlin. ..."；150 token 长文不劣化，KV 跨页正常），完整 step（含采样回读）
graph 2.7 ms ≈ 377 tok/s、eager ~3.0 ms，两路输出逐 token 一致。对照：
vLLM 0.28 本尊同卡 bs=1（TRITON_ATTN、graph 默认开）2.44 ms/token ≈
409 tok/s——kern ~92%。
**chunked prefill 实测**：709 token prompt 两块（512+197）58–60ms ≈
**12k tok/s**，vs 逐 token 假 prefill 2.18s——TTFT 提升 ~37×；三路交叉
验证（chunk=512 走图 / chunk=1 逐 token / eager）生成逐字节一致，2D 与
3D attention 实例在重叠输入上数值互证。

**nsys 定位（别猜，profile；纯 decode 窗口 + CUPTI 区间求并对账）**：
- GEMM 虽是唯一没从 vLLM 挖的核（nvjet ABI 挖不动，runtime 自己调
  cublasLt），但 heuristic 选出的 nvjet 内核和 vLLM 完全一致、逐核耗时
  持平（128x8 17.1 vs 17.7µs、splitK 7.9 vs 8.6、lm_head GEMV 124 vs
  126µs 已近带宽极限）——GEMM 不是差距。
- 每步 GPU busy：kern 2.25ms < vLLM 2.58ms（我们的 kernel 时间反而短，
  vLLM torch.compile 的 triton 小核并不更快）；差距全在每步边界 GPU
  空转：kern ~174µs vs vLLM ~71µs——我们 sync→8B 回读→4×H2D→graph
  launch 纯串行，vLLM async scheduling 把 host 活藏进 GPU 时间。

## 端到端流程（dump → manifest → run，宿主机裸跑即可，不需要 docker）

```bash
# 1) 挖：CUPTI 注入抓 vLLM（TRITON_ATTN）的全部 cubin + launch ABI 流水
#    （自动建 .venv 装 vLLM；挑张空卡跑，~几分钟）
CUDA_VISIBLE_DEVICES=0 tools/capture_qwen3.sh        # -> dumped-kernels/pid<N>/

# 2) 分析（可选，看切 pass/指针分类/表达式拟合报告）
.venv/bin/python tools/mine_capture.py dumped-kernels/pid<N>/launches.jsonl

# 3) 生成 manifest：真实 ABI + 手写连线，挖矿地址逐项断言证伪
.venv/bin/python tools/gen_qwen3_decode.py dumped-kernels/pid<N>/launches.jsonl
                                                     # -> examples/qwen3-4b.json

# 4) 抽核：按 manifest 钉的 sha256 从 dump 里拷 module、从 target/cubins 拷
#    手写核（registry 缓存 ~/.cache/kern/blobs，tools/kernels/import_handwritten.py 放的），落地 <module>-<sha12>.cubin；目录只增不减
tools/extract_kernels.sh examples/qwen3-4b.json dumped-kernels/pid<N>   # -> kernels/
# 或 `kern kernels`：按 kern.toml 的 [kernels].dumps/.sources 给每个 target 的 manifest 与 reference 落 cubin

# 5) 权重：就是 HF checkpoint 目录，不导出（拼接在 `bind`、派生表在 `load`
#    once program，都由生成器写进 manifest；见 manifest.md「权重」）
ln -s /path/to/hf/snapshots/<rev> weights/Qwen3-4B

# 6) 跑（构建在 kernel-lab 容器里做；binary 宿主机 dlopen CUDA 直接跑）
./target/release/kern run            # 一切来自 kern.toml 的 target；flag 覆盖：
./target/release/kern run \
  --manifest examples/qwen3-4b.json --kernels kernels \
  --weights weights/Qwen3-4B \
  --gpu 3 --capacity 4096 --chunk 512 --prompt "The capital of France is" --steps 320
```

启动输出即配置声明的展示面：manifest 元信息/var/state/buffer 分类统计、
逐 op 逐 launch 的 entry+参数布局+解析到哪个 module（gemm 显示 runtime
built-in）、权重绑定、graph 捕获（436 call → 每步 1 次 graph launch）。
