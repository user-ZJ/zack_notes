# SGLang HiCache 详解

> 本文档基于 `python/sglang/srt/mem_cache/hiradix_cache.py`、`python/sglang/srt/managers/cache_controller.py`、`python/sglang/srt/mem_cache/memory_pool_host.py`、`python/sglang/srt/mem_cache/hicache_storage.py` 等源码，以及仓库内的官方设计文档 `docs/advanced_features/hicache_design.md`，详细介绍 SGLang 的**分层 KV 缓存（Hierarchical Cache，HiCache）**。
>
> 前置阅读：`SGLang_RadixAttention详解.md`（HiCache 是 RadixAttention 的扩展）。

---

## 一、HiCache 是什么

RadixAttention 把请求间共享的前缀 KV cache 留在 **GPU 显存**里复用，省掉重复的 prefill。它的瓶颈是容量：显存放不下时只能按 LRU 淘汰，淘汰掉的前缀下次还得重算。

HiCache 借鉴 CPU 的三级缓存，把 KV cache 的存放位置扩展成三层：

| 层级 | 介质 | 归属 | 特点 |
| --- | --- | --- | --- |
| **L1** | GPU 显存 | 每个实例私有 | 最快，容量最小，可直接参与计算 |
| **L2** | 主机内存（pinned） | 每个实例私有 | 容量默认是 L1 的 2 倍，需拷回 GPU 才能用 |
| **L3** | 外部存储（Mooncake / 3FS / NIXL / 文件等） | 集群内所有实例共享 | 容量最大，可跨实例复用 |

带来的变化有两点：

1. **淘汰不等于丢失**：L1 淘汰的 KV 如果在 L2 有备份，下次命中时从 L2 拷回 GPU 即可，不用重新 prefill。
2. **跨实例共享**：写进 L3 的 KV 可以被集群里其他 SGLang 实例取用。

L3 是可选的。只开 `--enable-hierarchical-cache` 时是 L1+L2 两层；再指定 `--hicache-storage-backend` 才有 L3。

---

## 二、整体架构与代码组织

```mermaid
graph TD
    SCH[Scheduler<br/>调度线程]

    subgraph HiRadixCache
        TREE[HiRadixTree<br/>元数据：每个节点记录 KV 在哪一层]
    end

    subgraph HiCacheController
        WS[write_stream<br/>L1 → L2]
        LS[load_stream<br/>L2 → L1，逐层]
        PT[prefetch 线程<br/>L3 → L2]
        BT[backup 线程<br/>L2 → L3]
    end

    L1[(L1: GPU KV Pool)]
    L2[(L2: Host KV Pool<br/>pinned memory)]
    L3[(L3: HiCacheStorage<br/>Mooncake / 3FS / NIXL / file ...)]

    SCH -->|match / insert / evict| TREE
    TREE --> WS
    TREE --> LS
    TREE --> PT
    TREE --> BT
    WS --- L1
    WS --- L2
    LS --- L1
    LS --- L2
    PT --- L2
    PT --- L3
    BT --- L2
    BT --- L3

    style TREE fill:#e1f5ff
    style L3 fill:#fff3cd
```

三个核心角色：

| 组件 | 文件 | 职责 |
| --- | --- | --- |
| `HiRadixCache` | `mem_cache/hiradix_cache.py` | 继承 `RadixCache`，维护 HiRadixTree 元数据；决定何时写回、加载、预取、淘汰 |
| `HiCacheController` | `managers/cache_controller.py` | 真正搬数据：L1↔L2 用独立 CUDA stream，L2↔L3 用后台线程 |
| `HostKVCache` 及子类 | `mem_cache/memory_pool_host.py` | L2 主机内存池（`MHATokenToKVPoolHost` / `MLATokenToKVPoolHost` 等） |
| `HiCacheStorage` | `mem_cache/hicache_storage.py` | L3 后端的统一抽象接口 |
| `StorageBackendFactory` | `mem_cache/storage/backend_factory.py` | 按名字创建 L3 后端，支持动态加载 |

缓存实现的选择在 `mem_cache/registry.py`：开启 HiCache 后，普通模型用 `HiRadixCache`；带 SWA / Mamba 的混合模型走 `UnifiedRadixCache.init_hicache()`。`HiRadixCache` 支持 MHA、MLA、DSA 三类 KV 池，其他类型会直接报错。

---

## 三、HiRadixTree：节点记录"KV 在哪一层"

HiCache 没有另起一棵树，而是给 RadixTree 的 `TreeNode` 加了几个字段（定义在 `mem_cache/radix_cache.py`）：

```python
class TreeNode:
    self.value: Optional[torch.Tensor] = None        # L1：GPU KV 池里的索引
    self.host_value: Optional[torch.Tensor] = None   # L2：主机 KV 池里的索引
    self.hash_value: Optional[List[str]] = None      # 每个 page 的哈希，用作 L3 的 key
    self.hit_count = 0                               # 命中次数，决定是否写回 L2
    self.host_ref_counter = 0                        # L2 保护计数（有存储操作引用时 >0）

    @property
    def evicted(self):      # 不在 GPU 上
        return self.value is None

    @property
    def backuped(self):     # 在主机内存上有备份
        return self.host_value is not None
```

`value` 和 `host_value` 的组合决定了一个节点的状态：

| `value`（L1） | `host_value`（L2） | 状态 | 含义 |
| --- | --- | --- | --- |
| 有 | 无 | 仅 L1 | 刚算出来，还没备份 |
| 有 | 有 | L1 + L2 | 已备份，可以安全地从 GPU 淘汰 |
| 无 | 有 | 仅 L2 | 已从 GPU 淘汰，命中时需要 load back |
| 无 | 无 | 不存在 | 节点会被从树上删除 |

两点需要注意：

- **L3 不在树上记账**。树只精确记录本地两层的地址；L3 里有没有某段 KV，是访问时拿 page 哈希实时去后端查的。这样避免了和共享存储持续同步元数据。
- **两套保护机制**。`lock_ref` 保护节点不被从 GPU 淘汰（与 RadixAttention 相同）；`host_ref_counter` 通过 `protect_host()` / `release_host()` 保护 L2 数据在预取或备份进行期间不被淘汰。

### Page 哈希：L3 的 key

L3 以 **page** 为单位存取，每个 page 的 key 是一个链式 SHA-256（`mem_cache/utils.py`）：

```python
def get_hash_str(token_ids: List[int], prior_hash: Optional[str] = None) -> str:
    hasher = hashlib.sha256()
    if prior_hash:
        hasher.update(bytes.fromhex(prior_hash))
    for t in token_ids:
        hasher.update(t.to_bytes(4, byteorder="little", signed=False))
    return hasher.hexdigest()
```

每个 page 的哈希都把前一个 page 的哈希当作输入，所以它标识的是"从开头到这个 page 的整个前缀"。两个请求只有前缀完全相同，page key 才相同，这正是 KV cache 可复用的条件。

---

## 四、L2：主机内存池

### 4.1 容量

`HostKVCache.__init__` 里的计算逻辑：

```python
if host_size > 0:
    self.size = int(host_size * 1e9 // self.size_per_token)   # --hicache-size（GB）
else:
    self.size = int(device_pool.size * host_to_device_ratio)  # --hicache-ratio
self.page_num = self.size // self.page_size + 1
self.size = self.page_num * self.page_size                    # 向上对齐到 page

assert self.size > device_pool.size
```

- `--hicache-size`（GB，1GB = 1e9 字节）优先于 `--hicache-ratio`（默认 2.0）。
- **L2 必须比 L1 大**，否则断言失败。
- 启动时会检查可用主机内存，并预留 10 GiB（`HICACHE_HOST_MEMORY_RESERVE_BYTES`），不够直接报错。
- 容量是**每个 rank 各一份**。`--hicache-size 30` 配 8 个 rank，总共占 240 GB。
- CUDA 上通过 `cudaHostRegister` 把这块内存注册为 pinned memory，保证 CPU↔GPU 拷贝的速度和正确性。

### 4.2 内存布局

GPU 上的 KV 是按层组织的（layer first），因为计算本来就是逐层进行。但 L3 按 page 存取，如果 L2 也按层组织，一个 page 的数据就散落在各层 buffer 里，没法作为一整块交给存储后端。所以 L2 提供了几种布局（以 MHA 为例，`MHATokenToKVPoolHost.init_kv_buffer`）：

| 布局 | 张量维度 | 特点 |
| --- | --- | --- |
| `layer_first` | `(2, layer, token, head, dim)` | 与 GPU 一致，L1↔L2 最直接；但一个 page 的数据不连续 |
| `page_first` | `(2, token, layer, head, dim)` | 同一 page 的数据连续，可零拷贝交给 L3；L2→GPU 要按 token 粒度搬 |
| `page_first_direct` | `(2, page, layer, page_size, head, dim)` | page 内再按层聚合，L2→GPU 可以按"page-层"粒度批量搬 |
| `page_head` | `(2, page, head, page_size, layer, dim)` | 按 head 聚合，用于异构 TP 之间共享 L3（见 10.3） |

（MLA 的 host 池没有 K/V 之分，没有开头的 `2`；Ascend 另有 `page_first_kv_split`。）

### 4.3 布局与 I/O 后端的搭配

`--hicache-io-backend` 指定 L1↔L2 的拷贝方式：`kernel`（GPU 辅助的 I/O kernel，默认）、`direct`（普通 CUDA 内存拷贝）、`kernel_ascend`。

不是所有组合都合法，`ServerArgs._handle_hicache()` 会自动修正并打 warning：

| 你的配置 | 自动改成 |
| --- | --- |
| `page_first_direct` + `kernel` | I/O 后端改为 `direct` |
| `page_first` + `direct` | 布局改为 `page_first_direct` |
| `mooncake` + `layer_first` + `direct` | 布局改为 `page_first_direct` |
| `mooncake` + `layer_first` + `kernel` | 布局改为 `page_first` |

默认值是 `page_first` + `kernel`。

---

## 五、一条请求在 HiCache 里的全流程

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler
    participant T as HiRadixCache
    participant C as HiCacheController
    participant L3 as L3 存储

    Note over S: 请求入队
    S->>T: match_prefix（L1 + L2 本地匹配）
    S->>T: prefetch_from_storage（未命中的部分）
    T->>C: 预分配 L2 空间，入 prefetch 队列
    C->>L3: batch_exists 查命中 → 逐批读入 L2

    Note over S: 组 prefill batch
    S->>T: check_prefetch_progress
    T-->>S: 未完成则本轮跳过该请求
    T->>T: 把取回的 page 作为"仅 L2"节点插入树
    S->>T: match_prefix（此时包含 L3 取回的部分）
    S->>T: init_load_back（L2 命中部分）
    T->>C: 分配 GPU 索引，入 load 队列
    S->>C: ready_to_load_host_cache → 逐层 L2→L1

    Note over S: 前向计算，第 N 层计算与第 N+1 层加载重叠
    S->>T: insert（新算出的 KV 入树）
    T->>C: write（L1→L2 备份）
    C-->>T: 拷贝完成 ack
    T->>C: write_storage（L2→L3）
    C->>L3: batch_set
```

下面分 L1↔L2 和 L2↔L3 两部分展开。

---

## 六、L1 ↔ L2

### 6.1 本地匹配

`HiRadixCache.match_prefix` 沿树匹配后，返回的前缀分成两段：前一段在 GPU 上，后一段只在主机内存上。

```python
host_hit_length = 0
last_host_node = last_node
while last_node.evicted:                 # 末尾连续的"仅 L2"节点
    host_hit_length += len(last_node.host_value)
    last_node = last_node.parent
while not last_host_node.backuped:
    last_host_node = last_host_node.parent

return MatchResult(
    device_indices=value,                # L1 命中部分的 GPU 索引
    last_device_node=last_node,
    last_host_node=last_host_node,
    host_hit_length=host_hit_length,     # L2 命中的 token 数
)
```

这一步只走树、不拷数据，很快。

### 6.2 写回：L1 → L2

何时把 GPU 上的 KV 备份到主机内存，由 `--hicache-write-policy` 决定：

| 策略 | 触发时机 | 适用 |
| --- | --- | --- |
| `write_through`（默认） | 节点第 1 次被访问就备份（新节点插入时立即备份） | 带宽充足，追求最高命中率 |
| `write_through_selective` | 命中次数达到 2 才备份 | 只备份热数据，减少 I/O |
| `write_back` | 节点要被从 GPU 淘汰时才备份 | 存储紧张，尽量少写 |

前两种由命中计数驱动：

```python
self.write_through_threshold = 1 if write_policy == "write_through" else 2

def _inc_hit_count(self, node, chunked=False):
    if self.cache_controller.write_policy == "write_back" or chunked:
        return
    node.hit_count += 1
    if not node.backuped and node.hit_count >= self.write_through_threshold:
        self.write_backup(node)
```

chunked prefill 的中间块不计入命中次数，避免一个长请求把自己刚创建的节点反复计数。

`write_backup` 有三个细节：

1. **备份必须从根开始连续**。父节点还没备份时，子节点不备份（`write_back` 策略除外），保证 L2 里的内容始终是一段完整前缀。
2. **L2 满了先淘汰再重试**。分配主机索引失败时调用 `evict_host()` 腾空间。
3. **拷贝期间锁住节点**。备份是异步的，发起后对节点 `inc_lock_ref`，防止数据还没拷完就被从 GPU 淘汰。

拷贝本身在独立的 `write_stream` 上执行（`HiCacheController.start_writing`），不阻塞计算流。调度线程之后在 `writing_check()` 里轮询完成事件，确认后解锁节点；如果开了 L3，这时接着发起 L2→L3 的备份。

### 6.3 加载：L2 → L1

请求命中了"仅 L2"的节点时，调度器在 `PrefillAdder.add_one_req` 里调用 `init_load_back`，最终进入 `HiRadixCache.load_back`：

- **整段加载，要么全要要么不要**：收集从命中节点向上所有已淘汰的节点，一次性加载。
- **太短不值得加载**：少于 `load_back_threshold`（10 个 token）直接跳过，当作未命中重算。
- **GPU 空间不够先淘汰**：分配 GPU 索引失败时调用 `evict()` 再试一次，仍失败则放弃加载。

`load_back` 只是分配索引并登记到加载队列，真正的拷贝在 batch 组好之后由 `ready_to_load_host_cache()` → `start_loading()` 触发。

### 6.4 逐层加载与计算重叠

这是 HiCache 隐藏加载延迟的关键。`start_loading` 在独立的 `load_stream` 上**逐层**拷贝，每拷完一层就记录一个 CUDA event：

```python
with device_module.stream(self.load_stream):
    for i in range(self.layer_num):
        self.mem_pool_host.load_to_device_per_layer(
            self.mem_pool_device, host_indices, device_indices, i, self.io_backend
        )
        producer_event.complete(i)      # 第 i 层加载完成
```

而前向计算在取某一层的 KV buffer 时，会先等这一层的 event（`mem_cache/memory_pool.py`）：

```python
def get_key_buffer(self, layer_id: int):
    if self.layer_transfer_counter is not None:
        self.layer_transfer_counter.wait_until(layer_id - self.start_layer)
    return self._get_key_buffer(layer_id)
```

效果是：计算第 N 层时，第 N+1 层的 KV 正在另一个 stream 上加载。只要加载速度跟得上计算，加载耗时就被计算时间盖住了。`LayerDoneCounter` 准备了 3 组 event 轮换使用，以配合调度器的 overlap 模式。

### 6.5 淘汰

HiCache 有两级淘汰。

**GPU 淘汰**（`HiRadixCache.evict`）按节点状态分三种处理：

| 节点状态 | 处理 |
| --- | --- |
| 已备份 | 只释放 GPU 索引，`value = None`，节点留在树上变成"仅 L2" |
| 未备份，策略是 `write_back` | 先备份到 L2（阻塞等待完成），再释放 GPU 索引 |
| 未备份，其他策略 | 直接释放并从树上删除节点 |

**主机内存淘汰**（`HiRadixCache.evict_host`）只针对"仅 L2"且无人引用的叶子：节点必须已从 GPU 淘汰、`lock_ref == 0`、`host_ref_counter == 0`、没有已备份的子节点。淘汰后节点从树上删除。

两级淘汰用的是同一个淘汰策略，由 `--radix-eviction-policy` 指定（`lru` / `lfu` / `slru` / `priority`，默认 `lru`）。

---

## 七、L2 ↔ L3

L3 的读写都在后台线程里做，调度线程只负责发起和收尾。

### 7.1 预取：L3 → L2

**发起**。请求入队时（`Scheduler._add_request_to_queue` → `_prefetch_kvcache`），先做一次本地匹配，本地没命中的那段 token 交给 `prefetch_from_storage`。发起前有三道门槛：

- 对齐到 page 后的长度不少于 `prefetch_threshold`（默认 256 token）；
- 没有被限流：正在预取的 token 总数不超过 `0.8 × (L2 容量 − L1 容量)`；
- 能在 L2 预分配到空间（不够先 `evict_host`，再不够就按可用空间缩短；缩短后低于阈值则放弃）。

**查询与读取**。`prefetch_thread_func` 取出操作后分两步：

1. `_storage_hit_query`：计算各 page 的链式哈希，按每批 128 个 page（`STORAGE_BATCH_SIZE`）调用 `batch_exists`，得到 L3 上**连续命中**的 page 数。命中不足阈值则撤销预取、归还预分配的内存。
2. 命中足够则交给辅助 I/O 线程 `prefetch_io_aux_func`，逐批把 page 读进 L2。

**收尾**。调度器组 prefill batch 时对每个候选请求调用 `check_prefetch_progress`。预取没结束的请求**本轮被跳过**，留在等待队列里：

```python
if self.enable_hicache_storage:
    prefetch_done = self.tree_cache.check_prefetch_progress(req.rid)
    if not prefetch_done:
        continue      # 跳过仍在预取的请求
```

预取结束后，已取回的 page 通过 `_insert_helper_host` 作为"仅 L2"节点插入树。随后请求重新做前缀匹配，这些 page 就成了 L2 命中，走第六节的 load back 流程进 GPU。

### 7.2 预取何时停止

等多久由 `--hicache-storage-prefetch-policy` 决定（`can_terminate_prefetch`）：

| 策略 | 行为 | 适用 |
| --- | --- | --- |
| `best_effort` | 不等，轮到这个请求时取到多少用多少 | 对延迟极敏感 |
| `wait_complete` | 必须等全部取完 | 追求最高命中率 |
| `timeout`（默认） | 取完或超时即停 | 生产环境推荐，便于满足 SLO |

`timeout` 策略的超时时间随要取的 token 数线性增长，并有上限：

$$
\text{timeout} = \min\left(\text{max},\ \text{base} + \text{per\_ki\_token} \times \frac{\text{num\_tokens}}{1024}\right)
$$

默认值（`PrefetchTimeoutConfig`）：`base = 2.0` 秒，`per_ki_token = 0.1` 秒，`max = 30.0` 秒。这三个值以及 `prefetch_threshold` 都通过 `--hicache-storage-backend-extra-config` 配置：

```bash
--hicache-storage-backend-extra-config \
  '{"prefetch_threshold": 512, "prefetch_timeout_base": 0.5, "prefetch_timeout_per_ki_token": 0.25, "prefetch_timeout_max": 10}'
```

### 7.3 备份：L2 → L3

L1→L2 的拷贝确认完成后，`_finish_write_through_ack` 调用 `write_backup_storage`，把操作放进备份队列，由 `backup_thread_func` 逐批写入 L3。写入期间节点受 `protect_host()` 保护，写完后调度线程在 `drain_storage_control_queues` 里解除保护。

所以数据是**逐级下沉**的：先到 L2，L2 落稳了才写 L3。L3 后端通常会跳过已存在的 key，因此只有集群里还没有的数据才真正产生写入。

**MLA 的去重**。MHA 模型在多 TP 下每个 rank 只持有一个 token 的 `1/tp_size` 的 KV，各 rank 都要写。MLA 模型各 rank 的 KV 完全相同，所以只让 rank 0 写：

```python
self.backup_skip = self.storage_config.is_mla_model and self.storage_config.tp_rank != 0
```

### 7.4 零拷贝

`hf3fs`、`mooncake`、`eic`、`nixl`、`simm` 这几个后端（以及声明了 `interface_v1` 的动态后端）走零拷贝路径：直接把 L2 的索引传给后端的 `batch_get_v1` / `batch_set_v1`，由后端按地址读写主机内存，不经过中间 buffer。其余后端走通用路径，逐 page 取出数据再交给 `batch_get` / `batch_set`。

零拷贝要求一个 page 的数据在内存里连续，这就是 4.2 节 `page_first` 系列布局存在的原因。

---

## 八、多 rank 同步

多卡并行（TP 等）时，每个 rank 有自己的 HiRadixTree 和缓存池，它们必须保持一致，否则各 rank 对"前缀命中了多长"的判断不同，前向就会出错。HiCache 的做法是：凡是结果可能因 rank 而异的地方，都用 `all_reduce` 取一致的值。

| 位置 | 同步的量 | 操作 |
| --- | --- | --- |
| `writing_check` / `loading_check` | 已完成的写回 / 加载操作数 | `MIN` |
| `prefetch_thread_func` | L3 命中的 token 数 | `MIN` |
| `check_prefetch_progress` | 实际取回的 token 数 | `MIN` |
| `can_terminate_prefetch` | 是否可以终止 | `MAX`（任一 rank 已终止则全部终止） |
| `drain_storage_control_queues` | 三个控制队列的长度 | `MIN` |

取 `MIN` 的含义是"以最慢的 rank 为准"：只有所有 rank 都拿到的那部分 KV 才算命中。

预取线程里的同步使用专门创建的 gloo 进程组（`_create_prefetch_sync_groups`），与计算路径上的集合通信隔离。流水线并行（PP）下，由第一个 PP rank 做完 TP 内的归约后，再逐级传给后面的 PP rank（`_pp_sync`）。

---

## 九、L3 存储后端

### 9.1 统一接口

所有后端继承 `HiCacheStorage`，最基本的是三个方法：

```python
class HiCacheStorage(ABC):
    def get(self, key, target_location=None, target_sizes=None) -> torch.Tensor | None: ...
    def set(self, key, value=None, target_location=None, target_sizes=None) -> bool: ...
    def exists(self, key) -> bool: ...
```

在此之上有三代批量接口：

| 接口 | 用途 |
| --- | --- |
| `batch_get` / `batch_set` / `batch_exists` | 通用路径，传递数据本身 |
| `batch_get_v1` / `batch_set_v1` | 零拷贝路径，传递 L2 索引 |
| `batch_get_v2` / `batch_set_v2` / `batch_exists_v2` | 多池路径，用 `PoolTransfer` 描述 KV 之外的附属池（Mamba 状态、SWA、DSA indexer、draft KV 等） |

`batch_exists` 返回的是**从头开始连续存在**的 key 数量，对应"最长可用前缀"的语义。

### 9.2 内置后端

`StorageBackendFactory` 注册了以下后端，都是首次使用时才 import：

| 名称 | 实现类 | 说明 |
| --- | --- | --- |
| `file` | `HiCacheFile` | 每个 page 一个 `.bin` 文件，带 LRU 磁盘淘汰；用于演示和单机测试 |
| `mooncake` | `MooncakeStore` | RDMA、多网卡、零拷贝的分布式内存池 |
| `hf3fs` | `HiCacheHF3FS` | DeepSeek 3FS 分布式文件系统 |
| `nixl` | `HiCacheNixl` | 统一 API，可接 3FS、GDS、S3 兼容对象存储等插件 |
| `aibrix` | `AibrixKVCacheStorage` | AIBrix KVCache 卸载框架 |
| `eic` | `EICStorage` | EIC 存储 |
| `simm` | `HiCacheSiMM` | SiMM 存储 |
| `dynamic` | 自定义 | 运行时按模块路径加载 |

`file` 后端的目录默认是 `/tmp/hicache`，可用环境变量 `SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR` 修改。它会给 key 加上模型名后缀；非 MLA 模型还会加上 `tp_rank` 和 `tp_size`，因为各 rank 存的内容不同。

另外，`--enable-lmcache` 启用的 LMCache 是 HiCache 的**替代方案**（`LMCRadixCache`），两者不是叠加关系。

### 9.3 接入自定义后端

实现 `HiCacheStorage` 的子类后，有两种接入方式。

一是在 `backend_factory.py` 里注册：

```python
StorageBackendFactory.register_backend(
    "my_backend", "my_pkg.my_module", "MyHiCacheStorage"
)
```

二是用 `dynamic` 后端，不改仓库代码：

```bash
python3 -m sglang.launch_server \
  --model-path your-model \
  --enable-hierarchical-cache \
  --hicache-storage-backend dynamic \
  --hicache-storage-backend-extra-config \
    '{"backend_name": "my_backend", "module_path": "my_pkg.my_module", "class_name": "MyHiCacheStorage", "interface_v1": 1}'
```

`interface_v1` 设为 1 表示后端实现了 `batch_get_v1` / `batch_set_v1`，走零拷贝路径。调度、同步、线程管理都由 `HiCacheController` 负责，后端只需要实现存取。

---

## 十、进阶功能

### 10.1 运行时挂载 / 卸载 L3

L3 后端可以在服务运行中切换，无需重启：

```bash
# 查询
curl -s http://127.0.0.1:30000/hicache/storage-backend

# 挂载
curl -s -X PUT http://127.0.0.1:30000/hicache/storage-backend \
  -H 'Content-Type: application/json' \
  -d '{
    "hicache_storage_backend": "mooncake",
    "hicache_storage_backend_extra_config_json": "{\"master_server_address\":\"127.0.0.1:50051\",\"protocol\":\"tcp\"}",
    "hicache_storage_prefetch_policy": "timeout"
  }'

# 卸载
curl -s -X DELETE http://127.0.0.1:30000/hicache/storage-backend

# 清空后端数据（后端需实现 clear）
curl -s -X POST http://127.0.0.1:30000/hicache/storage-backend/clear
```

约束：

- **必须空闲**：没有运行中和排队中的请求，否则返回 HTTP 400 且不改动任何状态。
- **卸载不删数据**：只是停止预取/备份线程、不再使用该后端，远端存储里的数据保留。
- **已挂载时不能直接换后端**：需先卸载。对同一后端重复挂载会被视为成功，并更新预取策略和写策略。
- **布局约束仍然生效**：例如 Mooncake 不支持 `layer_first`，L2 的布局是启动时定的，不满足则挂载失败。
- **多 DP 没有自动回滚**：`dp_size > 1` 时请求会发给所有 DP rank，全部成功才算成功；部分失败时建议立即卸载、修正配置后重试。

进程退出时会自动尝试卸载（`atexit` 注册了 `shutdown`）。

### 10.2 与 PD 分离配合

HiCache 可以和 PD 分离同时使用，有两种配置：

1. **只在 Prefill 节点开 HiCache**：Prefill 实例之间通过 L3 共享 KV，适合共享 system prompt 的场景。
2. **Decode 节点同时开异步卸载**：Decode 节点加 `--disaggregation-decode-enable-offload-kvcache`，把 decode 产生的 KV 也写进 L3，Prefill 节点在多轮对话的下一轮就能复用。

第二种要求该参数只用在 decode 侧，且必须配置了 `--hicache-storage-backend`，否则启动报错。

### 10.3 异构 TP 共享 L3

不同部署使用不同 TP 大小（比如 `tp=4` 和 `tp=8`）时，MHA 模型各 rank 持有的 head 划分不同，默认无法共享 L3。解决办法是把 `tp_lcm_size` 设为所有 TP 大小的最小公倍数：

```bash
--hicache-storage-backend-extra-config '{"tp_lcm_size": 8}'
```

配合 Mooncake 和 `page_head` 布局，HiCache 会按 `tp_lcm_size` 切分 head 分片，使不同 TP 的部署生成相同的 key。TP 大小都相同时不需要这个选项。

---

## 十一、参数速查

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--enable-hierarchical-cache` | 关 | 开启 HiCache |
| `--hicache-ratio` | `2.0` | L2 容量 / L1 容量，必须使 L2 大于 L1 |
| `--hicache-size` | `0` | L2 容量（GB，每 rank），非 0 时覆盖 ratio |
| `--hicache-write-policy` | `write_through` | `write_through` / `write_through_selective` / `write_back` |
| `--hicache-io-backend` | `kernel` | `kernel` / `direct` / `kernel_ascend` |
| `--hicache-mem-layout` | `page_first` | `layer_first` / `page_first` / `page_first_direct` / `page_first_kv_split` / `page_head` |
| `--hicache-storage-backend` | 无 | `file` / `mooncake` / `hf3fs` / `nixl` / `aibrix` / `eic` / `simm` / `dynamic` |
| `--hicache-storage-prefetch-policy` | `timeout` | `best_effort` / `wait_complete` / `timeout` |
| `--hicache-storage-backend-extra-config` | 无 | JSON 字符串，或 `@文件路径`（JSON / YAML / TOML） |
| `--page-size` | — | 每 page 的 token 数，也是 L3 存取的粒度 |

`extra-config` 里由 HiCache 自己消费的键（其余原样传给后端）：

| 键 | 默认值 | 说明 |
| --- | --- | --- |
| `prefetch_threshold` | `256` | 触发预取的最少 token 数 |
| `prefetch_timeout_base` | `2.0` | 超时基数（秒） |
| `prefetch_timeout_per_ki_token` | `0.1` | 每 1024 token 的超时增量（秒） |
| `prefetch_timeout_max` | `30.0` | 超时上限（秒） |
| `hicache_storage_pass_prefix_keys` | `false` | 是否把前缀的 page key 一并传给后端 |
| `tp_lcm_size` | 无 | 异构 TP 共享时的最小公倍数 |

限制：

- 与 `--disable-radix-cache` 互斥，同时指定会报错。
- 扩散语言模型（dLLM）推理下 HiCache 会被自动关闭。

关于 `--page-size`：page 越大，元数据开销越小、L3 的 I/O 效率越高；但只有整 page 匹配才算命中，前缀多样的负载命中率会下降。官方示例普遍用 `--page-size 64`。

---

## 十二、典型配置

**L1 + L2**（不接外部存储）：

```bash
python3 -m sglang.launch_server \
  --model-path /path/to/model \
  --enable-hierarchical-cache \
  --hicache-ratio 2
```

**L1 + L2 + 文件后端**（单机验证 L3 流程）：

```bash
SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR=/data/hicache \
python3 -m sglang.launch_server \
  --model-path /path/to/model \
  --page-size 64 \
  --enable-hierarchical-cache \
  --hicache-storage-backend file
```

**L1 + L2 + Mooncake**（集群共享）：

```bash
export MOONCAKE_TE_META_DATA_SERVER="http://127.0.0.1:8080/metadata"
export MOONCAKE_MASTER=127.0.0.1:50051
export MOONCAKE_PROTOCOL="rdma"
export MOONCAKE_GLOBAL_SEGMENT_SIZE=816043786240

python3 -m sglang.launch_server \
  --model-path $MODEL_PATH \
  --tp 8 \
  --page-size 64 \
  --enable-hierarchical-cache \
  --hicache-ratio 2 \
  --hicache-mem-layout page_first_direct \
  --hicache-io-backend direct \
  --hicache-storage-backend mooncake \
  --hicache-write-policy write_through \
  --hicache-storage-prefetch-policy timeout
```

（Mooncake 的部署细节见 `python/sglang/srt/mem_cache/storage/mooncake_store/README.md`。）

### 观测命中情况

每个请求的缓存命中会按层拆开统计（`managers/schedule_batch.py`）：

| 字段 | 含义 |
| --- | --- |
| `cached_tokens_device` | 直接在 GPU 上命中的 token 数（L1） |
| `cached_tokens_host` | 从主机内存加载的 token 数（L2） |
| `cached_tokens_storage` | 从外部存储取回的 token 数（L3） |

启动时加 `--enable-cache-report`，OpenAI 接口的响应会在 `usage.prompt_tokens_details` 里返回缓存命中的 token 数；加 `--enable-metrics` 后，L3 的预取和备份 token 数会通过 `StorageMetricsCollector` 上报。

---

## 十三、总结

1. **三层结构**：L1（GPU）和 L2（主机内存）是实例私有的，L3（外部存储）是集群共享的。L3 可选。
2. **元数据**：HiRadixTree 就是给 RadixTree 节点加了 `host_value`，用 `value` / `host_value` 的有无表示 KV 在哪一层。L3 不在树上记账，访问时用链式 page 哈希实时查询。
3. **三个基本操作**：本地匹配（只走树）、预取（L3→L2，后台线程）、写回（L1→L2→L3，逐级下沉）。
4. **不阻塞计算**：L1↔L2 用独立 CUDA stream，加载按层进行并与前向计算重叠；L2↔L3 用后台线程。
5. **多 rank 一致**：所有因 rank 而异的结果都用 `all_reduce(MIN)` 对齐，以最慢的 rank 为准。
6. **布局服务于 I/O**：`page_first` 系列让一个 page 的数据在内存中连续，从而能零拷贝交给 L3。

### 关键文件速查

| 文件 | 职责 |
| --- | --- |
| `srt/mem_cache/hiradix_cache.py` | `HiRadixCache`：树的匹配、插入、两级淘汰、写回/加载/预取的发起与收尾 |
| `srt/managers/cache_controller.py` | `HiCacheController`：L1↔L2 的 stream 拷贝、L2↔L3 的后台线程、`LayerDoneCounter` |
| `srt/mem_cache/memory_pool_host.py` | L2 主机内存池、各种布局、与 GPU 池之间的拷贝函数 |
| `srt/mem_cache/hicache_storage.py` | `HiCacheStorage` 抽象接口、`HiCacheFile`、`PrefetchTimeoutConfig` |
| `srt/mem_cache/storage/backend_factory.py` | L3 后端注册与动态加载 |
| `srt/mem_cache/storage/*/` | 各 L3 后端实现（mooncake_store、hf3fs、nixl、aibrix_kvcache、eic、simm、lmcache） |
| `srt/mem_cache/radix_cache.py` | `TreeNode` 上的 HiCache 字段（`host_value`、`hash_value` 等） |
| `srt/mem_cache/registry.py` | 根据配置选择 `HiRadixCache` / `UnifiedRadixCache` |
| `srt/mem_cache/utils.py` | `get_hash_str` 等 page 哈希计算 |
| `srt/managers/scheduler.py` | `_prefetch_kvcache`、`check_hicache_events`、挂载/卸载的空闲检查 |
| `srt/managers/schedule_policy.py` | `PrefillAdder.add_one_req` 中的 `init_load_back` |
| `srt/server_args.py` | 全部 `--hicache-*` 参数及 `_handle_hicache` 兼容性修正 |
| `docs/advanced_features/hicache_design.md` | 官方设计文档 |
| `docs/advanced_features/hicache_best_practices.md` | 官方最佳实践与部署示例 |
| `docs/advanced_features/hicache_storage_runtime_attach_detach.md` | 运行时挂载/卸载说明 |
