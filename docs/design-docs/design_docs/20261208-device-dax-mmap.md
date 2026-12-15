# MEP: Device DAX backing for sealed data and vector indexes

- **Created:** 2026-12-08
- **Author(s):** @SangJun-Pae
- **Status:** Draft
- **Component:** QueryNode, Storage, Knowhere
- **Related Issues:** #53874

## Summary

Use a Device DAX character device as disposable backing for selected sealed raw
column groups and vector indexes. Existing mmap settings select the data; one
process-local arena manages the device and shares its capacity across collections,
segments, raw chunks and index images. DAX is disabled by default.

The feature changes loading and backing ownership. It preserves raw chunk layouts,
index serialization, query algorithms and remote storage as the recovery source.

## Support matrix

| Area | Device DAX support | Conditions or existing behavior |
|---|---|---|
| Runtime | Linux QueryNode and standalone | One exclusively assigned device per process; standalone components share that process's arena. StreamingNode does not open DAX through shared initialization. |
| Sealed raw data | Storage V3 ordinary manifest column groups with effective mmap enabled | Includes ordinary scalar/vector groups and External collections using this path. Existing raw types, including nullable fields, ARRAY and JSON, retain their chunk layout. |
| Other raw paths | No DAX backing | Storage V1/V2 raw data, growing segments, Vortex and default-value chunks retain their existing backing. |
| Persisted vector indexes | Ordinary non-nullable Faiss HNSW, IVF_FLAT, IVF_SQ8 and IVF_PQ | Effective index mmap must be enabled. HNSW requires index engine version 6 or later. Data types and structures are restricted as described below. |
| FLAT | Ordinary collections use the raw path | DataCoord skips persisted FLAT index builds. Use raw vector mmap for ordinary FLAT collections. The native loader also supports serialized FLAT artifacts. |
| Other vector indexes or structures | Existing file mmap or normal loader | Includes old hnswlib HNSW, other index types, nullable indexes, embedding lists, partitioned HNSW and refine structures. Selection happens before DAX allocation. |
| Scalar/text indexes and statistics | No DAX backing | Scalar indexes, Tantivy, JSON key statistics and other paths outside the supported set retain their existing backing. |

### Vector index requirements

All of the following must hold for a persisted vector index to use DAX:

- Type: `HNSW` (Faiss, version >= 6), `IVF_FLAT`, `IVF_SQ8`, `IVF_PQ`, or a
  serialized `FLAT` artifact.
- Vector data type: float32, float16, bfloat16 or int8.
- Metric: `L2`, `IP` or `COSINE`.
- Structure: ordinary, non-nullable vectors, without embedding-list, validity,
  refine or partitioned-index structures.
- Artifact: one logical engine entry in a supported serialized format. That
  entry may be assembled from multiple remote slices.

Binary and sparse vector indexes are outside this support set. The nullable
restriction applies to indexes, not to ordinary raw column groups.

Index loading uses existing V1/V2 logical index artifacts, including artifacts
attached to Storage V3 segments. The Storage V3 requirement for raw data does
not restrict the segment storage version for supported indexes. No packed V3
vector index format is introduced.

Known legacy IVF, refine and partitioned HNSW formats use the existing file
loader. Truncated, unknown or mismatched headers on an otherwise eligible image
are errors; they do not trigger fallback. The native adapter and Milvus loader
must agree on the supported serialized headers.

## Main constraints

| Constraint | Behavior |
|---|---|
| Startup configuration | DAX enablement and device path are startup-only. Changing either requires a process restart. |
| Eviction | `queryNode.segcore.tieredStorage.evictionEnabled` must be `false`. Startup rejects DAX with eviction enabled. |
| Warmup and lazy loading | Actual DAX loads complete synchronous warmup before publication, overriding `async`, `disable` and raw preload hints. Remote reads may still use asynchronous I/O. |
| Device ownership | One process owns one device. Concurrent processes need separate devices; no multi-device or cross-process allocator is provided. |
| Capacity | Raw chunks and indexes share one reservation counter. Each allocation checks remaining capacity and a contiguous free range under the same lock. There is no combined segment/collection DAX reservation before loading starts. |
| Failure after DAX selection | Capacity, I/O, corruption and cancellation errors fail the load attempt. They never switch the selected load to files or DRAM. |
| Retry | Existing higher-level retries remain. Persistent capacity shortage can leave an accepted collection load in `Loading`. |
| DRAM and disk | Loading buffers and native metadata still use DRAM. Existing conservative disk admission can reject a load even when DAX has enough capacity. |
| Persistence | DAX contents are disposable. Restart creates an empty arena and reloads data from existing storage. |

Raw mmap and index mmap are independent: an index can use DAX while raw mmap is
disabled, and raw data can use DAX while index mmap is disabled. Selecting DAX
does not move every allocation made by an index out of DRAM.

## Configuration and deployment

Example enabling both raw and supported vector index backing:

```yaml
queryNode:
  mmap:
    dax:
      enabled: true
      devicePath: /dev/dax0.0
    scalarField: true
    vectorField: true
    vectorIndex: true
  segcore:
    tieredStorage:
      evictionEnabled: false
```

`queryNode.mmap.dax.enabled` defaults to `false`; `devicePath` defaults to empty
and must be an absolute path when enabled. Existing field, collection and index
mmap overrides retain their precedence. In particular, explicit per-index
`mmap.enabled=false` prevents that index from using DAX even when
`queryNode.mmap.vectorIndex=true`. No new API or wire field is required.

Deployment requires:

- An exclusively assigned, disposable Device DAX device accessible for reading
  and writing by the runtime UID. Milvus does not provision or resize devices.
- `/sys/dev/char/<major>:<minor>` with readable `size` and `align`, and a
  `subsystem` link resolving to `/sys/bus/dax`.
- A writable `/run/milvus/dax` directory. Containers exposing the same device
  must bind-mount the same host directory at this path. Provision it for the
  runtime UID before startup and recreate it after host reboot.

Milvus creates missing lock directories when permitted and lock files with mode
`0600`. Existing lock files must be accessible to the runtime UID. Invalid
configuration, inaccessible devices/sysfs, mapping errors or lock failures
prevent startup. DAX-disabled processes do not access the lock directory.

## Shared arena and ownership

Only QueryNode startup opens DAX, after shared segcore initialization and before
segment loads. `MmapManager` publishes one immutable `DaxArena` for the process.
Initialization and arena access use the same native mutex.

`DaxArena` validates the character device through sysfs, acquires a nonblocking
advisory lock at `/run/milvus/dax/<major>:<minor>.lock`, and maps the full device
read/write. Cleanup never unlinks the device or lock file. There is no alternate
lock directory; other programs must honor device assignment because an advisory
lock cannot exclude arbitrary mmap users.

The full device capacity is the allocation limit, without a configurable cap.
Mapping it neither populates nor zeroes the entire device. The mapped arena size
is therefore not a measure of allocated or resident data.

The first-fit allocator reserves 4 KiB aligned contiguous ranges, including
padding, under one mutex. Concurrent raw/index allocations update the same
counter, so neither can reserve space already held by the other. Integer
overflow, insufficient capacity or fragmentation fails the allocation before
writing into its range. Adjacent free ranges coalesce on release, and releasing
an allocation requires no new allocator metadata. An empty allocation reserves
one page.

Each allocation retains the arena, mapping and ownership lock. Space becomes
reusable only when the last owner releases it. Old query readers can therefore
retain DAX capacity after unload or during replacement; capacity planning must
allow old and new generations to overlap. Individual allocations never unmap
subranges or unlink backing files.

## Loading paths

### Raw column groups

The existing raw loader selects ordinary mmap column groups and supplies the
arena to `ManifestGroupTranslator`. `create_group_chunk` keeps the existing
sizing and layout, reserves a range, and writes through `DaxChunkTarget`.
Remote reads, Arrow normalization and query operators retain their contracts.

Every field chunk in a group shares a `ChunkMmapGuard` retaining the allocation.
Actual DAX groups use synchronous warmup regardless of global, collection or
field warmup settings and eager-load/preload hints. This also applies during
reopen. Vortex and other paths outside this scope keep their existing behavior.

### Vector indexes

1. `VectorMemLoader` selects backing from effective mmap, type, data type,
   version, metric and entry/sidecar inventory. For eligible candidates it reads
   the four-byte decoded logical header before reserving DAX space. Prefix
   reads follow slice order; raw objects use bounded ranges and encoded objects
   admit a complete decode unit.
2. For a supported image, inspect its decoded length and reserve one contiguous
   DAX range. `FileSource::ReadEntryToMemoryAsync` assembles the image directly
   into that range with existing decoding, cancellation and read admission.
   No local index staging file or additional assembled heap image is created.
3. Deserialize a `BinarySet` alias using Knowhere's explicit
   `LoadOptions::borrow_index_data` option. Ordinary deserialization keeps its
   copying behavior.
4. Complete synchronous cache warmup and publish through the existing sealed
   Index/Reader machinery. `KnowhereEngine::backing_owner` retains the range;
   the native handle is destroyed before its backing owner. Readers and deferred
   iterators retain the exact engine generation they use.

DAX-capable type/version candidates bypass lazy sealed Index entry creation to
inspect the artifact before publication. If inspection selects file backing,
the Index entry is already created but the engine-cache warmup policy remains
configured. Types known to be outside the DAX set retain lazy entry creation.
Only actual DAX selections force synchronous engine warmup and disable eviction.

### Knowhere adapter

The patch in `internal/core/thirdparty/knowhere/patches/borrowed-index-data.patch`
adds borrowed serialized input to the pinned Knowhere and vendored Faiss source.
CMake applies it idempotently and rejects an incompatible source tree. Knowhere
and Milvus must be rebuilt together. Once the dependency change is upstream,
advance the Knowhere revision and remove the patch and its CMake application.

FLAT and Faiss HNSW use bounded `ZeroCopyIOReader` views. IVF borrows inverted-list
payloads, including inline cosine norms, while keeping metadata and quantizers
in DRAM as the file-mmap loader does. Borrowed lists are not unmapped by native
destructors. Bounds checks protect view/list ranges, and parser owners unwind
before their backing is released.

Knowhere receives no DAX device or Milvus allocator. Its caller must keep the
borrowed bytes immutable and alive through native index and iterator destruction.
This contract supports sealed loading, not index build or `Add`.

## Failure and resource accounting

| Condition | Result and cleanup |
|---|---|
| Valid index type/structure outside DAX support | Select the existing file mmap or normal loader before any DAX reservation, even when the arena is full. |
| Exhaustion, fragmentation or allocation-size overflow | Fail with `InsufficientResource`. Allocation diagnostics include requested/aligned bytes, reserved/total/available bytes and the largest free range. Overflow is rejected before alignment. |
| Invalid image header or decoded target length | Fail with `DataFormatBroken`. Header validation precedes allocation; later read failures drain writes and release unpublished backing. |
| Native parser error | Propagate the existing Knowhere error mapping; not every parser error is classified as corrupt data. Supported native objects unwind before image release. |
| Native allocation failure | Preserve `malloc_error` to `MemAllocateFailed` mapping. Release unpublished native objects and DAX backing. |
| Cancellation | Drain issued reads/writes and check cancellation again before publication. Native parsing itself is not interruptible, so cleanup may wait for it to return. |

A failed new-segment load releases partial data from that attempt. Already loaded
segments and readers retain their allocations. Existing QueryView/coordinator
retries remain active; a failure of one load attempt does not guarantee a terminal
API failure. Persistent shortage can repeat loading work until requirements are
released or sufficient capacity becomes available. There is no DAX eviction,
allocator capacity wait or fallback allocation after DAX selection.

Resource admission remains distinct from native capacity protection:

- QueryNode excludes only confirmed DAX raw mmap bytes from disk estimates and
  in-flight disk reservations. These estimates do not reserve DAX capacity.
- External V3 data keeps the temporary raw memory budget when stored fields may
  use DAX, even with warmup disabled. External disk estimates remain unchanged
  because per-group sizes are unavailable.
- Index DRAM/disk estimates remain conservative. Read/decode buffers, quantizers
  and native metadata still consume DRAM; an unsliced encoded entry can
  temporarily occupy its full size there.
- Cache DISK/`file_bytes` accounting and QueryCoord prechecks remain unchanged.
  Disk admission may reject a load that would fit in DAX. Existing disk metrics
  are not dedicated DAX allocation metrics.

## Compatibility and recovery

DAX is opt-in and disabled by default. Persisted formats, manifests, remote keys,
SDKs, collection properties, WAL and CDC messages are unchanged. Each cluster
chooses its own disposable backing; device paths and allocation offsets are not
replicated.

Restart discards the in-memory allocation map and reloads from existing storage;
DAX contents are not reused. No persistent allocator, recovery superblock or PMDK
dependency is introduced. A replacement process cannot acquire the device while
the previous owner retains its lock. Overlapping processes need separate devices;
rolling device handoff is unsupported. Rollback consists of stopping the process,
disabling DAX and reloading with the existing backing paths.

## Testing

| Repository tests | Coverage |
|---|---|
| `DaxArenaTest.cpp`, `DaxChunkTargetTest.cpp` | Alignment, overflow, capacity diagnostics, fragmentation/coalescing, concurrent reservations, bounds and last-owner release. |
| `ManifestGroupTranslatorTest.cpp` | Raw chunk layout, synchronous warmup and failure cleanup through both remote I/O transports. |
| `DaxVectorIndexTest.cpp` | Supported type/data-type/metric combinations, borrowed addresses, read-only backing, mmap/warmup settings, reader/iterator lifetime, capacity failures and file selection for unsupported structures. |
| `LegacyIndexFileIOTest.cpp` | Ordered slices, decoded lengths, bounded prefixes, encrypted decoding, cancellation and read failures. |
| Go tests in `initcore`, `loadresource`, QueryNode `segments` and `paramtable` | Startup configuration and raw resource admission, including External estimates. |
| Existing vector family, sealed loader, cache and ownership tests | File mmap and ordinary memory paths. |

After building the native test targets, use the normal native runtime environment:

```bash
cmake_build/unittest/index_tests --gtest_filter='DaxVectorIndex.*:Dense/DaxVectorIndexTest.*:DaxPartitionedIndexTest.*'
cmake_build/unittest/all_tests --gtest_filter='LegacyIndexFileIOTest.*:DaxArena.*:DaxChunkTarget.*:ManifestGroupTranslator/ManifestGroupTranslatorTest.*'
```

Go tests require `-tags dynamic,test -gcflags="all=-N -l"`. Hardware tests
`DaxArenaDevice` and `DaxVectorIndex.RealDeviceLoadSearchAndRelease` opt in through
`MILVUS_TEST_DAX_DEVICE`. They write to the specified device, which must be
exclusively assigned and disposable. Leave the variable unset to skip them.
Anonymous-arena tests do not validate sysfs, device mapping or service recovery.

Service verification should separately exercise release/reload, capacity failure
and recovery, and continued queries against already loaded segments. Unit coverage
does not establish complete corrupt-image fuzzing, sanitizer coverage, service-level
OOM handling, concurrent segment reopen behavior or performance improvements.

## Out of scope and follow-ups

- Dedicated DAX metrics, cluster admission/placement and per-node capacity advertisement.
- Multi-device allocation, cross-process sharing, NUMA placement controls and eviction.
- DAX adapters for additional vector engines, scalar/text indexes, Vortex and statistics.
- External group sizing and complete separation of DRAM, file and DAX accounting.
- Persistent DAX recovery, rolling device handoff and hot-unplug/fault recovery.

## References

- [DAX-backed mmap proposal, #53874](https://github.com/milvus-io/milvus/issues/53874)
- [Storage path and ownership contract](../../agent_guides/storage/path_contract.md)
- [Collection load resource model](qviews/collection_load_info.md)
- [Vector index contracts](../../../internal/core/src/index/vector/README.md)
- [Knowhere patch](../../../internal/core/thirdparty/knowhere/patches/README.md)
