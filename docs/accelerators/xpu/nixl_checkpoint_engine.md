# NIXL checkpoint engines on XPU-only hosts

Lets `rollout.checkpoint_engine.backend: nixl` (and `sharded_nixl`, below) run on a host that has an Intel XPU and no CUDA, with no change to the user's config.

Code: `verl_hardware_plugin/accelerators/xpu/engines/xpu_nixl_checkpoint_engine.py`, registered from `verl_hardware_plugin/accelerators/xpu/registration.py`.

## When it applies

Only when torch sees an XPU and no CUDA device. A CUDA node keeps verl's own engines, including the trainer node of a CUDA-trainer / XPU-rollout run. `mooncake` has its own module (`mooncake_checkpoint_engine.md`).

## What it does

verl's engine imports `cupy` at module level, defaults its buckets to `device="cuda"` and calls `torch.cuda.synchronize()`. On an XPU-only host the import fails, so `nixl` is not registered at all. The XPU engine registers under the same name and changes only:

| verl behaviour | On an XPU-only host |
|---|---|
| `device="cuda"` (engine default, or set in `engine_kwargs`) | `cpu`: pinned host buckets, registered with NIXL as host memory |
| `device="xpu"` set explicitly | kept; see below |
| module-level `import cupy` | replaced by an empty stand-in module (every attribute lookup raises `AttributeError`), so the import succeeds and introspection of `sys.modules` still works |
| `torch.cuda.synchronize()` | `torch.xpu.synchronize()` |
| `build_topology` with one rollout worker | rollout agents are sliced off first; verl's negative offsets return the whole list when there is a single worker |

Every translation is logged. `VERL_XPU_NIXL_DEVICE=cpu|xpu` overrides the choice.

## Device-memory buckets (`device="xpu"`)

They need NIXL built on a UCX with Level Zero support: UCX `--with-ze`, then NIXL from source. The stock `nixl` wheel is CUDA-only and cannot register XPU memory. Set `UCX_TLS` to include `ze_copy`; the engine sets `UCX_MEMTYPE_CACHE=n` if unset and warns when `UCX_TLS` lacks a `ze` transport. In internal tests this mode failed on the third weight update, so it is opt-in and host-staged buckets are the default.

## `sharded_nixl`

verl's `sharded_nixl` (each trainer rank sends only its own shards; each rollout worker receives only what it loads) imports the `nixl` module, so on an XPU-only host it fails to register for the same `cupy` reason. The same module registers an XPU subclass under `sharded_nixl` once the `cupy` stand-in is in place, and changes only:

| verl behaviour | On an XPU-only host |
|---|---|
| `device="cuda"` (default) or `"xpu"` | `cpu`: host staging. verl allocates device staging only through `cupy`; any other value gets host buffers. `"xpu"` logs a warning. |
| verl's pinned host buckets (`pin_memory=True`) | unpinned. On XPU a pinned tensor is SYCL host USM, and UCX over `rc_mlx5` aborts on the first RDMA WRITE from it (`proto_init.c:292 ... memtype_op=16`, B60 to B60 across nodes). `VERL_XPU_SHARDED_NIXL_PIN=1` keeps pinning. |
| waits for its async device-to-host and host-to-device copies only `if torch.cuda.is_available()` | the wait runs on XPU (`torch.xpu.synchronize`). Without it the trainer can hash and WRITE a bucket that is still being copied, and a rollout worker can hand a slot back while vLLM is still copying out of it. |

The topology and wire protocol are verl's, unchanged.

## Not covered

- Real RDMA between nodes was not measured.
- `mooncake`: the engine selects its transport as `"rdma"` for everything except NPU; there is no XPU path to translate to yet.

## If upstream changes

- **verl's engine becomes device-agnostic.** `register()` checks the verl source for `torch.cuda.synchronize` (and, for `sharded_nixl`, the `torch.cuda.is_available()` gate) and skips the `torch` redirection when it is gone. The `device` translation and the topology slice are then the only active parts; delete the module once verl's default device comes from the platform.
- **A platform transport hook** (verl#8940, RFC verl#8919) would replace the per-engine device handling here.
