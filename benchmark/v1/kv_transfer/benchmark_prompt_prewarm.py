# SPDX-License-Identifier: Apache-2.0
"""Compare fixed-prompt AIV and batched H2D on one idle decode NPU.

Run from LMCache-Ascend with matching vLLM-Ascend and LMCache imports.
The benchmark measures host submission and time until a same-stream reader
can proceed. It excludes model execution, the proxy, and the P node.
Use the fastest ready time as a candidate for the D worker setting
LMCACHE_ASCEND_PROMPT_PREWARM_SDMA_STREAMS, then compare service TTFT and TPOT.
"""

import argparse
import ctypes
from time import perf_counter_ns
from types import SimpleNamespace as NS
import uuid

import numpy as np
import torch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--prompt-len", type=int, default=200000)
    parser.add_argument("--window", type=int, default=16384)
    parser.add_argument("--dcp", type=int, default=4)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--layers", type=int, default=79)
    parser.add_argument(
        "--streams",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="0 selects fused AIV. SDMA stream counts include the current stream.",
    )
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()
    if not 0 <= args.rank < args.dcp:
        parser.error("Use 0 <= rank < dcp")

    import torch_npu  # noqa: F401
    from lmcache_ascend import c_ops
    from lmcache_ascend.v1.npu_connector.prompt_prewarm import (
        SdmaPromptPrewarm,
        try_fused_prompt_prewarm,
    )
    from lmcache.v1.rpc.storage_import import source_pointer_table
    from lmcache.v1.rpc.storage_lifetime import NativeSourceLifetime
    from lmcache.v1.shared_cpu_cache import LocalLeaseHandle
    from vllm.v1.core.dsa_shared_pool import dsa_dcp_reserved_blocks
    from vllm_ascend.distributed.kv_transfer.sparse_offload import resident_sorted_cache

    device = torch.device("npu", args.device)
    torch.npu.set_device(device)
    current = torch.npu.current_stream()
    page, chunk, layers = 128, 1024, args.layers
    end = args.prompt_len - 1
    scratch, pages = dsa_dcp_reserved_blocks(32, page, args.dcp, 2, args.window)
    first_slot = scratch * page
    blocks = np.random.default_rng(1).permutation(pages)
    plan = resident_sorted_cache.plan_fixed_prompt(
        args.prompt_len,
        end,
        args.window,
        page,
        args.dcp,
        args.rank,
        blocks,
        first_slot,
        max_rows=end - first_slot if args.dcp == 1 else None,
    )
    if not plan.num_rows:
        parser.error("No fixed rows on this rank")
    runs = plan.copy_runs(chunk, pages * page)
    # Only touched chunks need storage. Keep the full production pointer-table
    # dimensions, with the remaining entries pointing at the first packet.
    used = np.unique(runs[:, 0])
    packet = chunk * (512 + 64) * 2
    offsets = np.zeros((end + chunk - 1) // chunk, dtype="<u8")
    offsets[used] = np.arange(len(used)) * layers * packet
    capacity = len(used) * layers * packet
    manifest = NS(
        chunk_starts=range(len(offsets)),
        page_offsets=offsets.tobytes(),
        page_chunk_indices=b"",
        geometry_ids=bytes(len(offsets) * 4),
        geometries=[NS(layer_starts=tuple(i * packet for i in range(layers)))],
    )
    planes = [
        torch.empty((layers, pages, page, 1, w), dtype=torch.bfloat16, device=device)
        for w in (512, 64)
    ]
    caches = list(zip(*planes, strict=True))
    modes = [(n, SdmaPromptPrewarm(n) if n else None) for n in args.streams]
    print(
        f"rank={args.rank}/{args.dcp} layers={layers} rows={plan.num_rows} "
        f"runs={len(runs)} copies={2 * len(runs) * layers} "
        f"payload_MiB={plan.num_rows * layers * 1152 / 2**20:.2f} "
        f"shared_MiB={capacity / 2**20:.2f}",
        flush=True,
    )
    name = f"/lmc_prewarm_{uuid.uuid4().hex}"
    host = c_ops.alloc_shm_pinned_ptr(capacity, name)
    try:
        ctypes.memset(host, 0x3F, capacity)
        mapping = NS(ptr=host)
        ptrs = source_pointer_table(manifest, c_ops.get_device_ptr(host), layers)
        rows = (chunk,) * len(offsets)
        source = NS(
            layers=[NS(chunk_ptrs_npu=t) for t in ptrs.to(device).unbind()],
            owner_lease=LocalLeaseHandle(
                lease_id=name, mapping=mapping, retire=lambda *_: None
            ),
            binding_token=object(),
            validated_chunk_size=chunk,
            chunk_token_counts=(*rows[:-1], (end - 1) % chunk + 1),
            physical_chunk_token_counts=(rows,) * layers,
        )
        lifetime = NativeSourceLifetime(torch.npu.Event, print)
        connector = NS(
            _group_layouts={
                0: NS(kv_device=device, prompt_prewarm_row_bytes=(1024, 128))
            },
            _sealed_sparse_destination_layout=NS(kvcaches_ref=caches),
            compact_source_importer=NS(
                mapping=mapping, source_manifest=lambda _: manifest
            ),
            native_source_lifetime=lifetime,
        )
        timings = {n: [] for n in args.streams}
        _, slots = plan.token_rows()
        expected = torch.zeros(pages * page, dtype=torch.int16)
        expected[torch.as_tensor(np.asarray(slots))] = 0x3F3F
        current.synchronize()
        for i in range(args.warmup + args.iters):
            for n, sdma in modes:
                if i == 0:
                    for plane in planes:
                        plane.zero_()
                    current.synchronize()
                start = perf_counter_ns()
                submitted = try_fused_prompt_prewarm(
                    connector, source, caches, (), (), fixed_plan=plan, sdma=sdma
                )
                queued = perf_counter_ns()
                current.synchronize()  # Benchmark boundary only.
                ready = perf_counter_ns()
                if not submitted:
                    raise RuntimeError("Fixed-prompt transfer was skipped")
                if i == 0:
                    for plane in planes:
                        actual = plane[..., 0, 0].reshape(layers, -1).cpu()
                        torch.testing.assert_close(
                            actual.view(torch.int16), expected.expand(layers, -1)
                        )
                if i >= args.warmup:
                    timings[n].append((queued - start, ready - start))
        for n, samples in timings.items():
            p50, p95 = np.percentile(samples, [50, 95], axis=0) / 1e6
            print(
                f"mode={'sdma' if n else 'aiv'} streams={n or 1} "
                f"submit_p50_ms={p50[0]:.3f} ready_p50_ms={p50[1]:.3f} "
                f"ready_p95_ms={p95[1]:.3f}"
            )
        lifetime.close()
        source.owner_lease.release("never_imported")
    finally:
        torch.npu.synchronize()
        c_ops.free_shm_pinned_ptr(host, capacity, name)


if __name__ == "__main__":
    main()
