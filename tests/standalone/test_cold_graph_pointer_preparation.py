# SPDX-License-Identifier: Apache-2.0
"""Execute the derived cold-load hook with explicit stream/fence collaborators."""

import ast
import os
from collections import deque
from contextlib import closing, contextmanager
from dataclasses import dataclass, field
import logging
from pathlib import Path
import sys
import time
from types import ModuleType, SimpleNamespace as NS

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("enabled", [False, True])
def test_warm_deferral_uses_existing_full_graph_setting(monkeypatch, enabled):
    path = Path(__file__).resolve().parents[2] / (
        "lmcache_ascend/integration/vllm/vllm_v1_adapter.py"
    )
    cls = next(
        n for n in ast.parse(path.read_text(encoding="utf8")).body
        if isinstance(n, ast.ClassDef) and n.name == "LMCacheAscendConnectorV1Impl"
    )
    cls.body = [n for n in cls.body if getattr(n, "name", None) == "__init__"]

    class BeforeBaseInitialization(Exception):
        pass

    class Base:
        def __init__(self, *args, **kwargs):
            assert self._defer_prepared_sparse_setup is enabled
            raise BeforeBaseInitialization

    monkeypatch.setenv("VLLM_ASCEND_SFA_FULL_GRAPH", str(int(enabled)))
    namespace = dict(
        LMCacheConnectorV1Impl=Base, os=os, logger=NS(debug=lambda *a: None)
    )
    module = ast.parse("from __future__ import annotations")
    module.body.append(cls)
    exec(compile(module, str(path), "exec"), namespace)
    with pytest.raises(BeforeBaseInitialization):
        namespace[cls.name](None, None, None)


@pytest.mark.parametrize(
    "enabled,resident,explicit,unbundled",
    [
        (True, False, False, True),
        (False, False, False, True),
        (True, True, False, True),
        (True, False, True, True),
        (True, False, False, False),
    ],
)
def test_derived_preparation_precedes_final_fence(
    monkeypatch,
    enabled,
    resident,
    explicit,
    unbundled,
):
    path = (
        Path(__file__).resolve().parents[2]
        / "lmcache_ascend/integration/vllm/vllm_v1_adapter.py"
    )
    cls = next(
        n
        for n in ast.parse(path.read_text(encoding="utf-8")).body
        if isinstance(n, ast.ClassDef) and n.name == "LMCacheAscendConnectorV1Impl"
    )
    method = next(
        n
        for n in cls.body
        if isinstance(n, ast.FunctionDef)
        and n.name == "_record_dsa_cold_dense_load_readiness"
    )
    cls.body = [method]
    trace = []
    source, stream, owners = object(), object(), (object(),)
    event = object() if explicit else None

    @contextmanager
    def context(value):
        assert value is stream
        trace.append("enter")
        yield
        trace.append("exit")

    def prepare(value, chunk, width):
        assert value is source and chunk == 1024 and width == 1024
        trace.append("prepare")

    class Base:
        def _record_dsa_cold_dense_load_readiness(self, value, readiness, additional):
            assert value is state and readiness is event and additional is owners
            trace.append("fence")

    module = ModuleType("lmcache_ascend.v1.npu_connector.sparse_graph")
    module.prepare_source_pointer_pairs = prepare
    monkeypatch.setitem(sys.modules, module.__name__, module)
    scope = {"LMCacheConnectorV1Impl": Base, "torch": NS(npu=NS(stream=context))}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(path), "exec"), scope)
    adapter = scope[cls.name]()
    adapter._prepare_cold_graph_pointers = enabled
    adapter._lmcache_chunk_size = 1024
    adapter.lmcache_engine = NS(gpu_connector=NS(load_stream=stream))
    key = torch.empty((1, 128, 1, 512), dtype=torch.bfloat16)
    adapter._kvcaches_for_group = lambda group: [(key, key)] if unbundled else [key]
    state = NS(
        prepared_sparse_sources={0: source}, dense_prefix_resident_tokens=int(resident)
    )
    adapter._record_dsa_cold_dense_load_readiness(state, event, owners)
    expected = (
        ["enter", "prepare", "exit", "fence"]
        if enabled and not resident and not explicit and unbundled
        else ["fence"]
    )
    assert trace == expected


@pytest.fixture
def prewarm_methods(monkeypatch):
    monkeypatch.delenv("VLLM_ASCEND_DSA_TTFT_LOG_DIR", raising=False)
    path = Path(__file__).resolve().parents[2] / (
        "lmcache_ascend/integration/vllm/vllm_v1_adapter.py"
    )
    classes = {
        n.name: n
        for n in ast.parse(path.read_text()).body
        if isinstance(n, ast.ClassDef)
    }
    cls = classes["LMCacheAscendConnectorV1Impl"]
    names = {
        "_configure_prompt_prewarm", "_submit_prompt_prewarm", "_log_prompt_prewarm",
        "prewarm_prompt_tail", "prewarm_cold_fixed_prompt",
        "_submit_dsa_cold_compact_load", "_publish_completed_cold_load",
        "build_connector_worker_meta",
    }
    cls.body = [n for n in cls.body if getattr(n, "name", None) in names]

    class Base(NS):
        def _submit_dsa_cold_compact_load(self, request):
            self.submitted.append(request.req_id)

        def _publish_completed_cold_load(self, req_id, entry, state, was_aborted):
            self.submitted.remove(req_id)

    logger = logging.getLogger(__name__)
    scope = dict(
        torch=torch, np=np, closing=closing, logger=logger, logging=logging,
        LMCacheConnectorV1Impl=Base, os=os, KVConnectorRole=NS(WORKER="worker"),
        KVConnectorWorkerMetadata=object, dataclass=dataclass, field=field,
        deque=deque, time=time,
    )
    module = ast.parse("from __future__ import annotations")
    module.body.extend([
        classes["_WorkerTTFTTrace"], classes["LiveSourceWorkerMetadata"],
        classes["CheckpointWorkerMetadata"], cls,
    ])
    exec(compile(module, str(path), "exec"), scope)
    return scope[cls.name]


@pytest.mark.parametrize("enabled", [False, True])
def test_ttft_reports_only_completed_prewarm_intervals(
    monkeypatch, prewarm_methods, enabled
):
    if enabled:
        monkeypatch.setenv("VLLM_ASCEND_DSA_TTFT_LOG_DIR", "/trace")
    monkeypatch.setenv("VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS", "32768")
    monkeypatch.setenv("LMCACHE_ASCEND_PROMPT_PREWARM_SDMA_STREAMS", "0")
    monkeypatch.setenv("LMCACHE_ASCEND_FUSED_PROMPT_PREWARM", "1")
    events, operations = [], []

    class Event:
        ready = False

        def __init__(self, *, enable_timing):
            assert enabled and enable_timing
            events.append(self)

        def record(self):
            operations.append("event")

        def query(self):
            return self.ready

        def elapsed_time(self, end):
            assert end.ready and events.index(end) == events.index(self) + 1
            return 1.5

    def fused_copy(*args, **kwargs):
        operations.append("submit")
        return True

    monkeypatch.setattr(torch, "npu", NS(Event=Event), raising=False)
    monkeypatch.setitem(
        sys.modules, "lmcache_ascend.v1.npu_connector.prompt_prewarm",
        NS(try_fused_prompt_prewarm=fused_copy),
    )
    adapter = prewarm_methods(
        config=NS(pd_role="receiver", decoder_storage_mode="process"),
        lmcache_engine=NS(
            gpu_connector=NS(), metadata=NS(worker_id=3),
            drain_live_source_descriptors=lambda: {},
            drain_remote_fill_terminal_results=lambda: {},
        ),
        _fence_live_source_descriptors=lambda: None,
        _build_prefill_admission_report=lambda: (),
        _log_prompt_prewarm=lambda *args: None,
        submitted=[],
    )
    adapter._configure_prompt_prewarm("worker")
    start_ns = time.monotonic_ns()
    adapter._submit_dsa_cold_compact_load(NS(req_id="a", load_spec=NS()))
    assert adapter.submitted == ["a"]
    for req_id, cold in [("a", True), ("b", False)]:
        adapter._submit_prompt_prewarm(
            req_id, NS(owner_lease=object()), [object()], (1,), (1,), cold=cold
        )
    first = adapter.build_connector_worker_meta()
    adapter._publish_completed_cold_load("a", None, None, False)
    assert not adapter.submitted
    last = adapter.build_connector_worker_meta()
    if not enabled:
        assert first is last is None and operations == ["submit", "submit"]
        return
    assert operations == ["event", "submit", "event"] * 2
    (load,) = first.ttft_timings
    assert load["req_id"] == "a" and load["rank"] == 3
    assert load["event"] == "load_started" and start_ns <= load["ts_ns"]
    (ready,) = last.ttft_timings
    assert ready["req_id"] == "a" and ready["event"] == "load_ready"
    assert ready["ts_ns"] >= load["ts_ns"]
    assert adapter.build_connector_worker_meta() is None
    # Foreground transfer can finish while the earlier cold load is pending.
    for end, req_id, phase in [
        (events[3], "b", "running"), (events[1], "a", "cold_load")
    ]:
        end.ready = True
        (result,) = adapter.build_connector_worker_meta().ttft_timings
        assert result["rank"] == 3 and result["req_id"] == req_id
        assert result["phase"] == phase and result["prewarm_ms"] == 1.5
        assert result["event"] == "prewarm" and load["ts_ns"] <= result["ts_ns"]
    assert adapter.build_connector_worker_meta() is None


@pytest.mark.parametrize("overlap", [0, 1])
@pytest.mark.parametrize("fused,streams", [(0, 0), (1, 0), (1, 4), (0, 4)])
def test_overlap_switch_is_independent_of_backend(
    monkeypatch, prewarm_methods, overlap, fused, streams
):
    monkeypatch.setenv("VLLM_ASCEND_DSA_RESIDENT_PROMPT_TOKENS", "16384")
    monkeypatch.setenv("LMCACHE_ASCEND_FUSED_PROMPT_PREWARM", str(fused))
    monkeypatch.setenv("LMCACHE_ASCEND_PROMPT_PREWARM_SDMA_STREAMS", str(streams))
    monkeypatch.setenv("LMCACHE_ASCEND_OVERLAP_PROMPT_PREWARM", str(overlap))
    monkeypatch.setitem(
        sys.modules, "lmcache_ascend.v1.npu_connector.prompt_prewarm",
        NS(SdmaPromptPrewarm=lambda count: NS(streams=count)),
    )
    for role in ("worker", "scheduler"):
        adapter = prewarm_methods(
            config=NS(pd_role="receiver", decoder_storage_mode="process"),
            _fixed_prompt_geometry=(32, 34, 16384),
        )
        adapter._configure_prompt_prewarm(role)
        assert adapter._overlap_fixed_prompt_prewarm == bool(overlap)
        assert adapter._fuse_fixed_prompt_prewarm == bool(fused)
        sdma = adapter._cold_prompt_sdma if overlap else adapter._prompt_sdma
        expected = streams if role == "worker" and fused else 0
        assert getattr(sdma, "streams", 0) == expected


@pytest.mark.parametrize("process_source", [False, True])
@pytest.mark.parametrize(
    "mode", ["disabled", "unsupported", "fused", "sdma", "submit_error"]
)
@pytest.mark.parametrize("input_kind", ["tuple", "buffer", "plan"])
def test_prompt_tail_uses_global_rows_and_existing_slots_in_every_layer(
    monkeypatch, caplog, process_source, mode, input_kind, prewarm_methods
):
    waits = []
    stream = NS(synchronize=lambda: waits.append("fence"))
    monkeypatch.setattr(torch, "npu", NS(current_stream=lambda: stream), raising=False)
    cache = torch.full((2, 8), -1)
    cpu_rows = torch.arange(24).view(2, 12)
    source = NS(
        layers=cpu_rows, total_tokens=12,
        owner_lease=object() if process_source else None,
    )
    state = NS(
        shared_request_active=True, dense_prefix_resident_tokens=0, token_count=12
    )

    def copy_rows(**kwargs):
        assert kwargs["prepared_sparse_source"] is source and kwargs["kv_group"] == 0
        for cpu_layer, hbm_layer in zip(cpu_rows, kwargs["kvcaches"], strict=True):
            selected, _, slots = yield
            assert waits == ["source_ready"] and slots is kwargs["slot_mapping"]
            hbm_layer[slots] = cpu_layer[selected]
        yield

    submissions = []
    batch = NS(streams=2) if mode in ("sdma", "submit_error") else None

    def fused_copy(
        connector, prepared, destinations, positions, slots, *,
        fixed_plan=None, sdma=None,
    ):
        assert waits == ["source_ready"] and prepared is source
        assert sdma is (batch if process_source else None)
        if input_kind == "plan":
            assert fixed_plan is plan and positions == slots == ()
            positions, slots = (8, 11), (2, 5)
        if mode == "unsupported":
            return False
        submissions.append("fused")
        if mode == "submit_error":
            raise RuntimeError("submission failed")
        destinations[:, list(slots)] = cpu_rows[:, list(positions)]
        return True

    monkeypatch.setitem(sys.modules, "lmcache_ascend.v1.npu_connector.prompt_prewarm",
                        NS(try_fused_prompt_prewarm=fused_copy))
    engine = NS(
        is_healthy=lambda: True,
        gpu_connector=NS(
            batched_to_gpu_head_token_wise=copy_rows,
            checkpoint_plane_widths=lambda _: (1,),
        ),
        metadata=NS(worker_id=2),
        _shared_cpu_dtype_for_kv_group=lambda _: torch.int64,
    )
    adapter = prewarm_methods(
        config=NS(pd_role="receiver"), device="cpu", lmcache_engine=engine,
        _fuse_fixed_prompt_prewarm=mode != "disabled",
        _prompt_sdma=batch, _cold_prompt_sdma=None,
        _is_dsa_two_groups=lambda: True, _worker_retrieve_state={"req": state},
        _prepared_sparse_source=lambda *_: source, _kvcaches_for_group=lambda _: cache,
        _consume_dsa_cold_dense_load_readiness=lambda _: waits.append("source_ready"),
    )
    warm = prewarm_methods.prewarm_prompt_tail
    assert not warm(adapter, "req", (8, 12), (2, 5))  # Partially unavailable.
    assert not waits
    positions, slots = (8, 11), (2, 5)
    if input_kind == "buffer":
        positions = memoryview(np.asarray(positions, dtype=np.int64))
        slots = memoryview(np.asarray(slots, dtype=np.int64))
    kwargs = {}
    if input_kind == "plan":
        def token_rows():
            assert mode in ("disabled", "unsupported")
            return (8, 11), (2, 5)

        plan = NS(num_rows=2, ranges=NS(head_end=0, tail_end=13), token_rows=token_rows)
        assert not warm(adapter, "req", fixed_plan=plan)
        assert not waits
        plan.ranges.tail_end = 12
        positions, slots = (), ()
        kwargs["fixed_plan"] = plan
    if mode == "submit_error":
        with pytest.raises(RuntimeError, match="submission failed"):
            warm(adapter, "req", positions, slots, **kwargs)
        assert not cache.ne(-1).any()
        assert submissions == ["fused"]
        assert waits == (["source_ready"] if process_source else ["source_ready", "fence"])
        return
    with caplog.at_level(logging.INFO):
        assert warm(adapter, "req", positions, slots, **kwargs)
    assert submissions == (["fused"] if mode in ("fused", "sdma") else [])
    expected_mode = "fused" if submissions else "layerwise"
    if mode == "sdma" and process_source:
        expected_mode = "sdma streams=2"
    assert f"mode={expected_mode}" in caplog.text
    assert cache.tolist() == [
        [-1, -1, 8, -1, -1, 11, -1, -1], [-1, -1, 20, -1, -1, 23, -1, -1]
    ]
    assert waits == (["source_ready"] if process_source else ["source_ready", "fence"])
    assert "req_id=req rank=2 rows=2 layers=2 h2d_bytes=32" in caplog.text
    state.dense_prefix_resident_tokens = 12
    assert not warm(adapter, "req", (8, 11), (2, 5))


@pytest.mark.parametrize("world,rank", [(None, 0), (4, 0), (4, 3)])
@pytest.mark.parametrize("change", [None, "pages", "frontier"])
@pytest.mark.parametrize("mode", ["fused", "sdma", "layerwise", "unsupported"])
def test_fixed_prompt_load_stream_handoff(
    monkeypatch, prewarm_methods, world, rank, change, mode
):
    copies = []
    stream = object()
    current = ["forward"]
    caches = [object() for _ in range(4)]
    source = NS(total_tokens=20001, owner_lease=object(), layers=range(4))
    sdma_worker = NS(streams=4) if mode == "sdma" else None
    logged = []
    state = NS(shared_request_active=True, dense_prefix_resident_tokens=0, token_count=20001)
    request = NS(
        req_id="r", token_ids=range(20001), dsa_nonresident_frontier=20000,
        dsa_fixed_prompt_block_ids=(21, 22, 37, 38),
    )

    @contextmanager
    def use_stream(active):
        assert active is stream
        current.append(active)
        yield
        current.pop()

    def planner(length, frontier, window, block, size, owner, pages, first, *, max_rows):
        assert (length, frontier, window, block) == (20001, 20000, 512, 128)
        assert (size, owner, first) == (world or 1, rank, 4096)
        assert max_rows == (None if world else 15904)
        assert pages.tolist() == list(request.dsa_fixed_prompt_block_ids)
        return NS(num_rows=128, ranges=NS(head_end=0, tail_end=frontier), block_ids=pages,
                  token_rows=lambda: (range(128), range(128)))

    def submit(connector, prepared, dest, positions, slots, *, fixed_plan, sdma=None):
        assert prepared is source and dest is caches
        assert mode != "layerwise"
        if mode == "unsupported":
            return False
        if current[-1] is stream:
            assert sdma is sdma_worker
        elif mode == "sdma":
            assert sdma is not sdma_worker and sdma.streams == 4
        copies.append(current[-1])
        return True

    def layerwise(**kwargs):
        assert mode in ("layerwise", "unsupported")
        for _ in source.layers:
            selected, _, slots = yield
            assert selected.numel() == slots.numel() == 128
        copies.append(current[-1])
        yield

    monkeypatch.setattr(torch, "npu", NS(stream=use_stream), raising=False)
    monkeypatch.setitem(
        sys.modules, "vllm_ascend.distributed.kv_transfer.sparse_offload.resident_sorted_cache",
        NS(plan_fixed_prompt=planner),
    )
    monkeypatch.setitem(sys.modules, "lmcache_ascend.v1.npu_connector.prompt_prewarm",
                        NS(try_fused_prompt_prewarm=submit, SdmaPromptPrewarm=lambda n: NS(streams=n)))
    waits = []
    adapter = prewarm_methods(
        _fixed_prompt_geometry=(32, 4, 512), _block_size=128,
        _dsa_dcp_size=world, _fixed_prompt_rank=rank, _prompt_sdma=None,
        _cold_prompt_sdma=sdma_worker, _fuse_fixed_prompt_prewarm=mode != "layerwise",
        _log_prompt_prewarm=lambda *a: logged.append(a[-1]), device="cpu",
        config=NS(pd_role="receiver"), _is_dsa_two_groups=lambda: True,
        lmcache_engine=NS(gpu_connector=NS(load_stream=stream, batched_to_gpu_head_token_wise=layerwise),
                          is_healthy=lambda: True),
        _worker_retrieve_state={"r": state}, _prepared_sparse_source=lambda *_: source,
        _kvcaches_for_group=lambda _: caches, _consume_dsa_cold_dense_load_readiness=waits.append,
    )
    state.cold_fixed_prompt_plan = adapter.prewarm_cold_fixed_prompt(request, source, caches)
    assert copies == [stream] and not waits
    expected_mode = {"unsupported": "layerwise", "sdma": "sdma streams=4"}.get(mode, mode)
    assert logged == [expected_mode + " phase=cold_load"]
    actual = NS(
        num_rows=128, ranges=NS(head_end=0, tail_end=19999 if change == "frontier" else 20000),
        block_ids=np.asarray(request.dsa_fixed_prompt_block_ids),
        token_rows=lambda: (range(128), range(128)),
    )
    if change == "pages":
        actual.block_ids[0] = 44
    assert adapter.prewarm_prompt_tail("r", fixed_plan=actual)
    assert copies == ([stream, "forward"] if change else [stream])
    assert waits == [state] and state.cold_fixed_prompt_plan is None
