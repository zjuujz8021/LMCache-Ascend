// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <acl/acl_rt.h>
#include <pybind11/numpy.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/framework/OpCommand.h>

#include <cstdint>
#include <memory>
#include <vector>

namespace lmc {

// The task queue can execute the ACL call after the Python inputs are gone.
// Own only the three descriptor arrays. NativeSourceLifetime holds the KV data.
struct PromptCopyBatch {
  std::vector<void *> dst, src;
  std::vector<size_t> bytes;

  explicit PromptCopyBatch(size_t count) : dst(count), src(count), bytes(count) {}

  void set(size_t i, uintptr_t to, uintptr_t from, size_t size) {
    dst[i] = reinterpret_cast<void *>(to);
    src[i] = reinterpret_cast<void *>(from);
    bytes[i] = size;
  }
};

using PromptMatrix = pybind11::array_t<int64_t, pybind11::array::c_style>;

inline void sdma_prompt_prewarm(const PromptMatrix &host_chunks,
                                const PromptMatrix &layers,
                                const PromptMatrix &runs, size_t chunk_size,
                                size_t k_bytes, size_t pe_bytes) {
  const auto table = host_chunks.unchecked<2>();
  const auto planes = layers.unchecked<2>();
  const auto spans = runs.unchecked<2>();
  TORCH_CHECK(table.shape(0) == planes.shape(0) && planes.shape(1) == 3 &&
                  spans.shape(1) == 4,
              "Invalid prompt prewarm descriptor shape");
  // All arrays are now read-only views owned by the caller until we return.
  pybind11::gil_scoped_release release;
  const size_t count = 2 * planes.shape(0) * spans.shape(0);
  auto batch = std::make_shared<PromptCopyBatch>(count);
  size_t i = 0;
  for (int64_t r = 0; r < spans.shape(0); ++r) {
    const int64_t chunk = spans(r, 0);
    TORCH_CHECK(chunk >= 0 && chunk < table.shape(1),
                "Invalid prompt source chunk");
    const size_t offset = spans(r, 1), slot = spans(r, 2), rows = spans(r, 3);
    const bool last = chunk == table.shape(1) - 1;
    for (int64_t l = 0; l < planes.shape(0); ++l) {
      const uintptr_t base = table(l, chunk);
      // The PE plane starts after the physical K plane, including unused rows.
      const size_t capacity = last ? planes(l, 2) : chunk_size;
      batch->set(i++, planes(l, 0) + slot * k_bytes, base + offset * k_bytes,
                 rows * k_bytes);
      batch->set(i++, planes(l, 1) + slot * pe_bytes,
                 base + capacity * k_bytes + offset * pe_bytes, rows * pe_bytes);
    }
  }

  const auto current = c10_npu::getCurrentNPUStream();
  const auto stream = current.stream(false);
  const int device = current.device_index();
  at_npu::native::OpCommand::RunOpApi("sdma_prompt_prewarm", [=]() -> int {
    aclrtMemcpyBatchAttr attr{};
    attr.srcLoc.type = ACL_MEM_LOCATION_TYPE_HOST;
    attr.dstLoc.type = ACL_MEM_LOCATION_TYPE_DEVICE;
    attr.dstLoc.id = device;
    size_t first = 0, failed = SIZE_MAX;
    // Each destination range is exactly the size of the corresponding copy.
    const auto rc = aclrtMemcpyBatchAsync(
        batch->dst.data(), batch->bytes.data(), batch->src.data(),
        batch->bytes.data(), count, &attr, &first, 1, &failed, stream);
    TORCH_CHECK(rc == ACL_SUCCESS, "Prompt SDMA batch failed, rc=", rc,
                ", copy=", failed);
    return 0;
  });
}

} // namespace lmc
