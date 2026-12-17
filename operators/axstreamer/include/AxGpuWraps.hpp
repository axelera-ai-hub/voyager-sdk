// Copyright Axelera AI, 2026
// The GPU handles that wrap one block of host memory, kept by whatever owns
// that memory.
#pragma once

#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace ax_utils
{

//  A Vulkan import of a host allocation refers to that memory in place, and
//  must be released before the memory is freed. Making one costs about 60 us
//  inside the next vkQueueSubmit on Intel, so an import made per dispatch caps
//  a Vulkan operator well below its OpenCL twin.
//
//  So the handle is kept by the owner of the memory rather than by the operator
//  that uses it, because only the owner knows when the memory goes: a buffer
//  handed to an operator again reuses its handle, and the owner releases its
//  handles before it frees its memory. runtime2's Ax2::GpuWraps is the same,
//  plus its AXELERA_CL_BUFFER_CACHE=0 switch and the forget() and clear() its
//  host buffer pool needs; there is no switch here.
class GpuWraps
{
  public:
  //  The handle for `backend` and `tag`, made by `make` the first time that
  //  pair is asked for. One handle per backend: a new tag's replaces the old,
  //  so memory bound at many sizes keeps one import, not one per size.
  //  A null from `make` is handed back without being kept, for a backend that
  //  can bind this memory only by copying it. The lock spans `make`, so two
  //  threads asking for one key cannot each make a handle.
  std::shared_ptr<void> get(const void *backend, uint64_t tag,
      const std::function<std::shared_ptr<void>()> &make)
  {
    std::lock_guard<std::mutex> guard(mutex_);
    auto entry = std::find_if(entries_.begin(), entries_.end(),
        [&](const Entry &e) { return e.backend == backend; });
    if (entry != entries_.end() && entry->tag == tag)
      return entry->handle;
    auto handle = make();
    if (handle && entry != entries_.end())
      *entry = Entry{ backend, tag, handle };
    else if (handle)
      entries_.push_back(Entry{ backend, tag, handle });
    return handle;
  }

  //  How many handles this memory is kept under, one per backend.
  std::size_t size()
  {
    std::lock_guard<std::mutex> guard(mutex_);
    return entries_.size();
  }

  private:
  struct Entry {
    const void *backend;
    uint64_t tag;
    std::shared_ptr<void> handle;
  };

  std::mutex mutex_;
  std::vector<Entry> entries_;
};

} // namespace ax_utils
