#include "core/ring.h"

#include "core/check.h"
#include "core/os.h"
#include "core/perf.h"
#include "core/pinned_uploader.h"

#include <algorithm>
#include <atomic>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>

namespace tela {
namespace {

constexpr std::size_t k_huge_bytes = std::size_t(2) << 20;

std::size_t align_page_checked(std::size_t bytes) {
  if (bytes == 0) throw std::invalid_argument("Pinned: size must be nonzero");
  const std::size_t page = os::page_size_bytes();
  if (bytes > std::numeric_limits<std::size_t>::max() - (page - 1)) throw std::bad_alloc();
  return (bytes + page - 1) / page * page;
}

}

Pinned::Pinned(std::size_t bytes, UnpinnedTag) {
  size_ = align_page_checked(bytes);
  data_ = static_cast<std::byte*>(size_ >= k_huge_bytes ? os::alloc_host_huge(size_) : os::alloc_host(size_));
}

Pinned::Pinned(std::size_t bytes, ReservedTag) : is_reserved_(true) {
  size_ = align_page_checked(bytes);
#ifdef __linux__
  data_ = static_cast<std::byte*>(size_ >= k_huge_bytes ? os::alloc_host_huge(size_) : os::reserve_host(size_));
#else
  data_ = static_cast<std::byte*>(os::reserve_host(size_));
#endif
}

std::unique_ptr<Pinned> Pinned::unpinned(std::size_t bytes) {
  return std::unique_ptr<Pinned>(new Pinned(bytes, UnpinnedTag{}));
}

std::unique_ptr<Pinned> Pinned::reserved(std::size_t bytes) {
  return std::unique_ptr<Pinned>(new Pinned(bytes, ReservedTag{}));
}

std::size_t Pinned::total_pinned_bytes() noexcept { return os::currently_pinned_bytes(); }

PinPlan check_pin_budget(const PinBudget& b) noexcept {
  const auto fits = [&](std::size_t need, std::size_t avail) noexcept {
    return need <= avail && b.headroom_bytes <= avail - need;
  };
  const std::size_t need_phys = b.span_bytes - std::min(b.span_bytes, b.residency.resident_bytes);
  const std::size_t need_commit = b.is_reserved ? b.span_bytes - std::min(b.span_bytes, b.residency.committed_bytes) : 0;
  if (b.mem.total_bytes > 0 &&
      (!fits(need_phys, b.mem.available_bytes) || (b.is_reserved && !fits(need_commit, b.mem.commit_available_bytes))))
    return PinPlan::low_host_ram;
  if (b.span_bytes > b.pin_limit_bytes || b.pinned_bytes > b.pin_limit_bytes - b.span_bytes)
    return PinPlan::pin_limit;
  const std::size_t raw_phys =
      b.mem.available_bytes >= b.mem.reclaimable_ws_bytes ? b.mem.available_bytes - b.mem.reclaimable_ws_bytes : 0;
  if (b.mem.reclaimable_ws_bytes > 0 && !fits(need_phys, raw_phys)) return PinPlan::trim_ws;
  return PinPlan::ok;
}

PinPlan reserve_pin_budget(std::atomic<std::size_t>& total_pinned, PinBudget b) noexcept {
  b.pinned_bytes = total_pinned.load(std::memory_order_relaxed);
  for (;;) {
    const PinPlan plan = check_pin_budget(b);
    if (plan == PinPlan::low_host_ram || plan == PinPlan::pin_limit) return plan;
    if (total_pinned.compare_exchange_weak(b.pinned_bytes, b.pinned_bytes + b.span_bytes,
                                           std::memory_order_acq_rel, std::memory_order_relaxed))
      return plan;
  }
}

void release_pin_budget(std::atomic<std::size_t>& total_pinned, std::size_t span_bytes) noexcept {
  if (span_bytes > 0) total_pinned.fetch_sub(span_bytes, std::memory_order_acq_rel);
}

Pinned::Pinned(std::size_t bytes, std::size_t headroom_bytes) : Pinned(bytes, UnpinnedTag{}) {
  (void)pin(0, size_, headroom_bytes, "host_pin_pageable");
}

void Pinned::commit(std::size_t offset_bytes, std::size_t bytes) {
  if (!data_ || !is_reserved_ || bytes == 0 || offset_bytes >= size_) return;
  os::commit_host(data_, offset_bytes, std::min(bytes, size_ - offset_bytes));
}

void Pinned::decommit(std::size_t offset_bytes, std::size_t bytes) noexcept {
  if (!data_ || !is_reserved_ || bytes == 0 || offset_bytes >= size_) return;
  const std::size_t req_end = offset_bytes + std::min(bytes, size_ - offset_bytes);
  if (!is_pinned_ || !pinned_base_ || pinned_bytes_ == 0) {
    os::decommit_host(data_, offset_bytes, req_end - offset_bytes);
    return;
  }
  const std::size_t pin_start = static_cast<std::size_t>(pinned_base_ - data_);
  const std::size_t pin_end = pin_start + pinned_bytes_;
  if (offset_bytes < pin_start) {
    const std::size_t lo_end = std::min(req_end, pin_start);
    os::decommit_host(data_, offset_bytes, lo_end - offset_bytes);
  }
  if (req_end > pin_end) {
    const std::size_t hi_start = std::max(offset_bytes, pin_end);
    os::decommit_host(data_, hi_start, req_end - hi_start);
  }
}

bool Pinned::pin(std::size_t offset_bytes, std::size_t bytes, std::size_t headroom_bytes, const char* perf_key) {
  if (!data_ || bytes == 0 || offset_bytes >= size_) {
    unpin();
    return true;
  }
  const std::size_t clamped_bytes = std::min(bytes, size_ - offset_bytes);
  const std::size_t page = os::page_size_bytes();
  const std::size_t start = (offset_bytes / page) * page;
  const std::size_t end = std::min(size_, ((offset_bytes + clamped_bytes + page - 1) / page) * page);
  const std::size_t span = end - start;
  if (span == 0) {
    unpin();
    return true;
  }
  if (is_pinned_ && pinned_base_ == data_ + start && pinned_bytes_ == span) return true;

  unpin();
  auto& pinned_counter = os::detail::pinned_bytes_counter();
  const os::HostMemInfo mem = os::host_mem_info();
  const std::size_t pinned_now = pinned_counter.load(std::memory_order_relaxed);
  PinBudget budget{
      .span_bytes = span,
      .headroom_bytes = headroom_bytes > 0 ? headroom_bytes : os::host_pin_headroom_bytes(),
      .pinned_bytes = pinned_now,
      .pin_limit_bytes = os::host_pin_ceiling_bytes(mem, pinned_now),
      .mem = mem,
      .residency = os::host_range_residency(data_ + start, span),
      .is_reserved = is_reserved_,
  };
  const PinPlan plan = reserve_pin_budget(pinned_counter, budget);
  if (plan == PinPlan::low_host_ram || plan == PinPlan::pin_limit) {
    if (perf_key)
      perf::state().note(perf_key, plan == PinPlan::low_host_ram ? "low_host_ram" : "cudaHostRegister_fallback");
    return false;
  }
  if (plan == PinPlan::trim_ws) os::trim_working_set(std::size_t(256) << 20);
  if (is_reserved_) {
    try {
      os::commit_host(data_, start, span);
    } catch (...) {
      release_pin_budget(pinned_counter, span);
      throw;
    }
  }
  const cudaError_t error = cudaHostRegister(data_ + start, span, cudaHostRegisterPortable);
  if (error == cudaSuccess) {
    pinned_base_ = data_ + start;
    pinned_bytes_ = span;
    is_pinned_ = true;
    return true;
  }
  release_pin_budget(pinned_counter, span);
  (void)cudaGetLastError();
  if (perf_key) perf::state().note(perf_key, "cudaHostRegister_fallback");
  return false;
}

void Pinned::unpin() noexcept {
  if (is_pinned_ && pinned_base_) {
    (void)cudaHostUnregister(pinned_base_);
    release_pin_budget(os::detail::pinned_bytes_counter(), pinned_bytes_);
  }
  pinned_base_ = nullptr;
  pinned_bytes_ = 0;
  is_pinned_ = false;
}

Pinned::~Pinned() noexcept {
  unpin();
  if (data_) {
    if (is_reserved_) os::release_host(data_, size_);
    else os::free_host(data_, size_);
  }
}

Ring::Ring(const Pieces& pieces, int slots, std::byte* device, cudaStream_t compute, PinnedUploader* uploader)
    : pieces_(pieces),
      uploader_(uploader),
      window_{static_cast<int>(pieces.copies.size()), slots, 0, 0},
      device_(device),
      compute_(compute) {
  if (slots < 1 || pieces.copies.empty() || pieces.slot_bytes == 0)
    throw std::invalid_argument("Ring: needs slots, pieces and a slot size");
  for (const auto& copies : pieces.copies)
    for (const Copy& copy : copies) {
      if (copy.file && !uploader_) throw std::invalid_argument("Ring: file-backed copy needs an uploader");
      if (copy.offset > pieces.slot_bytes || copy.bytes > pieces.slot_bytes - copy.offset)
        throw std::invalid_argument("Ring: a copy does not fit its slot");
    }
  copy_ = gpu::Stream::create(true, true);
  copied_.reserve(pieces.copies.size());
  freed_.reserve(pieces.copies.size());
  for (std::size_t i = 0; i < pieces.copies.size(); ++i) {
    copied_.push_back(gpu::Event::create());
    freed_.push_back(gpu::Event::create());
  }
  const gpu::Event start = gpu::Event::create();
  start.record(compute_);
  start.wait_on(copy_);
  if (uploader_) {
    CUDA_CHECK(cudaGetDevice(&dev_));
    feeder_ = std::make_unique<RingFeeder>(
        window_.count, window_.slots,
        [this, dev_set = false](int piece) mutable {
          if (!dev_set) {
            CUDA_CHECK(cudaSetDevice(dev_));
            dev_set = true;
          }
          upload_piece(piece);
        },
        [this] {
          gpu::drain_teardown(copy_);
          if (uploader_) uploader_->release_staging();
        });
  }
}

Ring::~Ring() noexcept {
  if (feeder_) {
    feeder_->stop();
    if (feeder_->had_activity()) {
      int prev_dev = -1;
      const bool switched = (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != dev_);
      if (switched) (void)cudaSetDevice(dev_);
      gpu::drain_teardown(copy_);
      if (uploader_) uploader_->drain();
      if (switched) (void)cudaSetDevice(prev_dev);
    }
  }
}

void Ring::upload_piece(int piece) {
  if (piece >= window_.slots) freed_[static_cast<std::size_t>(piece - window_.slots)].wait_on(copy_);
  std::byte* dst = device_ + static_cast<std::size_t>(window_.slot_of(piece)) * pieces_.slot_bytes;
  const auto& copies = pieces_.copies[static_cast<std::size_t>(piece)];
  if (uploader_ && copies.size() > 1) {
    std::vector<DevCopy> batch;
    batch.reserve(copies.size());
    for (const Copy& copy : copies) {
      if (copy.file) {
        const auto off = copy.file->offset_of(copy.host, copy.bytes);
        if (!off) throw std::invalid_argument("Ring: source outside mapped file");
        batch.push_back(DevCopy{dst + copy.offset, {copy.host, copy.bytes, copy.file, *off}});
      } else {
        batch.push_back(DevCopy{dst + copy.offset, {copy.host, copy.bytes, nullptr, 0}});
      }
    }
    uploader_->upload_batch(batch, copy_);
  } else {
    for (const Copy& copy : copies) {
      if (copy.file) uploader_->upload_streamed(dst + copy.offset, copy, copy_);
      else CUDA_CHECK(cudaMemcpyAsync(dst + copy.offset, copy.host, copy.bytes, cudaMemcpyHostToDevice, copy_));
    }
  }
  copied_[static_cast<std::size_t>(piece)].record(copy_);
}

void Ring::prefetch() {
  if (!feeder_) {
    issue();
    return;
  }
  feeder_->prefetch();
}

void Ring::issue() try {
  if (issue_error_) std::rethrow_exception(issue_error_);
  while (window_.can_issue()) {
    upload_piece(window_.issued);
    window_.next_issue();
  }
} catch (...) {
  if (uploader_) {
    gpu::drain_teardown(copy_);
    uploader_->release_staging();
  }
  throw;
}

const std::byte* Ring::acquire(int piece) {
  window_.check_acquire_range(piece);
  if (!feeder_) {
    issue();
    window_.check_acquired(piece);
    copied_[static_cast<std::size_t>(piece)].wait_on(compute_);
    return slot(piece);
  }
  if (piece >= window_.released + window_.slots) {
    throw std::logic_error("Ring::acquire: piece " + std::to_string(piece) + " waits for piece " +
                           std::to_string(piece - window_.slots) + " to be released");
  }
  feeder_->wait_issued(piece);
  copied_[static_cast<std::size_t>(piece)].wait_on(compute_);
  return slot(piece);
}

void Ring::release(int piece) {
  window_.check_release(piece);
  freed_[static_cast<std::size_t>(piece)].record(compute_);
  ++window_.released;
  if (!feeder_) {
    issue();
    return;
  }
  feeder_->notify_released(window_.released, true);
}

void Ring::release_nothrow(int piece) noexcept {
  if (piece != window_.released) return;
  if (cudaEventRecord(freed_[static_cast<std::size_t>(piece)], compute_) != cudaSuccess) {
    (void)cudaGetLastError();
    return;
  }
  ++window_.released;
  if (!feeder_) {
    try { issue(); } catch (...) { issue_error_ = std::current_exception(); }
    return;
  }
  feeder_->notify_released(window_.released, false);
}

}
