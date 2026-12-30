#pragma once

#include "tela/engine.h"

#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>
#include <vector>

namespace tela::cli::studio {

enum class Phase : std::uint8_t {
  idle,
  starting,  // a studio render is accepted and has not reported a stage yet
  waiting,   // an agent's render has the engine
  encoding,
  sampling,
  decoding,
  done,
  failed,
  cancelled,  // the page stopped it
};
enum class Owner : std::uint8_t { none, studio, agent };  // whose render has the engine

struct Frame {
  std::uint64_t seq = 0;
  int width = 0, height = 0, count = 0;
  std::vector<std::uint8_t> rgb;
};

class Hub {
 public:
  explicit Hub(std::chrono::milliseconds watch_window = std::chrono::seconds(5));

  void touch();
  bool watching() const;

  void begin(std::string output_name);
  void observe(const tela_progress_event& ev);
  void finish(const std::string& out_path);
  void fail(std::string message);
  void cancelled();
  void reloading(bool on);

  void enter(bool is_studio);  // a render got the engine: events now describe it
  void leave() noexcept;
  double studio_seconds() const;  // how long the render started by begin() had the engine; 0 if it never did

  void follow(const tela_engine* engine, const tela_progress_event& ev);  // on the render thread, for each event
  void refresh_held(const tela_engine* engine) noexcept;  // only while nothing else can reload the engine
  std::size_t held() const noexcept { return held_.load(std::memory_order_relaxed); }  // never calls the engine
  void peak(std::size_t bytes);   // the engine's peak device bytes for the render that just ended
  void sample(std::size_t held);  // a held-bytes reading mid-render: the peak so far, until peak() lands

  nlohmann::json state(std::uint64_t vram_free_mb, std::uint64_t vram_total_mb) const;
  Frame frame() const;

 private:
  using Clock = std::chrono::steady_clock;

  void store_tiles(int tile_w, int tile_h, int count, std::vector<std::uint8_t> rgb);
  void preview_latent(const tela_progress_event& ev);

  mutable std::mutex mu_;
  std::atomic<std::size_t> held_{0};  // the engine's device bytes, as last read by a render, a load or /free
  Clock::time_point next_held_{};     // the render thread's own
  Clock::time_point turn_start_{};
  double studio_seconds_ = 0;
  std::chrono::milliseconds window_;
  Clock::time_point touched_{};
  bool has_touched_ = false;

  Phase phase_ = Phase::idle;
  Phase agent_phase_ = Phase::idle;  // an agent render's own phase, kept apart from a pending studio render's
  Owner owner_ = Owner::none;
  std::size_t peak_bytes_ = 0;
  int step_ = 0, steps_ = 0, block_ = 0, blocks_ = 0, resident_blocks_ = 0, total_blocks_ = 0, cc_ = 0;
  bool is_spark_ = false, is_reloading_ = false;
  bool is_studio_ = false;  // between begin() and finish()/fail()/cancelled()
  float spark_topk_ = 0.0f;
  double stage_ms_ = 0.0, encode_ms_ = -1.0, dit_ms_ = -1.0, decode_ms_ = -1.0;
  std::string quant_, gpu_name_, output_, error_;
  Frame frame_;
};

class Turn {  // tells the hub whose render has the engine; a null hub (no studio) is fine in all three
 public:
  Turn(Hub* hub, bool is_studio) : hub_(hub) { if (hub_) hub_->enter(is_studio); }
  ~Turn() { if (hub_) hub_->leave(); }
  Turn(const Turn&) = delete;
  Turn& operator=(const Turn&) = delete;

 private:
  Hub* hub_;
};

class HeldRefresh {  // reads the engine's device bytes again on success and failure; declare it under the render lock
 public:
  HeldRefresh(Hub* hub, tela_engine* const& engine) : hub_(hub), engine_(engine) {}  // the engine may open meanwhile
  ~HeldRefresh() { if (hub_) hub_->refresh_held(engine_); }
  HeldRefresh(const HeldRefresh&) = delete;
  HeldRefresh& operator=(const HeldRefresh&) = delete;

 private:
  Hub* hub_;
  tela_engine* const& engine_;
};

class ReloadGuard {  // the page shows "reloading weights" while the engine opens or changes its options
 public:
  explicit ReloadGuard(Hub* hub) : hub_(hub) { if (hub_) hub_->reloading(true); }
  ~ReloadGuard() { if (hub_) hub_->reloading(false); }
  ReloadGuard(const ReloadGuard&) = delete;
  ReloadGuard& operator=(const ReloadGuard&) = delete;

 private:
  Hub* hub_;
};

}
