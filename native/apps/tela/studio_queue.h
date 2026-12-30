#pragma once

#include "output_name.h"
#include "spec/render_spec.h"
#include "serve/router.h"
#include "studio_hub.h"
#include "studio_store.h"

#include <nlohmann/json.hpp>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

namespace tela::cli::studio {

inline constexpr std::size_t k_max_waiting = 100;   // each waiting job holds its page state and an output name
inline constexpr std::size_t k_max_finished = 50;  // tells the page what ended; the history on disk keeps them all

class Queue {  // tela-rocm: runs studio renders one at a time, in the order they were added, on its own thread
 public:
  struct Backend {
    std::function<std::shared_ptr<serve::SyncCancelToken>()> make_stop;  // one per render: stops it and no other
    std::function<void(const RenderSpec&, const std::shared_ptr<serve::SyncCancelToken>& stop)> render;
  };

  Queue(Store& store, Hub& hub, Backend backend);
  ~Queue();
  Queue(const Queue&) = delete;
  Queue& operator=(const Queue&) = delete;

  nlohmann::json add(nlohmann::json page_state);  // {id, output}; BadRequest on a bad state, a full queue or a shutdown
  bool remove(std::string_view id);  // drops a waiting job or stops the running one
  bool move(std::string_view id, int by);  // a waiting job, by -1 towards the front or 1 towards the back
  void clear_waiting();
  void resume();  // jobs saved by an earlier session wait for this, so a restart never starts the GPU on its own
  nlohmann::json list() const;  // {version, paused, jobs: [{id, status, output, error, state}]}: running, waiting, finished
  std::uint64_t version() const;  // changes with list()

  void request_stop() noexcept;  // no further job starts; the running one stops and is saved with the waiting ones
  void join() noexcept;

 private:
  enum class Status : std::uint8_t { waiting, running, stopping, done, failed, cancelled };
  struct Job {
    std::string id;
    Status status = Status::waiting;
    nlohmann::json state;
    RenderSpec spec;
    output_name::ReservedPath reserved;
    std::string output, error;  // output: the bare file name
    std::shared_ptr<serve::SyncCancelToken> stop;  // set when it starts
  };

  void restore();
  void work();
  void start_next();  // call with mu_ held; the hub shows the job before add() returns, never the last one's "done"
  void prepare(Job& job) const;  // reserves the output and fills the spec; BadRequest on a bad state
  std::optional<std::string> render(Job& job);  // the error text, if it failed
  void retire(Job job);                         // call with mu_ held, as changed()
  void changed() noexcept;                      // bumps the version and saves the queue
  std::string new_id();
  static const char* name_of(Status s);
  static nlohmann::json to_json(const Job& job);

  Store& store_;
  Hub& hub_;
  Backend backend_;

  mutable std::mutex mu_;  // taken before the hub's lock, never after it
  std::condition_variable wake_;
  std::deque<Job> waiting_, finished_;  // finished_: newest first
  std::optional<Job> running_;
  std::uint64_t next_id_ = 1, version_ = 1;
  bool is_stopped_ = false, is_paused_ = false;
  bool is_interrupted_ = false;  // the shutdown, not the page, stopped the running job
  std::thread worker_;
};

}
