#include "studio_queue.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <system_error>
#include <utility>

namespace tela::cli::studio {

using nlohmann::json;

Queue::Queue(Store& store, Hub& hub, Backend backend) : store_(store), hub_(hub), backend_(std::move(backend)) {
  restore();
  worker_ = std::thread([this] { work(); });
}

Queue::~Queue() {
  request_stop();
  join();
}

const char* Queue::name_of(Status s) {
  switch (s) {
    case Status::waiting: return "waiting";
    case Status::running: return "running";
    case Status::stopping: return "stopping";
    case Status::done: return "done";
    case Status::failed: return "failed";
    case Status::cancelled: return "cancelled";
  }
  return "waiting";
}

json Queue::to_json(const Job& job) {
  return {{"id", job.id}, {"status", name_of(job.status)}, {"output", job.output}, {"error", job.error}, {"state", job.state}};
}

void Queue::prepare(Job& job) const {
  job.reserved = store_.reserve_output(job.state);
  job.spec = to_spec(job.state, store_, job.reserved.path());  // if it throws, the empty file goes with the job
  job.output = job.reserved.path().filename().string();
}

std::string Queue::new_id() {  // by the clock, so an id is not used again after a restart
  const auto now = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch());
  next_id_ = std::max(next_id_ + 1, std::uint64_t(now.count()));
  return "job-" + std::to_string(next_id_);
}

void Queue::restore() {
  const json saved = store_.load_queue();
  for (const json& j : saved) {
    Job job;
    job.id = new_id();
    job.state = j["state"];
    try {
      prepare(job);
      waiting_.push_back(std::move(job));
    } catch (const std::exception& e) {  // a reference or LoRA is gone, or the file was edited
      job.status = Status::failed, job.error = e.what();
      retire(std::move(job));
    }
  }
  is_paused_ = !waiting_.empty();
  if (!saved.empty()) changed();
}

void Queue::changed() noexcept {
  ++version_;
  if (waiting_.empty()) is_paused_ = false;
  try {
    json jobs = json::array();
    const auto put = [&](const Job& j) { jobs.push_back({{"id", j.id}, {"output", j.output}, {"state", j.state}}); };
    if (running_ && (running_->status == Status::running || is_interrupted_)) put(*running_);
    for (const Job& j : waiting_) put(j);
    store_.save_queue(jobs);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "tela studio: warning: the queue was not saved: %s\n", e.what());
  }
}

json Queue::add(json page_state) {
  std::lock_guard<std::mutex> lock(mu_);
  if (is_stopped_) throw BadRequest("server is shutting down", "state", 503, "service_unavailable");
  if (waiting_.size() >= k_max_waiting)
    throw BadRequest("the studio queue is full (" + std::to_string(k_max_waiting) + " waiting jobs)", "state", 429, "queue_full");
  Job job;
  job.state = std::move(page_state);
  prepare(job);
  job.id = new_id();
  const json out = {{"id", job.id}, {"output", job.output}};
  waiting_.push_back(std::move(job));
  start_next();
  changed();
  return out;
}

bool Queue::remove(std::string_view id) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto is_it = [&](const Job& j) { return j.id == id; };
  if (running_ && running_->id == id) {
    running_->status = Status::stopping;
    running_->stop->trigger_disconnect();
  } else if (const auto w = std::find_if(waiting_.begin(), waiting_.end(), is_it); w != waiting_.end()) {
    waiting_.erase(w);
  } else {
    return false;
  }
  changed();
  return true;
}

bool Queue::move(std::string_view id, int by) {
  std::lock_guard<std::mutex> lock(mu_);
  const auto it = std::find_if(waiting_.begin(), waiting_.end(), [&](const Job& j) { return j.id == id; });
  if (it == waiting_.end()) return false;
  if (by < 0 && it != waiting_.begin()) std::iter_swap(it, it - 1);
  if (by > 0 && it + 1 != waiting_.end()) std::iter_swap(it, it + 1);
  changed();
  return true;
}

void Queue::resume() {
  std::lock_guard<std::mutex> lock(mu_);
  is_paused_ = false;
  start_next();
  changed();
}

void Queue::clear_waiting() {
  std::lock_guard<std::mutex> lock(mu_);
  waiting_.clear();
  changed();
}

json Queue::list() const {
  std::lock_guard<std::mutex> lock(mu_);
  json jobs = json::array();
  if (running_) jobs.push_back(to_json(*running_));
  for (const Job& j : waiting_) jobs.push_back(to_json(j));
  for (const Job& j : finished_) jobs.push_back(to_json(j));
  return {{"version", version_}, {"paused", is_paused_}, {"jobs", std::move(jobs)}};
}

std::uint64_t Queue::version() const {
  std::lock_guard<std::mutex> lock(mu_);
  return version_;
}

void Queue::request_stop() noexcept {
  std::lock_guard<std::mutex> lock(mu_);
  if (is_stopped_) return;
  is_stopped_ = true;
  if (running_ && running_->status == Status::running) {
    is_interrupted_ = true;
    running_->status = Status::stopping;
    running_->stop->trigger_disconnect();
  }
  changed();
  wake_.notify_all();
}

void Queue::join() noexcept {
  if (worker_.joinable()) worker_.join();
}

std::optional<std::string> Queue::render(Job& job) {
  try {
    backend_.render(job.spec, job.stop);
    store_.write_sidecar(job.reserved.path(), job.state, hub_.studio_seconds());
    job.reserved.commit();
    return std::nullopt;
  } catch (const std::exception& e) {
    return e.what();
  } catch (...) {
    return "render failed";
  }
}

void Queue::retire(Job job) {
  if (job.status != Status::done) {
    try {
      store_.write_job(job.id, {{"status", name_of(job.status)}, {"error", job.error}, {"state", job.state}, {"seconds", hub_.studio_seconds()}});
    } catch (const std::exception& e) {
      std::fprintf(stderr, "tela studio: warning: %s was not kept in the history: %s\n", job.id.c_str(), e.what());
    }
  }
  job.spec = {};
  job.reserved = {};  // an uncommitted reservation removes its empty file
  finished_.push_front(std::move(job));
  if (finished_.size() > k_max_finished) finished_.pop_back();
}

void Queue::start_next() {
  if (running_ || waiting_.empty() || is_paused_ || is_stopped_) return;
  running_ = std::move(waiting_.front());
  waiting_.pop_front();
  running_->status = Status::running;
  running_->stop = backend_.make_stop();
  hub_.begin(running_->output);
  wake_.notify_one();
}

void Queue::work() {
  std::unique_lock<std::mutex> lock(mu_);
  while (true) {
    wake_.wait(lock, [&] { return is_stopped_ || running_; });
    if (!running_) return;
    Job& job = *running_;  // only this thread replaces running_; others change its status alone, under mu_

    lock.unlock();
    std::optional<std::string> error = render(job);
    lock.lock();

    const bool is_cancelled = error && job.status == Status::stopping;
    const std::string out = job.reserved.path().string();
    if (error) {  // a render that failed or stopped while it wrote its file: back to the empty reservation
      std::error_code ec;
      std::filesystem::resize_file(job.reserved.path(), 0, ec);
    }
    job.status = !error ? Status::done : is_cancelled ? Status::cancelled : Status::failed;
    if (error && !is_cancelled) job.error = *error;
    if (is_cancelled && is_interrupted_) {  // the next session offers it again
      job.status = Status::waiting;
      waiting_.push_front(std::move(job));
    } else {
      retire(std::move(job));
    }
    running_.reset();
    if (!error) hub_.finish(out);
    else if (is_cancelled) hub_.cancelled();
    else hub_.fail(std::move(*error));
    start_next();
    changed();
  }
}

}
