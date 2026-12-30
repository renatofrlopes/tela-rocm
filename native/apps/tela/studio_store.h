#pragma once

// tela-rocm: studio store

#include "output_name.h"
#include "core/os.h"
#include "core/sha256.h"
#include "spec/render_spec.h"

#include <nlohmann/json.hpp>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>

namespace tela::cli::studio {

class Upload {  // one reference arriving in pieces: hashed as it comes, removed unless Store::finish_ref keeps it
 public:
  ~Upload();
  Upload(const Upload&) = delete;
  Upload& operator=(const Upload&) = delete;

  void append(std::string_view bytes);  // BadRequest past the declared size
  std::uint64_t received() const noexcept { return received_; }
  bool is_complete() const noexcept { return received_ == size_; }

 private:
  friend class Store;
  Upload(std::filesystem::path name, std::string ext, std::filesystem::path part, std::uint64_t size);

  std::filesystem::path name_, part_;
  std::string ext_;
  std::uint64_t size_, received_ = 0;
  Sha256 hash_;
  std::FILE* file_;
};

class Store {  // uploaded refs (deduplicated by content hash), render sidecars and the history built from them
 public:
  explicit Store(std::filesystem::path output_dir);

  std::unique_ptr<Upload> begin_ref(std::string_view filename, std::uint64_t size) const;
  std::pair<std::string, std::string> finish_ref(Upload& upload);  // {id, kind}: refs/<sha256-16hex>.<ext>, picture|video|audio
  std::filesystem::path ref_path(std::string_view id) const;  // empty if missing
  output_name::ReservedPath reserve_output(const nlohmann::json& page_state) const;
  void write_sidecar(const std::filesystem::path& output, nlohmann::json page_state, double seconds = 0) const;
  nlohmann::json history(int limit = 500) const;  // newest first; finished renders and the jobs write_job() kept
  void remove(std::string_view output_name) const;  // output + sidecar, never refs

  void write_job(const std::string& id, const nlohmann::json& job) const;  // a job with no output: {status, error, state, seconds}
  bool remove_job(std::string_view id) const;  // false: no such job
  void save_queue(const nlohmann::json& jobs) const;  // [{id, output, state}]
  nlohmann::json load_queue() const;  // an array; also removes the empty outputs a crash left reserved
  const std::filesystem::path& dir() const noexcept { return dir_; }

 private:
  std::filesystem::path dir_, refs_, jobs_;
  mutable std::mutex index_mu_;
};

RenderSpec to_spec(const nlohmann::json& page_state, const Store& store,  // BadRequest names the bad field or ref
                   const std::filesystem::path& out);

}
