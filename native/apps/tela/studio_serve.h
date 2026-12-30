#pragma once

// tela-rocm: tela studio on the HTTP server: the /studio routes, the loopback fence, uploads in pieces and the page's
// view of the engine.

#include "serve.h"
#include "serve/http.h"
#include "studio_hub.h"
#include "studio_queue.h"
#include "studio_store.h"
#include "tela/engine.h"

#include <nlohmann/json.hpp>

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace tela::cli {

inline constexpr std::uint64_t k_studio_max_upload = std::uint64_t(2) << 30;
inline constexpr std::size_t k_studio_upload_piece = std::size_t(8) << 20;  // the server holds a whole body in memory

inline bool is_loopback(std::string_view host) {  // the studio has no auth, so it binds only here
  if (host.size() >= 2 && host.front() == '[' && host.back() == ']') host = host.substr(1, host.size() - 2);
  if (host == "::1" || ascii_lower(std::string(host)) == "localhost") return true;
  int octet[4] = {};
  std::size_t at = 0;
  for (int i = 0; i < 4; ++i) {
    const std::size_t end = i < 3 ? host.find('.', at) : host.size();
    if (end == std::string_view::npos || end == at || end - at > 3) return false;
    for (std::size_t k = at; k < end; ++k) {
      if (host[k] < '0' || host[k] > '9') return false;
      octet[i] = octet[i] * 10 + (host[k] - '0');
    }
    if (octet[i] > 255) return false;
    at = end + 1;
  }
  return octet[0] == 127;
}

inline bool is_loopback_authority(std::string_view authority) {  // host[:port], as in Host or an origin
  std::string_view name = authority, port;
  if (authority.starts_with('[')) {
    const std::size_t close = authority.find(']');
    if (close == std::string_view::npos) return false;
    name = authority.substr(0, close + 1), port = authority.substr(close + 1);
  } else if (const std::size_t colon = authority.rfind(':'); colon != std::string_view::npos) {
    name = authority.substr(0, colon), port = authority.substr(colon);
  }
  if (!port.empty() && (port.size() < 2 || port.front() != ':' ||
                        port.find_first_not_of("0123456789", 1) != std::string_view::npos))
    return false;
  return is_loopback(name);
}

inline void enable_studio(ServeConfig& cfg, bool open_browser) {  // after the flags are parsed, for both entry points
  if (!is_loopback(cfg.host))
    throw std::runtime_error("--studio needs a loopback bind (127.0.0.0/8, ::1 or localhost), got '" + cfg.host + "'");
  cfg.studio = true;
  cfg.open_browser = open_browser;
}

inline std::string studio_url(std::string_view host, int port) {  // 127.0.0.1 for `localhost`: no IPv6 detour
  std::string name = ascii_lower(std::string(host)) == "localhost" ? "127.0.0.1" : std::string(host);
  if (name.find(':') != std::string::npos && !name.starts_with('[')) name = "[" + name + "]";
  return "http://" + name + ":" + std::to_string(port) + "/studio";
}

class Studio final : public serve::HttpMount {  // must outlive the server it is mounted on
 public:
  explicit Studio(const std::filesystem::path& output_dir,
                  std::chrono::milliseconds watch_window = std::chrono::seconds(5));
  ~Studio() override;
  Studio(const Studio&) = delete;
  Studio& operator=(const Studio&) = delete;

  studio::Hub& hub() noexcept { return hub_; }

  void start(serve::Server& server);        // before server.start(): restores the saved queue
  void set_caps(nlohmann::json caps);       // the GET /studio/caps body, once the engine is loaded
  void stop() noexcept;                     // on_drain(), then waits for that render; before the engine closes

  bool owns(std::string_view path) const noexcept override;
  std::size_t max_body_bytes(std::string_view path) const noexcept override;
  void on_request(const serve::HttpRequest& req, const serve::AsyncResponseHandle& handle) override;
  void on_drain() noexcept override;  // no further studio render starts; the running one stops and is saved, not drained

 private:
  struct Incoming {
    std::unique_ptr<studio::Upload> upload;
    std::chrono::steady_clock::time_point touched;
  };

  serve::HttpResponse get(const serve::HttpRequest& req);
  serve::HttpResponse post(const serve::HttpRequest& req);
  serve::HttpResponse remove(const serve::HttpRequest& req);
  serve::HttpResponse render(const serve::HttpRequest& req);
  serve::HttpResponse upload(const serve::HttpRequest& req);
  void send_output(const serve::HttpRequest& req, const serve::AsyncResponseHandle& handle);
  Incoming take_upload(const serve::HttpRequest& req);  // a new one, or the one X-Upload-Token names
  void require_ready() const;

  studio::Hub hub_;
  studio::Store store_;
  serve::TaskPool io_;  // reads the outputs that /studio/output sends
  serve::Server* server_ = nullptr;
  std::unique_ptr<studio::Queue> queue_;

  std::mutex mu_;  // caps_ and uploads_
  nlohmann::json caps_ = nlohmann::json::object();
  std::unordered_map<std::string, Incoming> uploads_;
};

nlohmann::json gpu_caps(const tela_engine* engine, const std::string& gpu, int device, std::uint64_t total_mb);
void open_browser(const std::string& host, int port);  // failure is a warning: the logged URL serves a headless user

}
