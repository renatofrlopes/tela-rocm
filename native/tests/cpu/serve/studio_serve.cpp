// tela-rocm: tela studio on the HTTP server: the routes, the loopback fence, uploads in pieces and ranges of an output.
#include "common/serve_fixture.h"
#include "common/test_support.h"
#include "core/os.h"
#include "core/safetensors.h"
#include "serve.h"
#include "serve/http.h"
#include "spec/render_spec.h"
#include "studio_hub.h"
#include "studio_serve.h"
#include "studio_store.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

using namespace tela;
namespace fs = std::filesystem;
using check::require;
using nlohmann::json;
using Headers = std::vector<serve_test::Header>;
using Response = serve_test::ClientResponse;

namespace {

struct TempDir {
  fs::path dir;
  explicit TempDir(const std::string& tag)
      : dir(fs::temp_directory_path() /
            (tag + "_" + std::to_string(os::process_id()) + "_" + std::to_string(cli::random_seed()))) {
    fs::create_directories(dir);
  }
  ~TempDir() noexcept {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
};

void write_bytes(const fs::path& p, std::string_view data) {
  if (p.has_parent_path()) fs::create_directories(p.parent_path());
  std::FILE* fp = os::open_file_write(p);
  require(fp != nullptr, "open_file_write failed for " + p.string());
  const bool ok = data.empty() || std::fwrite(data.data(), 1, data.size(), fp) == data.size();
  const int rc = std::fclose(fp);
  require(ok && rc == 0, "fwrite/fclose failed for " + p.string());
}

void write_stub_checkpoint(const fs::path& path) {  // a header the model scan recognizes as H3
  std::vector<std::uint16_t> w(4, 0x3f80);
  const TensorView tv{Dtype::bf16, {1, 4}, reinterpret_cast<const std::byte*>(w.data()), w.size() * 2};
  const std::vector<std::pair<std::string, TensorView>> tensors{{"blocks.0.attn.qkv_proj.weight", tv},
                                                                {"audio_patch_proj.weight", tv}};
  write_safetensors(path, tensors);
}

struct Client {  // one connection per request
  int port;
  Response get(const std::string& path, const Headers& h = {}) const { return serve_test::get(port, path, h, 30000); }
  Response del(const std::string& path, const Headers& h = {}) const { return serve_test::del(port, path, h, 30000); }
  Response post(const std::string& path, std::string_view body, const char* type = "application/json", const Headers& h = {}) const {
    return serve_test::post(port, path, body, type, h, 30000);
  }
};

json get_json(const Client& c, const std::string& path, const std::string& label) {
  const Response res = c.get(path);
  require(res.status == 200, label + ": GET " + path + " 200, got " + std::to_string(res.status));
  return json::parse(res.body);
}

json poll_state(const Client& c, const std::string& phase, const std::string& label) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (true) {
    const json st = get_json(c, "/studio/state", label);
    if (st["phase"] == phase) return st;
    require(std::chrono::steady_clock::now() < deadline, label + ": timed out in phase " + st["phase"].dump());
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
}

int post_render(const Client& c, const json& page, const Headers& headers = {}, const char* type = "application/json") {
  return c.post("/studio/render", page.dump(), type, headers).status;
}

serve::ServerOptions options_of(const fs::path& work_dir) {
  serve::ServerOptions opts;
  opts.work_dir = work_dir;
  opts.reactor_shards = 1;
  opts.parse_threads = 4;
  opts.io_threads = 2;
  return opts;
}

void test_studio_off() {
  TempDir tmp("tela_studio_off");
  serve::Server server(serve::RenderBackend{}, options_of(tmp.dir / "work"));
  server.start();
  const Client c{server.port()};
  for (const char* path : {"/studio", "/studio/state", "/studio/frame", "/studio/history", "/studio/queue"})
    require(c.get(path).status == 404, std::string("studio disabled: 404 for ") + path);
  require(post_render(c, json::object()) == 404, "studio disabled: render 404");
  server.stop();
}

constexpr std::string_view k_output = "0123456789";  // what the stand-in engine writes

void test_studio_routes() {
  TempDir tmp("tela_studio_routes");
  const fs::path out_dir = tmp.dir / "out";
  const fs::path models = tmp.dir / "models";
  write_stub_checkpoint(models / "diffusion_models" / "minimax-h3-ref2va-int4.safetensors");
  write_bytes(models / "loras" / "pika.safetensors", "l1");
  write_bytes(models / "loras" / "style" / "Ink.SafeTensors", "l2");
  write_bytes(models / "loras" / "readme.txt", "no");

  std::atomic<bool> fail_next{false}, is_held{false};
  std::atomic<int> delay_ms{50};
  cli::Studio studio(out_dir, std::chrono::milliseconds(300));
  cli::studio::Hub& hub = studio.hub();
  require(hub.held() == 0, "the held bytes start at 0");

  serve::RenderBackend backend;
  backend.model_roots = {{models, "tela"}};
  backend.default_model = "minimax-h3-ref2va-int4.safetensors";
  backend.vram_info = [] { return serve::VramInfo{12000, 16000}; };
  backend.render = [&](const cli::RenderSpec& spec, const serve::RenderContext&) -> cli::RenderResult {
    const cli::studio::Turn turn(&hub, spec.is_studio);  // as execute_render does
    std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms.load()));
    while (is_held) std::this_thread::sleep_for(std::chrono::milliseconds(2));
    if (fail_next.exchange(false)) throw std::runtime_error("out of memory");
    cli::RenderResult res;
    if (spec.out.empty()) return res;
    write_bytes(spec.out, k_output);
    res.out = spec.out;
    res.frames = 1;
    return res;
  };
  serve::ServerOptions opts = options_of(tmp.dir / "work");
  opts.mount = &studio;
  opts.max_body_mb = 64;
  opts.initially_ready = false;
  serve::Server server(std::move(backend), std::move(opts));
  studio.start(server);
  server.start();
  const Client c{server.port()};
  const auto count_history = [&](const std::string& status) {
    const json past = get_json(c, "/studio/history", "history");
    return std::size_t(std::count_if(past.begin(), past.end(), [&](const json& e) { return e["status"] == status; }));
  };
  const auto history_size = [&] { return count_history("done"); };

  require(!hub.watching(), "hub not watching before any studio request");
  {
    const json st = get_json(c, "/studio/state", "state");
    require(st["phase"] == "idle", "GET /studio/state idle");
    require(st["vram"]["total_mb"] == 16000 && st["vram"]["used_mb"] == 4000, "state carries the VRAM");
    require(hub.watching(), "GET /studio/state marks the page as watching");
    require(post_render(c, {{"prompt", "x"}}) == 503 && c.post("/studio/queue/resume", "").status == 503, "no renders before the engine is loaded");
    studio.set_caps({{"gpu", "Test GPU"}, {"cc", 120}, {"arch", "gfx1201"}, {"vram_total_mb", 16000}, {"caps", {{{"part", "dit"}, {"value", "int8"}, {"supported", true}, {"reason", ""}}}}});
    server.set_ready(true);
  }
  {
    const auto html = c.get("/studio");
    require(html.status == 200 && html.header("Content-Type").starts_with("text/html"), "GET /studio html");
    for (const char* id : {"id=\"render\"", "id=\"prompt\"", "id=\"refs\"", "id=\"preview\"", "id=\"memory\"", "id=\"queue\""})
      require(html.body.find(id) != std::string::npos, std::string("studio page has ") + id);
    require(html.body.find("http://") == std::string::npos && html.body.find("https://") == std::string::npos,
            "studio page has no absolute URL, so it works offline");
    const auto js = c.get("/studio/studio.js");
    require(js.header("Content-Type").starts_with("text/javascript") &&
                js.body.find("/studio/state") != std::string::npos,
            "GET /studio/studio.js polls /studio/state");
    const auto css = c.get("/studio/studio.css");
    require(css.header("Content-Type").starts_with("text/css") && css.body.find("#preview") != std::string::npos,
            "GET /studio/studio.css with the preview rule");
    const auto frame = c.get("/studio/frame");
    require(frame.status == 204, "no preview frame yet: 204");
    const json cj = get_json(c, "/studio/caps", "caps");
    require(cj["gpu"] == "Test GPU" && cj["caps"].size() == 1 && cj.value("arch", std::string{}) == "gfx1201",
            "GET /studio/caps body");
    require(cj.value("active_checkpoint", std::string{}) == "minimax-h3-ref2va-int4.safetensors",
            "/studio/caps names the engine's active checkpoint");
    const json mj = get_json(c, "/studio/models", "models");
    require(mj["checkpoints"] == json::array({"minimax-h3-ref2va-int4.safetensors"}), "GET /studio/models checkpoints: " + mj.dump());
    require(mj["loras"] == json::array({"pika.safetensors", "style/Ink.SafeTensors"}),
            "GET /studio/models loras are relative, forward-slashed, recursive: " + mj.dump());
  }

  const json page = {{"prompt", "a red apple"}, {"frames", 1}, {"seed", 7}, {"size", "64x64"}};
  std::string first_name;
  {
    const Response res = c.post("/studio/render", page.dump());
    require(res.status == 202, "POST /studio/render 202");
    first_name = json::parse(res.body)["output"].get<std::string>();
    require(!first_name.empty() && first_name.find('/') == std::string::npos, "202 names a bare output file");
    const json st = poll_state(c, "done", "first render");
    require(st["error"] == "", "no error after a good render");
    const json hist = get_json(c, "/studio/history", "history");
    require(hist.size() == 1 && hist[0]["state"]["prompt"] == "a red apple" && hist[0]["name"] == first_name,
            "history lists the studio render");
    require(get_json(c, "/v1/videos", "videos")["data"].empty(), "studio renders stay out of /v1/videos");
  }
  {
    // A page re-enables Render the moment it reads done or failed; the very next POST must not get 409.
    delay_ms = 2;
    for (int i = 0; i < 20; ++i) {
      const bool is_failing = i % 2 == 0;
      fail_next = is_failing;
      require(post_render(c, page) == 202, "POST right after done/failed is 202 (round " + std::to_string(i) + ")");
      const json st = poll_state(c, is_failing ? "failed" : "done", "round " + std::to_string(i));
      if (is_failing)
        require(st["error"].get<std::string>().find("out of memory") != std::string::npos, "failure message reaches state");
    }
    require(post_render(c, page) == 202, "POST after the last done 202");
    poll_state(c, "done", "render after the rounds");
    delay_ms = 50;
    require(history_size() == 12 && count_history("failed") == 10, "failed renders are kept apart from finished ones: " + std::to_string(history_size()) + " done, " + std::to_string(count_history("failed")) + " failed");
    std::string failed_id;
    const json past = get_json(c, "/studio/history", "history");
    for (const json& e : past)
      if (e["status"] == "failed") failed_id = e["name"].get<std::string>();
    const Response del = c.del("/studio/history/" + failed_id);
    require(del.status == 204 && count_history("failed") == 9 && history_size() == 12, "DELETE removes one failed job");
  }
  {
    delay_ms = 600;  // longer than the hub's 300 ms watch window
    const Response res = c.post("/studio/render", page.dump());
    require(res.status == 202, "unwatched render 202");
    const fs::path out = out_dir / json::parse(res.body)["output"].get<std::string>();
    const fs::path sidecar(out.string() + ".studio.json");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!fs::exists(sidecar) && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    require(!hub.watching(), "page stopped polling mid-render");
    require(fs::exists(sidecar) && fs::file_size(out) == k_output.size(), "render finishes and writes its sidecar with nobody watching");
    delay_ms = 50;
    poll_state(c, "done", "unwatched render");
  }
  {
    is_held = true;
    std::thread agent([&] {  // an API render has the engine
      try { (void)server.router().run_sync_legacy({}, server.router().make_sync_cancel_token()); } catch (const std::exception&) {}
    });
    while (get_json(c, "/studio/state", "agent")["owner"] != "agent") std::this_thread::sleep_for(std::chrono::milliseconds(2));
    require(post_render(c, page) == 202, "render while busy 202");
    const Response second = c.post("/studio/render", page.dump());
    require(second.status == 202, "a second studio render is queued: 202");
    const std::string id = json::parse(second.body)["id"].get<std::string>();
    const json jobs = get_json(c, "/studio/queue", "queue")["jobs"];
    require(jobs[1]["id"] == id && jobs[1]["status"] == "waiting" && jobs[1]["state"] == page, "GET /studio/queue lists it: " + jobs.dump());
    const auto version = [&] { return get_json(c, "/studio/state", "state")["queue_version"].get<std::uint64_t>(); };
    const std::uint64_t before = version();
    const auto del = [&](const std::string& path, const Headers& h = {}) { return c.del(path, h).status; };
    require(del("/studio/queue/" + id, {{"Origin", "http://evil.example"}}) == 403, "foreign Origin on a queued job: 403");
    require(del("/studio/queue", {{"Origin", "http://evil.example"}}) == 403, "foreign Origin on the queue: 403");
    const auto post = [&](const std::string& path, const Headers& h = {}) { return c.post(path, "", "text/plain", h).status; };
    require(post("/studio/queue/" + id + "/up") == 204 && post("/studio/queue/" + id + "/down") == 204, "a waiting job moves");
    require(post("/studio/queue/job-1/up") == 404 && post("/studio/queue/resume") == 204, "unknown job 404, resume 204");
    require(post("/studio/queue/" + id + "/up", {{"Origin", "http://evil.example"}}) == 403, "foreign Origin on a move: 403");
    require(del("/studio/queue/" + id) == 204 && del("/studio/queue/" + id) == 404, "a waiting job is cancelled once");
    require(version() > before, "/studio/state tells the page that the queue changed");
    require(post_render(c, page) == 202 && del("/studio/queue") == 204, "DELETE /studio/queue clears the waiting jobs");
    const json left = get_json(c, "/studio/queue", "queue");
    for (const json& j : left["jobs"]) require(j["status"] != "waiting", "none is left waiting");
    poll_state(c, "waiting", "render behind an agent");
    for (int i = 0; i < 5; ++i) {
      require(get_json(c, "/studio/state", "waiting")["phase"] == "waiting", "state shows waiting behind the agent");
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    is_held = false;
    agent.join();
    poll_state(c, "done", "render after busy");
  }
  {
    for (const char* bad : {"/studio/output/..%5Csecret", "/studio/output/..", "/studio/output/a%2Fb.png"}) {
      const auto r = c.get(bad);
      require(r.status == 400, std::string("bad output name 400: ") + bad);
    }
    const auto missing = c.get("/studio/output/missing.png");
    require(missing.status == 404, "missing output 404");
    const auto got = c.get("/studio/output/" + first_name);
    require(got.status == 200 && got.header("Content-Type") == "image/png" && got.body == k_output,
            "GET /studio/output serves the finished render");
    require(got.header("Accept-Ranges") == "bytes", "and says that it takes ranges");
    struct Case { const char *range; int status; const char *body, *content_range; };
    for (const Case& k : {Case{"bytes=0-3", 206, "0123", "bytes 0-3/10"}, Case{"bytes=4-", 206, "456789", "bytes 4-9/10"},
                          Case{"bytes=8-99", 206, "89", "bytes 8-9/10"}, Case{"bytes=-2", 206, "89", "bytes 8-9/10"},
                          Case{"bytes=-99", 206, "0123456789", "bytes 0-9/10"}, Case{"bytes=5-5", 206, "5", "bytes 5-5/10"},
                          Case{"bytes=0-1,4-5", 200, "0123456789", ""}, Case{"bytes=6-2", 200, "0123456789", ""},
                          Case{"bytes=x", 200, "0123456789", ""}, Case{"lines=1-2", 200, "0123456789", ""}}) {
      const Response part = c.get("/studio/output/" + first_name, {{"Range", k.range}});
      require(part.status == k.status && part.body == k.body && part.header("Content-Range") == k.content_range,
              std::string(k.range) + ": " + std::to_string(part.status) + " '" + part.body + "' " + std::string(part.header("Content-Range")));
    }
    for (const char* past : {"bytes=10-", "bytes=99-100", "bytes=-0"}) {
      const Response none = c.get("/studio/output/" + first_name, {{"Range", past}});
      require(none.status == 416 && none.header("Content-Range") == "bytes */10", std::string(past) + ": 416");
    }
  }
  {
    const auto bad_json = c.post("/studio/render", "{bad");
    require(bad_json.status == 400, "bad page JSON 400");
    const json bad_ref = {{"prompt", "x"}, {"frames", 1}, {"refs", {{{"id", "deadbeefdeadbeef"}, {"kind", "picture"}}}}};
    const auto r = c.post("/studio/render", bad_ref.dump());
    require(r.status == 400 && r.body.find("deadbeefdeadbeef") != std::string::npos, "missing ref: synchronous 400");
    std::size_t files = 0;
    for (const auto& e : fs::directory_iterator(out_dir)) files += e.is_regular_file() ? 1 : 0;
    require(files == 28, "a rejected render leaves no empty output behind");  // 14 outputs + 14 sidecars
  }
  {  // loopback is the studio's only fence, against DNS rebinding and cross-site writes
    const std::size_t before = history_size();
    for (const char* host : {"evil.example", "evil.example:8765", "127.0.0.1.evil.example", "127.0.0.1:80x", "[::2]:8765"}) {
      const auto r = c.get("/studio/history", {{"Host", host}});
      require(r.status == 403, std::string("foreign Host '") + host + "': 403");
    }
    const auto page_403 = c.get("/studio", {{"Host", "evil.example"}});
    require(page_403.status == 403, "foreign Host: the page itself 403");
    const std::string no_host = serve_test::raw_exchange(server.port(), "GET /studio/history HTTP/1.1\r\nConnection: close\r\n\r\n");
    require(no_host.starts_with("HTTP/1.1 40"), "no Host: refused: " + no_host.substr(0, 120));
    const Response del_host = c.del("/studio/history/" + first_name, {{"Host", "evil.example"}});
    require(del_host.status == 403, "foreign Host: DELETE 403");
    for (const char* host : {"127.0.0.1:8765", "127.0.0.2:9000", "localhost:8765", "LOCALHOST", "[::1]:8765", "127.0.0.1"}) {
      const auto r = c.get("/studio/history", {{"Host", host}});
      require(r.status == 200, std::string("loopback Host '") + host + "': 200");
    }
    const std::string self = "127.0.0.1:" + std::to_string(server.port());
    for (const char* origin : {"http://evil.example", "http://127.0.0.1:9999", "https://127.0.0.1:8765", "null"}) {
      const Headers h{{"Origin", origin}};
      require(post_render(c, page, h) == 403, std::string("foreign Origin '") + origin + "' on render: 403");
      const Response del = c.del("/studio/history/" + first_name, h);
      require(del.status == 403, std::string("foreign Origin '") + origin + "' on DELETE: 403");
      Headers up = h;
      up.push_back({"X-Filename", "o.png"});
      const Response r = c.post("/studio/upload", "PNGDATA", "application/octet-stream", up);
      require(r.status == 403, std::string("foreign Origin '") + origin + "' on upload: 403");
    }
    const auto cross_read = c.get("/studio/history", {{"Origin", "http://evil.example"}});
    require(cross_read.status == 200, "Origin is checked on writes only");

    for (const char* type : {"text/plain", "text/plain;charset=UTF-8", "application/x-www-form-urlencoded"})
      require(post_render(c, page, {}, type) == 415, std::string("render as '") + type + "': 415");
    require(history_size() == before, "refused requests leave no trace");

    require(post_render(c, page, {{"Host", self}, {"Origin", "http://" + self}}, "application/json; charset=utf-8") == 202,
            "loopback Host and same Origin: render 202");
    poll_state(c, "done", "guarded render");
    require(post_render(c, page) == 202, "no Origin (curl, the CLI): render 202");
    poll_state(c, "done", "render without Origin");
    require(history_size() == before + 2, "both accepted renders land in history");
  }
  {
    const Response del = c.del("/studio/history/" + first_name);
    require(del.status == 204, "DELETE history 204");
    require(!fs::exists(out_dir / first_name), "DELETE removes the output");
    const Response unknown = c.del("/studio/history/nope.png");
    require(unknown.status == 400, "DELETE unknown 400");
  }
  const auto upload = [&](std::string_view bytes, const Headers& h) { return c.post("/studio/upload", bytes, "application/octet-stream", h); };
  const fs::path refs = out_dir / ".studio" / "refs";
  const auto stored = [&](const json& j, const char* ext) { return refs / (j["id"].get<std::string>() + ext); };
  {
    require(upload("PNGDATA", {}).status == 400, "upload without X-Filename: 400");
    require(upload("", {{"X-Filename", "a.png"}}).status == 400, "an empty upload: 400");
    const Response ok = upload("PNGDATA", {{"X-Filename", "my%20pic.png"}});
    require(ok.status == 200, "a small file in one request: " + ok.body);
    const json j = json::parse(ok.body);
    require(j["kind"] == "picture" && fs::file_size(stored(j, ".png")) == 7, "upload stores the ref");
    const Response bad = upload("x", {{"X-Filename", "bad.exe"}});
    require(bad.status == 400 && bad.body.find("unsupported file type") != std::string::npos, "an unsupported type says so: " + bad.body);
  }
  {
    constexpr std::size_t k_big = std::size_t(70) << 20;  // above the 64 MiB body limit of the API routes
    std::string body(k_big, '\0');
    for (std::size_t i = 0; i < body.size(); ++i) body[i] = char((i * 2654435761u) >> 13);
    Headers h{{"X-Filename", "big.mp4"}, {"X-Upload-Size", std::to_string(k_big)}};
    json last;
    for (std::size_t at = 0; at < k_big; at += cli::k_studio_upload_piece) {
      const Response res = upload(std::string_view(body).substr(at, cli::k_studio_upload_piece), h);
      require(res.status == 200, "a piece at " + std::to_string(at) + ": " + res.body);
      last = json::parse(res.body);
      if (at == 0) h.push_back({"X-Upload-Token", last["token"].get<std::string>()});
    }
    require(last["kind"] == "video" && fs::file_size(stored(last, ".mp4")) == k_big, "70 MiB in pieces is stored whole: " + last.dump());
    std::string on_disk;
    {
      std::ifstream f(stored(last, ".mp4"), std::ios::binary);
      on_disk.assign(std::istreambuf_iterator<char>(f), {});
    }
    require(on_disk == body, "and byte for byte");
    require(upload("x", h).status == 404, "a finished upload takes no more pieces");
  }
  {
    const Headers first{{"X-Filename", "p.png"}, {"X-Upload-Size", "6"}};
    const std::string token = json::parse(upload("abc", first).body)["token"].get<std::string>();
    Headers next = first;
    next.push_back({"X-Upload-Token", token});
    next.push_back({"X-Upload-Offset", "2"});
    require(upload("def", next).status == 409, "a piece out of place: 409");
    require(upload("def", {{"X-Filename", "p.png"}, {"X-Upload-Token", "nope"}}).status == 404, "an unknown token: 404");
    require(upload("abcdefg", first).status == 400, "more than the declared size: 400");
    require(upload("a", {{"X-Filename", "p.png"}, {"X-Upload-Size", "six"}}).status == 400, "a size that is no number: 400");
    require(upload("a", {{"X-Filename", "huge.mp4"}, {"X-Upload-Size", std::to_string(cli::k_studio_max_upload + 1)}}).status == 413,
            "upload above 2 GiB: 413 at the first piece");
    for (const auto& e : fs::directory_iterator(refs)) require(e.path().extension() != ".part", "failed uploads leave nothing behind");
  }
  const auto declares = [&](const std::string& path, std::uint64_t bytes) {
    return serve_test::raw_exchange(server.port(), "POST " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n"
                                    "Content-Type: application/json\r\nContent-Length: " + std::to_string(bytes) + "\r\n\r\n");
  };
  require(declares("/studio/upload", cli::k_studio_upload_piece + 1).starts_with("HTTP/1.1 413"), "one piece is at most 8 MiB");
  require(declares("/studio/render", std::uint64_t(2) << 20).starts_with("HTTP/1.1 413"), "a page state is at most 1 MiB");
  require(declares("/v1/videos", (std::uint64_t(64) << 20) + 1).starts_with("HTTP/1.1 413"), "other routes keep the --max-body-mb limit");
  studio.stop();
  require(post_render(c, page) == 503, "no render after a stop");
  server.stop();
}

void test_studio_cli() {
  for (const char* host : {"127.0.0.1", "127.0.0.2", "127.255.255.254", "localhost", "LocalHost", "::1", "[::1]"})
    require(cli::is_loopback(host), std::string("loopback: ") + host);
  for (const char* host :
       {"0.0.0.0", "", "192.168.1.5", "128.0.0.1", "127.0.0", "127.0.0.1.5", "127.0.0.256", "::", "example.com", "localhost.evil.com"})
    require(!cli::is_loopback(host), std::string("not loopback: '") + host + "'");

  const auto parsed = [](const std::vector<std::string>& args, bool is_studio_cmd) { return cli::parse_serve_args(args, is_studio_cmd); };
  require(parsed({"--studio", "--port", "9000"}, false).studio && !parsed({"--port", "9000"}, false).studio, "--studio turns it on");
  require(parsed({}, true).open_browser && !parsed({"--studio=off"}, false).studio, "tela studio opens a browser");
  require(!check::error_of([&] { (void)parsed({"--studio", "--listen", "0.0.0.0:80"}, false); }).empty(), "the order of the flags does not matter");

  cli::ServeConfig cfg;
  cli::enable_studio(cfg, true);
  require(cfg.studio && cfg.open_browser, "studio command sets studio and open_browser");
  require(cfg.host == "127.0.0.1" && cfg.port == 8765, "studio command defaults to 127.0.0.1:8765");
  cli::ServeConfig flag;
  cli::enable_studio(flag, false);
  require(flag.studio && !flag.open_browser, "--studio does not open a browser");

  cli::ServeConfig open_bind;
  open_bind.host = "0.0.0.0";
  require(check::error_of([&] { cli::enable_studio(open_bind, false); }).find("loopback") != std::string::npos,
          "--studio on 0.0.0.0 throws mentioning loopback");
  cli::ServeConfig lan;
  lan.host = "192.168.1.5";
  require(!check::error_of([&] { cli::enable_studio(lan, true); }).empty(), "tela studio on a LAN address throws");
  require(cli::studio_url("localhost", 8766) == "http://127.0.0.1:8766/studio", "localhost opens as 127.0.0.1");
  require(cli::studio_url("127.0.0.2", 8767) == "http://127.0.0.2:8767/studio", "the URL names the listen address");
  require(cli::studio_url("::1", 8765) == "http://[::1]:8765/studio", "an IPv6 listen address is bracketed");

  for (const char* a : {"127.0.0.1", "127.0.0.1:8765", "localhost:1", "[::1]", "[::1]:8765", "127.9.9.9:65535"})
    require(cli::is_loopback_authority(a), std::string("loopback authority: ") + a);
  for (const char* a : {"", ":8765", "127.0.0.1:", "127.0.0.1:x", "[::1", "evil.example", "localhost.:80", "::1", "10.0.0.1:8765"})
    require(!cli::is_loopback_authority(a), std::string("not a loopback authority: '") + a + "'");
}

}

int main() {
  return check::run("studio_serve", [] {
    test_studio_cli();
    test_studio_off();
    test_studio_routes();
  });
}
