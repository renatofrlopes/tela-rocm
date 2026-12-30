#include "studio_store.h"  // tela-rocm

#include "core/parse.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <chrono>
#include <atomic>
#include <cstdio>
#include <fstream>
#include <set>
#include <vector>

namespace tela::cli::studio {

namespace fs = std::filesystem;
using nlohmann::json;

namespace {

constexpr std::string_view k_sidecar_ext = ".studio.json";

std::string lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
  return s;
}

bool in(const std::string& ext, std::initializer_list<std::string_view> list) {
  return std::find(list.begin(), list.end(), ext) != list.end();
}

std::string ref_kind(const std::string& ext) {  // ext lowercase, no dot; empty when unsupported
  if (in(ext, {"png", "jpg", "jpeg", "webp"})) return "picture";
  if (in(ext, {"mp4", "mov", "webm", "mkv"})) return "video";
  if (in(ext, {"wav", "mp3", "flac", "ogg", "m4a"})) return "audio";
  return {};
}

std::string num(double v) {  // shortest round-trip form: 1.0 -> "1", 0.75 -> "0.75"
  char buf[40];
  const auto r = std::to_chars(buf, buf + sizeof(buf), v);
  return std::string(buf, r.ptr);
}

bool is_id(std::string_view id) {  // lowercase hex only, so ref_path cannot walk out of refs/
  return id.size() == 16 && std::all_of(id.begin(), id.end(), [](unsigned char c) { return std::isxdigit(c) && !std::isupper(c); });
}

bool is_job_id(std::string_view id) {  // job-<digits>, as Queue numbers them: never a path
  return id.size() > 4 && id.starts_with("job-") &&
         std::all_of(id.begin() + 4, id.end(), [](unsigned char c) { return std::isdigit(c); });
}

std::int64_t unix_seconds(fs::file_time_type t) {  // not every standard library has clock_cast
  const auto age = std::chrono::duration_cast<std::chrono::seconds>(fs::file_time_type::clock::now() - t);
  return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch() - age).count();
}

fs::path sidecar_of(fs::path output) { return output += k_sidecar_ext; }

constexpr std::string_view k_advanced[] = {  // the page's box only: never device, reset or models, never a path
    "sampler", "shift", "step-cache", "window-frames", "window-overlap", "window-rope", "window-blend", "crf"};

std::string advanced_key(std::string key) {  // `_` and `-` spell the same option, as in serve.h's parse_options
  key = lower(std::move(key));
  std::replace(key.begin(), key.end(), '_', '-');
  if (std::find(std::begin(k_advanced), std::end(k_advanced), key) == std::end(k_advanced))
    throw BadRequest("advanced option '" + key + "' cannot be set from the studio; allowed: sampler, shift, "
                     "step-cache, window-frames, window-overlap, window-rope, window-blend, crf", "advanced");
  return key;
}

const std::string& lora_file(const std::string& file) {  // relative to loras/, as /studio/models lists them
  const fs::path p = parse::path_from_utf8(file);
  if (p.has_root_name() || p.has_root_directory() || file.find("..") != std::string::npos ||
      file.find_first_of(":\\") != std::string::npos)
    throw BadRequest("LoRA '" + file + "' must be a path relative to loras/ without traversal", "loras");
  return file;
}

const std::string& checkpoint_name(const std::string& name) {  // as /v1/videos checks 'model'
  bool is_bare = name.find(':') == std::string::npos;  // no drive prefix or alternate stream
  try {
    validate_model_id(name);
  } catch (const BadRequest&) {
    is_bare = false;
  }
  if (!is_bare) throw BadRequest("checkpoint '" + name + "' must be a bare file name under diffusion_models/", "checkpoint");
  return name;
}

struct File {  // os::open_file_write takes wide paths on Windows; closes on every exit path
  std::FILE* fp;
  explicit File(const fs::path& path) : fp(os::open_file_write(path)) {}
  ~File() { if (fp) std::fclose(fp); }
  File(const File&) = delete;
  File& operator=(const File&) = delete;
  bool write(const char* p, std::size_t n) { return fp && std::fwrite(p, 1, n, fp) == n; }
  bool close() {
    const bool is_ok = fp && std::fclose(fp) == 0;
    fp = nullptr;
    return is_ok;
  }
};

void write_atomic(const fs::path& path, const std::string& text) {
  fs::path part = path;
  part += ".part";
  {
    File f(part);
    if (!f.write(text.data(), text.size()) || !f.close()) throw std::runtime_error("cannot write " + part.string());
  }
  os::atomic_replace(part, path);
}

json read_json(const fs::path& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return json();
  return json::parse(f, nullptr, false);
}

}

Store::Store(fs::path output_dir) : dir_(std::move(output_dir)), refs_(dir_ / ".studio" / "refs"), jobs_(dir_ / ".studio" / "jobs") {
  fs::create_directories(refs_);
  fs::create_directories(jobs_);
}

Upload::Upload(fs::path name, std::string ext, fs::path part, std::uint64_t size)
    : name_(std::move(name)), part_(std::move(part)), ext_(std::move(ext)), size_(size), file_(os::open_file_write(part_)) {
  if (!file_) throw std::runtime_error("cannot write " + parse::utf8_from_path(part_));
}

Upload::~Upload() {
  if (file_) std::fclose(file_);
  std::error_code ec;
  fs::remove(part_, ec);  // already moved if finish_ref kept it
}

void Upload::append(std::string_view bytes) {
  if (bytes.size() > size_ - received_)
    throw BadRequest("upload did not deliver exactly " + std::to_string(size_) + " bytes", "file");
  if (std::fwrite(bytes.data(), 1, bytes.size(), file_) != bytes.size())
    throw std::runtime_error("cannot write " + parse::utf8_from_path(part_));
  hash_.update(bytes.data(), bytes.size());
  received_ += bytes.size();
}

std::unique_ptr<Upload> Store::begin_ref(std::string_view filename, std::uint64_t size) const {
  const fs::path name = parse::path_from_utf8(std::string(filename));
  std::string ext = lower(parse::utf8_from_path(name.extension()));
  if (!ext.empty()) ext.erase(0, 1);
  if (ref_kind(ext).empty()) throw BadRequest("unsupported file type '" + std::string(filename) + "'", "filename");
  static std::atomic<std::uint64_t> seq{0};  // one temp file per upload: they run side by side
  fs::path part = refs_ / ("upload-" + std::to_string(os::process_id()) + "-" + std::to_string(seq.fetch_add(1)) + ".part");
  return std::unique_ptr<Upload>(new Upload(name, std::move(ext), std::move(part), size));
}

std::pair<std::string, std::string> Store::finish_ref(Upload& upload) {
  const bool is_closed = std::fclose(std::exchange(upload.file_, nullptr)) == 0;
  if (!upload.is_complete()) throw BadRequest("upload did not deliver exactly " + std::to_string(upload.size_) + " bytes", "file");
  if (!is_closed) throw std::runtime_error("cannot write " + parse::utf8_from_path(upload.part_));
  const std::string id = upload.hash_.hex16();
  std::string kind = ref_kind(upload.ext_);  // identical bytes under another extension reuse the stored file and kind
  if (const fs::path have = ref_path(id); !have.empty()) {
    std::string have_ext = lower(have.extension().string());
    if (!have_ext.empty()) have_ext.erase(0, 1);
    kind = ref_kind(have_ext);
  } else {
    os::atomic_replace(upload.part_, refs_ / (id + "." + upload.ext_), true);
  }

  const std::lock_guard<std::mutex> lock(index_mu_);
  json index = read_json(refs_ / "index.json");
  if (!index.is_object()) index = json::object();
  index[id] = parse::utf8_from_path(upload.name_.filename());
  write_atomic(refs_ / "index.json", index.dump());
  return {id, kind};
}

fs::path Store::ref_path(std::string_view id) const {
  if (!is_id(id)) return {};
  std::error_code ec;
  for (const fs::directory_entry& e : fs::directory_iterator(refs_, ec))
    if (e.path().stem().string() == id) return e.path();
  return {};
}

output_name::ReservedPath Store::reserve_output(const json& s) const {
  output_name::Fields f;
  f.prompt = s.value("prompt", std::string{});
  f.seed = s.value("seed", std::uint64_t{0});
  f.frames = s.value("frames", 0);
  const std::string size = s.value("size", std::string{});
  if (const std::size_t x = size.find('x'); x != std::string::npos) {
    std::from_chars(size.data(), size.data() + x, f.width);
    std::from_chars(size.data() + x + 1, size.data() + size.size(), f.height);
  }
  f.model = parse::utf8_from_path(parse::path_from_utf8(s.value("checkpoint", std::string{})).stem());
  if (s.contains("quant") && s["quant"].is_object()) f.quant = s["quant"].value("dit", std::string{});
  if (s.contains("refs") && s["refs"].is_array()) {
    const json index = read_json(refs_ / "index.json");
    for (const json& r : s["refs"]) {
      if (r.value("kind", std::string{}) != "video") continue;
      const std::string id = r.value("id", std::string{});
      if (index.is_object() && index.contains(id) && index[id].is_string())
        f.guide = parse::utf8_from_path(parse::path_from_utf8(index[id].get<std::string>()).stem());
      break;
    }
  }
  return output_name::reserve(output_name::Spec{.output = dir_}, f);  // a directory: auto-name, .png when frames == 1
}

void Store::write_sidecar(const fs::path& output, json page_state, double seconds) const {
  if (seconds > 0) page_state["render"] = {{"seconds", seconds}};
  write_atomic(sidecar_of(output), page_state.dump(2));
}

json Store::history(int limit) const {
  struct Item {
    fs::file_time_type time;
    fs::path path;
    bool is_job;
  };
  std::vector<Item> found;
  std::error_code ec;
  for (const fs::directory_entry& e : fs::directory_iterator(dir_, ec)) {
    if (!e.is_regular_file(ec) || e.path().string().ends_with(k_sidecar_ext)) continue;
    if (fs::exists(sidecar_of(e.path()), ec)) found.push_back({e.last_write_time(ec), e.path(), false});
  }
  for (const fs::directory_entry& e : fs::directory_iterator(jobs_, ec))
    if (is_job_id(e.path().stem().string()) && e.path().extension() == ".json") found.push_back({e.last_write_time(ec), e.path(), true});
  std::sort(found.begin(), found.end(), [](const Item& a, const Item& b) { return a.time > b.time; });

  std::set<std::string> refs;
  for (const fs::directory_entry& e : fs::directory_iterator(refs_, ec)) refs.insert(e.path().stem().string());
  json out = json::array();
  for (const Item& item : found) {
    if (int(out.size()) >= limit) break;
    json entry = {{"date", unix_seconds(item.time)}, {"seconds", 0.0}, {"error", ""}};
    json state = read_json(item.is_job ? item.path : sidecar_of(item.path));
    if (!state.is_object()) continue;  // corrupt: not listed
    if (item.is_job) {
      json job = std::move(state);
      state = job.value("state", json());
      if (!state.is_object()) continue;
      for (const char* key : {"status", "error", "seconds"})
        if (job.contains(key)) entry[key] = job[key];
      entry["name"] = item.path.stem().string();
    } else {
      const std::string name = item.path.filename().string();
      entry.update({{"name", name}, {"output", item.path.string()}, {"thumb_frame", name}, {"status", "done"}});
      if (state.contains("render") && state["render"].is_object()) entry["seconds"] = state["render"].value("seconds", 0.0);
      state.erase("render");
    }
    json missing = json::array();
    const auto check = [&](const std::string& id) {
      if (!id.empty() && !refs.contains(id) && std::find(missing.begin(), missing.end(), id) == missing.end()) missing.push_back(id);
    };
    if (state.contains("refs") && state["refs"].is_array())
      for (const json& r : state["refs"]) check(r.value("id", std::string{}));
    check(state.value("first_frame", std::string{}));
    check(state.value("last_frame", std::string{}));
    entry["state"] = std::move(state);
    entry["missing_refs"] = std::move(missing);
    out.push_back(std::move(entry));
  }
  return out;
}

void Store::write_job(const std::string& id, const json& job) const {
  if (!is_job_id(id)) throw std::runtime_error("invalid studio job id " + id);
  write_atomic(jobs_ / (id + ".json"), job.dump(2));
}

bool Store::remove_job(std::string_view id) const {
  std::error_code ec;
  return is_job_id(id) && fs::remove(jobs_ / (std::string(id) + ".json"), ec);
}

void Store::save_queue(const json& jobs) const { write_atomic(dir_ / ".studio" / "queue.json", jobs.dump()); }

json Store::load_queue() const {
  json jobs = read_json(dir_ / ".studio" / "queue.json");
  json out = json::array();
  if (!jobs.is_array()) return out;
  for (json& j : jobs) {
    if (!j.is_object() || !j.contains("state") || !j["state"].is_object()) continue;
    const fs::path name = j.contains("output") && j["output"].is_string() ? parse::path_from_utf8(j["output"].get<std::string>()) : fs::path();
    std::error_code ec;
    if (!name.empty() && name.filename() == name && fs::is_regular_file(dir_ / name, ec) && fs::file_size(dir_ / name, ec) == 0 && !ec)
      fs::remove(dir_ / name, ec);
    out.push_back(std::move(j));
  }
  return out;
}

void Store::remove(std::string_view output_name) const {
  const fs::path name{std::string(output_name)};
  if (name.empty() || name.filename() != name || name == "." || name == "..") throw BadRequest("invalid output name", "name");
  const fs::path out = dir_ / name;
  std::error_code ec;
  if (name.string().ends_with(k_sidecar_ext) || !fs::is_regular_file(out, ec) || !fs::is_regular_file(sidecar_of(out), ec))
    throw BadRequest("not a studio output: " + name.string(), "name");  // only files with a sidecar, never a sidecar
  fs::remove(out, ec);
  fs::remove(sidecar_of(out), ec);
}

RenderSpec to_spec(const json& s, const Store& store, const fs::path& out) {
  RenderSpec job;
  job.out = out.string();
  job.is_studio = true;
  const auto text = [&](const char* key) { return s.contains(key) && s[key].is_string() ? s[key].get<std::string>() : std::string{}; };
  const auto ref = [&](const std::string& id, const char* field) {
    const fs::path p = store.ref_path(id);
    if (p.empty()) throw BadRequest("unknown reference '" + id + "'", field);
    return p.string();
  };
  const char* current = "state";
  try {
    if (!s.is_object()) throw BadRequest("page state must be an object", "state");
    job.prompt = text("prompt");
    job.prompt_neg = text("prompt_neg");
    current = "size", job.size = text("size");
    if (!job.size.empty()) apply_size_dims(job.size, job.width, job.height, job.options, "size");
    if (const std::string audio = text("audio"); !audio.empty()) {
      if (!is_audio_mode_word(audio)) throw BadRequest("audio must be forced, generate or none, got '" + audio + "'", "audio");
      job.options.push_back("audio=" + audio);
    }
    current = "frames", job.frames = s.value("frames", 0);
    if (job.frames == 0 && is_image_output_ext(out)) job.frames = 1;
    current = "seed", job.seed = s.value("seed", std::uint64_t{0});
    current = "cfg", job.cfg = s.value("cfg", 0.0f);

    current = "refs";
    if (s.contains("refs"))
      for (const json& r : s.at("refs")) {
        std::string spec = ref(r.at("id").get<std::string>(), "refs");
        if (const std::string size = r.value("size", std::string{}); !size.empty()) spec += ":" + size;
        job.refs.push_back(std::move(spec));
      }
    if (const std::string id = text("first_frame"); !id.empty()) job.options.push_back("first-frame=" + ref(id, "first_frame"));
    if (const std::string id = text("last_frame"); !id.empty()) job.options.push_back("last-frame=" + ref(id, "last_frame"));

    if (const std::string ck = text("checkpoint"); !ck.empty()) job.options.push_back("checkpoint=" + checkpoint_name(ck));
    current = "quant";
    if (s.contains("quant"))
      for (const auto& [part, v] : s["quant"].items())
        if (v.is_string() && !v.get<std::string>().empty()) job.options.push_back("quant=" + part + "=" + v.get<std::string>());

    current = "loras";
    job.options.push_back("lora=none");  // first, so the server's own --lora defaults do not stack with the page's
    if (s.contains("loras"))
      for (const json& l : s["loras"]) {
        const std::string file = l.value("file", std::string{});
        if (file.empty()) continue;
        job.options.push_back("lora=" + lora_file(file) + ":" + num(l.value("strength", 1.0)) + ":" + l.value("mode", std::string("fold")));
      }

    current = "spark";
    if (s.contains("spark")) {
      const json& sp = s["spark"];
      job.options.push_back(std::string("spark=") + (sp.value("on", false) ? "on" : "off"));
      if (sp.contains("topk")) job.options.push_back("spark-topk=" + num(sp["topk"].get<double>()));
      if (sp.contains("warmup")) job.options.push_back("spark-warmup=" + num(sp["warmup"].get<double>()));
    }
    current = "steps";
    if (const int steps = s.value("steps", 0); steps > 0) job.options.push_back("steps=" + std::to_string(steps));
    current = "advanced";
    if (s.contains("advanced"))
      for (const auto& [raw, v] : s["advanced"].items()) {
        const std::string k = advanced_key(raw);
        if (k == "crf") {  // the encoder's setting, not an engine option
          const std::string text = v.is_string() ? v.get<std::string>() : v.dump();
          int crf = -1;
          const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), crf);
          if (ec != std::errc{} || end != text.data() + text.size() || crf < 0 || crf > 51)
            throw BadRequest("crf must be an integer 0-51, got '" + text + "'", "crf");
          job.video_encode.crf = crf;
          job.video_flags.has_crf = true;
          continue;
        }
        job.options.push_back(k + "=" + (v.is_string() ? v.get<std::string>() : v.dump()));
      }
  } catch (const json::exception& e) {
    throw BadRequest(std::string(current) + ": " + e.what(), current);
  }
  return job;
}

}
