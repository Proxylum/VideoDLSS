#include "viewport/FrameStore.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <string_view>

#include "convert/ColorPlan.h"
#include "passes/ControlMaskPass.h"
#include "pipeline/PassVersions.h"
#include "util/Error.h"
#include "util/Half.h"
#include "util/Log.h"

namespace dlssvid {

namespace {

TextureKind KindForManifest(const Manifest& m) {
    // PR-8: the control mask is colour - ToRgba16f scales U16 to [0, 1] and shows one grey channel grey (as a Scalar it would be raw
    // 0..65535, white everywhere); the general rule for mask_* stays
    if (m.pass == kControlMaskPass) return TextureKind::Color;
    if (const auto k = m.Kind()) {
        switch (*k) {
            case PassKind::DepthRaw:
            case PassKind::DepthDlss: return TextureKind::Scalar;
            case PassKind::MvRaw:
            case PassKind::MvDlss: return TextureKind::Mv;
            case PassKind::Mask: return TextureKind::Mask;
            default: return TextureKind::Color;
        }
    }
    if (m.channels.size() == 1) return m.pixelType == PixelType::U8 ? TextureKind::Mask : TextureKind::Scalar;
    if (m.channels.size() == 2) return TextureKind::Mv;
    return TextureKind::Color;
}

DXGI_FORMAT FormatFor(TextureKind k) {
    switch (k) {
        case TextureKind::Color: return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case TextureKind::Scalar: return DXGI_FORMAT_R32_FLOAT;
        case TextureKind::Mv: return DXGI_FORMAT_R32G32_FLOAT;
        case TextureKind::Mask: return DXGI_FORMAT_R8_UNORM;
        default: return DXGI_FORMAT_UNKNOWN;
    }
}

// halves -> floats, four at a time with F16C (a 1080p depth pass: ~1 ms instead of ~7 ms through Get / Set)
void HalvesToFloats(const uint16_t* src, float* dst, size_t n) {
    static const bool f16c = HasF16C();
    size_t i = 0;
    if (f16c)
        for (; i + 4 <= n; i += 4) _mm_storeu_ps(dst + i, _mm_cvtph_ps(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(src + i))));
    for (; i < n; ++i) dst[i] = HalfToFloat(src[i]);
}

// Repack a pass image into the texture layout of its kind and compute statistics.
void Prepare(PassImage& img, TextureKind kind, float& minV, float& maxV, float& maxMag) {
    minV = 0.f;
    maxV = 1.f;
    maxMag = 1.f;
    switch (kind) {
        case TextureKind::Color: {
            if (img.type == PixelType::F16 && img.channels.size() == 4) break;  // already RGBA16F
            img = ToRgba16f(img);
            break;
        }
        case TextureKind::Scalar: {
            if (img.type == PixelType::F16 && img.channels.size() == 1) {  // EXR half: the common case, bulk
                PassImage out;
                out.Allocate(img.width, img.height, PixelType::F32, {"Z"});
                HalvesToFloats(img.As<uint16_t>(), out.As<float>(), static_cast<size_t>(img.width) * img.height);
                img = std::move(out);
            } else if (img.type != PixelType::F32 || img.channels.size() != 1) {
                PassImage out;
                out.Allocate(img.width, img.height, PixelType::F32, {"Z"});
                for (uint32_t y = 0; y < img.height; ++y)
                    for (uint32_t x = 0; x < img.width; ++x) out.Set(x, y, 0, img.Get(x, y, 0));
                img = std::move(out);
            }
            // min / max of the finite samples: v - v is 0 only for a finite v (NaN and inf give NaN), no branch to mispredict
            const float* d = img.As<float>();
            const size_t n = static_cast<size_t>(img.width) * img.height;
            float lo = std::numeric_limits<float>::infinity(), hi = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < n; ++i) {
                const float v = d[i];
                const bool finite = v - v == 0.f;
                lo = finite && v < lo ? v : lo;
                hi = finite && v > hi ? v : hi;
            }
            if (lo <= hi) {
                minV = lo;
                maxV = hi;
            } else {  // nothing finite
                minV = 0.f;
                maxV = 1.f;
            }
            break;
        }
        case TextureKind::Mv: {
            if (img.type == PixelType::F16 && img.channels.size() == 2) {  // EXR half u, v interleaved: bulk
                PassImage out;
                out.Allocate(img.width, img.height, PixelType::F32, {"u", "v"});
                HalvesToFloats(img.As<uint16_t>(), out.As<float>(), static_cast<size_t>(img.width) * img.height * 2);
                img = std::move(out);
            } else if (img.type != PixelType::F32 || img.channels.size() != 2) {
                PassImage out;
                out.Allocate(img.width, img.height, PixelType::F32, {"u", "v"});
                for (uint32_t y = 0; y < img.height; ++y)
                    for (uint32_t x = 0; x < img.width; ++x) {
                        out.Set(x, y, 0, img.Get(x, y, 0));
                        out.Set(x, y, 1, img.channels.size() > 1 ? img.Get(x, y, 1) : 0.f);
                    }
                img = std::move(out);
            }
            const float* d = img.As<float>();
            float m = 0.f;
            for (size_t i = 0; i < static_cast<size_t>(img.width) * img.height; ++i) {
                const float mag2 = d[2 * i] * d[2 * i] + d[2 * i + 1] * d[2 * i + 1];  // the max of squares, one sqrt
                if (std::isfinite(mag2)) m = std::max(m, mag2);
            }
            m = std::sqrt(m);
            maxMag = std::max(m, 1e-3f);
            minV = 0.f;
            maxV = maxMag;
            break;
        }
        case TextureKind::Mask: {
            if (img.type != PixelType::U8 || img.channels.size() != 1) {
                PassImage out;
                out.Allocate(img.width, img.height, PixelType::U8, {"A"});
                const float scale = img.type == PixelType::U16 ? 255.f / 65535.f : (img.type == PixelType::U8 ? 1.f : 255.f);
                for (uint32_t y = 0; y < img.height; ++y)
                    for (uint32_t x = 0; x < img.width; ++x) out.Set(x, y, 0, img.Get(x, y, 0) * scale);
                img = std::move(out);
            }
            break;
        }
        default: break;
    }
}

constexpr int64_t kWalkLimit = 48;  // decode forward instead of seeking when the target is this close ahead

}  // namespace

// ---- sources -----------------------------------------------------------------------------------

std::optional<ViewportSource> FrameStore::PassFolderSource(const std::filesystem::path& dir, const std::string& name, const std::string& pass,
                                                           const std::string& version) {
    ViewportSource s;
    s.manifest = std::make_shared<const Manifest>(Manifest::Load(dir));
    if (s.manifest->IsDataPass()) return std::nullopt;  // a data pass (scenes, PR-13): no frames to show
    s.name = name;
    s.pass = pass;
    s.version = version;
    s.path = dir;
    s.kind = KindForManifest(*s.manifest);
    s.firstFrame = s.manifest->firstFrame;
    s.lastFrame = s.manifest->lastFrame;
    s.width = s.manifest->width;
    s.height = s.manifest->height;
    s.fps = s.manifest->fps;
    s.isStatic = s.manifest->IsStatic();
    return s;
}

std::vector<ViewportSource> FrameStore::DiscoverPasses(const std::filesystem::path& passesRoot) {
    std::vector<ViewportSource> out;
    if (!std::filesystem::is_directory(passesRoot)) return out;
    for (const auto& entry : std::filesystem::directory_iterator(passesRoot)) {
        if (!entry.is_directory() || !Manifest::Exists(entry.path())) continue;
        try {
            // the folder, as the versions (PassVersions.h) and the pipeline name it; by the manifest's pass the NR masks mask_ui /
            // mask_ignore / mask_face / mask_skin (all "mask") were one source and exported from <root>/mask (TASK-0063)
            const std::string folder = entry.path().filename().string();
            if (auto s = PassFolderSource(entry.path(), folder, folder)) out.push_back(std::move(*s));
        } catch (const std::exception& e) {
            Log()->warn("pass folder {} skipped: {}", entry.path().string(), e.what());
        }
    }
    std::sort(out.begin(), out.end(), [](const ViewportSource& a, const ViewportSource& b) { return a.name < b.name; });
    return out;
}

std::vector<ViewportSource> FrameStore::DiscoverPassVersions(const std::filesystem::path& passesRoot) {
    std::vector<ViewportSource> out;
    if (!std::filesystem::is_directory(passesRoot)) return out;
    for (const auto& v : ListPassVersions(passesRoot)) {
        if (v.current) continue;
        try {
            if (auto s = PassFolderSource(v.dir, VersionSourceName(v.pass, v.id), v.pass, v.id)) out.push_back(std::move(*s));
        } catch (const std::exception& e) {
            Log()->warn("pass version {} skipped: {}", v.dir.string(), e.what());
        }
    }
    std::sort(out.begin(), out.end(), [](const ViewportSource& a, const ViewportSource& b) { return a.name < b.name; });
    return out;
}

namespace {
// TASK-0076: NVDEC's refusal of a file met by a loader as a verdict (the layout unknown to the probe, a later frame or part) - on the stream on this
// machine: kept for the process, so a new set of sources does not forget it (the plan would let a run start until a frame refuses again)
// (keyed by the path and checked against the file's size and time: a result written again on the same path is another stream)
struct RefusedFile {
    uintmax_t size = 0;
    std::filesystem::file_time_type time{};
    DecodeSupport support;
};
std::mutex refusedFilesMutex;
std::map<std::string, RefusedFile> refusedFiles;

// the file as one key however its path is written (separators, «..», letter case on Windows): the project's path and a loader's
std::string RefusedKey(const std::filesystem::path& file) {
    std::error_code ec;
    std::filesystem::path p = std::filesystem::weakly_canonical(file, ec);
    if (ec || p.empty()) p = std::filesystem::absolute(file, ec).lexically_normal();
    if (ec || p.empty()) p = file.lexically_normal();
    return p.make_preferred().string();
}

bool SameFile(const std::filesystem::path& file, const RefusedFile& r) {
    std::error_code e1, e2;
    const auto size = std::filesystem::file_size(file, e1);
    const auto time = std::filesystem::last_write_time(file, e2);
    return !e1 && !e2 && size == r.size && time == r.time;
}

// TASK-0076: a video that cannot be decoded here is said once per process at warning level - the GUI sets its sources again on many
// occasions (a preview, a mask, the result let go), each would say it again
bool SaidOnce(const std::string& what) {
    static std::mutex mutex;
    static std::set<std::string> said;
    std::lock_guard<std::mutex> lock(mutex);
    return said.insert(what).second;
}
}  // namespace

void FrameStore::ProbeSourceLook(const std::filesystem::path& file) {
    std::error_code ec;
    if (file.empty() || !std::filesystem::exists(file, ec)) return;
    try {
        const VideoDecoder look(file, VideoDecoder::Probe());
    } catch (const std::exception&) {  // the reader that needs it says why (the plan's probe, VideoSource)
    }
}

std::optional<ViewportSource> FrameStore::VideoSource(const std::string& name, const std::filesystem::path& file) {
    if (file.empty() || !std::filesystem::exists(file)) return std::nullopt;
    try {
        VideoDecoder::Options options = VideoDecoder::Probe();
        // TASK-0078: no look of its own (frames for the viewport); TC-2 review r2: the look a probe cached is taken (ProbeSourceLook of the
        // source and the result (r10), before the sources are set: AppModel::reloadSources (r3) and `dlssvid render` (r4); none cached: the
        // tags alone) - the viewport reads the video as info and the card do (View(): a mixed-signalling video by its first frame, not by its
        // codec parameters)
        options.colorProbe = false;
        options.colorFromCache = true;
        VideoDecoder dec(file, options);
        const VideoStreamInfo& info = dec.Info();
        ViewportSource s;
        s.name = name;
        s.path = file;
        s.isVideo = true;
        s.kind = TextureKind::Color;
        s.firstFrame = 0;
        int64_t frames = info.frameCount;
        if (frames <= 0 && info.durationUs > 0 && info.frameRate.num > 0)  // MKV/MOV without nb_frames: estimate from the duration
            frames = static_cast<int64_t>(std::llround(static_cast<double>(info.durationUs) * info.frameRate.ToDouble() / 1e6));
        s.lastFrame = frames > 0 ? frames - 1 : -1;
        s.width = info.width;
        s.height = info.height;
        s.fps = info.frameRate;
        s.sar = info.sar;
        s.color = ResolveColor(info).View();
        s.hasColor = true;
        s.hardwareOnly = info.hardwareOnly;
        {
            std::error_code e1, e2;
            s.fileSize = std::filesystem::file_size(file, e1);
            s.fileTime = std::filesystem::last_write_time(file, e2);
        }
        if (info.hardwareOnly) {
            std::lock_guard<std::mutex> lock(refusedFilesMutex);
            if (const auto it = refusedFiles.find(RefusedKey(file)); it != refusedFiles.end()) {  // met before (TASK-0076)
                if (SameFile(file, it->second)) s.undecodable = it->second.support;
                else refusedFiles.erase(it);  // the file was replaced: its verdict is not this one's
            }
        }
        if (info.hardwareOnly && !s.undecodable)  // TASK-0076: asked once here (the answer is cached), not by a decoder on every frame
            if (DecodeSupport d = CheckDecodeSupport(info); !d.Ok()) {
                Log()->log(SaidOnce(file.string()) ? spdlog::level::warn : spdlog::level::debug, "video {} ('{}') cannot be decoded here: {}",
                           file.string(), name, d.why);
                s.undecodable = std::move(d);
            }
        return s;
    } catch (const std::exception& e) {
        Log()->warn("video {} not usable as source '{}': {}", file.string(), name, e.what());
        return std::nullopt;
    }
}

FrameStore::FrameStore(D3D12Device& device, const Options& options) : device_(device), options_(options) {
    const int threads = options_.loaderThreads > 0 ? options_.loaderThreads : std::clamp(static_cast<int>(std::thread::hardware_concurrency()) / 2, 2, 4);
    for (int i = 0; i < threads; ++i) loaders_.emplace_back([this] { LoaderMain(); });
}

FrameStore::~FrameStore() {
    {
        // Under the mutex, or a loader between its predicate check and the wait misses the notification and the
        // join below never returns (incident 2026-09-22: a CI test process stuck after passing, one loader asleep).
        std::lock_guard<std::mutex> lock(mutex_);
        stop_ = true;
    }
    cv_.notify_all();
    loadedCv_.notify_all();
    for (auto& t : loaders_)
        if (t.joinable()) t.join();
}

void FrameStore::SetSources(std::vector<ViewportSource> sources) {
    std::unique_lock<std::mutex> lock(mutex_);
    // TASK-0076: nothing is queued while the loads of the old sources end (a load's requeue, a retry from a loader): they would load
    // more on the old runtimes and keep this wait going; their marks go now
    resetting_ = true;
    queue_.clear();
    queued_.clear();
    askedInFlight_.clear();
    retriedInFlight_.clear();
    idleCv_.wait(lock, [&] { return inFlight_.empty(); });  // loaders may still use the old runtimes
    resetting_ = false;
    sources_ = std::move(sources);
    runtimes_.clear();
    refusedInLoad_.clear();
    startFailed_.clear();
    uploading_.clear();
    for (const auto& s : sources_) runtimes_[s.name] = std::make_unique<SourceRuntime>();
    loaded_.clear();
    kept_.clear();
    freeTextures_.clear();
    prefetchActive_ = 0;  // inFlight_ is empty here
    missing_.clear();
    entries_.clear();
    residentBytes_ = 0;
    imageW_ = imageH_ = 0;
    fps_ = Rational{0, 1};
    duration_ = 0.0;
    // TASK-0073 (review): the pixels of each pass folder - the grid of an anamorphic source (depth, vectors, colour passes), square ones
    // (masks drawn over the frame as shown, a pass an explicit target of the build before stretched): its record, else its proportions
    // against the source video's; no source video - its record
    const ViewportSource* video = nullptr;
    for (const auto& s : sources_)
        if (s.name == "source" && s.isVideo) video = &s;
    for (auto& s : sources_)
        if (!s.isVideo && s.manifest)
            s.sar = video ? PassPixelAspect(*s.manifest, video->sar, video->width, video->height)
                          : PixelAspectFromStamp(StageParamText(*s.manifest, "pixel_aspect")).value_or(PixelAspect{});
    bool fromSource = false;
    for (const auto& s : sources_) {
        if (s.name == "source" || imageW_ == 0) {
            // TASK-0073: as shown - a pass by its record (the upscale's target)
            const auto [w, h] = !s.isVideo && s.manifest ? PassShownSize(*s.manifest, s.sar) : s.sar.DisplaySize(s.width, s.height);
            imageW_ = w;
            imageH_ = h;
        }
        if (s.fps.num <= 0 || s.fps.den <= 0) continue;
        // base rate: the source video's; without it the slowest source (the source is the slowest, FG doubles it)
        if (s.name == "source") {
            fps_ = s.fps;
            fromSource = true;
        } else if (!fromSource && (fps_.num == 0 || s.fps.ToDouble() < fps_.ToDouble())) {
            fps_ = s.fps;
        }
    }
    for (const auto& s : sources_)  // a static source has no length: one frame would not make the time line one frame long
        if (s.lastFrame >= 0 && !s.isStatic) duration_ = std::max(duration_, static_cast<double>(s.lastFrame + 1) / FpsOf(s.name));
}

std::optional<DecodeSupport> FrameStore::Undecodable(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& s : sources_)
        if (s.name == name && s.undecodable) return s.undecodable;
    if (const auto it = refusedInLoad_.find(name); it != refusedInLoad_.end()) return it->second;
    return std::nullopt;
}

bool FrameStore::SourceChanged(const std::string& name) const {
    std::filesystem::path path;
    uintmax_t size = 0;
    std::filesystem::file_time_type time{};
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = std::find_if(sources_.begin(), sources_.end(), [&](const ViewportSource& s) { return s.name == name && s.isVideo; });
        if (it == sources_.end()) return false;
        path = it->path;
        size = it->fileSize;
        time = it->fileTime;
    }
    std::error_code e1, e2;
    const auto nowSize = std::filesystem::file_size(path, e1);
    const auto nowTime = std::filesystem::last_write_time(path, e2);
    return !e1 && !e2 && (nowSize != size || nowTime != time);
}

void FrameStore::RetryStartFailures(const std::string& source) {
    std::lock_guard<std::mutex> lock(mutex_);  // one critical section: the time and the sources of now, not a copy a newer jump replaced
    // TASK-0076: a load of an NVDEC-only video in flight now began before this retry - a start failure it meets is stale (the memory may
    // be free now): Publish does not publish it, its loader asks for the frame again (retriedInFlight_); also when no failure of it is
    // recorded yet
    for (const auto& k : inFlight_) {
        if (!source.empty() && k.source != source) continue;
        if (const ViewportSource* s = FindSource(k.source); s && s->isVideo && s->hardwareOnly) retriedInFlight_.insert(k);
    }
    bool any = false;
    for (auto it = startFailed_.begin(); it != startFailed_.end();) {
        if (!source.empty() && it->first != source) {
            ++it;
            continue;
        }
        const std::string name = it->first;
        // its marks forgotten; a frame of it in flight whose mark is forgotten here (published before its loader is done) is asked for
        // again by the requeue below (askedInFlight_: its loader queues it when done)
        for (auto m = missing_.begin(); m != missing_.end();) m = m->source == name ? missing_.erase(m) : std::next(m);
        loaded_.erase(std::remove_if(loaded_.begin(), loaded_.end(), [&](const Loaded& l) { return l.missing && l.key.source == name; }), loaded_.end());
        it = startFailed_.erase(it);
        any = true;
    }
    if (any) RequeueLocked();  // the frames of the window are asked for again
}

bool FrameStore::RememberRefusedFile(const std::filesystem::path& file, const DecodeSupport& support, bool keep) {
    const std::string key = RefusedKey(file);
    std::lock_guard<std::mutex> files(refusedFilesMutex);
    RefusedFile r;
    std::error_code e1, e2;
    r.size = std::filesystem::file_size(file, e1);
    r.time = std::filesystem::last_write_time(file, e2);
    r.support = support;
    if (e1 || e2) return false;
    if (const auto it = refusedFiles.find(key); keep && it != refusedFiles.end() && it->second.size == r.size && it->second.time == r.time) return true;
    refusedFiles[key] = std::move(r);
    return true;
}

std::optional<DecodeSupport> FrameStore::StartFailure(const std::string& name) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (const auto it = startFailed_.find(name); it != startFailed_.end()) return it->second;
    return std::nullopt;
}

void FrameStore::SetHoldNvdec(bool hold) {
    if (holdNvdec_.exchange(hold) == hold) return;
    std::lock_guard<std::mutex> lock(mutex_);
    RequeueLocked();
}

void FrameStore::ReleaseNvdecDecoders() {
    std::vector<SourceRuntime*> runtimes;  // the videos that decode on NVDEC only
    {
        std::lock_guard<std::mutex> lock(mutex_);
        for (const auto& s : sources_)
            if (s.isVideo && s.hardwareOnly)
                if (const auto it = runtimes_.find(s.name); it != runtimes_.end()) runtimes.push_back(it->second.get());
    }
    for (SourceRuntime* rt : runtimes) {
        std::unique_lock<std::mutex> guard(rt->mutex, std::try_to_lock);  // the GUI thread does not wait for a walk through a long GOP
        if (!guard.owns_lock()) {
            rt->releasePending = true;  // its loader closes it after this load (ReleaseNvdecAfterLoad)
            continue;
        }
        if (rt->decoder && rt->decoder->HoldsCudaDevice()) rt->decoder.reset();
    }
}

void FrameStore::ReleaseNvdecAfterLoad(const std::string& source) {
    SourceRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);  // the key is still in flight: SetSources waits for it, the runtime stays valid
        const ViewportSource* s = FindSource(source);
        if (!s || !s->isVideo || !s->hardwareOnly) return;
        if (const auto it = runtimes_.find(source); it != runtimes_.end()) rt = it->second.get();
    }
    if (!rt || (holdNvdec_ && !rt->releasePending)) return;
    // busy: the loader that holds it closes it after its own load (it comes here too) - not waited for (a walk on a long GOP)
    std::unique_lock<std::mutex> guard(rt->mutex, std::try_to_lock);
    if (!guard.owns_lock()) return;
    rt->releasePending = false;
    if (rt->decoder && rt->decoder->HoldsCudaDevice()) rt->decoder.reset();
}

const ViewportSource* FrameStore::FindSource(const std::string& name) const {
    for (const auto& s : sources_)
        if (s.name == name) return &s;
    return nullptr;
}

// ---- time axis ----------------------------------------------------------------------------------------

Rational FrameStore::BaseFps() const { return fps_.num > 0 && fps_.den > 0 ? fps_ : Rational{1, 1}; }

Rational FrameStore::SourceFps(const std::string& source) const {
    const ViewportSource* s = FindSource(source);
    return s && s->fps.num > 0 && s->fps.den > 0 ? s->fps : BaseFps();
}

double FrameStore::MaxFps(const std::vector<std::string>& sources) const { return MaxRate(sources).ToDouble(); }

Rational FrameStore::MaxRate(const std::vector<std::string>& sources) const {
    Rational best = BaseFps();
    auto consider = [&](const std::string& name) {
        const Rational r = SourceFps(name);
        if (r.ToDouble() > best.ToDouble()) best = r;
    };
    if (sources.empty()) {
        for (const auto& s : sources_) consider(s.name);
    } else {
        for (const auto& n : sources) consider(n);
    }
    return best;
}

int64_t FrameStore::FrameCount() const { return static_cast<int64_t>(std::llround(duration_ * BaseFps().ToDouble())); }

int64_t FrameStore::FrameAt(const std::string& source, double time) const { return static_cast<int64_t>(std::llround(time * FpsOf(source))); }

double FrameStore::TimeOfFrame(const std::string& source, int64_t frame) const { return static_cast<double>(frame) / FpsOf(source); }

double FrameStore::ReferenceLastTime() const {
    if (const ViewportSource* src = FindSource("source"); src && src->lastFrame >= 0) return TimeOfFrame("source", src->lastFrame);
    double last = 0.0;
    for (const auto& s : sources_)
        if (s.lastFrame >= 0 && !s.isStatic) last = std::max(last, TimeOfFrame(s.name, s.lastFrame));
    return last;
}

int64_t FrameStore::ExpectedFrames(const std::string& source) const {
    if (sources_.empty()) return 0;
    if (const ViewportSource* s = FindSource(source); s && s->isStatic) return 1;
    return FrameAt(source, ReferenceLastTime()) + 1;
}

int64_t FrameStore::KeyFrame(const std::string& source, double time) const {
    if (const ViewportSource* s = FindSource(source); s && s->isStatic) return s->firstFrame;
    return FrameAt(source, time);
}

int FrameStore::SpanOf(const std::string& source) const {
    const double window = static_cast<double>(options_.prefetch) / MaxFps();  // seconds on either side
    return std::max(1, static_cast<int>(std::llround(window * FpsOf(source))));
}

int64_t FrameStore::CurrentFrame() const { return FrameAt("", currentTime_); }

// ---- scheduling -----------------------------------------------------------------------------------

bool FrameStore::InWindow(const Key& key) const { return std::llabs(key.frame - KeyFrame(key.source, currentTime_)) <= SpanOf(key.source); }

void FrameStore::SetCurrentTime(double time, const std::vector<std::string>& neededSources) {
    std::lock_guard<std::mutex> lock(mutex_);
    currentTime_ = std::max(0.0, time);
    needed_ = neededSources;
    RequeueLocked();
}

void FrameStore::RequeueLocked() {
    // Rebuild the queue: every source's current frame first, then prefetch outwards (forward first). Loads in
    // flight stay marked so they are not requested a second time.
    queue_.clear();
    queued_ = inFlight_;
    if (resetting_) return;  // TASK-0076: SetSources waits for the old sources' loads
    auto push = [&](const std::string& name, int64_t f) {
        const ViewportSource* s = FindSource(name);
        if (!s || !s->HasFrame(f)) return;
        const Key k{f, name};
        if (entries_.count(k) || missing_.count(k) || kept_.count(k) || uploading_.count(k)) return;
        // TASK-0076: in flight - its loader asks for it again when done if it is still wanted then (dropped by Update or forgotten by a
        // retry meanwhile); queued it would be loaded twice
        if (inFlight_.count(k)) {
            askedInFlight_.insert(k);
            return;
        }
        if (queued_.count(k)) return;
        // TASK-0076: published already, waiting for Update - its load would find it and publish nothing (as WantedLocked, LoadOne)
        for (const auto& l : loaded_)
            if (l.key.frame == k.frame && l.key.source == k.source) return;
        queue_.push_back(k);
        queued_.insert(k);
    };
    const auto spanOf = [&](const std::string& name) { return QueueSpanLocked(name); };
    int maxSpan = 0;
    for (const auto& name : needed_) maxSpan = std::max(maxSpan, spanOf(name));
    for (int d = 0; d <= maxSpan; ++d)
        for (const auto& name : needed_) {
            if (d > spanOf(name)) continue;
            const int64_t f0 = KeyFrame(name, currentTime_);  // a static source: its one frame; the neighbours are outside it
            push(name, f0 + d);
            if (d > 0 && f0 - d >= 0) push(name, f0 - d);
        }
    cv_.notify_all();
}

void FrameStore::SetCurrentFrame(int64_t frame, const std::vector<std::string>& neededSources) { SetCurrentTime(TimeOfFrame("", frame), neededSources); }

bool FrameStore::Wanted(const Key& key) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return WantedLocked(key);
}

void FrameStore::RequeueAfterLoadLocked(const Key& key) {
    if (resetting_ || !WantedLocked(key) || !InQueueWindowLocked(key)) return;
    // in flight with another loader (a kept frame of a load that threw may be): that loader asks for it again when done, if still
    // wanted; queued already: once is enough - a key queued twice would be loaded by two loaders at once (inFlight_ is a set). queue_
    // itself is looked at: queued_ may have lost a key still in it (a neighbour kept on another load's walk, published and uploaded -
    // Update forgets its mark - then evicted again); the queue is short (the windows of the shown sources)
    if (inFlight_.count(key)) {
        askedInFlight_.insert(key);
        return;
    }
    if (queued_.count(key) ||
        std::any_of(queue_.begin(), queue_.end(), [&](const Key& k) { return k.frame == key.frame && k.source == key.source; }))
        return;
    // a current frame first; another after the current ones queued (the loaders wait on the front: not ahead of a jump's target)
    auto at = queue_.begin();
    if (!IsCurrentLocked(key)) at = std::find_if(queue_.begin(), queue_.end(), [&](const Key& k) { return !IsCurrentLocked(k); });
    queue_.insert(at, key);
    queued_.insert(key);
    cv_.notify_one();
}

int FrameStore::QueueSpanLocked(const std::string& name) const {
    // TASK-0076: while a task runs (SetHoldNvdec(false)) a video decoding on NVDEC only, without a proxy, gets its shown frame only:
    // each of its loads opens a decoder (the CUDA device, a walk from the keyframe) and closes it after - no prefetch paid for that, on
    // the GPU the run has. A video refused here opens no decoder: its window stays (its frames are missing at once - playback goes on)
    const ViewportSource* s = FindSource(name);
    return !holdNvdec_ && s && s->isVideo && s->hardwareOnly && s->proxy.empty() && !s->undecodable && !refusedInLoad_.count(name) ? 0
                                                                                                                                       : SpanOf(name);
}

bool FrameStore::InQueueWindowLocked(const Key& key) const {
    return std::llabs(key.frame - KeyFrame(key.source, currentTime_)) <= QueueSpanLocked(key.source);
}

bool FrameStore::WantedLocked(const Key& key) const {
    if (!InWindow(key)) return false;
    if (std::find(needed_.begin(), needed_.end(), key.source) == needed_.end()) return false;
    if (entries_.count(key) || missing_.count(key) || kept_.count(key) || uploading_.count(key)) return false;
    for (const auto& l : loaded_)
        if (l.key.frame == key.frame && l.key.source == key.source) return false;
    return true;
}

FrameStore::Status FrameStore::GetStatus(int64_t frame, const std::string& source) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return StatusLocked(Key{frame, source});
}

FrameStore::Status FrameStore::StatusLocked(const Key& k) const {
    const int64_t frame = k.frame;
    const std::string& source = k.source;
    if (entries_.count(k)) return Status::Ready;
    // TASK-0076: a missing mark known (Update takes it at once) is Missing also while its load is still closing - no new load is
    // queued for a key in missing_ (RequeueLocked), and WaitForCurrent counts it as done
    if (missing_.count(k)) return Status::Missing;
    if (inFlight_.count(k) || kept_.count(k) || uploading_.count(k)) return Status::Loading;
    for (const auto& l : loaded_)
        if (l.key.frame == frame && l.key.source == source) return l.missing ? Status::Missing : Status::Loading;
    if (queued_.count(k)) return Status::Queued;
    const ViewportSource* s = FindSource(source);
    if (!s || !s->HasFrame(frame)) return Status::Missing;  // (missing_: above)
    return Status::Queued;  // not loaded yet but loadable
}

FrameTextures FrameStore::Textures(int64_t frame) const {
    std::lock_guard<std::mutex> lock(mutex_);
    FrameTextures out;
    for (const auto& [key, e] : entries_) {
        if (const ViewportSource* s = FindSource(key.source); key.frame != frame && !(s && s->isStatic)) continue;  // a static source: at any index
        out[key.source] = e.desc;
        const_cast<Entry&>(e).lastUse = ++const_cast<uint64_t&>(useCounter_);
    }
    return out;
}

std::map<FrameStore::Key, FrameStore::Entry>::const_iterator FrameStore::NearestResident(int64_t frame, const std::string& source) const {
    // entries_ is ordered by frame, then source: down from the first entry past `frame` for the nearest earlier frame
    // of the source, up from there for the nearest later one.
    const auto past = entries_.lower_bound(Key{frame + 1, std::string()});
    for (auto it = past; it != entries_.begin();) {
        --it;
        if (it->first.source == source) return it;
    }
    for (auto it = past; it != entries_.end(); ++it)
        if (it->first.source == source) return it;
    return entries_.end();
}

FrameTextures FrameStore::TexturesAt(double time) const {
    std::lock_guard<std::mutex> lock(mutex_);
    FrameTextures out;
    for (const auto& s : sources_) {
        const Key key{KeyFrame(s.name, time), s.name};
        std::map<Key, Entry>::const_iterator it = entries_.find(key);
        if (it == entries_.end()) {
            if (StatusLocked(key) == Status::Missing) continue;  // nothing to show and nothing to hold
            it = NearestResident(key.frame, s.name);          // hold the last frame while this one loads
            if (it == entries_.end()) continue;
        }
        out[s.name] = it->second.desc;
        const_cast<Entry&>(it->second).lastUse = ++const_cast<uint64_t&>(useCounter_);
    }
    return out;
}

std::optional<int64_t> FrameStore::HeldFrameAt(double time, const std::string& source) const {
    std::lock_guard<std::mutex> lock(mutex_);
    const Key key{KeyFrame(source, time), source};
    if (entries_.count(key) || StatusLocked(key) == Status::Missing) return std::nullopt;
    const auto it = NearestResident(key.frame, source);
    if (it == entries_.end()) return std::nullopt;
    return it->first.frame;
}

size_t FrameStore::ResidentCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

// ---- loader threads ---------------------------------------------------------------------------------

void FrameStore::LoaderMain() {
    for (;;) {
        Key key;
        bool prefetch = false;
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // the frame of the current time at once; prefetch only when no current frame is loading and with loaders to
            // spare (a jump finds a free loader and a free proxy decoder: TASK-0040)
            const int maxPrefetch = std::max(1, static_cast<int>(loaders_.size()) - 2);
            cv_.wait(lock, [&] {
                return stop_ || (!queue_.empty() && (IsCurrentLocked(queue_.front()) || (!CurrentPendingLocked() && prefetchActive_ < maxPrefetch)));
            });
            if (stop_) return;
            key = queue_.front();
            queue_.pop_front();
            inFlight_.insert(key);
            prefetch = !IsCurrentLocked(key);
            if (prefetch) ++prefetchActive_;
        }
        LoadResult result;
        std::optional<DecodeSupport> startFailure;  // TASK-0076: marked with the missing frame (Publish)
        try {
            result = LoadOne(key);
        } catch (const DecodeUnavailable& e) {  // TASK-0076: NVDEC refused the video - its later frames open no decoder
            SourceRuntime* refused = nullptr;
            std::filesystem::path file;  // a start failure is said once per file: its words name the frame's place - another each seek
            {
                std::lock_guard<std::mutex> lock(mutex_);
                // a start failure (memory, the driver) is no verdict on the video: the next frame tries a new decoder
                if (!e.support.Transient()) {
                    refusedInLoad_.emplace(key.source, e.support);
                    if (const ViewportSource* s = FindSource(key.source)) RememberRefusedFile(s->path, e.support);
                } else {
                    startFailure = e.support;
                    if (const ViewportSource* s = FindSource(key.source)) file = s->path;
                }
                if (const auto it = runtimes_.find(key.source); it != runtimes_.end()) refused = it->second.get();
            }
            if (refused) {  // the refused decoder still holds the CUDA device: let it go now (SetSources waits for this load: still valid)
                std::lock_guard<std::mutex> guard(refused->mutex);
                refused->decoder.reset();
            }
            const std::string once = !e.support.Transient() ? std::string(e.what()) : "start|" + (file.empty() ? key.source : RefusedKey(file));
            const auto level = SaidOnce(once) ? spdlog::level::warn : spdlog::level::debug;
            if (e.support.Transient())
                Log()->log(level, "'{}': NVDEC did not start now (its frames are asked for again later): {}", key.source, e.what());
            else
                Log()->log(level, "'{}' cannot be decoded here: {}", key.source, e.what());
            Loaded l;
            l.key = key;
            l.missing = true;
            result.loaded.push_back(std::move(l));
        } catch (const std::exception& e) {
            Log()->warn("frame {} of '{}' failed to load: {}", key.frame, key.source, e.what());
            Loaded l;
            l.key = key;
            l.missing = true;
            result.loaded.push_back(std::move(l));
        }
        ReleaseNvdecAfterLoad(key.source);  // TASK-0076: a pending release, or a task running
        if (result.decodedOriginal) RetryStartFailures(key.source);  // TASK-0076: NVDEC works again - the frames a start failure left out come again
        if (options_.beforePublishForTests) options_.beforePublishForTests(key.frame, key.source);
        for (auto& l : result.loaded) Publish(std::move(l), startFailure ? &*startFailure : nullptr);
        if (options_.afterLoadForTests) options_.afterLoadForTests(key.frame, key.source);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            inFlight_.erase(key);
            if (prefetch) --prefetchActive_;
            cv_.notify_all();  // a current frame done: the prefetch waiting for it may start
            // in flight no more, and not in queue_ (popped by this loader; RequeueLocked skips a key in flight): no longer queued -
            // queued_ stays within queue_ and inFlight_. A stale mark would make the requeue below (and KeptCleanup's) skip the key: nobody
            // would load it until the time moves
            queued_.erase(key);
            // TASK-0076: a frame a requeue wanted while this load ran (RequeueLocked skipped it in flight; a retry forgot its missing
            // mark; Update dropped it after the time moved, and the time came back) - asked for again here if it is still wanted, within
            // the window asked for now, or nobody loads it until the time moves; a load done as published is no longer wanted
            retriedInFlight_.erase(key);
            const bool asked = askedInFlight_.erase(key) > 0;
            // dropped before decoding (TASK-0040). In the same critical section as the erase: if the time came back to this frame
            // meanwhile, SetCurrentTime skipped it (it was in flight) - queue it again, or nobody loads it
            if (result.aborted || asked) RequeueAfterLoadLocked(key);
        }
        idleCv_.notify_all();
    }
}

void FrameStore::Publish(Loaded&& l, const DecodeSupport* startFailure) {
    if (!l.missing && !l.image.Empty() && !l.staged.texture) {
        // on the loader thread: the texture and the copy of the rows into an upload buffer (Update only records copies)
        l.bytes = l.image.ByteSize();
        const auto t0 = std::chrono::steady_clock::now();
        const DXGI_FORMAT format = FormatFor(l.kind);
        ComPtr<ID3D12Resource> reuse;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto it = freeTextures_.begin(); it != freeTextures_.end(); ++it) {
                const D3D12_RESOURCE_DESC d = (*it)->GetDesc();
                if (d.Width == l.image.width && d.Height == l.image.height && d.Format == format) {
                    reuse = std::move(*it);
                    freeTextures_.erase(it);
                    break;
                }
            }
        }
        l.staged = device_.StageTexture2D(l.image.width, l.image.height, format, l.image.data.data(), l.image.RowBytes(), std::move(reuse));
        if (Log()->should_log(spdlog::level::debug))
            Log()->debug("viewport stage {} {}: {:.1f} ms", l.key.source, l.key.frame, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        l.image.data.clear();
        l.image.data.shrink_to_fit();
    }
    bool current = false;
    std::function<void()> callback;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        kept_.erase(l.key);
        // TASK-0076: a start failure of a load a retry met in flight began before the retry (the memory may be free now): not
        // published - its loader asks for the frame again (askedInFlight_, LoaderMain)
        if (startFailure && l.missing && retriedInFlight_.count(l.key)) {
            askedInFlight_.insert(l.key);
            return;
        }
        current = !l.missing && IsCurrentLocked(l.key);
        // TASK-0076: the mark with its missing frame - one who sees the frame missing (render's shownAt, a retry) sees the mark as well,
        // and a retry erases both or neither
        if (startFailure && l.missing) startFailed_[l.key.source] = *startFailure;
        loaded_.push_back(std::move(l));
        if (current) callback = onCurrentLoaded_;
    }
    loadedCv_.notify_all();
    if (current) cv_.notify_all();
    if (callback) callback();
}

FrameStore::LoadResult FrameStore::LoadOne(const Key& key) {
    ViewportSource src;
    SourceRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (entries_.count(key) || kept_.count(key)) {  // arrived meanwhile (frame kept on the way to another one)
            queued_.erase(key);
            return {};
        }
        for (const auto& l : loaded_)
            if (l.key.frame == key.frame && l.key.source == key.source) return {};
        if (uploading_.count(key)) return {};  // TASK-0076: Update uploads it now
        const ViewportSource* s = FindSource(key.source);
        const auto it = runtimes_.find(key.source);
        if (!s || it == runtimes_.end()) {
            Loaded l;
            l.key = key;
            l.missing = true;
            LoadResult r;
            r.loaded.push_back(std::move(l));
            return r;
        }
        src = *s;
        if (const auto r = refusedInLoad_.find(key.source); r != refusedInLoad_.end() && !src.undecodable) src.undecodable = r->second;
        rt = it->second.get();
    }
    if (src.isVideo) return LoadVideo(key, src, *rt);
    LoadResult r;
    r.loaded.push_back(LoadPass(key, src, *rt));
    return r;
}

FrameStore::Loaded FrameStore::LoadPass(const Key& key, const ViewportSource& src, SourceRuntime& rt) {
    Loaded l;
    l.key = key;
    std::shared_ptr<const PassReader> reader;
    {
        std::lock_guard<std::mutex> guard(rt.mutex);
        if (!rt.reader) rt.reader = std::make_shared<const PassReader>(PassReader::Open(src.path));
        reader = rt.reader;
    }
    if (!reader->HasFrame(key.frame)) {
        l.missing = true;
        return l;
    }
    const auto t0 = std::chrono::steady_clock::now();
    l.image = reader->ReadFrame(key.frame);
    const auto t1 = std::chrono::steady_clock::now();
    l.kind = src.kind;
    Prepare(l.image, l.kind, l.minValue, l.maxValue, l.maxMagnitude);
    if (Log()->should_log(spdlog::level::debug))
        Log()->debug("viewport load {} {}: read {:.1f} ms, prepare {:.1f} ms", key.source, key.frame,
                     std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count());
    return l;
}

bool FrameStore::DecodeTo(VideoDecoder& dec, const Key& key, int64_t walkLimit, std::vector<CpuFrame>& kept, bool& missing) {
    // the time may have moved on while this load waited for the decoder: drop it before decoding anything
    if (!Wanted(key)) return false;
    std::set<int64_t> seen;
    auto keep = [&](const CpuFrame& f) {
        if (!seen.insert(f.index).second) return;
        kept.push_back(f);
        if (f.index != key.frame) {
            std::lock_guard<std::mutex> lock(mutex_);
            kept_.insert(Key{f.index, key.source});  // visible as pending: no second load walks the GOP for it
        }
    };
    // A short distance ahead is decoded through; otherwise seek to the keyframe before the target.
    const int64_t next = dec.NextIndex();
    bool afterSeek = false;
    if (dec.Drained() || !dec.PositionKnown() || key.frame < next || key.frame - next > walkLimit) {
        if (!dec.SeekToKeyframeBefore(key.frame)) missing = true;
        afterSeek = true;
    }
    // Walk forward. Frames on the way that the viewport wants (prefetch window) are kept: they are
    // decoded anyway, so stepping backwards afterwards finds them resident.
    CpuFrame f;
    int retries = 0;
    while (!missing) {
        // right after a seek the index of the next frame is unknown; otherwise decide before decoding
        const int64_t upcoming = dec.NextIndex();
        const bool want = afterSeek || upcoming == key.frame || Wanted(Key{upcoming, key.source});
        if (!dec.NextFrame(f, nullptr, want)) {  // end of stream before the target
            missing = true;
            break;
        }
        afterSeek = false;
        if (f.index == key.frame) {
            keep(f);
            break;
        }
        if (f.index > key.frame) {
            // landed after the target (timestamp rounding): retry from an earlier keyframe, then from the start
            if (retries++ >= 2 || !dec.SeekToKeyframeBefore(retries == 1 ? std::max<int64_t>(0, key.frame - 1) : 0)) {
                missing = true;
                break;
            }
            afterSeek = true;
            continue;
        }
        if (!f.data.empty() && Wanted(Key{f.index, key.source})) keep(f);
    }
    return true;
}

FrameStore::LoadResult FrameStore::LoadVideo(const Key& key, const ViewportSource& src, SourceRuntime& rt) {
    LoadResult result;
    using Clock = std::chrono::steady_clock;
    const auto tStart = Clock::now();
    Clock::time_point tDecoder{}, tDecoded{};
    const char* path = "original";
    std::vector<CpuFrame> kept;  // decoded frames to convert once the decoder is released
    bool missing = false;
    ColorInfo color = src.color;
    auto openOriginal = [&] {
        if (!rt.decoder) {
            VideoDecoder::Options o;
            o.probe = rt.openedOnce;  // TASK-0076: reopened (a task runs: NVDEC is let go after every frame) - not news in the log
            o.colorProbe = false;     // TASK-0078: frames for the viewport - no look of its own
            o.colorFromCache = true;  // the probe's cached look, as VideoSource (rt.color: View() of that reading)
            rt.decoder = std::make_unique<VideoDecoder>(src.path, o);
            rt.openedOnce = true;
            rt.color = ResolveColor(rt.decoder->Info()).View();
        }
        if (!src.hasColor) color = rt.color;
    };
    // frames marked in kept_ by DecodeTo leave it when published or dropped; an exception must not leave them "Loading"
    struct KeptCleanup {
        FrameStore& fs;
        const std::string& source;
        int64_t target;
        std::vector<CpuFrame>& frames;
        bool armed = true;
        ~KeptCleanup() {
            if (!armed) return;
            std::lock_guard<std::mutex> lock(fs.mutex_);
            for (const auto& f : frames) {
                // the target is no frame kept by this load (keep() marks the others only): a mark on it is another load's walk's
                if (f.index == target) continue;
                const Key k{f.index, source};
                // TASK-0076: still kept here - not published (the load threw): asked for again if still wanted (not queued twice, not
                // while another loader has it - RequeueAfterLoadLocked)
                if (fs.kept_.erase(k) > 0) fs.RequeueAfterLoadLocked(k);
            }
        }
    } cleanup{*this, key.source, key.frame, kept};
    // TASK-0076: a stream that cannot be decoded here opens no decoder (said once); its proxy (software, lossless) still shows it
    if (!src.HasFrame(key.frame) || (src.undecodable && src.proxy.empty())) {
        missing = true;
    } else {
        bool done = false;
        if (!src.proxy.empty()) {
            // hybrid (TASK-0040): a step forward walks the original decoder that stands just before the target; a jump
            // decodes one frame of the intra proxy - on its own decoder, so it does not wait for a walk in progress
            std::unique_lock<std::mutex> guard(rt.mutex, std::try_to_lock);
            if (guard.owns_lock() && !src.undecodable && rt.decoder && !rt.decoder->Drained() && rt.decoder->PositionKnown() && key.frame >= rt.decoder->NextIndex() &&
                key.frame - rt.decoder->NextIndex() <= kWalkLimit) {
                openOriginal();
                tDecoder = Clock::now();
                path = "walk";
                if (!DecodeTo(*rt.decoder, key, kWalkLimit, kept, missing)) result.aborted = true;
                tDecoded = Clock::now();
                done = true;
            }
        }
        if (!done && !src.proxy.empty()) {
            // a free decoder of the pool, the one standing at the target first (the next frame of a walk: no seek)
            SourceRuntime::ProxySlot* slot = nullptr;
            std::unique_lock<std::mutex> held;
            for (auto& s : rt.proxies) {
                std::unique_lock<std::mutex> l(s.mutex, std::try_to_lock);
                if (!l.owns_lock()) continue;
                const bool positioned = s.decoder && s.opened == src.proxy && !s.decoder->Drained() && s.decoder->PositionKnown() &&
                                        s.decoder->NextIndex() == key.frame;
                if (!slot || positioned) {
                    slot = &s;
                    held = std::move(l);  // releases the slot taken before
                }
                if (positioned) break;
            }
            if (!slot) {
                slot = &rt.proxies[static_cast<size_t>(key.frame) % rt.proxies.size()];
                held = std::unique_lock<std::mutex>(slot->mutex);
            }
            if (!slot->decoder || slot->opened != src.proxy) {
                VideoDecoder::Options po;
                po.probe = true;  // logged at debug level: a pool of decoders, not news
                po.sliceThreadsOnly = true;
                po.indexRate = src.fps;  // the original's rate: the proxy's container may guess another
                po.colorProbe = false;   // TASK-0078: the proxy's frames, not its colour
                slot->decoder = std::make_unique<VideoDecoder>(src.proxy, po);
                slot->opened = src.proxy;
            }
            if (!src.hasColor) {
                std::lock_guard<std::mutex> g2(rt.mutex);
                openOriginal();
            }
            ++rt.proxyLoads;
            tDecoder = Clock::now();
            path = "proxy";
            if (!DecodeTo(*slot->decoder, key, 1, kept, missing)) result.aborted = true;
            tDecoded = Clock::now();
            done = true;
        }
        if (!done) {
            std::lock_guard<std::mutex> guard(rt.mutex);  // one decoder per video: its frames decode sequentially
            // TASK-0076: another loader's verdict on this video since this one looked (it writes the verdict, then closes the decoder
            // under rt.mutex): no new NVDEC decoder for it - the frame is missing as the next ones will be
            bool refusedSince = false;
            if (!rt.decoder) {
                std::lock_guard<std::mutex> lock(mutex_);  // rt.mutex then mutex_, as DecodeTo takes them
                refusedSince = refusedInLoad_.count(key.source) > 0;
            }
            if (refusedSince) {
                missing = true;
            } else {
                openOriginal();
                tDecoder = Clock::now();
                if (!DecodeTo(*rt.decoder, key, kWalkLimit, kept, missing)) result.aborted = true;
                tDecoded = Clock::now();
            }
        }
    }
    if (result.aborted) {
        ++rt.aborted;
        return result;
    }
    // the target first, published as soon as it is converted; then the frames kept on the way, nearest first, each
    // only while it is still wanted (a stale neighbour must not take the CPU from the next jump)
    std::stable_sort(kept.begin(), kept.end(), [&](const CpuFrame& a, const CpuFrame& b) {
        if ((a.index == key.frame) != (b.index == key.frame)) return a.index == key.frame;
        return std::llabs(a.index - key.frame) < std::llabs(b.index - key.frame);
    });
    for (CpuFrame& f : kept) {
        const Key k{f.index, key.source};
        const bool target = f.index == key.frame;
        bool use = false;
        {
            // decided and dropped in one critical section: SetCurrentTime skips a key in kept_ (or the target, in flight),
            // so a drop the time came back to meanwhile would lose it; dropped, the target is re-queued by LoaderMain
            std::lock_guard<std::mutex> lock(mutex_);
            bool done = entries_.count(k) || missing_.count(k) || uploading_.count(k);  // (TASK-0076: Update uploads it now)
            for (const auto& l : loaded_) done = done || (l.key.frame == k.frame && l.key.source == k.source);
            const bool needed = std::find(needed_.begin(), needed_.end(), k.source) != needed_.end();
            // the target of a jump the time already left is still a stand-in for Update; a neighbour only in the window
            use = needed && !done && (target || InWindow(k));
            if (!use) {
                kept_.erase(k);
                if (target) result.aborted = true;
            }
        }
        if (!use) continue;
        Loaded l;
        l.key = k;
        const auto tc = Clock::now();
        l.image = YuvToRgba16f(f, color);
        l.kind = TextureKind::Color;
        Prepare(l.image, l.kind, l.minValue, l.maxValue, l.maxMagnitude);
        if (target && Log()->should_log(spdlog::level::debug)) {
            const auto ms = [](Clock::time_point a, Clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            Log()->debug("viewport load {} {} via {}: wait {:.1f} ms, decode {:.1f} ms ({} kept), convert {:.1f} ms", key.source, key.frame, path,
                         ms(tStart, tDecoder), ms(tDecoder, tDecoded), kept.size(), ms(tc, Clock::now()));
        }
        Publish(std::move(l));
        if (std::string_view(path) != "proxy") result.decodedOriginal = true;
    }
    cleanup.armed = false;
    if (result.aborted) ++rt.aborted;
    if (missing) {
        Loaded l;
        l.key = key;
        l.missing = true;
        result.loaded.push_back(std::move(l));
    }
    return result;
}

// ---- render thread ----------------------------------------------------------------------------------

bool FrameStore::CurrentPendingLocked() const {
    for (const auto& name : needed_) {
        const Key k{KeyFrame(name, currentTime_), name};
        if (entries_.count(k) || missing_.count(k)) continue;
        if (!inFlight_.count(k) && !kept_.count(k)) continue;  // queued or not loadable: a loader takes it first anyway (a current key
                                                               // is at the queue's front: RequeueLocked, and a requeue after a load)
        bool published = uploading_.count(k) > 0;  // TASK-0076: Update uploads it now
        for (const auto& l : loaded_) published = published || (l.key.frame == k.frame && l.key.source == k.source);
        if (!published) return true;
    }
    return false;
}

bool FrameStore::IsCurrentLocked(const Key& key) const {
    return std::find(needed_.begin(), needed_.end(), key.source) != needed_.end() && key.frame == KeyFrame(key.source, currentTime_);
}

bool FrameStore::Update() {
    std::vector<Loaded> batch;
    bool anyMissing = false;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // 1) frames of the current time and missing marks: alone, so the target of a jump is not held back. TASK-0076: a missing mark
        //    goes to missing_ here, in this critical section (no GPU work for it) - always in loaded_ or missing_, so a retry
        //    (RetryStartFailures) never misses it; a frame taken for the upload is uploading_ until resident (not loaded again meanwhile)
        for (auto it = loaded_.begin(); it != loaded_.end();) {
            if (it->missing) {
                missing_.insert(it->key);
                queued_.erase(it->key);
                anyMissing = true;
                it = loaded_.erase(it);
            } else if (IsCurrentLocked(it->key)) {
                uploading_.insert(it->key);
                batch.push_back(std::move(*it));
                it = loaded_.erase(it);
            } else {
                ++it;
            }
        }
        const bool currentUploaded = !batch.empty();
        // 2) otherwise up to uploadsPerUpdate others: the window first; a frame outside it only as a better stand-in
        //    than the resident one (fast drag without a proxy: the screen follows), the rest is dropped
        if (!currentUploaded) {
            int n = 0;
            for (auto it = loaded_.begin(); it != loaded_.end() && n < options_.uploadsPerUpdate;) {
                const Key& k = it->key;
                const bool needed = std::find(needed_.begin(), needed_.end(), k.source) != needed_.end();
                bool take = needed && InWindow(k);
                if (!take && needed) {
                    const int64_t target = FrameAt(k.source, currentTime_);
                    const auto held = NearestResident(target, k.source);
                    take = held == entries_.end() || std::llabs(k.frame - target) < std::llabs(held->first.frame - target);
                    if (take)  // the closest of the finished ones of this source only
                        for (const auto& o : loaded_)
                            if (&o != &*it && !o.missing && o.key.source == k.source && std::llabs(o.key.frame - target) < std::llabs(k.frame - target)) take = false;
                }
                if (take) {
                    uploading_.insert(it->key);
                    batch.push_back(std::move(*it));
                    it = loaded_.erase(it);
                    ++n;
                } else if (!needed || !InWindow(k)) {
                    queued_.erase(k);
                    it = loaded_.erase(it);
                } else {
                    ++it;
                }
            }
        }
    }
    if (options_.betweenUpdateSectionsForTests) options_.betweenUpdateSectionsForTests();
    if (batch.empty()) return anyMissing;
    const auto tUpload = std::chrono::steady_clock::now();
    // one command list and one wait for the whole batch (the textures and upload buffers were made by the loaders)
    std::vector<D3D12Device::StagedTexture*> copies;
    for (Loaded& l : batch)
        if (!l.missing && l.staged.texture) copies.push_back(&l.staged);
    const auto tCopy = std::chrono::steady_clock::now();
    device_.CopyStagedTextures(copies);
    if (Log()->should_log(spdlog::level::debug) && !copies.empty())
        Log()->debug("viewport copy {} texture(s): {:.1f} ms", copies.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tCopy).count());
    for (Loaded& l : batch) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (entries_.count(l.key) || !l.staged.texture) {  // already resident (loaded twice): keep the first texture
                queued_.erase(l.key);
                uploading_.erase(l.key);
                continue;
            }
        }
        Entry e;
        e.texture = l.staged.texture;
        e.desc.texture = e.texture.Get();
        e.desc.kind = l.kind;
        e.desc.width = l.image.width;
        e.desc.height = l.image.height;
        e.desc.minValue = l.minValue;
        e.desc.maxValue = l.maxValue;
        e.desc.maxMagnitude = l.maxMagnitude;
        e.bytes = l.bytes;
        std::lock_guard<std::mutex> lock(mutex_);
        e.lastUse = ++useCounter_;
        residentBytes_ += e.bytes;
        entries_[l.key] = std::move(e);
        queued_.erase(l.key);
        uploading_.erase(l.key);
    }
    if (Log()->should_log(spdlog::level::debug))
        Log()->debug("viewport upload {} frame(s) in {:.1f} ms", batch.size(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tUpload).count());
    Evict();
    return true;
}

void FrameStore::Evict() {
    std::lock_guard<std::mutex> lock(mutex_);
    // a static source no longer shown (PR-8: a mask version compared once): its one frame is «in the window» and «current» at any time,
    // so it would stay resident until the next SetSources - it goes as a frame outside the window does
    auto idleStatic = [&](const Key& k) {
        const ViewportSource* s = FindSource(k.source);
        return s && s->isStatic && std::find(needed_.begin(), needed_.end(), k.source) == needed_.end();
    };
    while (residentBytes_ > options_.vramBudgetBytes && !entries_.empty()) {
        // least recently used entry outside the prefetch window; if all are inside, the oldest anyway
        auto victim = entries_.end();
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (InWindow(it->first) && !idleStatic(it->first)) continue;
            if (victim == entries_.end() || it->second.lastUse < victim->second.lastUse) victim = it;
        }
        if (victim == entries_.end()) {
            for (auto it = entries_.begin(); it != entries_.end(); ++it)
                if ((it->first.frame != KeyFrame(it->first.source, currentTime_) || idleStatic(it->first)) &&
                    (victim == entries_.end() || it->second.lastUse < victim->second.lastUse))
                    victim = it;
        }
        if (victim == entries_.end()) break;
        residentBytes_ -= victim->second.bytes;
        if (freeTextures_.size() < 8) freeTextures_.push_back(victim->second.texture);  // the next frames reuse it
        entries_.erase(victim);
    }
}

void FrameStore::WaitForCurrent(uint32_t timeoutMs) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    for (;;) {
        Update();
        std::unique_lock<std::mutex> lock(mutex_);
        bool pending = false;
        for (const auto& name : needed_) {
            const Key k{KeyFrame(name, currentTime_), name};
            const ViewportSource* s = FindSource(name);
            if (!s || !s->HasFrame(k.frame) || missing_.count(k) || entries_.count(k)) continue;
            pending = true;
        }
        if (!pending) return;
        if (std::chrono::steady_clock::now() > deadline) Throw("FrameStore::WaitForCurrent timed out");
        // woken by Publish (TASK-0040: sleep_for(1 ms) is a 15.6 ms timer tick on Windows and quantised the benchmark)
        loadedCv_.wait_for(lock, std::chrono::milliseconds(5), [&] { return stop_ || !loaded_.empty(); });
    }
}

void FrameStore::SetProxy(const std::string& source, const std::filesystem::path& proxy) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto& s : sources_)
        if (s.name == source && s.isVideo) s.proxy = proxy;  // the loaders open it lazily; resident frames stay (the same pixels)
}

void FrameStore::SetOnCurrentLoaded(std::function<void()> callback) {
    std::lock_guard<std::mutex> lock(mutex_);
    onCurrentLoaded_ = std::move(callback);
}

FrameStore::SourceStats FrameStore::Stats(const std::string& source) const {
    SourceStats st;
    SourceRuntime* rt = nullptr;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto it = runtimes_.find(source);
        if (it == runtimes_.end()) return st;
        rt = it->second.get();
    }
    {
        std::lock_guard<std::mutex> g(rt->mutex);
        if (rt->decoder) {
            st.decodedFrames += rt->decoder->FramesDecoded();
            st.seeks += rt->decoder->Seeks();
        }
    }
    for (auto& slot : rt->proxies) {
        std::lock_guard<std::mutex> g(slot.mutex);
        if (slot.decoder) {
            st.decodedFrames += slot.decoder->FramesDecoded();
            st.seeks += slot.decoder->Seeks();
        }
    }
    st.aborted = rt->aborted.load();
    st.proxyLoads = rt->proxyLoads.load();
    return st;
}

}  // namespace dlssvid
