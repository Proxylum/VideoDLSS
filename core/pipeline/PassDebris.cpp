#include "pipeline/PassDebris.h"

#include "convert/ColorPlan.h"
#include "passes/Manifest.h"
#include "pipeline/PassVersions.h"
#include "util/Log.h"

namespace dlssvid {

namespace {
// a file of `dir` written after `t`
bool WrittenAfter(const std::filesystem::path& dir, std::filesystem::file_time_type t) {
    std::error_code ec;
    for (auto entry = std::filesystem::directory_iterator(dir, ec); !ec && entry != std::filesystem::directory_iterator(); entry.increment(ec)) {
        std::error_code tec;
        const auto when = std::filesystem::last_write_time(entry->path(), tec);
        if (!tec && when > t) return true;
    }
    return false;
}
}  // namespace

std::optional<std::filesystem::file_time_type> ManifestTimeOf(const std::filesystem::path& dir) {
    if (!Manifest::Exists(dir)) return std::nullopt;
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(dir / Manifest::kFileName, ec);
    if (ec) return std::nullopt;
    return t;
}

bool IsRunDebris(const std::filesystem::path& dir, const std::optional<std::filesystem::file_time_type>& manifestBefore) {
    if (!std::filesystem::exists(dir)) return false;
    if (!manifestBefore || !Manifest::Exists(dir)) return true;
    std::error_code ec;
    const auto now = std::filesystem::last_write_time(dir / Manifest::kFileName, ec);
    try {
        if (ec || now != *manifestBefore || Manifest::Load(dir).fingerprint.empty()) return true;
    } catch (const std::exception&) {
        return true;
    }
    return WrittenAfter(dir, *manifestBefore);
}

PassFolderBefore PassFolderBeforeOf(const std::filesystem::path& dir) {
    PassFolderBefore b;
    b.dir = dir;
    std::error_code ec;
    b.existed = std::filesystem::exists(dir, ec);
    b.manifest = ManifestTimeOf(dir);
    return b;
}

bool ChangedByRun(const PassFolderBefore& before) {
    std::error_code ec;
    if (!std::filesystem::exists(before.dir, ec)) return false;
    if (!before.existed) return true;  // made by this run
    const auto now = ManifestTimeOf(before.dir);
    if (!before.manifest) return now.has_value();       // a manifest where none was: this run's Finish
    if (!now || *now != *before.manifest) return true;  // the manifest rewritten (or gone)
    return WrittenAfter(before.dir, *before.manifest);  // frames of a rerun in place cut short
}

std::optional<uint64_t> RemoveRunDebris(const std::filesystem::path& dir, const std::string& who) {
    const uint64_t bytes = DirectoryBytes(dir);
    std::error_code ec;
    // the manifest first (TASK-0083): a folder whose removal stops at a file held open (an antivirus, the indexer) has none then - no
    // run takes what is left for a pass (DecideStage: missing, retired as _partial); with it, a cut pass would stay adoptable in MKV
    std::filesystem::remove(dir / Manifest::kFileName, ec);
    if (!ec) std::filesystem::remove_all(dir, ec);
    if (!ec) return bytes;
    Log()->warn("{}: cannot remove the partial {} {}: {}", who, dir.filename().string(), dir.string(), ec.message());
    return std::nullopt;
}

void RemoveFailedRunDebris(const char* stage, const std::vector<PassFolderBefore>& before, const std::exception_ptr& failure) noexcept {
    const char* why = "cut short by the failure";
    try {
        if (failure) std::rethrow_exception(failure);
    } catch (const ColourClassChanged&) {
        why = "cut at a frame of another colour class";
    } catch (...) {
    }
    for (const PassFolderBefore& b : before) {
        try {
            if (ChangedByRun(b) && RemoveRunDebris(b.dir, stage)) Log()->info("{}: {} removed: {}", stage, b.dir.string(), why);
        } catch (const std::exception& e) {  // the folder stays as the run left it: the failure is what the caller reports
            Log()->warn("{}: cannot check {} after the failure: {}", stage, b.dir.string(), e.what());
        } catch (...) {
            Log()->warn("{}: cannot check {} after the failure", stage, b.dir.string());
        }
    }
}

}  // namespace dlssvid
