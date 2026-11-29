#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <system_error>
#include <vector>

namespace dlssvid {

struct Manifest;

// A pass without a fingerprint stands for its source and length; a y-up motion-vector pass also for its orientation:
// PassReader negates v on read, so toggling mv.y_up changes what the stages below read and must recompute them. The id
// such a pass has among the `inputs` of the passes made from it (process; the settings note follows them, PR-11).
std::string LegacyPassId(const Manifest& m);

// The id a pass has among the `inputs` of the passes made from it: its fingerprint, else LegacyPassId. Also what NR records of the
// protect and skin masks it read (stage_params.mask_ids): the plan compares a standalone pass's masks with its inputs (TASK-0064).
std::string PassInputId(const Manifest& m);

// Pass versions (stage 9, MR A — docs/architecture.md «Отпечатки и версии пассов»). The current version of a pass
// lives in <root>/<pass>/ so every reader keeps working; when a run with another fingerprint replaces it, the folder
// is moved aside to <root>/<pass>.v/<YYYYMMDD-HHMMSS_<fp8>>/. Switching a version swaps the folders. `gc` keeps the
// newest N versions per pass (the current one counts) and never removes a version that any pass, current or
// historical, lists among its inputs. Folders without a fingerprint (made before MR A) are simply «current».

struct PassVersionInfo {
    std::string pass;
    std::string id;  // history folder name; empty for the current version
    bool current = false;
    std::filesystem::path dir;
    std::string fingerprint;  // empty for legacy passes
    std::string created;      // ISO-8601 UTC: the manifest's `created`, else the manifest file time
    // the manifest file's write time: orders versions made within one second of `created` (two quick runs)
    std::filesystem::file_time_type written{};
    int64_t frames = 0;
    uint64_t bytes = 0;
    nlohmann::json params = nlohmann::json::object();  // canonical parameters (empty for legacy passes)
    nlohmann::json tool = nlohmann::json::object();
    std::map<std::string, std::string> inputs;
    // TASK-0083 (HDR step TC-3): the manifest's `source.format` (SourceFormatLabel: the layout, the turn, the colour token of the reading
    // it was made from); "" when the manifest says none. ToJson writes it as "source_format" only when it holds a colour token, so the
    // JSON of an SDR project keeps its bytes.
    std::string sourceFormat;
    // the manifest's `source.hash` ("sha256:<hex>"; "" when it says none): the versions panel tells a version of another file at the
    // source's path from one of another reading by it, as the stage card does. Not in ToJson
    std::string sourceHash;
    nlohmann::json ToJson() const;
};

std::filesystem::path PassHistoryDir(const std::filesystem::path& root, const std::string& pass);  // <root>/<pass>.v
// "<YYYYMMDD-HHMMSS>_<fp8>" of a pass folder (fp8 = "legacy" without a fingerprint).
std::string PassVersionId(const Manifest& m, const std::filesystem::path& dir);
uint64_t DirectoryBytes(const std::filesystem::path& dir);

// Names of the pass folders (with a manifest) directly under root, sorted.
std::vector<std::string> PassesUnderRoot(const std::filesystem::path& root);
std::optional<PassVersionInfo> CurrentPassVersion(const std::filesystem::path& root, const std::string& pass);
// One pass (or every pass with a current version or a history): the current version first, then history newest first.
std::vector<PassVersionInfo> ListPassVersions(const std::filesystem::path& root, const std::string& pass = {});

// Moves <root>/<pass>/ into the history; returns its id, or nothing when the folder does not exist. A folder without
// a manifest (an interrupted run) is moved as "<time>_partial".
std::optional<std::string> RetirePassVersion(const std::filesystem::path& root, const std::string& pass);
// The same without throwing on the move (PR-8: the control mask's import tells a file held by another program, Locked, from other
// failures by the error code): nullopt and `ec` set when the folder could not be moved.
std::optional<std::string> RetirePassVersion(const std::filesystem::path& root, const std::string& pass, std::error_code& ec);
// Makes history version `id` (or its unique prefix) the current one; the previous current version goes to the
// history. Returns the id it was retired under. Throws when the version is unknown or ambiguous.
std::optional<std::string> UsePassVersion(const std::filesystem::path& root, const std::string& pass, const std::string& id);
// Fingerprints that any version of any pass under root lists among its inputs.
std::set<std::string> ReferencedFingerprints(const std::filesystem::path& root);

struct PassGcReport {
    std::vector<PassVersionInfo> removed;
    uint64_t bytes = 0;
};
// Removes history versions beyond the newest `keep - 1` per pass (the current version counts) unless they are
// referenced; keep <= 0 removes nothing. Passes are processed from the end of the pipeline so that a removed
// color_fg version releases the color_nr version it referenced in the same call.
PassGcReport GcPassVersions(const std::filesystem::path& root, int keep, const std::string& pass = {}, bool dryRun = false);

}  // namespace dlssvid
