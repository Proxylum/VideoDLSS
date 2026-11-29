#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>

namespace dlssvid {

// TASK-0082 (reviews r1 / r2 of HDR step TC-2): what a run left of a pass folder it was writing when it stopped - its debris, told from
// what was there before the run, and removed. Two rules: a failed fg stage of `process` (IsRunDebris: an unsigned pass in place counts as
// this run's) and a stage stopped at a frame of another colour class (ChangedByRun: what the run changed only; WithoutClassChangeDebris,
// stages/StageColour.h).

// The time of a pass folder's manifest: nullopt when it has none
std::optional<std::filesystem::file_time_type> ManifestTimeOf(const std::filesystem::path& dir);

// fg's rule (`process`, a failed fg stage): the folder is this run's debris - it must not stay the current pass nor go to the history: no
// manifest (the stage died before Finish), a manifest this run wrote (no fingerprint, or not the one that was there), or frames newer than
// the manifest that was there (a rerun in place - forced, incomplete - cut short). A signed version the run did not touch is not.
bool IsRunDebris(const std::filesystem::path& dir, const std::optional<std::filesystem::file_time_type>& manifestBefore);

// What a pass folder holds before a run writes it
struct PassFolderBefore {
    std::filesystem::path dir;
    bool existed = false;
    std::optional<std::filesystem::file_time_type> manifest;  // its manifest's time (nullopt: none)
};
PassFolderBefore PassFolderBeforeOf(const std::filesystem::path& dir);

// The run changed the folder: created it, wrote a manifest into a folder that had none, rewrote the manifest there, or wrote a file after
// it. A pass the run did not touch - signed or not (a standalone command's, an incomplete one completed in place) - is not.
bool ChangedByRun(const PassFolderBefore& before);

// Removes the debris `dir`: its bytes; nullopt when it could not be removed (logged, the line started by `who`)
std::optional<uint64_t> RemoveRunDebris(const std::filesystem::path& dir, const std::string& who = "process");

}  // namespace dlssvid
