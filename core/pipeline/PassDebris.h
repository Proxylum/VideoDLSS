#pragma once

#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <type_traits>
#include <vector>

namespace dlssvid {

// TASK-0082 (reviews r1 / r2 of HDR step TC-2), TASK-0083: what a run left of a pass folder it was writing when it stopped - its debris,
// told from what was there before the run, and removed. Two rules: a failed fg stage of `process` (IsRunDebris: an unsigned pass in place
// counts as this run's - its child process may die without unwinding) and a stage that failed in any way (ChangedByRun: what the run
// changed only; WithoutRunDebris below).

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

// Removes the debris `dir`, its manifest first: its bytes; nullopt when it could not be removed (logged, the line started by `who`) -
// what is left then has no manifest, unless that one could not be removed
std::optional<uint64_t> RemoveRunDebris(const std::filesystem::path& dir, const std::string& who = "process");

// The folders of `before` a run that failed with `failure` changed (ChangedByRun) removed, each said in the log - "<stage>: <dir> removed:
// cut at a frame of another colour class" (ColourClassChanged) or "... removed: cut short by the failure". Never throws: the failure is
// what the caller rethrows.
void RemoveFailedRunDebris(const char* stage, const std::vector<PassFolderBefore>& before, const std::exception_ptr& failure) noexcept;

// What a stage's run may tell WithoutRunDebris: its passes are complete on disk. RunFg finishes its pipeline through it (the stage's
// Finish writes the manifest): a failure after that - its result handed on (`onWritten`: the fg process of `process` says its result
// there), the backend released (DLSS-G waits for the device) - leaves the complete color_fg, which `process` keeps on the exit code of
// a process that failed after its result (audit fg-2). The other stages' runs do not say it: any failure of theirs removes what they wrote.
class RunWrites {
public:
    template <class Pipeline>
    void Finish(Pipeline& pipeline) {
        pipeline.Finish();
        complete_ = true;
    }
    bool Complete() const { return complete_; }

private:
    bool complete_ = false;
};

// TASK-0083 (TASK-0082 for a frame of another colour class): a stage's run (`run()`, or `run(RunWrites&)`: the whole of it, its pipeline
// - whose PassWriters Finish while unwinding - gone when it returns or throws) writing the pass folders `dirs`. Whatever it throws (before
// it said its passes complete, RunWrites::Finish) - a frame of another colour class, a frame of another size mid-stream, a backend's
// error - what this run changed of each folder is removed (RemoveFailedRunDebris) and the exception goes on as it was: the manifest a
// PassWriter wrote while unwinding is an unsigned pass cut at the failure, and in MKV (no frame count to check a pass by, PassComplete)
// the next `process` would adopt it whole (legacy) and encode a result cut there. A pass the run did not touch stays, signed or not, and
// so does the history. One rule for RunUpscale, RunNr, RunFg, RunDepth and RunFlow, whoever calls them (`process`, its fg child, the
// stage commands, the GUI's «Запустить отдельно»); `stage` starts the log line of each folder removed (or not removable). AnalyseScenes
// needs none: it writes its pass after the last frame.
template <class Run>
decltype(auto) WithoutRunDebris(const char* stage, const std::vector<std::filesystem::path>& dirs, Run&& run) {
    std::vector<PassFolderBefore> before;
    for (const auto& dir : dirs) before.push_back(PassFolderBeforeOf(dir));
    RunWrites writes;
    try {
        if constexpr (std::is_invocable_v<Run&, RunWrites&>)
            return run(writes);
        else
            return run();
    } catch (...) {
        if (!writes.Complete()) RemoveFailedRunDebris(stage, before, std::current_exception());
        throw;
    }
}

}  // namespace dlssvid
