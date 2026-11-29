#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "convert/ColorPlan.h"
#include "io/VideoDecoder.h"
#include "pipeline/PassDebris.h"
#include "pipeline/PassFingerprint.h"
#include "pipeline/ResultColour.h"
#include "util/Log.h"

namespace dlssvid {

// TASK-0082 (HDR step TC-2): the label a stage writes into its manifests (`source.format`): SourceFormatLabel with the colour token of
// its role - ColourToken() for the colour stages, GuideToken() for the guides (depth, flow, scenes; StageReadsGuideColour) - and only with
// a token: an SDR source's (and a stopped one's) pass keeps its manifest as before. `process` stamps its own label over it.
inline std::string StageSourceFormat(const VideoStreamInfo& info, const std::string& token) {
    return token.empty() ? std::string() : SourceFormatLabel(info.decoded, info.orientation, token);
}

// TASK-0082 (HDR step TC-2): the colour of a colour stage (upscale, nr, fg) from the source's plan - one rule for RunUpscale, RunNr and
// RunFg, whoever calls them (process, the stage commands, the GUI's «Запустить отдельно»):
// - `color`: how the frames are read - Colour(), which throws ColourUnsupported for a source whose processing stops;
// - `passColour`: what the colour pass holds - the manifest's colorspace / primaries ({srgb, ""} on the SDR path);
// - `videoColor` / `videoTags`: how the preview video is encoded and tagged - ResultEncode() / EncodeTags() off the SDR path; on it none
//   and untagged, as before (the decode matrix by ColorInfoFromStream, players taking their defaults). Off the SDR path its container is
//   checked as a result's (RequirePreviewContainer: wide gamut / log codes refused where no tag is kept, before any file);
// - `sourceFormat`: the label with the colour token (StageSourceFormat).
// `stage` names the stage in a refusal ("upscale --video <file>: ...").
template <class StageOptions>
void ApplyStageColour(StageOptions& o, const ColorPlan& plan, const VideoStreamInfo& info, const char* stage) {
    o.color = plan.Colour();
    o.passColour = plan.ColourPass();
    o.videoColor = plan.legacy ? std::nullopt : std::optional<ColorInfo>(plan.ResultEncode());
    o.videoTags = plan.legacy ? ColorTags{} : plan.EncodeTags();
    o.sourceFormat = StageSourceFormat(info, plan.ColourToken());
    if (!o.videoOut.empty()) RequirePreviewContainer(plan, o.videoCodec, o.videoOut, std::string(stage) + " --video " + o.videoOut.string());
}

// TASK-0082 (review r2 of TC-2): a stage's run (`run`: the whole of it, its pipeline - whose PassWriters Finish while unwinding - gone
// when it returns or throws) writing the pass folders `dirs`. A ColourClassChanged out of it - a frame of another colour class, the passes
// cut there - removes what this run changed of each (ChangedByRun) and goes on: in MKV (no frame count to check a pass by) a later
// `process` would adopt the cut pass whole and encode a result cut at that frame. A pass the run did not touch stays, signed or not; other
// failures leave theirs as before. One rule for RunUpscale, RunNr, RunFg, RunDepth and RunFlow, whoever calls them (`process`, its fg
// child, the stage commands, the GUI's «Запустить отдельно»); `stage` starts the log line of each folder removed (or not removable).
// AnalyseScenes needs none: it writes its pass after the last frame.
template <class Run>
auto WithoutClassChangeDebris(const char* stage, const std::vector<std::filesystem::path>& dirs, Run&& run) -> decltype(run()) {
    std::vector<PassFolderBefore> before;
    for (const auto& dir : dirs) before.push_back(PassFolderBeforeOf(dir));
    try {
        return run();
    } catch (const ColourClassChanged&) {
        for (const PassFolderBefore& b : before)
            if (ChangedByRun(b) && RemoveRunDebris(b.dir, stage))
                Log()->info("{}: {} removed: cut at a frame of another colour class", stage, b.dir.string());
        throw;
    }
}

}  // namespace dlssvid
