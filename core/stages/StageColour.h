#pragma once

#include <optional>
#include <string>

#include "convert/ColorPlan.h"
#include "io/VideoDecoder.h"
#include "pipeline/PassFingerprint.h"
#include "pipeline/ResultColour.h"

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

}  // namespace dlssvid
