#pragma once

#include <filesystem>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <vector>

#include "convert/ColorPlan.h"
#include "io/OutputFormat.h"
#include "io/ResultFile.h"
#include "io/VideoDecoder.h"

namespace dlssvid {

// TASK-0079 (HDR step TB-2): what a passthrough writes of a source's colour, and what it loses. An SDR source on the legacy path: its
// tags as before, nothing else. Any other: the effective tags (WrittenTags: unspecified ones filled with the class's assumption), a PQ /
// HLG source's static HDR records, what the output container keeps of them checked back (ResultFile), and notes of what is lost. TC-2:
// a processed result's colour is planned by the same rule on the result's tags, records and class (PlanResultColour).
struct PassthroughColour {
    ColorTags tags;
    HdrStatic meta;
    std::optional<ResultColor> expect;   // nullopt: an SDR source, checked as before
    std::vector<PlanNote> encodeNotes;   // scope "encode": encode.tags_filled, encode.hdr_8bit, encode.range_lost, encode.mdcv_lost, encode.mdcv_unfit, encode.mdcv_invalid, encode.cll_invalid, encode.no_amve, encode.unchecked, encode.records_dropped
};

// Throws ColourUnsupported: a source refused in every mode (a Dolby Vision IPT base, RGB HDR; RequireColour), or a non-SDR class into a
// container without colour tags (AVI, the ipod muxer of .m4v, MPEG-TS, raw streams: NoContainerTags). `where` starts the message.
PassthroughColour PlanPassthroughColour(const VideoStreamInfo& info, const std::string& codec, const OutputFormatRequest& format,
                                        const std::filesystem::path& output, const std::string& where);

// TASK-0082 (HDR step TC-2): what a processed result writes of its colour - the result's, not the source's (tc-plan §4.3). An SDR source
// on the legacy path: as before (ResultEncode, EncodeTags, nothing checked back). SDR BT.709 from HDR: BT.709 tagged {range, 1, 1, 1}, no
// HDR record; into a container without colour tags as any SDR video, with the note of the matrix players take there. Wide gamut and log
// codes: their tags (WrittenTags), what their passthrough loses and keeps - refused where no tag is kept.
struct ResultColourPlan {
    ColorInfo encode;                   // the colour pass into Y'CbCr
    ColorTags tags;                     // the tags written
    std::optional<ResultColor> expect;  // nullopt: an SDR source, checked as before
    std::vector<PlanNote> encodeNotes;  // scope "encode": encode.untagged_matrix, encode.range_lost, encode.unchecked; wide / log also encode.tags_filled, encode.records_dropped
};
// Throws ColourUnsupported: a source whose processing stops (ColorPlan::ResultEncode), or wide gamut / log into a container without
// colour tags (NoContainerTags). `where` starts the message.
ResultColourPlan PlanResultColour(const VideoStreamInfo& info, const std::string& codec, const OutputFormatRequest& format,
                                  const std::filesystem::path& output, const std::string& where);

// TASK-0082: what processing does to a source off the legacy path, scope "convert": SDR from HDR (convert.to_sdr), PQ highlights above
// 1000 nits (convert.above_1000), 12 bits and more in passes of half floats (convert.twelve_bit), the full range kept (convert.full_range),
// NR's input curve not applied to SDR from HDR (convert.nr_curve_not_applied; `nrParams`: NR's effective parameters, null when NR is
// off). Empty for an SDR source and for a stopped one.
std::vector<PlanNote> ProcessingNotes(const ColorPlan& plan, const SourceColor& c, const nlohmann::json* nrParams);

// TASK-0082 (review r2 of TC-2): a colour stage's preview video (`--video` of upscale / nr / fg; ApplyStageColour) by a result's container
// rule: wide gamut and log codes into a container without colour tags (AVI, .m4v, MPEG-TS, raw streams) refused - ColourUnsupported
// (NoContainerTags), the words of the result's refusal, before the preview's encoder opens; SDR BT.709 from HDR there with a codec that
// writes no tags of its own (not NVENC) written with encode.untagged_matrix's warning in the log (a stage has no plan notes). Nothing for
// an SDR source or without a preview. `where` starts the message.
void RequirePreviewContainer(const ColorPlan& plan, const std::string& codec, const std::filesystem::path& video, const std::string& where);

// The codec keeps the range in its own bitstream: the NVENC codecs (their VUI / sequence header) - and no other, an encoder outside the
// table included (`--codec` takes any): FFmpeg's ProRes header has no range (its decoder says limited to every frame), FFV1 writes none.
bool CodecKeepsRange(const std::string& codec);

}  // namespace dlssvid
