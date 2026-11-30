#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "convert/ColorConvert.h"
#include "io/SourceColor.h"
#include "io/VideoEncoder.h"
#include "passes/Manifest.h"
#include "util/Error.h"

namespace dlssvid {

// What a source cannot get here (TASK-0079, HDR step TB-2; TASK-0082, TC-2). Processing reads an HDR source (PQ / HLG under BT.2020 or
// BT.709 primaries) as SDR BT.709 (the transfer `sdr1`, convert/HdrTransfer.h), a wide-gamut or log one as its codes under its tags;
// passthrough writes any source as it is, with its HDR records - except what no output can carry right.
enum class ColourStop : uint8_t {
    None,
    Matrix,           // matrix 10 / 14 (BT.2020 CL, ICtCp), and off the legacy path any matrix but 1, 2, 5, 6, 9: no processing
    DolbyVisionIpt,   // a Dolby Vision IPT base layer: neither processed nor passed through (wrong colours without the RPU)
    RgbHdr,           // RGB of HDR / BT.2020, or the RGB matrix on Y'CbCr: neither processed nor passed through
    NoContainerTags,  // a non-SDR colour written into a container that carries no colour tags (AVI, M4V, MPEG-TS, raw streams)
    OtherGamut,       // PQ / HLG under primaries other than BT.2020 / BT.709 (P3 ...): the SDR reading converts those two only
    LayersDiffer,     // mixed signalling - SDR frames over HDR codec parameters (an SDR class off the legacy path): no processing
};
// "", "matrix", "dolby vision ipt", "rgb hdr", "no container tags", "other gamut", "layers differ"
std::string_view ToString(ColourStop s);
// Process: stages, a stage's preview, an SDR export. Passthrough: no stages. Codes: the codes read as they are (export's HDR branch).
enum class ColourUse : uint8_t { Process, Passthrough, Codes };

// The version of the HDR -> SDR transfer the colour tokens name (G1 with the knee 0.8 and the BT.709 edge knots, convert/HdrGamut.h):
// a pass made with another version is recomputed.
inline constexpr const char* kHdrToSdrToken = "sdr1";

// The stop of processing of a source - the one rule ResolveColor and the source card's tip (app/ColourText) both take: a refusal of
// SourceColor, else off the legacy path an SDR class (layers that disagree), a matrix the reading has no Y'CbCr for, PQ / HLG under
// other primaries.
ColourStop ProcessStopOf(const SourceColor& c);

// A note of the plan and the result: a source's (its SourceColor notes of plan level), the conversion's or the encoding's.
struct PlanNote {
    std::string key;    // "source.dv_removed", "convert.to_sdr", "encode.hdr_8bit" ...
    std::string level;  // "note" | "warning"
    std::string scope;  // "source" | "convert" | "encode"
    std::string text;   // English (the CLI, the logs); the GUI says it in Russian by `key`
    bool operator==(const PlanNote&) const = default;
};

// TASK-0083 (HDR step TC-3): the colour a processed or passed-through result is written in, off the SDR path (PlanColourOf). SdrFromHdr:
// a colour pass of PQ / HLG, SDR BT.709 tagged {range, 1, 1, 1}; Codes: a colour pass of wide gamut / log, the codes under the source's
// tags (WrittenTags); AsIs: no colour pass (every stage off, guides only, --passthrough, a stopped source passed through) - the source as
// it is, under the tags passthrough writes. The source's class is not here: the GUI takes it from the source's SourceColor.
struct PlanColour {
    enum class Domain : uint8_t { SdrFromHdr, Codes, AsIs };
    Domain domain = Domain::AsIs;
    ColorTags tags;  // the tags the encoder is given: EncodeTags() with a colour pass, PassthroughTags() without one (what the container
                     // keeps of them the encode.* notes say)
    bool operator==(const PlanColour&) const = default;
};
std::string_view ToString(PlanColour::Domain d);  // "sdr_from_hdr", "codes", "as_is" (the plan's JSON)

// How one source is read, shown and written (TASK-0075): every consumer takes its colour from here, so all of them see the same thing.
// - An SDR source on the legacy path (SourceColor::legacyPath) is read as before: every role ColorInfoFromStream, the result tagged with
//   the matrix and range used and the source's primaries and transfer; its passes carry no colour token.
// - PQ / HLG under BT.2020 or BT.709 primaries: the stages read SDR BT.709 from HDR (the matrix by its tag, convert HdrToSdr1), the result
//   is SDR BT.709 tagged {range, 1, 1, 1}; the viewport, info, compare and export's codes read the codes as they are.
// - Wide gamut and log curves: every role reads the codes under the source's tags (no conversion), the result keeps its tags.
// - Anything else has its processing stopped (ColourStop): the roles that would process it throw ColourUnsupported; passthrough writes it.
// Recent projects' thumbnails (TC-3, Thumbnail()) read as the guides do - legacy as before, SDR BT.709 from HDR, the codes of wide gamut
// and log -, a stopped source as the viewport does.
class ColorPlan {
public:
    SourceClass cls = SourceClass::Legacy;  // SourceColor::cls
    bool legacy = true;                     // SourceColor::legacyPath
    ColourStop process = ColourStop::None;  // processing (stages, an SDR export, a stage's preview)
    ColourStop all = ColourStop::None;      // processing and passthrough
    ColourStop codes = ColourStop::None;    // reading the codes as they are (export's HDR branch): all, a matrix, layers that disagree
    std::string why;                        // the stop in English: what the source is, why, what still works
    std::vector<PlanNote> notes;            // the source's notes of plan level (SourceColor::notes, plan = true), any class

    const ColorInfo& Colour() const;        // colour stages (upscale, nr, fg), an SDR export: throws ColourUnsupported when process != None
    const ColorInfo& Guide() const;         // guide stages (depth, flow, scenes): the same
    const ColorInfo& ResultEncode() const;  // RGB -> YUV of a processed result: the same
    const ColorTags& EncodeTags() const;    // the tags of a processed result: the same
    const ColorInfo& Codes() const;         // the codes as they are (export's HDR branch): throws when codes != None
    const ColorInfo& View() const { return viewDecode_; }           // viewport, info: never throws
    // recent projects' thumbnails (TASK-0083, TC-3): Guide()'s reading, a stopped source's View() - never throws (the GUI's worker thread)
    const ColorInfo& Thumbnail() const { return process == ColourStop::None ? guideDecode_ : viewDecode_; }
    const ColorInfo& MeasureDecode() const { return measureDecode_; }  // compare: the codes of the source's domain, never throws
    const ColorTags& PassthroughTags() const { return passthroughTags_; }  // passthrough: legacy as before; else WrittenTags
    const HdrStatic& PassthroughMeta() const { return passthroughMeta_; }  // a PQ / HLG source's MDCV / CLL / amve for passthrough
    const PassColour& ColourPass() const { return colourPass_; }  // the colour a colour pass of this plan holds (legacy: {srgb, ""})
    const PassColour& CodesPass() const { return codesPass_; }    // the domain of Codes() / MeasureDecode(): {pq | hlg | srgb | log, P}
    const std::string& ColourToken() const { return colourToken_; }  // c.pq.sdr1, c.hlg.sdr1, c.2020, c.log; "" legacy and stopped
    const std::string& GuideToken() const { return guideToken_; }    // the same with g.
    bool FromHdr() const;  // the colour stages read SDR from HDR (c.*.sdr1)

private:
    ColorInfo colourDecode_, guideDecode_, viewDecode_, measureDecode_, codesDecode_, resultEncode_;
    ColorTags encodeTags_, passthroughTags_;
    HdrStatic passthroughMeta_;
    PassColour colourPass_, codesPass_;
    std::string colourToken_, guideToken_;
    friend ColorPlan ResolveColor(const VideoStreamInfo& info);
};

ColorPlan ResolveColor(const VideoStreamInfo& info);

// TASK-0083 (TC-3): the result's colour of a plan - nullopt on the legacy path; with a colour pass encoded (`colourPass`) SdrFromHdr
// (FromHdr) or Codes, tagged EncodeTags() (throws ColourUnsupported for a stopped plan: Prepare refused its stages before); without one
// AsIs, tagged PassthroughTags().
std::optional<PlanColour> PlanColourOf(const ColorPlan& plan, bool colourPass);
// The words of `process --plan`'s line "colour: ..." (the result's; `info`'s colour line is the source's): "SDR BT.709 from HDR - matrix
// bt709, primaries bt709, transfer bt709, range tv", "the codes as they are, under the source's tags - ...", "the source as it is, with
// its HDR - ..." (a PQ / HLG transfer) or "... with its colour tags - ...".
std::string PlanColourWords(const PlanColour& c);

// A stop, thrown by RequireColour and by ColorPlan's processing roles: its kind and the source's class for the GUI's words.
class ColourUnsupported : public Error {
public:
    ColourUnsupported(ColourStop kind, SourceClass cls, const std::string& message) : Error(message), kind(kind), cls(cls) {}
    ColourStop kind;
    SourceClass cls;
};
// Throws ColourUnsupported ("<where>: <why>") when the plan stops `use`: Process - process; Passthrough - all; Codes - codes.
void RequireColour(const ColorPlan& plan, ColourUse use, const std::string& where);

// TC-2: the frames of a source processed by its class turned to another class (an SDR stretch in a PQ source ...): processing stops at
// the first such frame - the frames after it would be read with the wrong colour. A legacy source keeps the warning of before
// (ClassChangeText, the result's warnings). Seen by a decoder reading from the first frame only (VideoDecoder::ClassChange): after a
// seek - `nr --start` through the video past kSequentialSeekFrames, so the GUI's NR preview there - the class is not checked.
class ColourClassChanged : public Error {
public:
    ColourClassChanged(const ColorClassChange& change, const std::string& message) : Error(message), change(change) {}
    ColorClassChange change;
};
// "frame N and on are SDR (...), the source is processed as HDR PQ: cut the video at frame N; passthrough (no stages) keeps both parts"
std::string ClassChangeStopText(const ColorClassChange& change);
// Throws ColourClassChanged ("<where>: <text>") when the plan is not legacy and the decoder saw the class change.
void RequireOneColourClass(const std::optional<ColorClassChange>& change, const ColorPlan& plan, const std::string& where);
void RequireOneColourClass(const VideoDecoder& decoder, const ColorPlan& plan, const std::string& where);

// TC-2: what `export --input` writes (tc-plan §4.5). Auto: the codes as they are (pq / hlg under their primaries, wide and log under
// their tags), SDR as before; Hdr: the codes, refused for an SDR, wide or log source; Sdr: SDR BT.709 from HDR, refused where there is no
// conversion. `sdrPreset` (comfyui) takes SDR: Hdr with it is an error of the arguments.
enum class DynamicRange : uint8_t { Auto, Hdr, Sdr };
std::string_view ToString(DynamicRange d);  // "auto", "hdr", "sdr"
struct ExportColour {
    ColorInfo decode;        // how the frames are read
    PassColour pass;         // what the pass holds (its colorspace / primaries)
    bool converted = false;  // SDR from HDR
};
ExportColour ResolveExportColour(const ColorPlan& plan, DynamicRange mode, bool sdrPreset, const std::string& where);

// The tags a non-legacy source is written with (passthrough): its effective tags, unspecified ones filled with the class's assumption
// (the user's decision 2026-11-26) - matrix and primaries BT.2020 for PQ / HLG / BT.2020 primaries, the transfer BT.709 under BT.2020
// primaries -, the range limited unless full; a source of mixed signalling (SDR frames over HDR codec parameters) its effective tags as
// they are. MP4 / MOV write colr only when all three are said (movenc).
ColorTags WrittenTags(const SourceColor& c);
// Whether WrittenTags filled a tag the source did not say.
bool TagsFilled(const SourceColor& c);

// The tags of a stream encoded with `encode` from a source with `info`: the matrix and range used, the source's
// primaries and transfer passed through (BT.601 is written as the source said, BT470BG, else SMPTE170M).
ColorTags ResultColorTags(const ColorInfo& encode, const VideoStreamInfo& info);

}  // namespace dlssvid
