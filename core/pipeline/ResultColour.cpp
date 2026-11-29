#include "pipeline/ResultColour.h"

#include <cmath>

#include "io/VideoEncoder.h"
#include "util/Log.h"

extern "C" {
#include <libavutil/mathematics.h>
}

namespace dlssvid {

namespace {
bool NvencCodec(const std::string& codec) { return codec == "h264_nvenc" || codec == "hevc_nvenc" || codec == "av1_nvenc"; }
bool ProResCodec(const std::string& codec) { return codec.rfind("prores", 0) == 0; }  // prores_ks, prores_aw, prores

// What Matroska's reader keeps of a mastering display (matroskadec, mkv_parse_video_color): the primaries when every coordinate is above
// 0, the luminance when max > min >= 0 - a half that does not hold is written and dropped on reading. The values as matroskaenc writes
// them (av_q2d: a zero denominator is inf, 0/0 NaN - a value past INT_MAX in Matroska's floats comes as {1, 0} from av_d2q)
double Written(const Ratio& r) { return static_cast<double>(r.num) / r.den; }
bool PrimariesHold(const Mdcv& m) {
    for (const auto& xy : m.primaries)
        if (!(Written(xy[0]) > 0 && Written(xy[1]) > 0)) return false;
    return Written(m.white[0]) > 0 && Written(m.white[1]) > 0;
}
bool LuminanceHolds(const Mdcv& m) { return Written(m.maxLum) > Written(m.minLum) && Written(m.minLum) >= 0; }

// What MP4 / MOV's boxes hold (movenc: mdcv's coordinates in 16 bits of 1/50000, its luminance in 32 bits of 1/10000; clli in 16 bits):
// a value outside them is written as its low bits - a record from Matroska's floats in other units (x265's 34000 for 0.68) included.
// Counted as movenc counts it (rescale_rational: av_rescale, half away from zero; a zero denominator gives INT64_MIN). The luminance up to
// INT32_MAX only: mov.c reads the u32 through av_make_q(int, ...) - above it the value comes back negative (the result check would fail)
bool Fits(const Ratio& r, int64_t per, int64_t top) {
    const int64_t v = av_rescale(r.num, per, r.den);
    return v >= 0 && v <= top;
}
bool MdcvFitsBox(const Mdcv& m) {
    for (const auto& xy : m.primaries)
        if (!Fits(xy[0], 50000, 65535) || !Fits(xy[1], 50000, 65535)) return false;
    return Fits(m.white[0], 50000, 65535) && Fits(m.white[1], 50000, 65535) && Fits(m.maxLum, 10000, 2147483647LL) && Fits(m.minLum, 10000, 2147483647LL);
}

std::string TagWords(const ColorTags& t) {
    return "matrix " + MatrixName(t.matrix) + ", primaries " + PrimariesName(t.primaries) + ", transfer " + TrcName(t.transfer);
}

// TASK-0082 (TC-2): what a result off the legacy path writes - the RESULT's tags, records and class (tc-plan §4.3, D26). A passthrough's
// are the source's; SDR BT.709 from HDR is SDR without records; wide gamut / log codes keep the source's tags and drop its stale records.
struct ResultSide {
    ColorTags tags;
    HdrStatic meta;
    SourceClass cls = SourceClass::Legacy;  // a class off SDR needs its tags: refused a container without them
    bool tagsFilled = false;                // the tags hold the class's assumption where the source said none
    std::string staleRecords;               // an HDR master's records under an SDR grade, not written ("mastering display, light level")
    bool sdrFromHdr = false;                // SDR BT.709 from HDR: a container without tags takes it, its players' matrix noted
};

// The records of an HDR master a source of no HDR class carries (wide gamut, log, SDR frames under HDR codec parameters): "" when none
std::string StaleRecords(const SourceColor& c) {
    std::string what;
    if (c.Hdr()) return what;
    for (const auto& [has, name] : {std::pair{c.hdr.mdcv.has_value(), "mastering display"}, std::pair{c.hdr.cll.has_value(), "light level"},
                                    std::pair{c.hdr.amve.has_value(), "ambient viewing environment"}})
        if (has) what += (what.empty() ? "" : ", ") + std::string(name);
    return what;
}

// The output's container as the colour rules see it: what it keeps (ContainerColorCapsFor) and its name in a message (the muxer, else the
// extension)
struct ContainerColour {
    VideoEncoder::ContainerColorCaps caps;
    std::string name;
};
ContainerColour ContainerColourOf(const std::filesystem::path& output) {
    ContainerColour k;
    k.caps = VideoEncoder::ContainerColorCapsFor(output);
    k.name = k.caps.muxer.empty() ? output.extension().string() : k.caps.muxer;
    return k;
}

// The container rule of a result off the legacy path - one for a passthrough, a processed result and a stage's preview (TC-2 review r2):
// a class off SDR (`cls`: PQ / HLG passed through, wide gamut, log) needs its tags - refused where the container keeps none
void RequireContainerTags(const ContainerColour& k, SourceClass cls, const std::filesystem::path& output, const std::string& where) {
    if (!output.empty() && cls != SourceClass::Legacy && !k.caps.tags)
        throw ColourUnsupported(ColourStop::NoContainerTags, cls,
                                where + ": " + std::string(ClassWords(cls)) + " needs its colour tags, and " + k.name +
                                    " has no place for them: players would show it as SDR - write it as .mp4, .mov or .mkv");
}
// ... and SDR from HDR where no tag is kept (D21): a player takes the matrix by the frame height - BT.601 below 720 lines - from a BT.709
// result (NVENC writes its own tags into the stream)
std::optional<PlanNote> UntaggedMatrixNote(const ContainerColour& k, bool sdrFromHdr, const std::string& codec) {
    if (!sdrFromHdr || k.caps.tags || NvencCodec(codec)) return std::nullopt;
    return PlanNote{"encode.untagged_matrix", "warning", "encode",
                    k.name + " keeps no colour tags: players take the matrix by the frame height (BT.601 below 720 lines), the result is BT.709 - "
                             "write .mp4, .mov or .mkv"};
}

// The colour a result off the legacy path writes, what its output container keeps of it (checked back, ResultFile) and notes of what is
// lost - one rule for a passthrough and a processed result
PassthroughColour WrittenColour(const ResultSide& side, const VideoStreamInfo& info, const std::string& codec, const OutputFormatRequest& format,
                                const std::filesystem::path& output, const std::string& where) {
    PassthroughColour pc;
    pc.tags = side.tags;
    const ContainerColour k = ContainerColourOf(output);
    const VideoEncoder::ContainerColorCaps& caps = k.caps;
    const std::string& container = k.name;
    RequireContainerTags(k, side.cls, output, where);
    pc.meta = side.meta;
    auto note = [&](std::string key, std::string level, std::string text) {
        pc.encodeNotes.push_back(PlanNote{std::move(key), std::move(level), "encode", std::move(text)});
    };
    if (!side.staleRecords.empty()) note("encode.records_dropped", "note", "the source is no HDR (" + std::string(ClassWords(side.cls)) + "): its " + side.staleRecords + " not written");
    if (side.tagsFilled) note("encode.tags_filled", "note", "the result is tagged " + TagWords(pc.tags) + ": the class's assumption where the source said none");
    const OutputFormat of = ResolveOutputFormat(codec, format, SourceLayout(info));
    if ((side.cls == SourceClass::Pq || side.cls == SourceClass::Hlg) && of.desc.bitDepth < 10)
        note("encode.hdr_8bit", "warning",
             "HDR in 8 bits (" + codec + "): its gradations come out in steps (banding) - a 10-bit encoder keeps them (hevc_nvenc, av1_nvenc, prores_ks)");
    if (output.empty()) return pc;  // a plan without an output named: what the container keeps is not known yet
    if (auto untagged = UntaggedMatrixNote(k, side.sdrFromHdr, codec)) pc.encodeNotes.push_back(std::move(*untagged));

    ResultColor expect;
    // the tags read back: the container's colour (MP4 / MOV colr only with all three said) or the codec's own (NVENC's VUI)
    const bool colr = caps.tags && (!caps.allThreeOrNone || (pc.tags.matrix != 2 && pc.tags.primaries != 2 && pc.tags.transfer != 2));
    if (colr || NvencCodec(codec)) {
        expect.matrix = pc.tags.matrix;
        expect.primaries = pc.tags.primaries;
        expect.trc = pc.tags.transfer;
    }
    expect.range = pc.tags.range;
    // the container's range: Matroska's Colour, MP4's colr (written with the three tags only); else the codec's own
    expect.checkRange = (caps.range && colr) || CodecKeepsRange(codec);
    if (pc.tags.range == 2 && ProResCodec(codec))  // in any container: FFmpeg's ProRes decoder says limited to every frame
        note("encode.range_lost", "warning", "full range: ProRes keeps no range - decoders will read it as limited");
    else if (pc.tags.range == 2 && !expect.checkRange)
        note("encode.range_lost", "warning", "full range: " + container + " with " + codec + " keeps no range - players will read it as limited");
    const bool matroska = caps.muxer == "matroska" || caps.muxer == "webm", box = caps.muxer == "mp4" || caps.muxer == "mov";
    if (pc.meta.mdcv) {
        Mdcv m = *pc.meta.mdcv;
        const bool whole = m.hasPrimaries && m.hasLuminance;
        if (caps.mdcvNeedsBoth && !whole) {
            note("encode.mdcv_lost", "warning",
                 "the mastering display says only its " + std::string(m.hasPrimaries ? "primaries" : "luminance") + ": " + container +
                     " writes one only whole - not carried");
        } else if (caps.mdcv && box && !MdcvFitsBox(m)) {
            note("encode.mdcv_unfit", "warning",
                 "the mastering display has a value outside " + container + "'s mdcv fields (a coordinate above 1.31, a luminance below 0 or above "
                 "214748 cd/m2) - not carried");
            pc.meta.mdcv.reset();  // not written: the box would hold its low bits
        } else if (caps.mdcv) {
            if (matroska) {
                const bool primaries = m.hasPrimaries && !PrimariesHold(m), luminance = m.hasLuminance && !LuminanceHolds(m);
                if (primaries || luminance)
                    note("encode.mdcv_invalid", "warning",
                         "the mastering display's " + std::string(primaries && luminance ? "primaries and luminance do" : primaries ? "primaries do" : "luminance does") +
                             " not hold (a coordinate 0, a minimum below 0 or max not above min): " + container + "'s readers drop " + (primaries && luminance ? "them" : "it"));
                m.hasPrimaries = m.hasPrimaries && !primaries;
                m.hasLuminance = m.hasLuminance && !luminance;
            }
            if (m.hasPrimaries || m.hasLuminance) expect.mdcv = m;
        }
    }
    if (pc.meta.cll && caps.cll) {
        const Cll l = *pc.meta.cll;
        const std::string said = "the light level MaxCLL " + std::to_string(l.maxCll) + " / MaxFALL " + std::to_string(l.maxFall);
        if (box && (l.maxCll > 65535 || l.maxFall > 65535)) {
            note("encode.cll_invalid", "warning", said + " does not fit " + container + "'s clli fields (16 bits) - not carried");
            pc.meta.cll.reset();
        } else if (matroska && (l.maxCll == 0) != (l.maxFall == 0)) {  // both 0 say nothing: nothing lost
            note("encode.cll_invalid", "warning", said + ": " + container + "'s readers keep one only with both values - lost on reading");
        } else if (!(matroska && l.maxCll == 0)) {
            expect.cll = l;
        }
    }
    if (pc.meta.amve) {
        if (!caps.amve)
            note("encode.no_amve", "note", "the ambient viewing environment: " + container + " has no place for it - not carried");
        else if (pc.meta.amve->illuminance.num != 0)
            expect.amve = pc.meta.amve;
    }
    if (!FindCodecCaps(codec)) {
        // an encoder outside the table (--codec takes any): what it and its decoder keep of the colour is not known - mpeg2video's decoder
        // says limited to every frame, utvideo reads its matrix its own way; the result is written as planned and not checked back (a
        // check would fail after the whole encode)
        note("encode.unchecked", "note", codec + " is outside the encoder table: the result's colour is written as planned, not checked back");
        expect = ResultColor{};
        expect.checkRange = false;
    }
    pc.expect = expect;
    return pc;
}
}  // namespace

bool CodecKeepsRange(const std::string& codec) { return NvencCodec(codec); }

void RequirePreviewContainer(const ColorPlan& plan, const std::string& codec, const std::filesystem::path& video, const std::string& where) {
    if (plan.legacy || video.empty()) return;  // SDR: written as before
    const ContainerColour k = ContainerColourOf(video);
    RequireContainerTags(k, plan.FromHdr() ? SourceClass::Legacy : plan.cls, video, where);  // SDR BT.709 from HDR: no class needing tags
    if (const auto untagged = UntaggedMatrixNote(k, plan.FromHdr(), codec)) Log()->warn("{}: {}", where, untagged->text);
}

PassthroughColour PlanPassthroughColour(const VideoStreamInfo& info, const std::string& codec, const OutputFormatRequest& format,
                                        const std::filesystem::path& output, const std::string& where) {
    const ColorPlan plan = ResolveColor(info);
    RequireColour(plan, ColourUse::Passthrough, where);
    if (plan.legacy) {  // SDR: written and checked as before
        PassthroughColour pc;
        pc.tags = plan.PassthroughTags();
        return pc;
    }
    const SourceColor& c = info.color;
    ResultSide side;
    side.tags = plan.PassthroughTags();
    side.meta = plan.PassthroughMeta();
    side.cls = c.cls;
    side.tagsFilled = TagsFilled(c);
    side.staleRecords = StaleRecords(c);
    return WrittenColour(side, info, codec, format, output, where);
}

ResultColourPlan PlanResultColour(const VideoStreamInfo& info, const std::string& codec, const OutputFormatRequest& format,
                                  const std::filesystem::path& output, const std::string& where) {
    const ColorPlan plan = ResolveColor(info);
    ResultColourPlan rc;
    rc.encode = plan.ResultEncode();  // throws for a source whose processing stops
    rc.tags = plan.EncodeTags();
    if (plan.legacy) return rc;  // SDR: written and checked as before
    const SourceColor& c = info.color;
    ResultSide side;
    side.tags = rc.tags;
    if (plan.FromHdr()) {  // SDR BT.709: no HDR record, no class that needs its tags
        side.sdrFromHdr = true;
    } else {  // wide gamut, log: the codes under the source's tags - their passthrough's rule; no HDR record either
        side.cls = c.cls;
        side.tagsFilled = TagsFilled(c);
        side.staleRecords = StaleRecords(c);
    }
    PassthroughColour pc = WrittenColour(side, info, codec, format, output, where);
    rc.expect = std::move(pc.expect);
    rc.encodeNotes = std::move(pc.encodeNotes);
    return rc;
}

std::vector<PlanNote> ProcessingNotes(const ColorPlan& plan, const SourceColor& c, const nlohmann::json* nrParams) {
    std::vector<PlanNote> notes;
    if (plan.legacy || plan.process != ColourStop::None) return notes;
    auto note = [&](std::string key, std::string level, std::string text) {
        notes.push_back(PlanNote{std::move(key), std::move(level), "convert", std::move(text)});
    };
    if (plan.FromHdr())
        note("convert.to_sdr", "note",
             "the result is SDR BT.709 from " + std::string(ClassWords(plan.cls)) +
                 " (BT.2390 EETF, peak 1000 nits, white 203 nits), tagged bt709 with the source's range; passthrough (no stages) keeps the HDR");
    // PQ only: the EETF takes a peak of 1000 nits, brighter highlights go to white (HLG's OOTF peaks at 1000 nits - nothing above, D25)
    if (plan.cls == SourceClass::Pq && plan.FromHdr()) {
        std::string above;
        if (c.hdr.mdcv && c.hdr.mdcv->hasLuminance && c.hdr.mdcv->maxLum.Value() > 1000.0)
            above = "mastered up to " + std::to_string(std::llround(c.hdr.mdcv->maxLum.Value())) + " nits";
        if (c.hdr.cll && c.hdr.cll->maxCll > 1000) above += (above.empty() ? "" : ", ") + std::string("MaxCLL ") + std::to_string(c.hdr.cll->maxCll);
        if (!above.empty())
            note("convert.above_1000", "warning",
                 "the source is brighter than 1000 nits (" + above + "): the SDR reading takes a peak of 1000 nits - brighter highlights are clipped "
                 "to white");
    }
    if (c.bitDepth >= 12)
        note("convert.twelve_bit", "note", "the source has " + std::to_string(c.bitDepth) + " bits: passes (EXR half) keep about 11 bits");
    if (c.effective.range == 2)  // what the file keeps of it is the encode's note (encode.range_lost: ProRes, MOV's nclc, AVI)
        note("convert.full_range", "note", "the source is full range: processing keeps it (a codec or container that keeps no range is warned of)");
    if (nrParams && plan.FromHdr()) {
        const std::string asked = nrParams->is_object() ? nrParams->value("input_transfer", std::string("srgb")) : std::string("srgb");
        if (asked != "srgb")
            note("convert.nr_curve_not_applied", "note",
                 "nr: the input transfer " + asked + " is not applied - its frames are SDR BT.709 from HDR already");
    }
    return notes;
}

}  // namespace dlssvid
