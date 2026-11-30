#include "convert/ColorPlan.h"

namespace dlssvid {

std::string_view ToString(ColourStop s) {
    switch (s) {
        case ColourStop::None: return "";
        case ColourStop::Matrix: return "matrix";
        case ColourStop::DolbyVisionIpt: return "dolby vision ipt";
        case ColourStop::RgbHdr: return "rgb hdr";
        case ColourStop::NoContainerTags: return "no container tags";
        case ColourStop::OtherGamut: return "other gamut";
        case ColourStop::LayersDiffer: return "layers differ";
    }
    return "";
}

std::string_view ToString(DynamicRange d) {
    switch (d) {
        case DynamicRange::Auto: return "auto";
        case DynamicRange::Hdr: return "hdr";
        case DynamicRange::Sdr: return "sdr";
    }
    return "";
}

std::string_view ToString(PlanColour::Domain d) {
    switch (d) {
        case PlanColour::Domain::SdrFromHdr: return "sdr_from_hdr";
        case PlanColour::Domain::Codes: return "codes";
        case PlanColour::Domain::AsIs: return "as_is";
    }
    return "";
}

namespace {

ColourStop StopOf(ColourRefusal r) {
    switch (r) {
        case ColourRefusal::None: return ColourStop::None;
        case ColourRefusal::Matrix: return ColourStop::Matrix;
        case ColourRefusal::DolbyVisionIpt: return ColourStop::DolbyVisionIpt;
        case ColourRefusal::RgbHdr: return ColourStop::RgbHdr;
    }
    return ColourStop::None;
}

// The Y'CbCr matrix a non-legacy source is read with: its tag (D5) - 2 (unsaid) and 9 BT.2020, 1 BT.709, 5 / 6 BT.601; else none.
std::optional<ColorMatrix> MatrixOfTag(int matrix) {
    switch (matrix) {
        case 1: return ColorMatrix::Bt709;
        case 2:
        case 9: return ColorMatrix::Bt2020;
        case 5:
        case 6: return ColorMatrix::Bt601;
        default: return std::nullopt;
    }
}

// The primaries a non-legacy source is read under (2 unsaid is BT.2020, as WrittenTags writes it).
int PrimariesOf(const SourceColor& c) { return c.effective.primaries == 2 ? 9 : c.effective.primaries; }

[[noreturn]] void Stopped(ColourStop kind, const ColorPlan& p, const char* role) {
    throw ColourUnsupported(kind, p.cls, std::string(role) + ": " + p.why);
}

std::string WhyOf(const ColorPlan& p, const SourceColor& c) {
    const std::string what = std::string(ClassWords(c.cls)) + " (" + ColourWords(c.effective) + ")";
    switch (p.all != ColourStop::None ? p.all : p.process) {
        case ColourStop::DolbyVisionIpt:
            return "a Dolby Vision IPT base layer" + std::string(c.iptAssumed ? " (taken for one: a base nobody names, no matrix nor transfer said)" : "") +
                   ": its colours are wrong without the RPU, which nothing here applies - it can be neither processed nor passed through";
        case ColourStop::RgbHdr:
            return c.rgbLayout ? "an RGB stream of HDR / BT.2020 (" + ColourWords(c.effective) +
                                     "): it is read as 8-bit SDR - it can be neither processed nor passed through"
                               : "the RGB matrix on a Y'CbCr stream of HDR / BT.2020 (" + ColourWords(c.effective) +
                                     "): no Y'CbCr matrix fits it - it can be neither processed nor passed through";
        case ColourStop::Matrix:
            return "matrix " + MatrixName(c.effective.matrix) + " (" + what +
                   "): its colours cannot be processed; passthrough (no stages) writes it as it is";
        case ColourStop::LayersDiffer:  // an SDR frame over HDR codec parameters ... (the user's decision 2026-11-27: no processing)
            return "the source's layers disagree: " + std::string(LayersWords(c)) + " " + ColourWords(c.effective) + " (" +
                   std::string(ToString(c.cls)) + "), the codec parameters " + ColourWords(c.stream) + " (" + std::string(ToString(c.rawCls)) +
                   ") - its processing is not supported: its frames and codec parameters say different colours; passthrough (no stages) "
                   "writes it as it is";
        case ColourStop::OtherGamut:
            return std::string(ClassWords(c.cls)) + " under primaries " + PrimariesName(c.effective.primaries) + " (" + ColourWords(c.effective) +
                   "): the SDR reading converts BT.2020 and BT.709 only - its processing comes with HDR results (a later version); "
                   "passthrough (no stages) writes it as it is, with its HDR";
        case ColourStop::NoContainerTags:
        case ColourStop::None: break;
    }
    return {};
}

}  // namespace

ColourStop ProcessStopOf(const SourceColor& c) {
    const ColourStop all = StopOf(c.refuseAll);
    if (all != ColourStop::None) return all;
    const ColourStop processing = StopOf(c.refuseProcessing);
    if (processing != ColourStop::None || c.legacyPath) return processing;
    if (c.cls == SourceClass::Legacy) return ColourStop::LayersDiffer;  // off the legacy path an SDR class: its layers disagree
    if (!MatrixOfTag(c.effective.matrix)) return ColourStop::Matrix;
    const int p = PrimariesOf(c);
    if (c.Hdr() && p != 1 && p != 9) return ColourStop::OtherGamut;
    return ColourStop::None;
}

const ColorInfo& ColorPlan::Colour() const {
    if (process != ColourStop::None) Stopped(process, *this, "colour stages");
    return colourDecode_;
}

const ColorInfo& ColorPlan::Guide() const {
    if (process != ColourStop::None) Stopped(process, *this, "guide stages");
    return guideDecode_;
}

const ColorInfo& ColorPlan::ResultEncode() const {
    if (process != ColourStop::None) Stopped(process, *this, "the result");
    return resultEncode_;
}

const ColorTags& ColorPlan::EncodeTags() const {
    if (process != ColourStop::None) Stopped(process, *this, "the result");
    return encodeTags_;
}

const ColorInfo& ColorPlan::Codes() const {
    if (codes != ColourStop::None) Stopped(codes, *this, "the codes");
    return codesDecode_;
}

bool ColorPlan::FromHdr() const {
    return !legacy && process == ColourStop::None && (cls == SourceClass::Pq || cls == SourceClass::Hlg);
}

void RequireColour(const ColorPlan& plan, ColourUse use, const std::string& where) {
    ColourStop stop = ColourStop::None;
    switch (use) {
        case ColourUse::Process: stop = plan.process; break;
        case ColourUse::Passthrough: stop = plan.all; break;
        case ColourUse::Codes: stop = plan.codes; break;
    }
    if (stop != ColourStop::None) throw ColourUnsupported(stop, plan.cls, where + ": " + plan.why);
}

ColorTags WrittenTags(const SourceColor& c) {
    const RawTags& e = c.effective;
    ColorTags t;
    t.matrix = e.matrix;
    t.primaries = e.primaries;
    t.transfer = e.trc;
    t.range = e.range == 2 ? 2 : 1;  // AVCOL_RANGE_JPEG as said, else MPEG (unspecified: limited, as every reader takes it)
    const bool hdr = c.cls == SourceClass::Pq || c.cls == SourceClass::Hlg;
    const bool wide = c.cls == SourceClass::Wide || c.cls == SourceClass::Log;
    if (hdr || wide) {  // the class's assumption written down: MP4 / MOV write colr only when all three are said
        if (t.matrix == 2) t.matrix = 9;
        if (t.primaries == 2) t.primaries = 9;
        if (wide && t.transfer == 2) t.transfer = 1;
    }
    return t;
}

bool TagsFilled(const SourceColor& c) {
    const ColorTags t = WrittenTags(c);
    return t.matrix != c.effective.matrix || t.primaries != c.effective.primaries || t.transfer != c.effective.trc;
}

ColorPlan ResolveColor(const VideoStreamInfo& info) {
    ColorPlan p;
    const ColorInfo sdr = ColorInfoFromStream(info);
    const SourceColor& c = info.color;
    p.cls = c.cls;
    p.legacy = c.legacyPath;
    p.all = StopOf(c.refuseAll);
    p.process = ProcessStopOf(c);
    // the codes as they are stop with everything, with a matrix the reading has no Y'CbCr for and with layers that disagree; another
    // gamut's codes are read (export writes them under their primaries)
    p.codes = p.all != ColourStop::None ? p.all
              : p.process == ColourStop::Matrix || p.process == ColourStop::LayersDiffer ? p.process
                                                                                         : ColourStop::None;
    p.why = WhyOf(p, c);
    for (const ColourNote& n : c.notes)
        if (n.plan) p.notes.push_back(PlanNote{n.key, "note", "source", n.detail});
    if (p.legacy) {  // as before, bit for bit
        p.colourDecode_ = p.guideDecode_ = p.viewDecode_ = p.measureDecode_ = p.codesDecode_ = p.resultEncode_ = sdr;
        p.encodeTags_ = p.passthroughTags_ = ResultColorTags(sdr, info);
        return p;
    }
    p.passthroughTags_ = WrittenTags(c);
    if (c.Hdr()) p.passthroughMeta_ = c.hdr;  // an SDR one of mixed signalling: no mastering
    if (p.codes != ColourStop::None) {        // nothing reads its codes: the viewport, info and compare keep the SDR reading
        p.viewDecode_ = p.measureDecode_ = sdr;
        return p;
    }
    const ColorRange r = c.effective.range == 2 ? ColorRange::Full : ColorRange::Limited;
    const ColorInfo codesInfo{*MatrixOfTag(c.effective.matrix), r};
    const int primaries = PrimariesOf(c);
    const std::string pName = PrimariesName(primaries);
    p.viewDecode_ = p.measureDecode_ = p.codesDecode_ = codesInfo;
    std::string domain;
    switch (c.cls) {
        case SourceClass::Pq: p.codesPass_ = {"pq", pName}; domain = std::string("pq.") + kHdrToSdrToken; break;
        case SourceClass::Hlg: p.codesPass_ = {"hlg", pName}; domain = std::string("hlg.") + kHdrToSdrToken; break;
        case SourceClass::Wide: p.codesPass_ = {"srgb", pName}; domain = "2020"; break;
        case SourceClass::Log: p.codesPass_ = {"log", pName}; domain = "log"; break;
        case SourceClass::Legacy: break;  // off the legacy path an SDR class stops (LayersDiffer)
    }
    if (p.process != ColourStop::None) return p;  // another gamut: its codes are read, nothing processes it
    if (c.Hdr()) {
        ColorInfo toSdr = codesInfo;
        toSdr.convert = Convert::HdrToSdr1;
        toSdr.curve = c.cls == SourceClass::Pq ? Curve::Pq : Curve::Hlg;
        toSdr.gamut = primaries == 1 ? Gamut::Bt709 : Gamut::Bt2020;
        p.colourDecode_ = p.guideDecode_ = toSdr;
        p.resultEncode_ = ColorInfo{ColorMatrix::Bt709, r};
        p.encodeTags_ = ColorTags{r == ColorRange::Full ? 2 : 1, 1, 1, 1};
        p.colourPass_ = {"srgb", PrimariesName(1)};
    } else {  // wide gamut, log: the codes under the source's tags
        p.colourDecode_ = p.guideDecode_ = p.resultEncode_ = codesInfo;
        p.encodeTags_ = p.passthroughTags_;
        p.colourPass_ = p.codesPass_;
    }
    p.colourToken_ = "c." + domain;
    p.guideToken_ = "g." + domain;
    return p;
}

std::optional<PlanColour> PlanColourOf(const ColorPlan& plan, bool colourPass) {
    if (plan.legacy) return std::nullopt;  // an SDR source: nothing said, as before
    if (!colourPass) return PlanColour{PlanColour::Domain::AsIs, plan.PassthroughTags()};
    return PlanColour{plan.FromHdr() ? PlanColour::Domain::SdrFromHdr : PlanColour::Domain::Codes, plan.EncodeTags()};
}

std::string PlanColourWords(const PlanColour& c) {
    const ColorTags& t = c.tags;
    std::string words;
    switch (c.domain) {
        case PlanColour::Domain::SdrFromHdr: words = "SDR BT.709 from HDR"; break;
        case PlanColour::Domain::Codes: words = "the codes as they are, under the source's tags"; break;
        case PlanColour::Domain::AsIs:  // the transfer written is the source's: PQ / HLG exactly when its class is HDR (WrittenTags)
            words = std::string("the source as it is, with its ") + (t.transfer == 16 || t.transfer == 18 ? "HDR" : "colour tags");
            break;
    }
    return words + " - " + ColourWords(RawTags{t.matrix, t.primaries, t.transfer, t.range, 0});  // ColorTags and RawTags order their fields apart
}

std::string ClassChangeStopText(const ColorClassChange& ch) {
    const std::string to = std::string(ClassWords(ch.to)) + " (" + ColourWords(ch.tags) + ")";
    if (ch.index <= 0)  // no first frame was looked at: the frames say another class from the first one
        return "the frames are " + to + " from the first one, the source is processed as " + std::string(ClassWords(ch.from)) +
               " by its tags - its colours would be wrong; passthrough (no stages) writes it as it is";
    const std::string n = std::to_string(ch.index);
    return "frame " + n + " and on are " + to + ", the source is processed as " + std::string(ClassWords(ch.from)) + ": cut the video at frame " +
           n + "; passthrough (no stages) keeps both parts";
}

void RequireOneColourClass(const std::optional<ColorClassChange>& change, const ColorPlan& plan, const std::string& where) {
    if (!plan.legacy && change) throw ColourClassChanged(*change, where + ": " + ClassChangeStopText(*change));
}

void RequireOneColourClass(const VideoDecoder& decoder, const ColorPlan& plan, const std::string& where) {
    RequireOneColourClass(decoder.ClassChange(), plan, where);
}

ExportColour ResolveExportColour(const ColorPlan& plan, DynamicRange mode, bool sdrPreset, const std::string& where) {
    if (mode == DynamicRange::Hdr && sdrPreset)  // an error of the arguments, whatever the source
        throw Error(where + ": --dynamic-range hdr does not go with the comfyui preset: it takes SDR");
    RequireColour(plan, ColourUse::Codes, where);  // ICtCp, IPT, RGB of HDR, layers that disagree: neither codes nor SDR
    const bool sdr = mode == DynamicRange::Sdr || sdrPreset;
    if (plan.legacy) {
        if (mode == DynamicRange::Hdr) throw Error(where + ": the source is SDR: it has no HDR codes - export it without --dynamic-range hdr");
        return {plan.Colour(), plan.ColourPass(), false};
    }
    const std::string what = std::string(ClassWords(plan.cls));
    if (plan.cls == SourceClass::Pq || plan.cls == SourceClass::Hlg) {
        if (!sdr) return {plan.Codes(), plan.CodesPass(), false};
        if (plan.process == ColourStop::OtherGamut) {
            const std::string gamut = plan.CodesPass().primaries;
            if (sdrPreset)
                throw ColourUnsupported(ColourStop::OtherGamut, plan.cls,
                                        where + ": the comfyui preset takes SDR, and " + what + " under primaries " + gamut +
                                            " has no SDR reading yet - export its codes without the preset");
            throw ColourUnsupported(ColourStop::OtherGamut, plan.cls,
                                    where + ": the SDR reading of " + what + " under primaries " + gamut +
                                        " comes with HDR results (a later version) - export its codes without --dynamic-range sdr");
        }
        RequireColour(plan, ColourUse::Process, where);
        return {plan.Colour(), plan.ColourPass(), true};
    }
    // wide gamut, log: the codes under the source's tags - there is no SDR reading of them, and they are not HDR
    if (sdrPreset)
        throw Error(where + ": the comfyui preset takes SDR BT.709, and " + what +
                    " is not converted - export its codes as they are without the preset");
    if (mode == DynamicRange::Sdr)
        throw Error(where + ": SDR is not available for " + what + ": wide gamut and log curves are not converted - export its codes as they "
                            "are without --dynamic-range sdr");
    if (mode == DynamicRange::Hdr)
        throw Error(where + ": the source is not HDR (" + what + "): its codes are written as they are anyway - export it without "
                            "--dynamic-range hdr");
    RequireColour(plan, ColourUse::Process, where);
    return {plan.Codes(), plan.CodesPass(), false};
}

ColorTags ResultColorTags(const ColorInfo& encode, const VideoStreamInfo& info) {
    ColorTags t;
    t.range = encode.range == ColorRange::Full ? 2 : 1;  // AVCOL_RANGE_JPEG / MPEG
    switch (encode.matrix) {
        case ColorMatrix::Bt709: t.matrix = 1; break;                                // AVCOL_SPC_BT709
        case ColorMatrix::Bt601: t.matrix = info.colorSpace == 5 ? 5 : 6; break;     // BT470BG as the source said, else SMPTE170M
        case ColorMatrix::Bt2020: t.matrix = 9; break;                               // AVCOL_SPC_BT2020_NCL
    }
    t.primaries = info.colorPrimaries;
    t.transfer = info.colorTrc;
    return t;
}

}  // namespace dlssvid
