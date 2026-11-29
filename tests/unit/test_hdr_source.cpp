// TASK-0078 (HDR TB-1): what a source's colour is - the truth table, Dolby Vision, the layers, the first look's condition, the notes and
// the lines `dlssvid info` prints. Pure functions: no file, no decoder.
#include <catch2/catch_test_macros.hpp>
#include <nlohmann/json.hpp>

#include <optional>
#include <string>
#include <vector>

#include "convert/ColorPlan.h"
#include "io/SourceColor.h"
#include "pipeline/ResultColour.h"
#include "stages/flow/FlowStage.h"

using namespace dlssvid;

namespace {

RawTags Tags(int m, int p, int t, int range = 1) { return RawTags{m, p, t, range, 0}; }

// a source whose every layer says (m, p, t), classified
SourceColor Classified(int m, int p, int t, std::string_view layout = "420", std::string_view codec = "hevc") {
    SourceColor c;
    c.stream = c.effective = Tags(m, p, t);
    Classify(c, layout, codec);
    return c;
}

// the layers merged as the decoder merges them, then classified
SourceColor Layered(const RawTags& frame, const RawTags& stream, const RawTags& container, std::string_view codec = "hevc") {
    SourceColor c;
    c.frame = frame;
    c.stream = stream;
    c.container = container;
    TagFrom from[4];
    c.effective = MergeTags(frame, stream, container, from);
    c.matrixFrom = from[0];
    c.primariesFrom = from[1];
    c.trcFrom = from[2];
    c.rangeFrom = from[3];
    Classify(c, "420", codec);
    return c;
}

SourceColor WithDovi(int m, int p, int t, int profile, int compat) {
    SourceColor c;
    c.stream = c.effective = Tags(m, p, t);
    DoviConf d;
    d.major = 1;
    d.profile = profile;
    d.level = 6;
    d.blCompat = compat;
    d.rpu = d.bl = true;
    c.doviConf = d;
    Classify(c, "420", "hevc");
    return c;
}

SourceColor WithRpu(int m, int p, int t, int vdrProfile, bool fullRange, bool elResampling = false, bool disableResidual = false, int bitDepth = 10) {
    SourceColor c;
    c.stream = c.effective = Tags(m, p, t);
    DoviRpu r;
    r.vdrRpuProfile = vdrProfile;
    r.blFullRange = fullRange;
    r.elResampling = elResampling;
    r.disableResidual = disableResidual;
    r.vdrBitDepth = bitDepth;
    c.doviRpu = r;
    Classify(c, "420", "hevc");
    return c;
}

bool In(int v, std::initializer_list<int> set) {
    for (int s : set)
        if (v == s) return true;
    return false;
}

std::vector<std::string> Keys(const SourceColor& c) {
    std::vector<std::string> k;
    for (const ColourNote& n : c.notes) k.push_back(n.key);
    return k;
}

}  // namespace

TEST_CASE("HDR class follows the truth table rows over the whole M x P x T grid", "[hdr][color]") {
    int cells = 0;
    for (int m = 0; m <= 18; ++m)
        for (int p = 0; p <= 22; ++p)
            for (int t = 0; t <= 18; ++t) {
                const SourceColor c = Classified(m, p, t);
                // the design's rows, each as its own predicate (the design of TASK-0075, its truth table)
                const bool pq = t == 16, hlg = t == 18;
                const bool wideCurve = p == 9 && In(t, {1, 2, 6, 13, 14, 15});
                const bool log = p == 9 && !pq && !hlg && !wideCurve;
                const bool wideMatrix = m == 9 && p != 9 && !pq && !hlg;
                const SourceClass want = pq ? SourceClass::Pq
                                         : hlg ? SourceClass::Hlg
                                         : log ? SourceClass::Log
                                         : (wideCurve || wideMatrix) ? SourceClass::Wide
                                                                     : SourceClass::Legacy;
                INFO("m " << m << " p " << p << " t " << t);
                REQUIRE(c.cls == want);
                REQUIRE(c.rawCls == want);  // every layer says the same
                // what is refused: matrix 10 / 14 processing; matrix 15 (IPT) everything; an RGB matrix with HDR or BT.2020 everything
                REQUIRE((c.refuseProcessing == ColourRefusal::Matrix) == In(m, {10, 14}));
                const bool rgbHdr = m == 0 && (pq || hlg || p == 9);
                REQUIRE(c.refuseAll == (m == 15 ? ColourRefusal::DolbyVisionIpt : rgbHdr ? ColourRefusal::RgbHdr : ColourRefusal::None));
                REQUIRE(c.legacyPath == (want == SourceClass::Legacy && !In(m, {10, 14, 15}) && !rgbHdr));
                // the notes of the class's assumptions - not for a source refused in every mode (rows 1 and 3 stop there)
                const bool classed = m != 15 && !rgbHdr;
                REQUIRE((c.Note("source.bt2020_assumed") != nullptr) == (classed && (pq || hlg) && (m == 2 || p == 2)));
                REQUIRE((c.Note("source.trc_unspecified") != nullptr) == (classed && p == 9 && t == 2));
                REQUIRE((c.Note("source.trc_not_converted") != nullptr) == (classed && log));
                REQUIRE((c.Note("source.matrix_2020") != nullptr) == (classed && wideMatrix));
                REQUIRE((c.Note("source.no_hdr_metadata") != nullptr) == (classed && pq));  // hevc, no records
                REQUIRE(c.Note("source.layers_differ") == nullptr);
                ++cells;
            }
    CHECK(cells == 19 * 23 * 19);
    // a few rows by name
    CHECK(Classified(1, 1, 1).legacyPath);
    CHECK(Classified(6, 6, 6).cls == SourceClass::Legacy);
    CHECK(Classified(2, 2, 2).legacyPath);
    CHECK(Classified(9, 9, 16).cls == SourceClass::Pq);
    CHECK(Classified(9, 9, 18).cls == SourceClass::Hlg);
    CHECK(Classified(9, 9, 14).cls == SourceClass::Wide);
    CHECK(Classified(9, 9, 8).cls == SourceClass::Log);
    CHECK(Classified(9, 1, 1).cls == SourceClass::Wide);
    CHECK(Classified(1, 1, 16).cls == SourceClass::Pq);  // PQ with BT.709 primaries: no BT.2020 assumed
    CHECK(Classified(1, 1, 16).Note("source.bt2020_assumed") == nullptr);
}

TEST_CASE("PQ and HLG with an untagged matrix or primaries assume BT.2020 and say so", "[hdr]") {
    for (int t : {16, 18}) {
        INFO("t " << t);
        CHECK(Classified(2, 9, t).Note("source.bt2020_assumed") != nullptr);
        CHECK(Classified(9, 2, t).Note("source.bt2020_assumed") != nullptr);
        CHECK(Classified(2, 2, t).Note("source.bt2020_assumed")->detail.find("matrix and primaries") != std::string::npos);
        CHECK(Classified(9, 9, t).Note("source.bt2020_assumed") == nullptr);
        CHECK(Classified(2, 9, t).Note("source.bt2020_assumed")->plan);
    }
}

TEST_CASE("Frame trc 18 over stream 1 6 14 or 15 is HLG without a note; other differences name both", "[hdr]") {
    for (int st : {1, 6, 14, 15}) {
        const SourceColor c = Layered(Tags(9, 9, 18), Tags(9, 9, st), RawTags{});
        INFO("stream trc " << st);
        CHECK(c.cls == SourceClass::Hlg);
        CHECK(c.trcFrom == TagFrom::Frame);
        CHECK(c.notes.empty());
    }
    // the frame says HLG over a PQ stream: another class from another layer - the plan hears it
    const SourceColor pqStream = Layered(Tags(9, 9, 18), Tags(9, 9, 16), RawTags{});
    CHECK(pqStream.cls == SourceClass::Hlg);
    CHECK(pqStream.rawCls == SourceClass::Pq);
    REQUIRE(pqStream.Note("source.layers_differ") != nullptr);
    CHECK(pqStream.Note("source.layers_differ")->plan);
    // the same class from two layers that differ: only `info` says it, with both values
    const SourceColor sameClass = Layered(Tags(6, 1, 1), Tags(1, 1, 1), RawTags{});
    CHECK(sameClass.cls == SourceClass::Legacy);
    CHECK(sameClass.legacyPath);
    REQUIRE(sameClass.Note("source.frame_differs") != nullptr);
    CHECK_FALSE(sameClass.Note("source.frame_differs")->plan);
    CHECK(sameClass.Note("source.frame_differs")->detail.find("smpte170m / bt709") != std::string::npos);
    // the container against the stream: of no consequence within a class (info), heard by the plan across classes
    const SourceColor sdrContainer = Layered(RawTags{}, Tags(6, 6, 6), Tags(1, 1, 1));
    REQUIRE(sdrContainer.Note("source.container_differs") != nullptr);
    CHECK_FALSE(sdrContainer.Note("source.container_differs")->plan);
    const SourceColor pqContainer = Layered(RawTags{}, Tags(1, 1, 1), Tags(9, 9, 16));
    CHECK(pqContainer.cls == SourceClass::Legacy);  // the stream's taken
    REQUIRE(pqContainer.Note("source.container_differs") != nullptr);
    CHECK(pqContainer.Note("source.container_differs")->plan);
    // the plan takes only the plan's notes (TASK-0079): an SDR source whose layers differ within its class plans and runs with no note
    VideoStreamInfo info;
    for (const SourceColor* c : {&sameClass, &sdrContainer}) {
        info.color = *c;
        REQUIRE(info.color.legacyPath);
        CHECK(ResolveColor(info).notes.empty());
    }
    info.color = pqContainer;
    const ColorPlan heard = ResolveColor(info);
    CHECK(std::any_of(heard.notes.begin(), heard.notes.end(), [](const PlanNote& n) { return n.key == "source.container_differs"; }));
}

TEST_CASE("RGB layout or matrix 0 with PQ HLG or BT.2020 primaries is refused in every mode", "[hdr]") {
    CHECK(Classified(1, 9, 16, "rgb").refuseAll == ColourRefusal::RgbHdr);
    CHECK(Classified(1, 1, 18, "rgb").refuseAll == ColourRefusal::RgbHdr);
    CHECK(Classified(1, 9, 1, "rgb").refuseAll == ColourRefusal::RgbHdr);
    CHECK(Classified(0, 9, 14, "420").refuseAll == ColourRefusal::RgbHdr);
    CHECK(Classified(0, 1, 16, "444").refuseAll == ColourRefusal::RgbHdr);
    CHECK(Classified(0, 9, 14, "420").Note("source.rgb_hdr") != nullptr);
    // RGB SDR is read as before
    CHECK(Classified(0, 1, 13, "rgb").refuseAll == ColourRefusal::None);
    CHECK(Classified(0, 1, 13, "rgb").legacyPath);
    CHECK(Classified(2, 2, 2, "rgb").legacyPath);
}

TEST_CASE("Dolby Vision verdict over profile and compatibility, reserved compatibilities and unknown profiles included", "[hdr][dovi]") {
    // an IPT base: profiles 1, 3, 5 and 10.0 - whatever the tags
    for (auto [p, cmp] : std::vector<std::pair<int, int>>{{5, 0}, {10, 0}, {1, 0}, {3, 0}, {5, 2}}) {
        INFO("profile " << p << " compatibility " << cmp);
        const SourceColor c = WithDovi(9, 9, 16, p, cmp);
        CHECK(c.refuseAll == ColourRefusal::DolbyVisionIpt);
        CHECK(c.Note("source.dv_ipt") != nullptr);
        CHECK_FALSE(c.legacyPath);
    }
    // a named base: HDR10 (1, 6), SDR (2), HLG (4) - the class from the tags, the RPU dropped
    const SourceColor p81 = WithDovi(9, 9, 16, 8, 1), p101 = WithDovi(9, 9, 16, 10, 1), p7 = WithDovi(9, 9, 16, 7, 6);
    const SourceColor p82 = WithDovi(1, 1, 1, 8, 2), p84 = WithDovi(9, 9, 18, 8, 4), p104 = WithDovi(9, 9, 18, 10, 4);
    for (const SourceColor* c : {&p81, &p101, &p7, &p82, &p84, &p104}) {
        CHECK(c->refuseAll == ColourRefusal::None);
        REQUIRE(c->Note("source.dv_removed") != nullptr);
        CHECK(c->Note("source.dv_removed")->plan);
    }
    CHECK(p81.cls == SourceClass::Pq);
    CHECK(p84.cls == SourceClass::Hlg);
    CHECK(p84.Note("source.dv_removed")->detail.find("HLG base") != std::string::npos);
    CHECK(p82.cls == SourceClass::Legacy);
    CHECK(p82.legacyPath);  // an SDR base is read as before - with its note
    CHECK(p7.Note("source.dv_removed")->detail.find("HDR10 base") != std::string::npos);
    // a record too short to say its base (FFmpeg: compatibility 0) of a profile that has one
    for (int p : {4, 7, 8, 9}) {
        const SourceColor c = WithDovi(9, 9, 16, p, 0);
        INFO("profile " << p);
        CHECK(c.refuseAll == ColourRefusal::None);
        CHECK(c.Note("source.dv_record_short") != nullptr);
        CHECK(c.cls == SourceClass::Pq);
    }
    // compatibilities FFmpeg does not name (3, 5, 7-15) and profiles without a base (0, 2, 6, 11+ at 0): untagged -> IPT, else the tags
    for (auto [p, cmp] : std::vector<std::pair<int, int>>{{8, 3}, {8, 5}, {8, 7}, {8, 15}, {11, 0}, {0, 0}, {2, 0}, {6, 0}, {12, 1}}) {
        INFO("profile " << p << " compatibility " << cmp);
        if (p >= 11 && cmp == 1) {  // a future profile with a named base: as any named base
            CHECK(WithDovi(9, 9, 16, p, cmp).Note("source.dv_removed") != nullptr);
            continue;
        }
        const SourceColor untagged = WithDovi(2, 2, 2, p, cmp);
        CHECK(untagged.refuseAll == ColourRefusal::DolbyVisionIpt);
        const SourceColor tagged = WithDovi(9, 9, 16, p, cmp);
        CHECK(tagged.refuseAll == ColourRefusal::None);
        CHECK(tagged.cls == SourceClass::Pq);
        CHECK(tagged.Note("source.dv_unknown") != nullptr);
        // only the matrix and the transfer decide it: untagged primaries do not
        CHECK(WithDovi(2, 9, 2, p, cmp).refuseAll == ColourRefusal::DolbyVisionIpt);
        CHECK(WithDovi(9, 2, 2, p, cmp).refuseAll == ColourRefusal::None);
    }
    // the RPU of the first frame, no record (a raw .hevc)
    CHECK(WithRpu(9, 9, 16, 0, true).refuseAll == ColourRefusal::DolbyVisionIpt);  // guessed 5
    CHECK(WithRpu(9, 9, 16, 1, false).Note("source.dv_removed") != nullptr);        // guessed 8
    CHECK(WithRpu(9, 9, 16, 1, false).doviProfile == 8);
    CHECK(WithRpu(2, 2, 2, 0, false).refuseAll == ColourRefusal::DolbyVisionIpt);   // unknown, untagged
    CHECK(WithRpu(9, 9, 16, 0, false).Note("source.dv_unknown") != nullptr);        // unknown, tagged
    // matrix 15 (IPT-C2) without any record
    CHECK(Classified(15, 9, 16).refuseAll == ColourRefusal::DolbyVisionIpt);
    CHECK(Classified(15, 9, 16).Note("source.dv_ipt") != nullptr);
}

TEST_CASE("Dolby Vision RPU guess follows FFmpeg 7.1.1", "[hdr][dovi]") {
    auto guess = [](int profile, bool full, bool el, bool noResidual, int depth) {
        DoviRpu r;
        r.vdrRpuProfile = profile;
        r.blFullRange = full;
        r.elResampling = el;
        r.disableResidual = noResidual;
        r.vdrBitDepth = depth;
        return GuessDoviProfile(r);
    };
    CHECK(guess(0, true, false, false, 12) == 5);
    CHECK(guess(0, false, false, false, 12) == 0);
    CHECK(guess(1, false, true, false, 12) == 7);
    CHECK(guess(1, false, true, false, 10) == 4);
    CHECK(guess(1, false, true, true, 12) == 8);
    CHECK(guess(1, false, false, false, 12) == 8);
    CHECK(guess(2, true, true, false, 12) == 0);
    CHECK(guess(-1, true, true, false, 12) == 0);
}

TEST_CASE("First look: SDR AV1 VP9 FFV1 none; HEVC trc 14 15, matrix 9, untagged 10-bit, raw streams, ProRes decode; PQ in Matroska reads a packet",
          "[hdr]") {
    const std::string mp4 = "mov,mp4,m4a,3gp,3g2,mj2", mkv = "matroska,webm";
    CHECK(NeedsFirstLook("hevc", mp4, 8, Tags(1, 1, 1)) == FirstLook::None);
    CHECK(NeedsFirstLook("h264", mp4, 8, Tags(6, 6, 6)) == FirstLook::None);
    CHECK(NeedsFirstLook("hevc", mp4, 8, Tags(2, 2, 2)) == FirstLook::None);  // 8-bit untagged: SDR
    CHECK(NeedsFirstLook("hevc", mp4, 10, Tags(2, 2, 2)) == FirstLook::Decode);
    CHECK(NeedsFirstLook("hevc", mp4, 10, Tags(1, 1, 1)) == FirstLook::None);
    for (int t : {14, 15, 16, 18}) {
        CHECK(NeedsFirstLook("hevc", mp4, 10, Tags(9, 9, t)) == FirstLook::Decode);
        CHECK(NeedsFirstLook("hevc", mp4, 8, Tags(1, 1, t)) == FirstLook::Decode);  // the curve alone is the hint
        CHECK(NeedsFirstLook("h264", mp4, 8, Tags(2, 2, t)) == FirstLook::Decode);
    }
    for (int m : {9, 10, 14, 15}) CHECK(NeedsFirstLook("h264", mp4, 8, Tags(m, 1, 1)) == FirstLook::Decode);
    CHECK(NeedsFirstLook("h264", mp4, 8, Tags(1, 9, 1)) == FirstLook::Decode);
    CHECK(NeedsFirstLook("hevc", "hevc", 8, Tags(1, 1, 1)) == FirstLook::Decode);  // a raw stream: no container to say it
    CHECK(NeedsFirstLook("h264", "h264", 8, Tags(1, 1, 1)) == FirstLook::Decode);
    CHECK(NeedsFirstLook("prores", mp4, 10, Tags(9, 9, 14)) == FirstLook::Decode);
    CHECK(NeedsFirstLook("prores", mp4, 10, Tags(1, 1, 1)) == FirstLook::None);
    // the codecs without a frame's own colour: nothing to decode
    for (const char* codec : {"av1", "vp9", "ffv1"}) {
        INFO(codec);
        CHECK(NeedsFirstLook(codec, mp4, 10, Tags(9, 9, 16)) == FirstLook::None);
        CHECK(NeedsFirstLook(codec, mkv, 10, Tags(9, 9, 18)) == FirstLook::None);
        CHECK(NeedsFirstLook(codec, mkv, 10, Tags(9, 9, 16)) == FirstLook::Packet);  // HDR10+ rides in a BlockAdditional
        CHECK(NeedsFirstLook(codec, mkv, 10, Tags(1, 1, 1)) == FirstLook::None);
    }
    CHECK(NeedsFirstLook("hevc", mkv, 10, Tags(9, 9, 16)) == FirstLook::Decode);  // a decode reads the packet's side data too
}

TEST_CASE("MergeTags takes frame over stream over container; a frame equal to the stream is the stream's; frame range is ignored", "[hdr]") {
    TagFrom from[4];
    // the frame differs: the frame's
    RawTags e = MergeTags(Tags(9, 9, 18), Tags(9, 9, 14), Tags(1, 1, 1), from);
    CHECK(e.trc == 18);
    CHECK(from[2] == TagFrom::Frame);
    CHECK(from[0] == TagFrom::Stream);  // equal to the stream's: FFmpeg filled the frame from it
    CHECK(from[1] == TagFrom::Stream);
    // the frame silent: the stream's, else the container's
    e = MergeTags(RawTags{}, Tags(2, 9, 2, 0), Tags(9, 1, 16, 2), from);
    CHECK(e == RawTags{9, 9, 16, 2, 0});
    CHECK(from[0] == TagFrom::Container);
    CHECK(from[1] == TagFrom::Stream);
    CHECK(from[2] == TagFrom::Container);
    CHECK(from[3] == TagFrom::Container);
    // everything silent
    e = MergeTags(RawTags{}, RawTags{2, 2, 2, 0, 0}, RawTags{2, 2, 2, 0, 0}, from);
    CHECK(e == RawTags{2, 2, 2, 0, 0});
    CHECK(from[0] == TagFrom::None);
    // a ProRes frame says limited whatever the stream: the container's full range stands
    e = MergeTags(Tags(9, 9, 18, 1), Tags(9, 9, 18, 0), Tags(9, 9, 18, 2), from);
    CHECK(e.range == 2);
    CHECK(from[3] == TagFrom::Container);
    // a frame's range alone says nothing
    e = MergeTags(Tags(1, 1, 1, 2), Tags(1, 1, 1, 0), Tags(1, 1, 1, 0), from);
    CHECK(e.range == 0);
    CHECK(from[3] == TagFrom::None);
    // the stream's range over the container's
    e = MergeTags(RawTags{}, Tags(1, 1, 1, 1), Tags(1, 1, 1, 2), from);
    CHECK(e.range == 1);
    CHECK(from[3] == TagFrom::Stream);
    // optional out-parameter
    CHECK(MergeTags(Tags(1, 1, 1), RawTags{}, RawTags{}).matrix == 1);
}

TEST_CASE("An AV1 PQ or HLG source says its stream metadata is neither read nor carried; HEVC PQ without metadata says none was found", "[hdr]") {
    const SourceColor av1Pq = Classified(9, 9, 16, "420", "av1");
    REQUIRE(av1Pq.Note("source.av1_stream_metadata") != nullptr);
    CHECK(av1Pq.Note("source.av1_stream_metadata")->detail.find("the container has none") != std::string::npos);
    CHECK(av1Pq.Note("source.no_hdr_metadata") == nullptr);
    SourceColor av1Hlg;
    av1Hlg.stream = av1Hlg.effective = Tags(9, 9, 18);
    av1Hlg.hdr.mdcv = Mdcv{};
    Classify(av1Hlg, "420", "av1");
    REQUIRE(av1Hlg.Note("source.av1_stream_metadata") != nullptr);
    CHECK(av1Hlg.Note("source.av1_stream_metadata")->detail.find("from the container: mastering display") != std::string::npos);
    CHECK(Classified(1, 1, 1, "420", "av1").Note("source.av1_stream_metadata") == nullptr);
    // HEVC
    CHECK(Classified(9, 9, 16).Note("source.no_hdr_metadata") != nullptr);
    CHECK(Classified(9, 9, 18).Note("source.no_hdr_metadata") == nullptr);  // HLG needs none
    SourceColor withLight;
    withLight.stream = withLight.effective = Tags(9, 9, 16);
    withLight.hdr.cll = Cll{1000, 400};
    Classify(withLight, "420", "hevc");
    CHECK(withLight.Note("source.no_hdr_metadata") == nullptr);
}

TEST_CASE("A source whose frames are SDR over PQ codec parameters is not on the legacy path", "[hdr]") {
    // a ProRes MOV: colr PQ (the codec parameters), frame headers BT.709
    const SourceColor c = Layered(Tags(1, 1, 1), Tags(9, 9, 16), Tags(9, 9, 16), "prores");
    CHECK(c.cls == SourceClass::Legacy);
    CHECK(c.rawCls == SourceClass::Pq);
    CHECK_FALSE(c.legacyPath);
    REQUIRE(c.Note("source.layers_differ") != nullptr);
    CHECK(c.Note("source.layers_differ")->plan);
    CHECK(c.Note("source.layers_differ")->detail.rfind("the first frame says matrix bt709", 0) == 0);  // the layer that says it
    CHECK(c.Note("source.container_differs") == nullptr);  // colr = the codec parameters: one difference, one note
    // and the other way round: frames PQ, colr SDR
    const SourceColor up = Layered(Tags(9, 9, 16), Tags(1, 1, 1), Tags(1, 1, 1), "prores");
    CHECK(up.cls == SourceClass::Pq);
    CHECK(up.rawCls == SourceClass::Legacy);
    CHECK_FALSE(up.legacyPath);
    CHECK(up.Note("source.layers_differ") != nullptr);
    // codec parameters silent, the container says PQ (an HEVC MP4 whose VUI says nothing): PQ, not legacy - nothing to reconcile
    const SourceColor silent = Layered(RawTags{}, RawTags{2, 2, 2, 1, 0}, Tags(9, 9, 16));
    CHECK(silent.cls == SourceClass::Pq);
    CHECK_FALSE(silent.legacyPath);
    CHECK(silent.Note("source.layers_differ") == nullptr);
}

TEST_CASE("HDR10+ and a failed first look are notes for the plan", "[hdr]") {
    SourceColor c;
    c.stream = c.effective = Tags(9, 9, 16);
    c.hdr10Plus = true;
    c.hdr10PlusFrom = TagFrom::Packet;
    c.probeError = "no frame in the first 64 video packets";
    Classify(c, "420", "ffv1");
    REQUIRE(c.Note("source.hdr10plus") != nullptr);
    CHECK(c.Note("source.hdr10plus")->detail.find("first packet") != std::string::npos);
    REQUIRE(c.Note("source.probe_failed") != nullptr);
    CHECK(c.Note("source.probe_failed")->detail.find("no frame in the first 64") != std::string::npos);
    CHECK(c.Note("source.hdr10plus")->plan);
    CHECK(c.Note("source.probe_failed")->plan);
    // a legacy source whose look failed still says so: info prints it
    ColourLayers sdr;
    sdr.stream = sdr.container = Tags(1, 1, 1);
    FirstLookColor failed;
    failed.how = FirstLook::Decode;
    failed.error = "no frame";
    sdr.first = failed;
    const SourceColor legacy = SourceColorOf(sdr, "420", "hevc");
    CHECK(legacy.legacyPath);
    const std::vector<std::string> lines = ColourInfoLines(legacy);
    REQUIRE(lines.size() == 2);
    CHECK(lines[1] == "note:        the first frame could not be read (no frame): the colour comes from the stream and the container only, the "
                      "frame's HDR records unread");
}

TEST_CASE("info colour lines: none for SDR, the class with each tag's layer, the records and Dolby Vision", "[hdr][cli]") {
    CHECK(ColourInfoLines(Classified(1, 1, 1)).empty());
    CHECK(ColourInfoLines(Layered(Tags(6, 1, 1), Tags(1, 1, 1), RawTags{})).empty());  // a difference of no consequence: SDR prints as before
    SourceColor hlg = Layered(Tags(9, 9, 18), Tags(9, 9, 14), RawTags{}, "prores");
    hlg.hdr.cll = Cll{1000, 400};
    hlg.cllFrom = TagFrom::Container;
    Mdcv m;
    m.primaries[0][0] = {35400, 50000};
    m.primaries[0][1] = {14600, 50000};
    m.primaries[1][0] = {8500, 50000};
    m.primaries[1][1] = {39850, 50000};
    m.primaries[2][0] = {6550, 50000};
    m.primaries[2][1] = {2300, 50000};
    m.white[0] = {15635, 50000};
    m.white[1] = {16450, 50000};
    m.minLum = {1, 10000};
    m.maxLum = {1000, 1};
    m.hasPrimaries = m.hasLuminance = true;
    hlg.hdr.mdcv = m;
    hlg.mdcvFrom = TagFrom::Container;
    DoviConf d;
    d.profile = 8;
    d.level = 6;
    d.blCompat = 4;
    hlg.doviConf = d;
    Classify(hlg, "422", "prores");
    const std::vector<std::string> lines = ColourInfoLines(hlg);
    REQUIRE(lines.size() >= 5);
    CHECK(lines[0] ==
          "colour:      HDR HLG - matrix bt2020nc (stream), primaries bt2020 (stream), transfer arib-std-b67 (frame; stream bt2020-10), range tv (stream)");
    CHECK(lines[1] == "mastering:   R 0.708,0.292 G 0.17,0.797 B 0.131,0.046 white 0.3127,0.329, luminance 0.0001-1000 cd/m2 (container)");
    CHECK(lines[2] == "light level: MaxCLL 1000, MaxFALL 400 cd/m2 (container)");
    CHECK(lines[3] == "dolby vision: profile 8, level 6, compatibility 4 (record): removed in every output");
    CHECK(lines[4].rfind("note:        Dolby Vision profile 8", 0) == 0);
    // an IPT base: the colours, not a refusal (TB-1 only says it)
    const std::vector<std::string> ipt = ColourInfoLines(WithDovi(9, 9, 16, 5, 0));
    bool said = false;
    for (const std::string& l : ipt) said = said || l == "dolby vision: profile 5, level 6, compatibility 0 (record): IPT base - not supported (colours wrong without the RPU)";
    CHECK(said);
    // TB-2 (TASK-0079): the refusal stands - said as one
    // an SDR base: printed (the RPU is dropped), the class stays SDR
    const std::vector<std::string> sdrBase = ColourInfoLines(WithDovi(1, 1, 1, 8, 2));
    REQUIRE_FALSE(sdrBase.empty());
    CHECK(sdrBase[0].rfind("colour:      SDR - ", 0) == 0);
}

// ---- review round 1 (TASK-0078) -------------------------------------------------------------------------------------------------

namespace {
Mdcv Bt2020Display(bool reduced) {  // the same display as MP4 / an SEI writes it (1/50000, 1/10000) and as Matroska's floats read back
    Mdcv m;
    if (reduced) {
        m.primaries[0][0] = {177, 250};
        m.primaries[0][1] = {73, 250};
        m.primaries[1][0] = {17, 100};
        m.primaries[1][1] = {797, 1000};
        m.primaries[2][0] = {131, 1000};
        m.primaries[2][1] = {23, 500};
        m.white[0] = {3127, 10000};
        m.white[1] = {329, 1000};
        m.minLum = {1, 10000};
        m.maxLum = {1000, 1};
    } else {
        m.primaries[0][0] = {35400, 50000};
        m.primaries[0][1] = {14600, 50000};
        m.primaries[1][0] = {8500, 50000};
        m.primaries[1][1] = {39850, 50000};
        m.primaries[2][0] = {6550, 50000};
        m.primaries[2][1] = {2300, 50000};
        m.white[0] = {15635, 50000};
        m.white[1] = {16450, 50000};
        m.minLum = {1, 10000};
        m.maxLum = {10000000, 10000};
    }
    m.hasPrimaries = m.hasLuminance = true;
    return m;
}

FirstLookColor Decoded(RawTags tags) {
    FirstLookColor f;
    f.how = FirstLook::Decode;
    f.tags = tags;
    return f;
}
}  // namespace

TEST_CASE("Reserved tag values are unspecified; a ProRes header's 0 is unknown, not RGB", "[hdr]") {
    CHECK(WithoutReserved(RawTags{0, 0, 0, 1, 0}, "prores") == RawTags{2, 2, 2, 1, 0});
    CHECK(WithoutReserved(RawTags{0, 0, 0, 1, 0}, "hevc") == RawTags{0, 2, 2, 1, 0});  // matrix 0 is RGB (GBR) outside ProRes
    CHECK(WithoutReserved(RawTags{3, 3, 3, 2, 1}, "hevc") == RawTags{2, 2, 2, 2, 1});
    CHECK(WithoutReserved(RawTags{9, 9, 16, 1, 0}, "prores") == RawTags{9, 9, 16, 1, 0});
    // values H.273 does not define (FFmpeg has no name): unspecified, as mov.c and h2645_vui read them (TASK-0079)
    CHECK(WithoutReserved(RawTags{18, 13, 19, 1, 0}, "hevc") == RawTags{2, 2, 2, 1, 0});
    CHECK(WithoutReserved(RawTags{9, 255, 255, 1, 0}, "hevc") == RawTags{9, 2, 2, 1, 0});
    CHECK(WithoutReserved(RawTags{17, 22, 18, 1, 0}, "hevc") == RawTags{17, 22, 18, 1, 0});  // the last named ones kept
    // FFmpeg's own prores encoder writes 0 for a curve outside its list (bt2020-10): the colr box's 14 stands
    ColourLayers in;
    in.container = in.stream = Tags(9, 9, 14);
    in.first = Decoded(RawTags{9, 9, 0, 1, 0});
    const SourceColor c = SourceColorOf(in, "422", "prores");
    CHECK(c.cls == SourceClass::Wide);
    CHECK(c.effective.trc == 14);
    CHECK(c.trcFrom == TagFrom::Stream);
    CHECK(c.notes.empty());
    // a matrix outside its list (bt2020c -> 0) under PQ: unknown, not an RGB refusal
    in.container = in.stream = RawTags{};
    in.first = Decoded(RawTags{0, 9, 16, 1, 0});
    const SourceColor pq = SourceColorOf(in, "422", "prores");
    CHECK(pq.cls == SourceClass::Pq);
    CHECK(pq.refuseAll == ColourRefusal::None);
    CHECK(pq.Note("source.bt2020_assumed") != nullptr);
}

TEST_CASE("HDR records are compared by value: Matroska's fractions and an SEI's are the same display", "[hdr]") {
    CHECK(SameRecord(Bt2020Display(true), Bt2020Display(false)));
    CHECK_FALSE(Bt2020Display(true) == Bt2020Display(false));  // other fractions
    Mdcv other = Bt2020Display(false);
    other.maxLum = {4000, 1};
    CHECK_FALSE(SameRecord(other, Bt2020Display(true)));
    Mdcv white = Bt2020Display(false);
    white.white[0] = {15700, 50000};
    CHECK_FALSE(SameRecord(white, Bt2020Display(false)));
    Mdcv lumOnly = Bt2020Display(false);
    lumOnly.hasPrimaries = false;
    CHECK_FALSE(SameRecord(lumOnly, Bt2020Display(false)));
    Mdcv lumOnly2 = Bt2020Display(true);
    lumOnly2.hasPrimaries = false;
    lumOnly2.primaries[0][0] = {0, 1};  // primaries not said: not compared
    CHECK(SameRecord(lumOnly, lumOnly2));
    CHECK(SameRecord(Amve{{314, 1}, {3127, 10000}, {329, 1000}}, Amve{{3140000, 10000}, {15635, 50000}, {16450, 50000}}));
    CHECK_FALSE(SameRecord(Amve{{314, 1}, {3127, 10000}, {329, 1000}}, Amve{{315, 1}, {3127, 10000}, {329, 1000}}));
}

TEST_CASE("SourceColorOf takes the container's records, the codec's where it has none, the frame's where they differ", "[hdr]") {
    ColourLayers in;
    in.container = in.stream = Tags(9, 9, 16);
    in.containerRecords.mdcv = Bt2020Display(true);  // a Matroska source
    in.containerRecords.cll = Cll{1000, 400};
    FirstLookColor first = Decoded(Tags(9, 9, 16));
    first.hdr.mdcv = Bt2020Display(false);  // the SEI's: the same display
    first.hdr.cll = Cll{1000, 400};
    in.first = first;
    SourceColor c = SourceColorOf(in, "420", "hevc");
    CHECK(c.mdcvFrom == TagFrom::Container);
    CHECK(c.cllFrom == TagFrom::Container);
    CHECK(c.hdr.mdcv == Bt2020Display(true));
    CHECK(c.looked == FirstLook::Decode);
    // the frame says another display and light: the frame's
    first.hdr.mdcv->maxLum = {40000000, 10000};
    first.hdr.cll = Cll{4000, 1000};
    first.hdr.amve = Amve{{314, 1}, {3127, 10000}, {329, 1000}};
    in.first = first;
    c = SourceColorOf(in, "420", "hevc");
    CHECK(c.mdcvFrom == TagFrom::Frame);
    CHECK(c.hdr.mdcv->maxLum.Value() == 4000.0);
    CHECK(c.cllFrom == TagFrom::Frame);
    CHECK(c.hdr.cll == Cll{4000, 1000});
    CHECK(c.amveFrom == TagFrom::Frame);  // none in the container
    // the codec's records (an hvcC's SEI) where the container has none
    ColourLayers codec;
    codec.stream = Tags(9, 9, 16);
    codec.codecRecords.mdcv = Bt2020Display(false);
    codec.codecRecords.cll = Cll{1000, 400};
    codec.containerRecords.cll = Cll{800, 300};
    c = SourceColorOf(codec, "420", "hevc");
    CHECK(c.mdcvFrom == TagFrom::Stream);
    CHECK(c.cllFrom == TagFrom::Container);
    CHECK(c.hdr.cll == Cll{800, 300});
    CHECK(c.Note("source.no_hdr_metadata") == nullptr);
    // the RPU and HDR10+ of a decoded frame
    FirstLookColor dv = Decoded(Tags(9, 9, 16));
    DoviRpu rpu;
    rpu.vdrRpuProfile = 1;
    dv.rpu = rpu;
    dv.hdr10Plus = true;
    codec.first = dv;
    c = SourceColorOf(codec, "420", "hevc");
    REQUIRE(c.doviRpu);
    CHECK(c.doviProfile == 8);
    CHECK(c.Note("source.dv_removed") != nullptr);
    CHECK(c.hdr10Plus);
    CHECK(c.hdr10PlusFrom == TagFrom::Frame);
    // a look that failed: said, with what it was
    FirstLookColor failed;
    failed.how = FirstLook::Packet;
    failed.error = "no video packet";
    codec.first = failed;
    c = SourceColorOf(codec, "420", "ffv1");
    CHECK(c.lookFailed == FirstLook::Packet);
    CHECK(c.looked == FirstLook::None);
    REQUIRE(c.Note("source.probe_failed") != nullptr);
    CHECK(c.Note("source.probe_failed")->detail.rfind("the first video packet could not be read (no video packet)", 0) == 0);
    failed.how = FirstLook::Decode;
    codec.first = failed;
    CHECK(SourceColorOf(codec, "420", "hevc").Note("source.probe_failed")->detail.rfind("the first frame could not be read", 0) == 0);
}

TEST_CASE("The container is compared with what was taken: HLG from an SEI is no news, a container's other class is", "[hdr]") {
    // colr 18, VUI 14, the SEI's 18 in the frame: the container agrees with what was taken
    const SourceColor hevc = Layered(Tags(9, 9, 18), Tags(9, 9, 14), Tags(9, 9, 18));
    CHECK(hevc.cls == SourceClass::Hlg);
    CHECK(hevc.notes.empty());
    // H.264: find_stream_info decodes, the SEI's 18 is in the codec parameters already; colr says the VUI's 14
    const SourceColor h264 = Layered(RawTags{}, Tags(9, 9, 18), Tags(9, 9, 14), "h264");
    CHECK(h264.cls == SourceClass::Hlg);
    CHECK(h264.notes.empty());
    // the container says PQ, the VUI nothing, the frame HLG: another class - the plan hears it
    const SourceColor pqOverHlg = Layered(Tags(9, 9, 18), RawTags{2, 2, 2, 1, 0}, Tags(9, 9, 16));
    CHECK(pqOverHlg.cls == SourceClass::Hlg);
    REQUIRE(pqOverHlg.Note("source.container_differs") != nullptr);
    CHECK(pqOverHlg.Note("source.container_differs")->plan);
    CHECK(pqOverHlg.Note("source.container_differs")->detail.find("transfer smpte2084 / arib-std-b67") != std::string::npos);
    const std::vector<TagDifference> d = ContainerDifferences(pqOverHlg);
    REQUIRE(d.size() == 1);
    CHECK(d[0].field == "transfer");
    CHECK(d[0].a == 16);
    CHECK(d[0].b == 18);
    // a matrix that differs beside the SEI's curve is news
    // primaries that differ beside the SEI's curve are news too
    REQUIRE(Layered(Tags(9, 1, 18), Tags(9, 9, 14), RawTags{}).Note("source.layers_differ") != nullptr);
    CHECK(Layered(Tags(9, 1, 18), Tags(9, 9, 14), RawTags{}).Note("source.layers_differ")->plan);
    const SourceColor matrix = Layered(Tags(1, 9, 18), Tags(9, 9, 14), RawTags{});
    CHECK(matrix.Note("source.layers_differ") != nullptr);
}

TEST_CASE("A ProRes without all three tags in its container is looked at", "[hdr]") {
    const std::string mov = "mov,mp4,m4a,3gp,3g2,mj2";
    CHECK(NeedsFirstLook("prores", mov, 10, RawTags{2, 2, 2, 0, 0}) == FirstLook::Decode);
    CHECK(NeedsFirstLook("prores", mov, 10, Tags(1, 1, 2)) == FirstLook::Decode);
    CHECK(NeedsFirstLook("prores", mov, 10, Tags(2, 1, 1)) == FirstLook::Decode);
    CHECK(NeedsFirstLook("prores", mov, 10, Tags(1, 1, 1)) == FirstLook::None);
    CHECK(NeedsFirstLook("ffv1", mov, 10, RawTags{2, 2, 2, 0, 0}) == FirstLook::None);
}

TEST_CASE("TB-1 says what a source cannot get without refusing it: ICtCp, BT.2020 CL, RGB HDR", "[hdr][cli]") {
    for (const SourceColor& c : {Classified(14, 9, 16), Classified(10, 9, 14), Classified(0, 9, 16, "rgb"), Classified(1, 9, 1, "rgb")}) {
        const std::vector<std::string> lines = ColourInfoLines(c);
        REQUIRE_FALSE(lines.empty());
        for (const std::string& l : lines) {
            INFO(l);
            CHECK(l.find("not supported") == std::string::npos);
            CHECK(l.find("refused") == std::string::npos);
        }
    }
    CHECK(Classified(14, 9, 16).Note("source.matrix_unsupported")->detail == "matrix ictcp: read as BT.709 / BT.601 - its colours come out wrong when processed");
    CHECK(Classified(0, 9, 16, "rgb").Note("source.rgb_hdr")->detail ==
          "an RGB stream of smpte2084 / bt2020: read as 8-bit 4:2:0 SDR through swscale - its colours come out wrong");
}

// ---- review round 2 (TASK-0078) -------------------------------------------------------------------------------------------------

TEST_CASE("A frame record that repeats the codec's (an SEI in hvcC) is the stream's; another one is the frame's", "[hdr]") {
    ColourLayers in;
    in.stream = Tags(9, 9, 16);
    in.containerRecords.mdcv = Bt2020Display(false);  // 1000 cd/m2 in the container
    Mdcv hvcc = Bt2020Display(false);
    hvcc.maxLum = {40000000, 10000};  // 4000 in the hvcC SEI
    in.codecRecords.mdcv = hvcc;
    in.codecRecords.cll = Cll{4000, 1000};
    in.containerRecords.cll = Cll{1000, 400};
    FirstLookColor first;
    first.how = FirstLook::Decode;
    first.tags = Tags(9, 9, 16);
    first.hdr.mdcv = hvcc;  // the frame carries what the decoder took from hvcC
    first.hdr.cll = Cll{4000, 1000};
    in.first = first;
    SourceColor c = SourceColorOf(in, "420", "hevc");
    CHECK(c.mdcvFrom == TagFrom::Stream);
    CHECK(c.hdr.mdcv->maxLum.Value() == 4000.0);
    CHECK(c.cllFrom == TagFrom::Stream);
    // a frame whose SEI says a third value: the frame's
    first.hdr.cll = Cll{2000, 500};
    in.first = first;
    c = SourceColorOf(in, "420", "hevc");
    CHECK(c.cllFrom == TagFrom::Frame);
    CHECK(c.hdr.cll == Cll{2000, 500});
}

TEST_CASE("A source refused in every mode gets no notes of a class it is not read in", "[hdr]") {
    const SourceColor rgb = Classified(2, 9, 16, "rgb");  // an RGB master: no matrix at all
    CHECK(rgb.refuseAll == ColourRefusal::RgbHdr);
    CHECK(rgb.Note("source.bt2020_assumed") == nullptr);
    CHECK(rgb.Note("source.no_hdr_metadata") == nullptr);
    CHECK(rgb.Note("source.rgb_hdr") != nullptr);
    const SourceColor ipt = WithDovi(2, 9, 16, 5, 0);
    CHECK(ipt.refuseAll == ColourRefusal::DolbyVisionIpt);
    CHECK(ipt.Note("source.bt2020_assumed") == nullptr);
    CHECK(ipt.Note("source.no_hdr_metadata") == nullptr);
    // matrix 10 / 14 take their class from the rows below, with its notes
    CHECK(Classified(14, 2, 16).Note("source.bt2020_assumed") != nullptr);
}

TEST_CASE("Layer words name where the differing tags were read", "[hdr]") {
    CHECK(LayersWords(Layered(Tags(1, 1, 1), Tags(9, 9, 16), RawTags{})) == "the first frame says");
    CHECK(LayersWords(Layered(RawTags{}, RawTags{2, 9, 2, 1, 0}, Tags(1, 9, 16))) == "the container says");
    CHECK(LayersWords(Layered(RawTags{2, 2, 18, 1, 0}, RawTags{2, 2, 2, 1, 0}, Tags(9, 9, 16))) == "the first frame and the container say");
    // a container that says what the frame overrides, the stream silent: the container's news (the stream not saying it)
    const SourceColor c = Layered(Tags(1, 1, 1), RawTags{2, 2, 2, 1, 0}, Tags(9, 9, 16), "prores");
    CHECK(c.Note("source.container_differs") != nullptr);
}

// ---- review round 3 (TASK-0078) -------------------------------------------------------------------------------------------------

TEST_CASE("A PQ source whose first frame was not read is not said to lack HDR metadata", "[hdr]") {
    ColourLayers in;
    in.stream = in.container = Tags(9, 9, 16);
    FirstLookColor failed;
    failed.how = FirstLook::Decode;
    failed.error = "no frame";
    in.first = failed;
    const SourceColor notRead = SourceColorOf(in, "420", "hevc");
    CHECK(notRead.Note("source.no_hdr_metadata") == nullptr);
    CHECK(notRead.Note("source.probe_failed")->detail.find("the frame's HDR records unread") != std::string::npos);
    // a packet that was not read: no frame records were going to be read - the records are absent, and HDR10+ unchecked
    failed.how = FirstLook::Packet;
    in.first = failed;
    const SourceColor packet = SourceColorOf(in, "420", "ffv1");
    CHECK(packet.Note("source.no_hdr_metadata") != nullptr);
    CHECK(packet.Note("source.probe_failed")->detail == "the first video packet could not be read (no frame): HDR10+ was not checked");
}

TEST_CASE("The RGB matrix on a Y'CbCr stream is said as such, not as swscale's 8-bit path", "[hdr]") {
    const SourceColor yuv = Classified(0, 9, 16, "420");
    CHECK(yuv.refuseAll == ColourRefusal::RgbHdr);
    CHECK_FALSE(yuv.rgbLayout);
    CHECK(yuv.Note("source.rgb_hdr")->detail ==
          "the RGB matrix (gbr) on a Y'CbCr stream of smpte2084 / bt2020: no Y'CbCr matrix fits it - its colours come out wrong");
    const SourceColor rgb = Classified(1, 9, 16, "rgb");
    CHECK(rgb.rgbLayout);
    CHECK(rgb.Note("source.rgb_hdr")->detail.find("through swscale") != std::string::npos);
}

TEST_CASE("info says a Dolby Vision RPU without a record: the guessed profile, or an unknown one", "[hdr][cli][dovi]") {
    auto line = [](const SourceColor& c) {
        for (const std::string& l : ColourInfoLines(c))
            if (l.rfind("dolby vision:", 0) == 0) return l;
        return std::string();
    };
    CHECK(line(WithRpu(9, 9, 16, 1, false)) == "dolby vision: profile 8 (guessed from the first frame's RPU): removed in every output");
    CHECK(line(WithRpu(9, 9, 16, 0, false)) == "dolby vision: an RPU of an unknown profile: unknown base - removed in every output");
    CHECK(line(WithRpu(9, 9, 16, 0, true)) == "dolby vision: profile 5 (guessed from the first frame's RPU): IPT base - not supported (colours wrong without the RPU)");
    // an IPT base taken for one (a base nobody names, no colour tags): said as an assumption
    CHECK(line(WithRpu(2, 2, 2, 0, false)) ==
          "dolby vision: an RPU of an unknown profile: unknown base without a matrix or a transfer, taken for IPT - not supported (colours wrong "
          "without the RPU)");
    CHECK(WithRpu(2, 2, 2, 0, false).iptAssumed);
    CHECK(WithDovi(2, 2, 2, 8, 3).iptAssumed);
    CHECK_FALSE(WithDovi(2, 2, 2, 5, 0).iptAssumed);
    CHECK_FALSE(Classified(15, 9, 16).iptAssumed);
    CHECK(line(WithDovi(9, 9, 16, 8, 0)) == "dolby vision: profile 8, level 6, compatibility 0 (record): unknown base - removed in every output");
}

// ---- review round 5 (TASK-0078) -------------------------------------------------------------------------------------------------

TEST_CASE("info names an IPT base for what it is, not the class of its tags", "[hdr][cli][dovi]") {
    const std::vector<std::string> p5 = ColourInfoLines(WithDovi(2, 2, 2, 5, 0));
    REQUIRE_FALSE(p5.empty());
    CHECK(p5[0].rfind("colour:      Dolby Vision IPT base - matrix unknown", 0) == 0);
    const std::vector<std::string> assumed = ColourInfoLines(WithDovi(2, 2, 2, 8, 3));
    CHECK(assumed[0].rfind("colour:      Dolby Vision, taken for an IPT base - ", 0) == 0);
    CHECK(ColourInfoLines(WithDovi(9, 9, 18, 8, 4))[0].rfind("colour:      HDR HLG - ", 0) == 0);  // a named base: its class
    CHECK(WithDovi(9, 9, 16, 8, 0).Note("source.dv_record_short")->detail.find("the record names no base") != std::string::npos);
}

TEST_CASE("Reserved values are dropped in the stream and the container as well as in the frame", "[hdr]") {
    // a transfer 0 (reserved) under BT.2020 primaries in the codec parameters: unspecified - wide gamut, not a log curve
    ColourLayers in;
    in.stream = in.container = RawTags{9, 9, 0, 1, 0};
    const SourceColor wide = SourceColorOf(in, "420", "hevc");
    CHECK(wide.cls == SourceClass::Wide);
    CHECK(wide.effective.trc == 2);
    CHECK(wide.Note("source.trc_unspecified") != nullptr);
    // ProRes: colr and the header say matrix 0 - unknown in every layer, no RGB refusal
    ColourLayers prores;
    prores.stream = RawTags{0, 9, 16, 1, 0};
    FirstLookColor header;
    header.how = FirstLook::Decode;
    header.tags = RawTags{0, 9, 16, 1, 0};
    prores.first = header;
    CHECK(SourceColorOf(prores, "422", "prores").refuseAll == ColourRefusal::None);
    CHECK(SourceColorOf(prores, "422", "prores").cls == SourceClass::Pq);
    ColourLayers containerOnly;
    containerOnly.container = RawTags{0, 9, 16, 1, 0};
    CHECK(SourceColorOf(containerOnly, "422", "prores").refuseAll == ColourRefusal::None);
    // primaries 3 in the container (reserved): unspecified, the stream's taken - no container difference
    ColourLayers three;
    three.stream = Tags(9, 9, 16);
    three.container = RawTags{9, 3, 16, 1, 0};
    CHECK(SourceColorOf(three, "420", "hevc").Note("source.container_differs") == nullptr);
}

TEST_CASE("The first look's hint drops reserved values: a ProRes colr with matrix 0 is looked at", "[hdr]") {
    ColourLayers in;
    in.stream = in.container = RawTags{0, 1, 1, 1, 0};  // movenc writes colr when all three are said - matrix 0 among them
    const std::string mov = "mov,mp4,m4a,3gp,3g2,mj2";
    CHECK(LookHint(in, "prores") == RawTags{2, 1, 1, 1, 0});
    CHECK(NeedsFirstLook("prores", mov, 10, LookHint(in, "prores")) == FirstLook::Decode);
    in.stream = RawTags{2, 9, 0, 1, 0};  // a transfer 0 under BT.2020: no curve said
    in.container = RawTags{};
    CHECK(LookHint(in, "hevc").trc == 2);
    CHECK(NeedsFirstLook("hevc", mov, 10, LookHint(in, "hevc")) == FirstLook::Decode);
    // the stream's over the container's
    in.stream = RawTags{2, 2, 2, 0, 0};
    in.container = Tags(9, 9, 16);
    CHECK(LookHint(in, "hevc") == RawTags{9, 9, 16, 1, 0});
}

TEST_CASE("Rows 1-3 exclude each other: a Dolby Vision verdict is not overruled by matrix 15, 10, 14 or an RGB matrix", "[hdr][dovi]") {
    // a record of an HDR10 base with matrix 15 in the VUI: the record decides (removed, not IPT)
    const SourceColor hdr10 = WithDovi(15, 9, 16, 8, 1);
    CHECK(hdr10.refuseAll == ColourRefusal::None);
    CHECK(hdr10.Note("source.dv_removed") != nullptr);
    CHECK(hdr10.Note("source.dv_ipt") == nullptr);
    // an IPT base with matrix 14 or the RGB matrix: one verdict, one note
    const SourceColor p5 = WithDovi(14, 9, 16, 5, 0);
    CHECK(p5.refuseAll == ColourRefusal::DolbyVisionIpt);
    CHECK(p5.refuseProcessing == ColourRefusal::None);
    CHECK(p5.Note("source.matrix_unsupported") == nullptr);
    const SourceColor rgb = WithDovi(0, 9, 16, 5, 0);
    CHECK(rgb.refuseAll == ColourRefusal::DolbyVisionIpt);
    CHECK(rgb.Note("source.rgb_hdr") == nullptr);
    // matrix 15 alone (no record, no RPU) is row 1
    CHECK(Classified(15, 9, 16).refuseAll == ColourRefusal::DolbyVisionIpt);
    // an RPU decides as a record does: profile 8 guessed - removed; an unknown profile with tags - by the tags
    const SourceColor rpu8 = WithRpu(15, 9, 16, 1, false);
    CHECK(rpu8.refuseAll == ColourRefusal::None);
    CHECK(rpu8.Note("source.dv_removed") != nullptr);
    CHECK(rpu8.Note("source.dv_ipt") == nullptr);
    const SourceColor rpu0 = WithRpu(15, 9, 16, 0, false);
    CHECK(rpu0.refuseAll == ColourRefusal::None);
    CHECK(rpu0.Note("source.dv_unknown") != nullptr);
}

// ---- TASK-0079 (HDR step TB-2) ----------------------------------------------------------------------------------------------------

TEST_CASE("Written tags of an HDR passthrough are the effective ones with matrix 9 kept and untagged PQ HLG fields filled", "[hdr]") {
    auto written = [](RawTags stream, RawTags frame = RawTags{}) {
        ColourLayers in;
        in.stream = in.container = stream;
        if (frame.matrix != 2 || frame.primaries != 2 || frame.trc != 2) {
            FirstLookColor f;
            f.how = FirstLook::Decode;
            f.tags = frame;
            in.first = f;
        }
        const SourceColor c = SourceColorOf(in, "420", "hevc");
        return std::pair{WrittenTags(c), TagsFilled(c)};
    };
    auto same = [](const ColorTags& t, int m, int p, int tr, int range) { return t.matrix == m && t.primaries == p && t.transfer == tr && t.range == range; };
    CHECK(same(written(Tags(9, 9, 16)).first, 9, 9, 16, 1));  // TA's legacy path wrote matrix 1
    CHECK_FALSE(written(Tags(9, 9, 16)).second);
    CHECK(same(written(RawTags{2, 2, 16, 0, 0}).first, 9, 9, 16, 1));  // filled; range limited
    CHECK(written(RawTags{2, 2, 16, 0, 0}).second);
    CHECK(same(written(RawTags{2, 9, 18, 2, 0}).first, 9, 9, 18, 2));  // full range kept
    CHECK(same(written(RawTags{9, 9, 2, 1, 0}).first, 9, 9, 1, 1));  // BT.2020 primaries without a transfer: BT.709's curve
    CHECK(same(written(Tags(9, 9, 8)).first, 9, 9, 8, 1));  // a log curve: kept
    CHECK(same(written(Tags(9, 12, 16)).first, 9, 12, 16, 1));  // P3 PQ: its primaries
    CHECK(same(written(Tags(2, 9, 8)).first, 9, 9, 8, 1));          // a log curve without its matrix: BT.2020's
    CHECK(written(Tags(2, 9, 8)).second);
    CHECK(same(written(Tags(9, 2, 2)).first, 9, 9, 1, 1));          // wide by the matrix alone: BT.2020 assumed, BT.709's curve
    CHECK(same(written(Tags(9, 1, 2)).first, 9, 1, 1, 1));          // the BT.2020 matrix under BT.709 primaries: their curve
    CHECK(same(written(Tags(14, 9, 16)).first, 14, 9, 16, 1));      // ICtCp: kept as it is
    CHECK(same(written(RawTags{9, 9, 16, 0, 0}).first, 9, 9, 16, 1));  // the range unsaid: limited, and no tag filled
    CHECK_FALSE(written(RawTags{9, 9, 16, 0, 0}).second);
    CHECK_FALSE(written(Tags(14, 9, 16)).second);
    // mixed signalling (SDR frames over PQ codec parameters): the frames' tags as they are, nothing filled
    CHECK(same(written(Tags(9, 9, 16), Tags(1, 1, 1)).first, 1, 1, 1, 1));
    CHECK_FALSE(written(Tags(9, 9, 16), Tags(1, 1, 1)).second);
}

// TC-2 (TASK-0082): PQ under primaries the SDR reading does not convert (Display P3) is stopped as another gamut - the roles that would
// process it throw; its codes are read (the viewport, compare, export's HDR branch) and passthrough writes it with its records.
TEST_CASE("A plan stopped for another gamut throws from the processing roles, not from View MeasureDecode or Codes", "[hdr]") {
    VideoStreamInfo info;
    info.width = 1920;
    info.height = info.codedHeight = 1080;
    ColourLayers in;
    in.stream = in.container = Tags(9, 12, 16);
    in.containerRecords.cll = Cll{1000, 400};
    info.color = SourceColorOf(in, "420", "hevc");
    const ColorPlan p = ResolveColor(info);
    CHECK_FALSE(p.legacy);
    CHECK(p.process == ColourStop::OtherGamut);
    CHECK(p.all == ColourStop::None);
    CHECK(p.codes == ColourStop::None);  // its codes are read: export writes them under their primaries
    CHECK_THROWS_AS(p.Colour(), ColourUnsupported);
    CHECK_THROWS_AS(p.Guide(), ColourUnsupported);
    CHECK_THROWS_AS(p.ResultEncode(), ColourUnsupported);
    CHECK_THROWS_AS(p.EncodeTags(), ColourUnsupported);
    const ColorInfo codes{ColorMatrix::Bt2020, ColorRange::Limited};
    CHECK(p.View() == codes);
    CHECK(p.MeasureDecode() == codes);
    CHECK(p.Codes() == codes);
    CHECK(p.CodesPass() == PassColour{"pq", "smpte432"});
    CHECK(p.ColourToken().empty());
    CHECK(p.GuideToken().empty());
    CHECK_FALSE(p.FromHdr());
    CHECK_NOTHROW(RequireColour(p, ColourUse::Codes, "export: a.mkv"));
    CHECK_NOTHROW(RequireColour(p, ColourUse::Passthrough, "process: a.mkv"));
    CHECK_THROWS_AS(RequireColour(p, ColourUse::Process, "process: a.mkv"), ColourUnsupported);
    CHECK(p.PassthroughTags().matrix == 9);
    CHECK(p.PassthroughTags().primaries == 12);
    REQUIRE(p.PassthroughMeta().cll);
    CHECK(*p.PassthroughMeta().cll == Cll{1000, 400});
    try {
        (void)p.Colour();
        FAIL("Colour() of a P3 PQ plan did not throw");
    } catch (const ColourUnsupported& e) {
        CHECK(e.kind == ColourStop::OtherGamut);
        CHECK(e.cls == SourceClass::Pq);
        CHECK(std::string(e.what()).rfind("colour stages: HDR PQ under primaries smpte432 (", 0) == 0);
    }
    // the notes of plan level, scope source, of any class (an SDR base's Dolby Vision)
    ColourLayers sdr;
    sdr.stream = sdr.container = Tags(1, 1, 1);
    DoviConf d;
    d.profile = 8;
    d.blCompat = 2;
    sdr.dovi = d;
    info.color = SourceColorOf(sdr, "420", "hevc");
    const ColorPlan legacy = ResolveColor(info);
    CHECK(legacy.legacy);
    REQUIRE(legacy.notes.size() == 1);
    CHECK(legacy.notes[0].key == "source.dv_removed");
    CHECK(legacy.notes[0].scope == "source");
    CHECK(legacy.PassthroughMeta().Empty());
    // matrix 14: processing refused, passthrough allowed
    ColourLayers ictcp;
    ictcp.stream = ictcp.container = Tags(14, 9, 16);
    info.color = SourceColorOf(ictcp, "420", "hevc");
    const ColorPlan m = ResolveColor(info);
    CHECK(m.process == ColourStop::Matrix);
    CHECK(m.all == ColourStop::None);
    CHECK_NOTHROW(RequireColour(m, ColourUse::Passthrough, "x"));
    CHECK_THROWS_AS(RequireColour(m, ColourUse::Process, "x"), ColourUnsupported);
    // the words of a stop: another gamut keeps its HDR when passed through; a matrix stop of wide gamut SDR promises no HDR
    CHECK(p.why.find("passthrough (no stages) writes it as it is, with its HDR") != std::string::npos);
    ColourLayers wideCl;
    wideCl.stream = wideCl.container = Tags(10, 9, 1);
    info.color = SourceColorOf(wideCl, "420", "hevc");
    const ColorPlan cl = ResolveColor(info);
    CHECK(cl.process == ColourStop::Matrix);
    CHECK(cl.why.find("passthrough (no stages) writes it as it is") != std::string::npos);
    CHECK(cl.why.find("HDR") == std::string::npos);
    // wide gamut SDR is no stop now: its codes are processed under its tags; a stale record of an HDR master is not carried
    ColourLayers wide;
    wide.stream = wide.container = Tags(9, 9, 1);
    wide.containerRecords.cll = Cll{1000, 400};  // a stale record of an HDR master: not the SDR grade's
    info.color = SourceColorOf(wide, "420", "hevc");
    const ColorPlan w = ResolveColor(info);
    CHECK(w.PassthroughMeta().Empty());
    CHECK(w.process == ColourStop::None);
    CHECK(w.why.empty());
    CHECK(w.Colour() == ColorInfo{ColorMatrix::Bt2020, ColorRange::Limited});
}

// TC-2 (TASK-0082): the frames of a source processed by its class turning to another class stop the processing of a source off the
// legacy path at the first such frame (the decoder's ColorClassChange, made here by hand: no decoder); a legacy source keeps the warning
// of before. A change seen with no first frame looked at (index 0: AV1 on NVDEC) says the frames are of the other class from the first.
TEST_CASE("A class change stops processing of a non-legacy source only", "[hdr]") {
    VideoStreamInfo info;
    info.width = 1920;
    info.height = info.codedHeight = 1080;
    ColourLayers in;
    in.stream = in.container = Tags(9, 9, 16);
    info.color = SourceColorOf(in, "420", "hevc");
    const ColorPlan pq = ResolveColor(info);
    REQUIRE_FALSE(pq.legacy);
    ColorClassChange toSdr;
    toSdr.index = 6;
    toSdr.from = SourceClass::Pq;
    toSdr.to = SourceClass::Legacy;
    toSdr.tags = Tags(1, 1, 1);
    CHECK_NOTHROW(RequireOneColourClass(std::nullopt, pq, "upscale: a.mkv"));
    try {
        RequireOneColourClass(toSdr, pq, "upscale: a.mkv");
        FAIL("frames turning SDR did not stop the processing of a PQ source");
    } catch (const ColourClassChanged& e) {
        CHECK(e.change.index == 6);
        CHECK(e.change.to == SourceClass::Legacy);
        CHECK(std::string(e.what()) ==
              "upscale: a.mkv: frame 6 and on are SDR (matrix bt709, primaries bt709, transfer bt709, range tv), the source is processed as "
              "HDR PQ: cut the video at frame 6; passthrough (no stages) keeps both parts");
    }
    ColorClassChange first = toSdr;
    first.index = 0;
    CHECK(ClassChangeStopText(first) ==
          "the frames are SDR (matrix bt709, primaries bt709, transfer bt709, range tv) from the first one, the source is processed as HDR PQ "
          "by its tags - its colours would be wrong; passthrough (no stages) writes it as it is");
    CHECK_THROWS_AS(RequireOneColourClass(first, pq, "scenes: a.mkv"), ColourClassChanged);
    // a legacy source: the warning of before, no stop
    ColourLayers sdr;
    sdr.stream = sdr.container = Tags(1, 1, 1);
    info.color = SourceColorOf(sdr, "420", "hevc");
    const ColorPlan legacy = ResolveColor(info);
    REQUIRE(legacy.legacy);
    ColorClassChange toPq;
    toPq.index = 3;
    toPq.from = SourceClass::Legacy;
    toPq.to = SourceClass::Pq;
    toPq.tags = Tags(9, 9, 16);
    CHECK_NOTHROW(RequireOneColourClass(toPq, legacy, "upscale: a.mkv"));
}

// U20 (tc-plan §7.2, TASK-0082): the flow of a source off the SDR path reads its guide colour from the host frames - no GPU frame asked of
// the decoder (NVDEC's NV12 frames are the codes, not the SDR picture) and OFA opened for ABGR8 ("abgr": the spelling its config parses;
// its manifest says "abgr8"). Each half is checked on its own: with either one alone the manifest still says "abgr8" (OFA falls back to
// ABGR without GPU frames and ignores them when opened for ABGR), so a GPU test sees only both dropped. The SDR path is as before.
TEST_CASE("Flow of a non-legacy source opens OFA in ABGR8 and takes no GPU frames", "[hdr][flow]") {
    VideoStreamInfo info;
    info.width = 1920;
    info.height = info.codedHeight = 1080;
    auto planOf = [&](const RawTags& t) {
        ColourLayers in;
        in.stream = in.container = t;
        info.color = SourceColorOf(in, "420", "hevc");
        return ResolveColor(info);
    };
    // what the flow options hold after the fill: OFA's keys of the command or the project stay as they were
    auto applied = [](const ColorPlan& plan) {
        FlowStageOptions o;
        o.estimator.extra["perf_level"] = "medium";
        o.estimator.extra["grid"] = 2;
        ApplyGuideColour(o, plan);
        return o;
    };
    const nlohmann::json userKeys = {{"perf_level", "medium"}, {"grid", 2}};
    nlohmann::json abgrKeys = userKeys;
    abgrKeys["input"] = "abgr";

    const ColorPlan pq = planOf(Tags(9, 9, 16));
    REQUIRE_FALSE(pq.legacy);
    CHECK_FALSE(FlowTakesGpuFrames(pq, true));
    CHECK_FALSE(FlowTakesGpuFrames(pq, false));
    const FlowStageOptions pqFlow = applied(pq);
    CHECK(pqFlow.color == pq.Guide());
    CHECK(pqFlow.color.convert == Convert::HdrToSdr1);  // the SDR picture, not the PQ codes
    CHECK(pqFlow.estimator.extra == abgrKeys);

    // wide gamut: codes under its tags, no conversion - still off the SDR path (its own guide token): ABGR8 as well
    const ColorPlan wide = planOf(Tags(9, 9, 1));
    REQUIRE_FALSE(wide.legacy);
    CHECK_FALSE(FlowTakesGpuFrames(wide, true));
    const FlowStageOptions wideFlow = applied(wide);
    CHECK(wideFlow.color == (ColorInfo{ColorMatrix::Bt2020, ColorRange::Limited}));
    CHECK(wideFlow.estimator.extra == abgrKeys);

    // a stopped source (ICtCp): no guide colour at all
    const ColorPlan ictcp = planOf(Tags(14, 9, 16));
    REQUIRE(ictcp.process == ColourStop::Matrix);
    CHECK_FALSE(FlowTakesGpuFrames(ictcp, true));
    CHECK_THROWS_AS(applied(ictcp), ColourUnsupported);

    // SDR: NVDEC frames whenever the decoder hands them out, the decode matrix of before, OFA's input left to OFA (NV12)
    const ColorPlan sdr = planOf(Tags(1, 1, 1));
    REQUIRE(sdr.legacy);
    CHECK(FlowTakesGpuFrames(sdr, true));
    CHECK_FALSE(FlowTakesGpuFrames(sdr, false));
    const FlowStageOptions sdrFlow = applied(sdr);
    CHECK(sdrFlow.color == ColorInfoFromStream(info));
    CHECK(sdrFlow.estimator.extra == userKeys);
}

// U22 (tc-plan §7.2, TASK-0082): the notes of what processing does to a source off the SDR path (scope "convert"). Highlights above
// 1000 nits only of PQ (its EETF takes a peak of 1000 nits; HLG's OOTF peaks at 1000 - nothing is clipped, D25): above, not at, 1000 by
// MaxCLL or by the mastering display. 12 bits in half-float passes, the full range kept, NR's input curve not applied to SDR from HDR. An
// SDR source and a stopped one get none; wide gamut gets no SDR words.
TEST_CASE("Processing notes: above 1000 nits for PQ only, 12 bits, full range, SDR from HDR", "[hdr]") {
    VideoStreamInfo info;
    info.width = 1920;
    info.height = info.codedHeight = 1080;
    // the source of tags `t` and records, at `bits` bits; the notes' keys with NR's parameters `nr` (null: NR off)
    struct Source {
        RawTags tags;
        std::optional<Mdcv> mdcv;
        std::optional<Cll> cll;
        int bits = 10;
    };
    auto notesOf = [&](const Source& s, const nlohmann::json* nr = nullptr) {
        ColourLayers in;
        in.stream = in.container = s.tags;
        in.containerRecords.mdcv = s.mdcv;
        in.containerRecords.cll = s.cll;
        info.color = SourceColorOf(in, "420", "hevc");
        info.color.bitDepth = s.bits;
        return ProcessingNotes(ResolveColor(info), info.color, nr);
    };
    auto keys = [&](const Source& s, const nlohmann::json* nr = nullptr) {
        std::vector<std::string> k;
        for (const PlanNote& n : notesOf(s, nr)) {
            CHECK(n.scope == "convert");
            CHECK_FALSE(n.text.empty());
            k.push_back(n.key);
        }
        return k;
    };
    using Keys = std::vector<std::string>;
    // the mastering display of a 1000- and a 4000-nit grade (BT.2020, D65)
    auto mastering = [](int maxNits) {
        Mdcv m;
        const int xy[3][2] = {{35400, 14600}, {8500, 39850}, {6550, 2300}};
        for (int i = 0; i < 3; ++i)
            for (int j = 0; j < 2; ++j) m.primaries[i][j] = {xy[i][j], 50000};
        m.white[0] = {15635, 50000};
        m.white[1] = {16450, 50000};
        m.minLum = {1, 10000};
        m.maxLum = {maxNits * 10000, 10000};
        m.hasPrimaries = m.hasLuminance = true;
        return m;
    };
    const RawTags pq = Tags(9, 9, 16), hlg = Tags(9, 9, 18);

    // SDR from HDR: the result's words, exactly
    const std::vector<PlanNote> plain = notesOf({pq});
    REQUIRE(plain.size() == 1);
    CHECK(plain[0] == PlanNote{"convert.to_sdr", "note", "convert",
                               "the result is SDR BT.709 from HDR PQ (BT.2390 EETF, peak 1000 nits, white 203 nits), tagged bt709 with the source's range; "
                               "passthrough (no stages) keeps the HDR"});
    CHECK(keys({hlg}) == Keys{"convert.to_sdr"});
    CHECK(notesOf({hlg})[0].text.find("from HDR HLG (") != std::string::npos);

    // above 1000 nits: MaxCLL or the mastering display above 1000, never at it; PQ only
    CHECK(keys({pq, std::nullopt, Cll{1000, 400}}) == Keys{"convert.to_sdr"});
    CHECK(keys({pq, std::nullopt, Cll{1001, 400}}) == Keys{"convert.to_sdr", "convert.above_1000"});
    CHECK(keys({pq, std::nullopt, Cll{4000, 400}}) == Keys{"convert.to_sdr", "convert.above_1000"});
    CHECK(keys({pq, mastering(1000)}) == Keys{"convert.to_sdr"});
    CHECK(keys({pq, mastering(4000)}) == Keys{"convert.to_sdr", "convert.above_1000"});
    CHECK(keys({pq, mastering(1000), Cll{1000, 400}}) == Keys{"convert.to_sdr"});
    const std::vector<PlanNote> bright = notesOf({pq, mastering(4000), Cll{4000, 400}});
    REQUIRE(bright.size() == 2);
    CHECK(bright[1].level == "warning");  // a loss: the highlights go to white
    CHECK(bright[1].text ==
          "the source is brighter than 1000 nits (mastered up to 4000 nits, MaxCLL 4000): the SDR reading takes a peak of 1000 nits - brighter highlights "
          "are clipped to white");
    CHECK(keys({hlg, mastering(4000), Cll{4000, 400}}) == Keys{"convert.to_sdr"});  // HLG: its OOTF peaks at 1000 nits

    // 12 bits and more; the full range
    CHECK(keys({pq, std::nullopt, std::nullopt, 12}) == Keys{"convert.to_sdr", "convert.twelve_bit"});
    CHECK(notesOf({pq, std::nullopt, std::nullopt, 12})[1].text == "the source has 12 bits: passes (EXR half) keep about 11 bits");
    CHECK(keys({pq, std::nullopt, std::nullopt, 16}) == Keys{"convert.to_sdr", "convert.twelve_bit"});
    CHECK(keys({pq, std::nullopt, std::nullopt, 0}) == Keys{"convert.to_sdr"});  // the depth not known: no note
    CHECK(keys({Tags(9, 9, 16, 2)}) == Keys{"convert.to_sdr", "convert.full_range"});
    // processing keeps it; the tag is the file's (ProRes, MOV's nclc and AVI keep no range: encode.range_lost) - not claimed here
    CHECK(notesOf({Tags(9, 9, 16, 2)})[1].text == "the source is full range: processing keeps it (a codec or container that keeps no range is warned of)");

    // NR's input curve: not applied to SDR from HDR - said when another one than srgb was asked
    const nlohmann::json nrPq = {{"input_transfer", "pq"}}, nrSrgb = {{"input_transfer", "srgb"}}, nrDefault = nlohmann::json::object();
    CHECK(keys({pq}, &nrPq) == Keys{"convert.to_sdr", "convert.nr_curve_not_applied"});
    CHECK(notesOf({pq}, &nrPq)[1].text == "nr: the input transfer pq is not applied - its frames are SDR BT.709 from HDR already");
    CHECK(keys({pq}, &nrSrgb) == Keys{"convert.to_sdr"});
    CHECK(keys({pq}, &nrDefault) == Keys{"convert.to_sdr"});

    // wide gamut and log: their codes, no SDR words, no NR note; 12 bits and the full range all the same
    CHECK(keys({Tags(9, 9, 1, 2), std::nullopt, std::nullopt, 12}, &nrPq) == Keys{"convert.twelve_bit", "convert.full_range"});
    CHECK(keys({Tags(9, 9, 9)}, &nrPq).empty());
    // an SDR source (the legacy path) and a stopped one (P3 PQ, ICtCp): nothing
    CHECK(keys({Tags(1, 1, 1, 2), std::nullopt, std::nullopt, 12}, &nrPq).empty());
    CHECK(keys({Tags(9, 12, 16), mastering(4000), Cll{4000, 400}, 12}, &nrPq).empty());
    CHECK(keys({Tags(14, 9, 16, 2)}).empty());
}
