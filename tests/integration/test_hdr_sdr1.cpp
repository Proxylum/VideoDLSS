// TASK-0082 (HDR step TC-2): an HDR source processed as SDR BT.709 from HDR (the token sdr1) - Output/hdr-design/tc-plan.md §7.2. First the
// helpers its tests build their sources from and read their results with (TestClips.h; the reference light: HdrReference.h): exact codes
// in, the same codes out, the tags and records as given - before any test reads the product's numbers off them. CPU cases on FFV1 / ProRes.
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cmath>
#include <filesystem>
#include <string>
#include <vector>

#include "HdrReference.h"
#include "TestClips.h"
#include "passes/Manifest.h"
#include "passes/PassSequence.h"
#include "util/Error.h"

using namespace dlssvid;
using namespace dlssvid::test;
using Catch::Matchers::ContainsSubstring;

namespace {

std::filesystem::path Dir(const char* name) {
    const auto d = TempDir() / "hdr_sdr1" / name;
    std::filesystem::remove_all(d);
    std::filesystem::create_directories(d);
    return d;
}

// a code of 10 bits at another depth (the same level: narrow range scales by the power of two)
int At(int code10, int bits) { return bits >= 10 ? code10 << (bits - 10) : code10 >> (10 - bits); }

}  // namespace

TEST_CASE("Flat clips keep their exact codes in FFV1 at 8 10 and 12 bits in 4:2:0 4:2:2 and 4:4:4 under the tags and records given",
          "[integration][hdr][testclips]") {
    const auto dir = Dir("flat_ffv1");
    REQUIRE(hdrref::PqCode(203) == 573);  // the grey of the TC-2 tests: 203 nits written as 10-bit PQ
    ClipHdr hdr;
    hdr.mastering = Mastering(4000);
    hdr.light = Cll{4000, 400};
    struct Case {
        const char* pixFmt;
        int bits;
    };
    for (const Case c : {Case{"yuv420p", 8}, Case{"yuv420p10le", 10}, Case{"yuv422p10le", 10}, Case{"yuv420p12le", 12}, Case{"yuv444p12le", 12}}) {
        INFO(c.pixFmt);
        ClipSpec spec = PqFfv1Spec(hdr);
        spec.pixFmt = c.pixFmt;
        spec.containerColor = Tags(9, 9, 16, 1);
        // grey 573 with a stripe of BT.2020 red (294/387/960) over the right half and a 2x2 dot of white on it
        const YuvCodes grey{At(573, c.bits), At(512, c.bits), At(512, c.bits)};
        const YuvCodes red{At(294, c.bits), At(387, c.bits), At(960, c.bits)};
        const YuvCodes white{At(940, c.bits), At(512, c.bits), At(512, c.bits)};
        const FlatPicture picture{grey, {CodePatch{32, 0, 32, 48, red}, CodePatch{40, 10, 2, 2, white}}};
        const auto clip = WriteFlatClip(dir / (std::string(c.pixFmt) + ".mkv"), spec, picture);
        for (const int64_t frame : {0, 3}) {
            INFO("frame " << frame);
            CHECK(SampleAt(clip, frame, 0, 0).codes == grey);
            CHECK(SampleAt(clip, frame, 31, 47).codes == grey);  // the last pixel before the stripe
            CHECK(SampleAt(clip, frame, 32, 0).codes == red);
            CHECK(SampleAt(clip, frame, 63, 47).codes == red);
            CHECK(SampleAt(clip, frame, 41, 11).codes == white);
            CHECK(SampleAt(clip, frame, 42, 11).codes == red);
        }
        const YuvSample s = SampleAt(clip, 1, 10, 10);
        CHECK(s.bitDepth == c.bits);
        CHECK(s.pixelFormat == c.pixFmt);
        CHECK(s.width == 64);
        CHECK(s.height == 48);
        CHECK(s.tags.matrix == 9);
        CHECK(s.tags.primaries == 9);
        CHECK(s.tags.trc == 16);
        CHECK(s.tags.range == 1);
        // the product's decoder reads the same codes
        const std::vector<CpuFrame> frames = DecodeAll(clip);
        REQUIRE(frames.size() == 4);
        CHECK(CodesAt(frames[2], 10, 10) == grey);
        CHECK(CodesAt(frames[2], 50, 30) == red);
        CHECK(CodesAt(frames[2], 40, 11) == white);
        // the records: Matroska stores the luminance as a float
        const StreamSummary sum = Summarize(clip);
        CHECK(sum.container == Tags(9, 9, 16, 1));
        REQUIRE(sum.hdr.mdcv);
        CHECK(std::fabs(sum.hdr.mdcv->maxLum.Value() - 4000.0) < 1e-3);
        REQUIRE(sum.hdr.cll);
        CHECK(sum.hdr.cll->maxCll == 4000);
        CHECK(sum.hdr.cll->maxFall == 400);
    }

    // frame i's own picture: three greys cut one after the other
    ClipSpec cuts = PqFfv1Spec();
    const auto cut = WriteFlatClipWith(dir / "cuts.mkv", cuts, [](int64_t i) { return FlatPicture{{i < 2 ? 450 : 855, 512, 512}, {}}; });
    CHECK(SampleAt(cut, 1, 20, 20).codes == YuvCodes{450, 512, 512});
    CHECK(SampleAt(cut, 2, 20, 20).codes == YuvCodes{855, 512, 512});
    CHECK(SampleAt(cut, 2, 20, 20).tags == Tags(9, 9, 16, 1));  // PqFfv1Spec's tags, limited range by default, no container's of its own

    // a test's mistakes throw instead of writing another picture
    const FrameDesc d420 = FrameDescFor(PqFfv1Spec());
    CHECK_THROWS_WITH(FlatFrame(0, d420, FlatPicture{{1024, 512, 512}, {}}), ContainsSubstring("does not fit 10 bits"));
    CHECK_THROWS_WITH(FlatFrame(0, d420, FlatPicture{{573, 512, 512}, {CodePatch{31, 0, 2, 2, {}}}}), ContainsSubstring("chroma grid"));
    CHECK_THROWS_WITH(FlatFrame(0, d420, FlatPicture{{573, 512, 512}, {CodePatch{0, 0, 2, 3, {}}}}), ContainsSubstring("chroma grid"));
    CHECK_THROWS_WITH(FlatFrame(0, d420, FlatPicture{{573, 512, 512}, {CodePatch{62, 0, 4, 2, {}}}}), ContainsSubstring("off the 64x48"));
    FrameDesc d444 = d420;
    d444.format = PixelFormat::Yuv444p16;
    CHECK(CodesAt(FlatFrame(0, d444, FlatPicture{{573, 512, 512}, {CodePatch{31, 0, 1, 1, {600, 500, 700}}}}), 31, 0) == YuvCodes{600, 500, 700});
    CHECK_THROWS_WITH(SampleAt(dir / "cuts.mkv", 4, 0, 0), ContainsSubstring("has 4 frames"));
    CHECK_THROWS_WITH(SampleAt(dir / "cuts.mkv", 0, 64, 0), ContainsSubstring("off the 64x48 frame"));
}

TEST_CASE("Flat ProRes keeps the codes of whole blocks under its colr and the frame headers said frame by frame", "[integration][hdr][testclips]") {
    const auto dir = Dir("flat_prores");
    // the HLG clip of TB: colr 9/9/14, the frame headers HLG - here only the first two, then BT.709
    ClipSpec spec = HlgProResSpec();
    spec.frameColor = [](int64_t i) { return i < 2 ? Tags(9, 9, 18) : Tags(1, 1, 1); };
    REQUIRE(hdrref::HlgCode(0.75) == 721);
    const YuvCodes grey{721, 512, 512}, red{294, 387, 960};
    const auto clip = WriteFlatClip(dir / "hlg.mov", spec, FlatPicture{grey, {CodePatch{32, 0, 32, 48, red}}});
    for (const int64_t frame : {0, 3}) {
        INFO("frame " << frame);
        // inside an 8x8 block of one code (ProRes codes 8x8 blocks; 4:2:2 chroma blocks are 16 luma pixels wide)
        CHECK(SampleAt(clip, frame, 4, 4).codes == grey);
        CHECK(SampleAt(clip, frame, 12, 40).codes == grey);
        CHECK(SampleAt(clip, frame, 36, 4).codes == red);
        CHECK(SampleAt(clip, frame, 60, 44).codes == red);
    }
    const YuvSample hlg = SampleAt(clip, 1, 4, 4), sdr = SampleAt(clip, 2, 4, 4);
    CHECK(hlg.pixelFormat == "yuv422p10le");
    CHECK(hlg.tags.trc == 18);
    CHECK(hlg.tags.primaries == 9);
    CHECK(sdr.tags.trc == 1);
    CHECK(sdr.tags.matrix == 1);
    const StreamSummary sum = Summarize(clip);
    CHECK(sum.container.trc == 14);  // colr: what the encoder's context said
    REQUIRE(sum.hdr.mdcv);
    CHECK(*sum.hdr.mdcv == Mastering1000());  // mdcv keeps MP4 / MOV's units exactly
    CHECK(sum.hdr.mdcv->maxLum == Ratio{10000000, 10000});
    CHECK(Mastering(4000).maxLum == Ratio{40000000, 10000});
}

TEST_CASE("A colour pass written for a test says the colour and label it was given; an SDR one keeps the legacy manifest",
          "[integration][hdr][testclips]") {
    const auto dir = Dir("colour_pass");
    ColourPassSpec pq;
    pq.frames = 2;
    pq.colorspace = "pq";
    pq.primaries = "bt2020";
    pq.sourceFormat = "yuv420p10+c.pq.sdr1";
    pq.r = 0.25f;
    pq.g = 0.5f;
    pq.b = 0.75f;
    WriteColourPass(dir / "pq", pq);
    const Manifest m = Manifest::Load(dir / "pq");
    CHECK(m.pass == "color_sr");
    CHECK(m.width == 64);
    CHECK(m.height == 48);
    CHECK(m.frameCount == 2);
    CHECK(m.colorspace == "pq");
    CHECK(m.primaries == "bt2020");
    CHECK(m.sourceFormat == "yuv420p10+c.pq.sdr1");
    CHECK(PassColourMismatch(m, PassColour{"pq", "bt2020"}, "color_sr").empty());
    CHECK_THAT(PassColourMismatch(m, PassColour{}, "color_sr"), ContainsSubstring("holds pq / bt2020 colour of a source that is not SDR"));
    CHECK_THAT(PassColourMismatch(m, PassColour{"srgb", "bt709"}, "color_sr"), ContainsSubstring("this source reads as srgb / bt709"));
    const PassImage f = PassReader::Open(dir / "pq").ReadFrame(1);
    CHECK(f.Get(0, 0, 0) == 0.25f);  // F16 holds these exactly
    CHECK(f.Get(63, 47, 1) == 0.5f);
    CHECK(f.Get(10, 20, 2) == 0.75f);

    // an SDR source's pass (the defaults): srgb, neither primaries nor a label written - the legacy reading takes it
    WriteColourPass(dir / "sdr", ColourPassSpec{});
    const nlohmann::json j = Manifest::Load(dir / "sdr").ToJson();
    CHECK(j["colorspace"] == "srgb");
    CHECK_FALSE(j.contains("primaries"));
    CHECK_FALSE(j["source"].contains("format"));
    CHECK(PassColourMismatch(Manifest::Load(dir / "sdr"), PassColour{}, "color_sr").empty());
    CHECK_THAT(PassColourMismatch(Manifest::Load(dir / "sdr"), PassColour{"srgb", "bt709"}, "color_sr"), ContainsSubstring("was made before HDR"));

    // another kind and file format: a 16-bit PNG color_nr, its samples full range
    ColourPassSpec nr;
    nr.kind = PassKind::ColorNr;
    nr.format = FileFormat::Png;
    nr.width = 32;
    nr.height = 16;
    nr.frames = 1;
    nr.colorspace = "hlg";
    nr.primaries = "bt709";
    WriteColourPass(dir / "nr", nr);
    const Manifest mn = Manifest::Load(dir / "nr");
    CHECK(mn.pass == "color_nr");
    CHECK(mn.format == FileFormat::Png);
    CHECK(mn.pixelType == PixelType::U16);
    CHECK(PassReader::Open(dir / "nr").ReadFrame(0).Get(5, 5, 0) == 32768.0f);  // 0.5 of 65535, rounded
    ColourPassSpec depth;
    depth.kind = PassKind::DepthRaw;
    CHECK_THROWS_WITH(WriteColourPass(dir / "depth", depth), ContainsSubstring("no colour pass"));
}
