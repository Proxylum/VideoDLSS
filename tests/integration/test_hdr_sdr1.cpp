// TASK-0082 (HDR step TC-2): an HDR source processed as SDR BT.709 from HDR (the token sdr1) - Output/hdr-design/tc-plan.md §7.2. First the
// helpers its tests build their sources from and read their results with (TestClips.h; the reference light: HdrReference.h): exact codes
// in, the same codes out, the tags and records as given - before any test reads the product's numbers off them. CPU cases on FFV1 / ProRes.
// Then the colour stages (upscale, nr, fg) on WARP: their passes and previews, what colour pass they read, NR's input curve, the colour
// token the fg child checks.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <nlohmann/json.hpp>

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include "HdrReference.h"
#include "TestClips.h"
#include "gpu/D3D12Device.h"
#include "io/VideoDecoder.h"
#include "passes/Manifest.h"
#include "passes/PassSequence.h"
#include "pipeline/SettingsNote.h"
#include "stages/fg/FgStage.h"
#include "stages/nr/NrStage.h"
#include "util/Error.h"
#include "util/Subprocess.h"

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

// The CLI with its log (stdout and stderr) in a file: what a refusal said. Arguments without quotes of their own (cmd.exe).
struct CliRun {
    int code = 0;
    std::string out;
};
CliRun RunAll(const std::vector<std::string>& args, const std::filesystem::path& log) {
    std::string cmd = "\"\"" DLSSVID_CLI_PATH "\"";
    for (const auto& a : args) cmd += " \"" + a + "\"";
    cmd += " > \"" + log.string() + "\" 2>&1\"";
    CliRun r;
    r.code = std::system(cmd.c_str());
    std::ifstream in(log, std::ios::binary);
    r.out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return r;
}
// The CLI through Subprocess (any argument, JSON too); its exit code
uint32_t RunCli(std::vector<std::string> args) {
    args.insert(args.begin(), DLSSVID_CLI_PATH);
    return Subprocess::Run(args);
}

nlohmann::json ReadJson(const std::filesystem::path& p) {
    std::ifstream f(p);
    return nlohmann::json::parse(f);
}

// 2020 red (294/387/960) and the 203-nit grey (573) of the TC-2 tests, 10-bit narrow range
constexpr YuvCodes kGrey573{573, 512, 512};
constexpr YuvCodes kRed2020{294, 387, 960};

// codes within `tol` of each other, each of Y', Cb and Cr
bool Near(const YuvCodes& a, const YuvCodes& b, int tol) {
    return std::abs(a.y - b.y) <= tol && std::abs(a.cb - b.cb) <= tol && std::abs(a.cr - b.cr) <= tol;
}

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

// I15 (tc-plan §7.2, §15.7-§15.8): a colour stage's preview of a PQ source is the result's SDR BT.709 - put to Y'CbCr by BT.709 and tagged
// 1/1/1 (an SDR source's preview keeps the decode matrix untagged: I2) - and its pass says the colour it holds and the colour token of its
// label. 2020 red 294/387/960 is V' (1, 0.31354, 0.26534) after G1, in 8 bits 115.87 / 104.98 / 205.38.
TEST_CASE("upscale, nr and fg --video of a PQ clip: tags 1/1/1, red by BT.709", "[integration][hdr][sdr1]") {
    const auto dir = Dir("previews");
    // the 203-nit grey with a stripe of 2020 red over the right half
    const auto clip = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {CodePatch{32, 0, 32, 48, kRed2020}}});
    struct Cmd {
        const char* stage;
        std::vector<std::string> extra;
        const char* pass;
        uint32_t scale;
    };
    const std::vector<Cmd> cmds = {{"upscale", {"--backend", "bicubic"}, "color_sr", 2},
                                   {"nr", {"--backend", "stub", "--intensity", "0"}, "color_nr", 1},
                                   {"fg", {"--backend", "blend", "--multiplier", "2"}, "color_fg", 1}};
    for (const Cmd& c : cmds) {
        INFO(c.stage);
        const auto passes = dir / (std::string(c.stage) + "_passes");
        const auto video = dir / (std::string(c.stage) + ".mkv");
        std::vector<std::string> args{c.stage, "-i", clip.string(), "-o", passes.string(), "--warp", "--video", video.string(), "--codec", "ffv1"};
        args.insert(args.end(), c.extra.begin(), c.extra.end());
        const CliRun r = RunAll(args, dir / (std::string(c.stage) + ".log"));
        INFO(r.out);
        REQUIRE(r.code == 0);
        const std::vector<RawTags> tags = FrameColors(video);
        REQUIRE(tags.size() == 1);
        CHECK(tags[0] == Tags(1, 1, 1, 1));
        for (const int64_t frame : {0, 1}) {
            INFO("frame " << frame);
            const YuvSample red = SampleAt(video, frame, 48 * c.scale, 24 * c.scale);
            CHECK(red.bitDepth == 8);
            INFO("red " << red.codes);
            CHECK(Near(red.codes, YuvCodes{116, 105, 205}, 1));  // BT.709; BT.2020's matrix gives 124 / 101 / 205
            const YuvSample grey = SampleAt(video, frame, 8 * c.scale, 24 * c.scale);
            INFO("grey " << grey.codes);
            CHECK(Near(grey.codes, YuvCodes{214, 128, 128}, 1));  // V' 0.90390
        }
        // the pass: SDR BT.709, labelled with the colour token of the source's reading
        const Manifest m = Manifest::Load(passes / c.pass);
        CHECK(m.colorspace == "srgb");
        CHECK(m.primaries == "bt709");
        CHECK(m.sourceFormat == "yuv420p10+c.pq.sdr1");
    }
}

// I12 (tc-plan §7.2): NR and FG read a colour pass of their source's colour only - exported PQ codes and a pass made before HDR was read
// (no primaries) are refused before any frame, naming the pass and what to do; an SDR source's pair reads as before.
TEST_CASE("NR and FG refuse a colour pass of another domain with what to recompute", "[integration][hdr][sdr1]") {
    const auto dir = Dir("pass_domain");
    const auto pq = PqFfv1(dir, "pq.mkv");
    const auto sdr = WriteClip(dir / "sdr.mkv", Small("ffv1", "yuv420p"));
    D3D12Device dev({true, false});
    auto pass = [&](const char* folder, PassKind kind, const char* colorspace, const char* primaries) {
        ColourPassSpec s;
        s.kind = kind;
        s.colorspace = colorspace;
        s.primaries = primaries;
        return WriteColourPass(dir / folder / std::string(ToString(kind)), s);
    };
    // what export writes of a PQ source (its codes), what a stage of this build writes of it (SDR BT.709), a pass of before
    const auto srCodes = pass("codes", PassKind::ColorSr, "pq", "bt2020");
    const auto srSdr1 = pass("sdr1", PassKind::ColorSr, "srgb", "bt709");
    const auto srBefore = pass("before", PassKind::ColorSr, "srgb", "");
    const auto nrCodes = pass("codes", PassKind::ColorNr, "pq", "bt2020");
    const auto nrSdr1 = pass("sdr1", PassKind::ColorNr, "srgb", "bt709");
    const auto nrBefore = pass("before", PassKind::ColorNr, "srgb", "");
    // "" when the stage ran, else its error
    auto nr = [&](const std::filesystem::path& clip, const std::filesystem::path& colorDir, const char* out) {
        NrStageOptions o;
        o.backend = "stub";
        o.intensity = 0.f;
        o.colorDir = colorDir;
        o.outputDir = dir / out;
        VideoDecoder dec(clip);
        try {
            RunNr(dec, dev, o);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };
    auto fg = [&](const std::filesystem::path& clip, const std::filesystem::path& colorDir, const char* out) {
        FgStageOptions o;
        o.backend = "blend";
        o.colorDir = colorDir;
        o.outputDir = dir / out;
        VideoDecoder dec(clip);
        try {
            RunFg(dec, dev, o);
        } catch (const std::exception& e) {
            return std::string(e.what());
        }
        return std::string();
    };

    // PQ: the codes and a pass of before are refused, with nothing written
    CHECK(nr(pq, srCodes, "nr_codes") == "nr: color_sr holds pq / bt2020 colour, this source reads as srgb / bt709 - recompute it");
    CHECK(nr(pq, srBefore, "nr_before") == "nr: color_sr was made before HDR and wide-gamut sources were read - recompute it");
    CHECK(fg(pq, nrCodes, "fg_codes") == "fg: color_nr holds pq / bt2020 colour, this source reads as srgb / bt709 - recompute it");
    CHECK(fg(pq, nrBefore, "fg_before") == "fg: color_nr was made before HDR and wide-gamut sources were read - recompute it");
    CHECK(fg(pq, srCodes, "fg_sr_codes") == "fg: color_sr holds pq / bt2020 colour, this source reads as srgb / bt709 - recompute it");
    for (const char* out : {"nr_codes", "nr_before", "fg_codes", "fg_before", "fg_sr_codes"}) {
        INFO(out);
        CHECK_FALSE(std::filesystem::exists(dir / out));
    }
    // PQ: SDR BT.709 from HDR is read, and passed on
    CHECK(nr(pq, srSdr1, "nr_sdr1") == "");
    CHECK(Manifest::Load(dir / "nr_sdr1" / "color_nr").primaries == "bt709");
    CHECK(fg(pq, nrSdr1, "fg_sdr1") == "");
    CHECK(Manifest::Load(dir / "fg_sdr1" / "color_fg").primaries == "bt709");
    // an SDR source: its pair as before; a pass of a source that is not SDR is refused
    CHECK(nr(sdr, srBefore, "sdr_nr") == "");
    CHECK(fg(sdr, nrBefore, "sdr_fg") == "");
    const nlohmann::json legacy = Manifest::Load(dir / "sdr_fg" / "color_fg").ToJson();
    CHECK(legacy["colorspace"] == "srgb");
    CHECK_FALSE(legacy.contains("primaries"));
    CHECK_FALSE(legacy["source"].contains("format"));
    CHECK(nr(sdr, srSdr1, "sdr_nr_sdr1") == "nr: color_sr holds srgb / bt709 colour of a source that is not SDR, this source reads as SDR - recompute it");
    CHECK(fg(sdr, nrCodes, "sdr_fg_codes") == "fg: color_nr holds pq / bt2020 colour of a source that is not SDR, this source reads as SDR - recompute it");
}

// I16 (tc-plan §7.2): asked for the PQ input curve, NR on a PQ source takes the SDR BT.709 it is given as SDR - the curve would bend the
// 203-nit grey (V' 0.9039) to white - and says so: the manifest names what was applied and what was asked, the settings note both. The
// plan's note (convert.nr_curve_not_applied) comes with the processing notes (tc-plan §4.1; plan step 6, I23).
TEST_CASE("NR with input transfer PQ on a PQ clip applies no curve and says so in manifest, note and plan", "[integration][hdr][sdr1]") {
    const auto dir = Dir("nr_pq");
    const auto clip = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    const auto passes = dir / "passes";
    const CliRun r = RunAll({"process", "-i", clip.string(), "-o", (dir / "out.mkv").string(), "--passes", passes.string(), "--warp", "--stages", "nr", "--param",
                             "nr.backend=stub", "--param", "nr.intensity=0", "--param", "nr.input_transfer=pq", "--codec", "ffv1"},
                            dir / "run.log");
    INFO(r.out);
    REQUIRE(r.code == 0);
    const nlohmann::json j = ReadJson(passes / "color_nr" / Manifest::kFileName);
    CHECK(j["stage_params"]["tonemap"].dump() ==
          R"({"curve":"passthrough","exposure_ev":0.0,"input_transfer":"srgb","input_transfer_asked":"pq","input_transfer_note":"not applied: HDR source"})");
    CHECK_FALSE(j["stage_params"].contains("input_transfer_asked"));
    CHECK(j["colorspace"] == "srgb");
    CHECK(j["primaries"] == "bt709");
    const std::string note = BuildSettingsNote(passes, "color_nr");
    REQUIRE(note.find(" | ") != std::string::npos);
    CHECK(note.substr(note.find(" | ")) == " | nr: stub (no model) intensity=0 input_transfer=srgb (pq not applied: HDR source)");
    const PassReader rd = PassReader::Open(passes / "color_nr");
    for (const int64_t i : {int64_t{0}, rd.Man().lastFrame}) {
        const PassImage f = rd.ReadFrame(i);
        for (size_t ch = 0; ch < 3; ++ch) {
            INFO("frame " << i << " channel " << ch);
            CHECK(f.Get(20, 20, ch) == Catch::Approx(0.9039).margin(2e-3));
        }
    }
}

// I33 (tc-plan §7.2, D24): `process` stamps color_fg with its label while the fg child reads the frames' colour by its own first look -
// the child refuses a colour token of the label its reading does not give (an absent label is an SDR one), before it reads a frame.
TEST_CASE("fg --as-stage refuses a planned colour token its own reading does not give", "[integration][hdr][sdr1][cli][fg]") {
    const auto dir = Dir("fg_as_stage");
    const auto pq = PqFfv1(dir, "pq.mkv");
    const auto sdr = WriteClip(dir / "sdr.mkv", Small("ffv1", "yuv420p10le"));
    // a refusal: its text (the backend is never reached)
    auto refused = [&](const std::filesystem::path& clip, const char* out, std::vector<std::string> label) {
        std::vector<std::string> args{"fg", "--as-stage", "--warp", "-i", clip.string(), "-o", (dir / out).string(), "--no-auto"};
        args.insert(args.end(), label.begin(), label.end());
        const CliRun r = RunAll(args, dir / (std::string(out) + ".log"));
        CHECK(r.code != 0);
        CHECK_FALSE(std::filesystem::exists(dir / out / "color_fg"));
        return r.out;
    };
    CHECK_THAT(refused(pq, "pq_untokened", {"--source-format", "yuv420p10"}),
               ContainsSubstring("fg: the source's colour reads otherwise here (c.pq.sdr1) than in the plan (no colour token): run again"));
    CHECK_THAT(refused(pq, "pq_unlabelled", {}), ContainsSubstring("reads otherwise here (c.pq.sdr1) than in the plan (no colour token)"));
    CHECK_THAT(refused(pq, "pq_hlg", {"--source-format", "yuv420p10+c.hlg.sdr1"}),
               ContainsSubstring("reads otherwise here (c.pq.sdr1) than in the plan (c.hlg.sdr1)"));
    CHECK_THAT(refused(sdr, "sdr_pq", {"--source-format", "yuv420p10+c.pq.sdr1"}),
               ContainsSubstring("fg: the source's colour reads otherwise here (no colour token) than in the plan (c.pq.sdr1): run again"));

    // the token of its own reading: it runs (blend), color_fg is SDR BT.709 under its own label
    CHECK(RunCli({"fg", "--as-stage", "--warp", "-i", pq.string(), "-o", (dir / "pq_ok").string(), "--no-auto", "--params-json", R"({"backend":"blend"})",
                  "--source-format", "yuv420p10+c.pq.sdr1"}) == 0);
    const Manifest m = Manifest::Load(dir / "pq_ok" / "color_fg");
    CHECK(m.primaries == "bt709");
    CHECK(m.sourceFormat == "yuv420p10+c.pq.sdr1");
    CHECK(RunCli({"fg", "--as-stage", "--warp", "-i", sdr.string(), "-o", (dir / "sdr_ok").string(), "--no-auto", "--params-json", R"({"backend":"blend"})",
                  "--source-format", "yuv420p10"}) == 0);
    CHECK(Manifest::Load(dir / "sdr_ok" / "color_fg").sourceFormat.empty());
}
