// TASK-0082 (HDR step TC-2): an HDR source processed as SDR BT.709 from HDR (the token sdr1) - Output/hdr-design/tc-plan.md §7.2. First the
// helpers its tests build their sources from and read their results with (TestClips.h; the reference light: HdrReference.h): exact codes
// in, the same codes out, the tags and records as given - before any test reads the product's numbers off them. CPU cases on FFV1 / ProRes.
// Then the colour stages (upscale, nr, fg) on WARP: their passes and previews, what colour pass they read, NR's input curve, the colour
// token the fg child checks. Then the guides (depth, flow, scenes): the SDR picture they read, the labels of the standalone commands and
// of `dlssvid scenes` that `process` reuses, the stop at a frame of another class. Then `process` itself: the result's colour and its
// check back, the labels it reuses and retires passes by, the encode's refusals, the notes of what processing does, the result's colour
// its plan says (TC-3: `colour:` of --plan), the inputs of a stage off, the containers without colour tags. Last `export` and `compare`: an HDR source's codes as they are, SDR from HDR when asked,
// a pass folder as it holds, the domain each side of a comparison is read in.
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "HdrReference.h"
#include "TestClips.h"
#include "convert/ColorConvert.h"
#include "convert/ColorPlan.h"
#include "convert/SceneCut.h"
#include "gpu/D3D12Device.h"
#include "io/ResultFile.h"
#include "io/VideoDecoder.h"
#include "io/VideoEncoder.h"
#include "passes/Manifest.h"
#include "passes/PassImage.h"
#include "passes/PassSequence.h"
#include "passes/ScenesPass.h"
#include "pipeline/PassFingerprint.h"
#include "pipeline/PassVersions.h"
#include "pipeline/ProcessRunner.h"
#include "pipeline/SettingsNote.h"
#include "stages/depth/DepthStage.h"
#include "stages/fg/FgStage.h"
#include "stages/flow/FlowStage.h"
#include "stages/nr/NrStage.h"
#include "stages/scenes/ScenesStage.h"
#include "util/Error.h"
#include "util/Sha256.h"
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

// I10 / I11: PQ greys (10-bit narrow range, Cb = Cr = 512) cut at frames 2, 4 and 6. The cut at 2 (50 -> 203 nits) is small in the codes
// and large in the SDR picture; the other two are cuts in both; every other step is small in both - each score clear of 0.24 (the
// thumbnail's grey table maps Y' alone: its scores are the SDR render's on greys only, tc-plan R7)
constexpr int kPqCutLevels[] = {450, 460, 573, 580, 200, 200, 723, 715};
const std::vector<int64_t> kPqCuts = {2, 4, 6};
std::filesystem::path PqCutsClip(const std::filesystem::path& path, DisplayOrientation turn = {}) {
    ClipSpec spec = PqFfv1Spec();
    spec.frames = static_cast<int>(std::size(kPqCutLevels));
    spec.orientation = turn;
    return WriteFlatClipWith(path, spec, [](int64_t i) { return FlatPicture{YuvCodes{kPqCutLevels[i], 512, 512}, {}}; });
}

// `process` over `root` with only the stages `on`: the test backends (depth / flow stub, upscale bicubic), WARP, FFV1
ProcessOptions OnlyStages(const std::filesystem::path& clip, const std::filesystem::path& root, const std::vector<std::string>& on) {
    ProcessOptions o;
    o.input = clip;
    o.output = root.parent_path() / (root.filename().string() + ".mkv");
    o.passesRoot = root;
    o.stages = DefaultProcessStages();
    for (const char* spec : {"depth.backend=stub", "flow.backend=stub", "upscale.backend=bicubic"}) ApplyParamSpec(o.stages, spec);
    for (auto& st : o.stages) st.enabled = std::find(on.begin(), on.end(), st.name) != on.end();
    o.codec = "ffv1";
    o.warp = true;
    return o;
}

const StageDecision& Decision(const ProcessPlan& p, const std::string& name) {
    for (const auto& d : p.stages)
        if (d.name == name) return d;
    throw std::runtime_error("no decision for " + name);
}

const ProcessStageReport& Report(const ProcessResult& r, const std::string& name) {
    for (const auto& st : r.stages)
        if (st.name == name) return st;
    throw std::runtime_error("no report for " + name);
}

// a plan's note of `key` (nullptr: none)
const PlanNote* NoteOf(const std::vector<PlanNote>& notes, const std::string& key) {
    for (const PlanNote& n : notes)
        if (n.key == key) return &n;
    return nullptr;
}
bool HasKey(const std::vector<PlanNote>& notes, const std::string& key) { return NoteOf(notes, key) != nullptr; }
// any note of scope "convert" (what processing does)
bool HasConvert(const std::vector<PlanNote>& notes) {
    return std::any_of(notes.begin(), notes.end(), [](const PlanNote& n) { return n.key.rfind("convert.", 0) == 0; });
}
bool Has(const std::vector<std::string>& v, const std::string& part) {
    return std::any_of(v.begin(), v.end(), [&](const std::string& s) { return s.find(part) != std::string::npos; });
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

// Review r4 of TC-2: a colour stage's preview of wide gamut (9/9/1) or a log curve (9/9/9) is the result's codes under its tags - tagged
// as the result would be (WrittenTags: the source's, limited range), put back to Y'CbCr by BT.2020 as they were read (a flat frame keeps
// its codes, at 8 bits within a code) - and its pass holds the colour of the reading (srgb / log, BT.2020) under its colour token. Untagged,
// players would read BT.2020 codes as SDR BT.709 / BT.601.
TEST_CASE("upscale, nr and fg --video of wide gamut and log: the source's tags, its codes by BT.2020", "[integration][hdr][sdr1][cli]") {
    const auto dir = Dir("previews_codes");
    struct Clip {
        const char* name;
        RawTags tags;
        const char* colorspace;
        const char* label;
    };
    const YuvCodes codes{600, 400, 700};
    struct Cmd {
        const char* stage;
        std::vector<std::string> extra;
        const char* pass;
        uint32_t scale;
    };
    const std::vector<Cmd> cmds = {{"upscale", {"--backend", "bicubic"}, "color_sr", 2},
                                   {"nr", {"--backend", "stub", "--intensity", "0"}, "color_nr", 1},
                                   {"fg", {"--backend", "blend", "--multiplier", "2"}, "color_fg", 1}};
    for (const Clip& k : {Clip{"wide", Tags(9, 9, 1), "srgb", "yuv420p10+c.2020"}, Clip{"log", Tags(9, 9, 9), "log", "yuv420p10+c.log"}}) {
        INFO(k.name);
        ClipSpec spec = Small();
        spec.color = k.tags;
        const auto clip = WriteFlatClip(dir / (std::string(k.name) + ".mkv"), spec, FlatPicture{codes, {}});
        for (const Cmd& c : cmds) {
            INFO(c.stage);
            const std::string name = std::string(k.name) + "_" + c.stage;
            const auto passes = dir / (name + "_passes");
            const auto video = dir / (name + ".mkv");
            std::vector<std::string> args{c.stage, "-i", clip.string(), "-o", passes.string(), "--warp", "--video", video.string(), "--codec", "ffv1"};
            args.insert(args.end(), c.extra.begin(), c.extra.end());
            const CliRun r = RunAll(args, dir / (name + ".log"));
            INFO(r.out);
            REQUIRE(r.code == 0);
            const std::vector<RawTags> tags = FrameColors(video);
            REQUIRE(tags.size() == 1);
            CHECK(tags[0] == Tags(k.tags.matrix, k.tags.primaries, k.tags.trc, 1));
            for (const int64_t frame : {0, 1}) {
                INFO("frame " << frame);
                const YuvSample s = SampleAt(video, frame, 32 * c.scale, 24 * c.scale);
                CHECK(s.bitDepth == 8);
                INFO("codes " << s.codes);
                CHECK(Near(s.codes, YuvCodes{At(codes.y, 8), At(codes.cb, 8), At(codes.cr, 8)}, 1));  // 150 / 100 / 175
            }
            const Manifest m = Manifest::Load(passes / c.pass);
            CHECK(m.colorspace == k.colorspace);
            CHECK(m.primaries == "bt2020");
            CHECK(m.sourceFormat == k.label);
        }
    }
}

// Review r2 of TC-2: a colour stage's preview is written by a result's container rule (RequirePreviewContainer) - wide gamut and log codes
// into a container without colour tags (AVI with FFV1, which writes none either) refused in the result's words before any file (no
// preview, no pass); SDR from HDR written there with the warning of the matrix its players take; an SDR source's preview as before.
TEST_CASE("A stage preview of wide gamut or log into AVI is refused before any file; SDR from HDR there is warned of",
          "[integration][hdr][sdr1][cli]") {
    const auto dir = Dir("preview_avi");
    ClipSpec wideSpec = Small(), logSpec = Small();
    wideSpec.color = Tags(9, 9, 1);
    logSpec.color = Tags(9, 9, 9);
    const auto wide = WriteFlatClip(dir / "wide.mkv", wideSpec, FlatPicture{{600, 400, 700}, {}});
    const auto logCurve = WriteFlatClip(dir / "log.mkv", logSpec, FlatPicture{{600, 400, 700}, {}});
    const auto pq = PqFfv1(dir, "pq.mkv");
    const auto sdr = WriteClip(dir / "sdr.mkv", Small("ffv1", "yuv420p10le"));
    struct Cmd {
        const char* stage;
        std::vector<std::string> extra;
        const char* pass;
    };
    const std::vector<Cmd> cmds = {{"upscale", {"--backend", "bicubic"}, "color_sr"},
                                   {"nr", {"--backend", "stub", "--intensity", "0"}, "color_nr"},
                                   {"fg", {"--backend", "blend", "--multiplier", "2"}, "color_fg"}};
    const std::string untagged = "avi keeps no colour tags: players take the matrix by the frame height (BT.601 below 720 lines), the result is BT.709";
    for (const Cmd& c : cmds) {
        INFO(c.stage);
        struct Run {
            CliRun cli;
            std::filesystem::path passes, video;
        };
        auto run = [&](const std::filesystem::path& clip) {
            Run r;
            const std::string name = clip.stem().string() + "_" + c.stage;
            r.passes = dir / (name + "_passes");
            r.video = dir / (name + ".avi");
            std::vector<std::string> args{c.stage, "-i", clip.string(), "-o", r.passes.string(), "--warp", "--video", r.video.string(), "--codec", "ffv1"};
            args.insert(args.end(), c.extra.begin(), c.extra.end());
            r.cli = RunAll(args, dir / (name + ".log"));
            return r;
        };
        const std::vector<std::pair<std::filesystem::path, std::string>> refused = {{wide, "wide gamut SDR"}, {logCurve, "log curve"}};
        for (const auto& [clip, words] : refused) {
            INFO(clip.filename().string());
            const Run r = run(clip);
            INFO(r.cli.out);
            CHECK(r.cli.code != 0);
            CHECK_THAT(r.cli.out, ContainsSubstring(std::string(c.stage) + " --video " + r.video.string() + ": " + words +
                                                    " needs its colour tags, and avi has no place for them: players would show it as SDR - "
                                                    "write it as .mp4, .mov or .mkv"));
            CHECK_FALSE(std::filesystem::exists(r.video));
            CHECK_FALSE(std::filesystem::exists(r.passes / c.pass));
        }
        {  // SDR BT.709 from HDR: written, the players' matrix warned of
            const Run r = run(pq);
            INFO(r.cli.out);
            REQUIRE(r.cli.code == 0);
            CHECK(std::filesystem::exists(r.video));
            CHECK_THAT(r.cli.out, ContainsSubstring(std::string(c.stage) + " --video " + r.video.string() + ": " + untagged));
        }
        {  // SDR: as before
            const Run r = run(sdr);
            INFO(r.cli.out);
            REQUIRE(r.cli.code == 0);
            CHECK(std::filesystem::exists(r.video));
            CHECK_THAT(r.cli.out, !ContainsSubstring("keeps no colour tags"));
        }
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
// 203-nit grey (V' 0.9039) to white - and says so: the manifest names what was applied and what was asked, the settings note both, the
// plan and the result the processing note (convert.nr_curve_not_applied).
TEST_CASE("NR with input transfer PQ on a PQ clip applies no curve and says so in manifest, note and plan", "[integration][hdr][sdr1]") {
    const auto dir = Dir("nr_pq");
    const auto clip = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    const auto passes = dir / "passes";
    const std::vector<std::string> args{"process", "-i", clip.string(), "-o", (dir / "out.mkv").string(), "--passes", passes.string(), "--warp", "--stages", "nr", "--param",
                                        "nr.backend=stub", "--param", "nr.intensity=0", "--param", "nr.input_transfer=pq", "--codec", "ffv1"};
    std::vector<std::string> planArgs = args;
    planArgs.push_back("--plan");
    const CliRun plan = RunAll(planArgs, dir / "plan.log");
    INFO(plan.out);
    REQUIRE(plan.code == 0);
    CHECK_THAT(plan.out, ContainsSubstring("note: convert: nr: the input transfer pq is not applied - its frames are SDR BT.709 from HDR already"));
    const CliRun r = RunAll(args, dir / "run.log");
    INFO(r.out);
    REQUIRE(r.code == 0);
    CHECK_THAT(r.out, ContainsSubstring("warning:     nr: the input transfer pq is not applied"));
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
// the child refuses a colour token of the label its reading does not give (an absent label is an SDR one), before it reads a frame. The
// runner's own child gets the label of fg's role (c.pq.sdr1) and runs.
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

    // the runner's own child (process with fg in its own process, as the CLI and the GUI run it): the label it passes carries the colour
    // token of fg's role, so the child reads on and color_fg is stamped with it
    ProcessOptions o = OnlyStages(pq, dir / "process", {"fg"});
    ApplyParamSpec(o.stages, "fg.backend=blend");
    ApplyParamSpec(o.stages, "fg.multiplier=2");
    o.fgExecutable = DLSSVID_CLI_PATH;
    const ProcessResult r = RunProcess(o);
    const ProcessStageReport& fg = Report(r, "fg");
    INFO(fg.reason);
    CHECK(fg.status == "ran");
    CHECK(fg.details.value("isolated", false));
    CHECK(Manifest::Load(o.passesRoot / "color_fg").sourceFormat == "yuv420p10+c.pq.sdr1");
}

// ---- the guides (depth, flow, scenes): the SDR picture, the labels, one class ----

// I26 (tc-plan §7.2): depth reads a PQ source's SDR proxy (Guide()), the picture its models were trained on - the stub's depth is
// 1 + 4 * luminance: 4.616 at the 203-nit grey's V' 0.90390; the PQ codes read as they are would give 1 + 4 * (573 - 64) / 876 = 3.32.
// Both manifests carry the guide token (D23: RunDepth labels them, whoever calls it).
TEST_CASE("Depth on a PQ clip reads the SDR proxy", "[integration][hdr][sdr1][depth]") {
    const auto dir = Dir("depth_proxy");
    const auto clip = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    VideoDecoder dec(clip);
    D3D12Device dev({true, false});
    DepthStageOptions o;
    o.backend = "stub";
    o.outputDir = dir / "passes";
    o.sourceFile = "pq.mkv";
    const DepthRunResult r = RunDepth(dec, dev, o);
    REQUIRE(r.stats.frames == 4);
    const PassReader raw = PassReader::Open(r.rawDir);
    for (const int64_t i : {int64_t{0}, int64_t{3}}) {
        const PassImage d = raw.ReadFrame(i);
        for (const auto& [x, y] : {std::pair{0u, 0u}, std::pair{32u, 24u}, std::pair{63u, 47u}}) {
            INFO("frame " << i << " at " << x << "," << y);
            CHECK(d.Get(x, y, 0) == Catch::Approx(4.616).margin(0.01));
        }
    }
    CHECK(raw.Man().sourceFormat == "yuv420p10+g.pq.sdr1");
    CHECK(Manifest::Load(r.dlssDir).sourceFormat == "yuv420p10+g.pq.sdr1");
}

// I11 (tc-plan §7.2): the scene cuts of a PQ clip are judged on its SDR picture - the cuts and the scores of its SDR render (the frames
// the stages read, Colour(), written as SDR codes). Precondition: the cut at frame 2 scores under the threshold on the PQ codes and over
// it after the grey table, so a reading of the codes would miss it.
TEST_CASE("Scene cuts of a PQ clip are those of its SDR render", "[integration][hdr][sdr1][scenes]") {
    const auto dir = Dir("scenes_render");
    const auto clip = PqCutsClip(dir / "pq.mkv");
    const std::vector<CpuFrame> pqFrames = DecodeAll(clip);
    REQUIRE(pqFrames.size() == std::size(kPqCutLevels));
    VideoDecoder probe(clip);
    const ColorPlan plan = ResolveColor(probe.Info());
    REQUIRE(plan.FromHdr());
    // the SDR render: each frame's grey as the colour stages read it, back into 10-bit narrow-range codes
    std::vector<int> sdrLevels;
    for (const CpuFrame& f : pqFrames) {
        const PassImage rgb = YuvToRgb(f, plan.Colour(), PixelType::F32);
        sdrLevels.push_back(static_cast<int>(std::lround(64.0 + 876.0 * rgb.Get(8, 8, 1))));
    }
    CHECK(std::abs(sdrLevels[2] - 856) <= 1);  // the 203-nit grey: Y'10 856 (tc-plan §6)
    const ClipSpec sdrSpec = Small("ffv1", "yuv420p10le", static_cast<int>(sdrLevels.size()));
    const auto sdrClip =
        WriteFlatClipWith(dir / "sdr_render.mkv", sdrSpec, [&](int64_t i) { return FlatPicture{YuvCodes{sdrLevels[static_cast<size_t>(i)], 512, 512}, {}}; });
    VideoDecoder sdrProbe(sdrClip);
    REQUIRE(ResolveColor(sdrProbe.Info()).legacy);

    // the scores frame by frame: the PQ clip by its guide colour = the render by its SDR reading; the codes read as they are miss frame 2
    const std::vector<CpuFrame> sdrFrames = DecodeAll(sdrClip);
    REQUIRE(sdrFrames.size() == pqFrames.size());
    SceneCutDetector guide(plan.Guide()), codes(plan.View()), render(ColorInfoFromStream(sdrProbe.Info()));
    for (size_t i = 0; i < pqFrames.size(); ++i) {
        const double g = guide.Score(pqFrames[i]), c = codes.Score(pqFrames[i]), s = render.Score(sdrFrames[i]);
        INFO("frame " << i << ": guide " << g << ", codes " << c << ", render " << s << " (SDR level " << sdrLevels[i] << ")");
        CHECK(std::fabs(g - s) <= 2e-3);
        const bool cut = std::find(kPqCuts.begin(), kPqCuts.end(), static_cast<int64_t>(i)) != kPqCuts.end();
        if (cut) CHECK(g > 0.3);
        else CHECK(g < 0.1);
        if (i == 2) CHECK(c < 0.2);  // the precondition: on the codes this cut is no cut
    }

    // the stage itself: the same three cuts for the clip and its render
    auto cutsOf = [&](const std::filesystem::path& file, const char* root) {
        VideoDecoder dec(file);
        ScenesStageOptions o;
        o.outputDir = dir / root;
        o.sourceFile = file.filename().string();
        o.sourceHash = "sha256:" + Sha256File(file);
        return AnalyseScenes(dec, o).list.cuts;
    };
    CHECK(cutsOf(clip, "pq") == kPqCuts);
    CHECK(cutsOf(sdrClip, "sdr") == kPqCuts);
}

// I10 (tc-plan §7.2): `dlssvid scenes` labels a PQ clip's list with the guide token, as `process` does - the plan adopts it, a new
// threshold goes over its stored scores, the run re-derives them without decoding. Threshold 0 (no decoding) carries the token as well.
TEST_CASE("dlssvid scenes then process reuses the scores of a PQ source", "[integration][hdr][sdr1][cli][scenes]") {
    const auto dir = Dir("scenes_cli");
    const auto clip = PqCutsClip(dir / "pq.mkv");
    const auto root = dir / "passes";
    {
        const CliRun r = RunAll({"scenes", "-i", clip.string(), "-o", root.string()}, dir / "scenes.log");
        INFO(r.out);
        REQUIRE(r.code == 0);
    }
    const Manifest m = Manifest::Load(root / kScenesPass);
    CHECK(m.sourceFormat == "yuv420p10+g.pq.sdr1");
    CHECK(m.stageParams.at("analysis").at("source_format") == "yuv420p10+g.pq.sdr1");
    const auto list = ReadSceneList(root / kScenesPass, "");
    REQUIRE(list);
    CHECK(list->cuts == kPqCuts);

    ProcessOptions o = OnlyStages(clip, root, {"scenes"});
    o.encode = false;
    const ProcessPlan plan = PlanProcess(o);
    const StageDecision& adopted = Decision(plan, "scenes");
    INFO(adopted.kind << ": " << adopted.detail);
    CHECK(adopted.action == "reuse");
    CHECK(adopted.sourceFormat == "yuv420p10+g.pq.sdr1");
    CHECK(adopted.sceneCuts.cuts == kPqCuts);
    // 0.24 -> 0.3: over the stored scores of the SDR picture - the same cuts, no decoding
    ApplyParamSpec(o.stages, "scenes.threshold=0.3");
    const ProcessPlan plan2 = PlanProcess(o);
    const StageDecision& rederive = Decision(plan2, "scenes");
    CHECK(rederive.action == "run");
    CHECK(rederive.sceneCuts.rederive);
    const ProcessResult run = RunProcess(o);
    CHECK(Report(run, "scenes").details.value("rederived", false));
    CHECK(ReadSceneList(root / kScenesPass, "")->cuts == kPqCuts);
    CHECK(Manifest::Load(root / kScenesPass).sourceFormat == "yuv420p10+g.pq.sdr1");
    // the scores process analyses itself (forced: decoded again) are stored under the same label: the next threshold goes over them
    o.forceStages = {"scenes"};
    const ProcessResult analysed = RunProcess(o);
    CHECK_FALSE(Report(analysed, "scenes").details.value("rederived", true));
    CHECK(Manifest::Load(root / kScenesPass).stageParams.at("analysis").at("source_format") == "yuv420p10+g.pq.sdr1");
    o.forceStages.clear();
    ApplyParamSpec(o.stages, "scenes.threshold=0.26");
    const ProcessPlan plan3 = PlanProcess(o);
    CHECK(Decision(plan3, "scenes").sceneCuts.rederive);

    // threshold 0: the pass written off without decoding is labelled by the same plan
    const auto off = dir / "off";
    REQUIRE(RunCli({"scenes", "-i", clip.string(), "-o", off.string(), "--threshold", "0"}) == 0);
    CHECK(Manifest::Load(off / kScenesPass).sourceFormat == "yuv420p10+g.pq.sdr1");
}

// I32 (tc-plan §7.2, D23): a standalone stage command labels the passes of a source off the SDR path with its role's token - depth and
// flow the guide's, upscale the colour's - so `process` adopts them as its own; an SDR source's manifests are as before, without
// `source.format`.
TEST_CASE("A standalone stage command labels its pass of a non-SDR source only", "[integration][hdr][sdr1][cli]") {
    const auto dir = Dir("standalone_labels");
    const auto pq = PqFfv1(dir, "pq.mkv");
    const auto sdr = WriteClip(dir / "sdr.mkv", Small("ffv1", "yuv420p10le"));
    const std::vector<std::vector<std::string>> commands = {
        {"depth", "--backend", "stub"}, {"flow", "--backend", "stub", "--hwaccel", "none"}, {"upscale", "--backend", "bicubic"}};
    auto standalone = [&](const std::filesystem::path& clip, const std::filesystem::path& root) {
        for (const auto& c : commands) {
            std::vector<std::string> args = c;
            args.insert(args.end(), {"--warp", "-i", clip.string(), "-o", root.string()});
            const CliRun r = RunAll(args, dir / (clip.stem().string() + "_" + c[0] + ".log"));
            INFO(c[0] << ": " << r.out);
            REQUIRE(r.code == 0);
        }
    };
    const auto pqRoot = dir / "pq_passes";
    standalone(pq, pqRoot);
    for (const char* pass : {"depth_raw", "depth_dlss", "mv_raw", "mv_dlss"}) {
        INFO(pass);
        CHECK(Manifest::Load(pqRoot / pass).sourceFormat == "yuv420p10+g.pq.sdr1");
    }
    CHECK(Manifest::Load(pqRoot / "color_sr").sourceFormat == "yuv420p10+c.pq.sdr1");

    // process adopts them under its own labels: depth by the guide's, upscale by the colour's
    const ProcessPlan withDepth = PlanProcess(OnlyStages(pq, pqRoot, {"depth"}));
    const StageDecision& depth = Decision(withDepth, "depth");
    INFO("depth: " << depth.kind << ": " << depth.detail);
    CHECK(depth.kind != "source_changed");
    CHECK(depth.action == "reuse");
    CHECK(depth.sourceFormat == "yuv420p10+g.pq.sdr1");
    const ProcessPlan withUpscale = PlanProcess(OnlyStages(pq, pqRoot, {"upscale"}));
    const StageDecision& upscale = Decision(withUpscale, "upscale");
    INFO("upscale: " << upscale.kind << ": " << upscale.detail);
    CHECK(upscale.kind != "source_changed");
    CHECK(upscale.sourceFormat == "yuv420p10+c.pq.sdr1");
    // depth and flow off, read by DLSS: guides labelled for this reading - no note of a guide made before HDR was read, no error
    ProcessOptions dlss = OnlyStages(pq, pqRoot, {"upscale"});
    ApplyParamSpec(dlss.stages, "upscale.backend=dlss");
    const ProcessPlan guidesOff = PlanProcess(dlss);
    const StageDecision& reader = Decision(guidesOff, "upscale");
    CHECK(reader.inputs.count("depth_dlss") == 1);
    CHECK(reader.inputs.count("mv_dlss") == 1);
    CHECK(reader.error.empty());
    for (const PlanNote& n : guidesOff.warnings) CHECK(n.key != "convert.guide_unlabelled");

    // an SDR source: the manifests of before - `source` holds the file and the hash only
    const auto sdrRoot = dir / "sdr_passes";
    standalone(sdr, sdrRoot);
    const nlohmann::json source = {{"file", "sdr.mkv"}, {"hash", "sha256:" + Sha256File(sdr)}};
    for (const char* pass : {"depth_raw", "depth_dlss", "mv_raw", "mv_dlss", "color_sr"}) {
        INFO(pass);
        const nlohmann::json j = ReadJson(sdrRoot / pass / Manifest::kFileName);
        CHECK(j.at("source") == source);
        CHECK_FALSE(j.contains("primaries"));
    }
}

// The guides stop at the first frame of another colour class (TC-2, the guides' half of I17 (1)): frames 0-5 of a ProRes PQ clip are PQ,
// 6 and on SDR by their headers - depth, flow and scenes refuse frame 6 with its number; the first six frames alone pass.
TEST_CASE("Depth flow and scenes of a PQ source stop at its first SDR frame", "[integration][hdr][sdr1][depth][flow][scenes]") {
    const auto dir = Dir("guide_class");
    ClipSpec spec = Small("prores_ks", "yuv422p10le", 8);
    spec.color = Tags(9, 9, 16);
    spec.frameColor = [](int64_t i) { return i < 6 ? Tags(9, 9, 16) : Tags(1, 1, 1); };
    const auto clip = WriteFlatClip(dir / "pq_then_sdr.mov", spec, FlatPicture{kGrey573, {}});
    D3D12Device dev({true, false});
    using Run = std::function<void(VideoDecoder&, int64_t)>;
    const Run depth = [&](VideoDecoder& d, int64_t frames) {
        DepthStageOptions o;
        o.backend = "stub";
        o.outputDir = dir / "depth";
        RunDepth(d, dev, o, frames);
    };
    const Run flow = [&](VideoDecoder& d, int64_t frames) {
        FlowStageOptions o;
        o.backend = "stub";
        o.outputDir = dir / "flow";
        RunFlow(d, dev, o, frames);
    };
    const Run scenes = [&](VideoDecoder& d, int64_t frames) {
        ScenesStageOptions o;
        o.outputDir = dir / "scenes";
        AnalyseScenes(d, o, frames);
    };
    for (const auto& [where, run] : std::vector<std::pair<std::string, Run>>{{"depth", depth}, {"flow", flow}, {"scenes", scenes}}) {
        INFO(where);
        {
            VideoDecoder d(clip);
            REQUIRE(ResolveColor(d.Info()).FromHdr());
            try {
                run(d, -1);
                FAIL("frames turning SDR did not stop " << where);
            } catch (const ColourClassChanged& e) {
                CHECK(e.change.index == 6);
                CHECK_THAT(std::string(e.what()), ContainsSubstring(where + ": frame 6 and on are SDR"));
            }
        }
        VideoDecoder d(clip);
        CHECK_NOTHROW(run(d, 6));
    }
}

// ---- process: the result's colour, the labels, the encode's refusals, the notes, the inputs of a stage off ----

// I4 (tc-plan §7.2, §15.8): bicubic on a PQ clip writes SDR BT.709 - tagged 1/1/1 with the source's range, the 203-nit grey at Y'10 856,
// BT.2020 red through G1 at 463/420/822; under BT.709 primaries (a 1/16/1 clip: no gamut step) 172/452/772 at 232/419/916. The source's
// 4000-nit records are not written - they make a note, and the grey stays where the 1000-nit peak puts it (the peak is not MaxCLL).
TEST_CASE("bicubic on PQ FFV1 writes SDR BT.709", "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("bicubic_pq");
    ClipHdr hdr;
    hdr.mastering = Mastering(4000);
    hdr.light = Cll{4000, 400};
    const auto clip = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(hdr), FlatPicture{kGrey573, {CodePatch{32, 0, 32, 48, kRed2020}}});
    ProcessOptions o = OnlyStages(clip, dir / "passes", {"upscale"});
    o.settingsNote = false;
    const ProcessPlan plan = PlanProcess(o);
    CHECK(HasKey(plan.warnings, "convert.to_sdr"));
    CHECK(HasKey(plan.warnings, "convert.above_1000"));
    const ProcessResult r = RunProcess(o);
    CHECK(Has(r.warnings, "the result is SDR BT.709 from HDR PQ"));
    CHECK(Has(r.warnings, "brighter than 1000 nits"));
    const StreamSummary s = Summarize(o.output);
    CHECK(s.colorSpace == 1);
    CHECK(s.colorPrimaries == 1);
    CHECK(s.colorTrc == 1);
    CHECK(s.colorRange == 1);
    CHECK_FALSE(s.hdr.mdcv);  // SDR: the source's records are not the result's
    CHECK_FALSE(s.hdr.cll);
    CHECK(FrameColors(o.output)[0] == Tags(1, 1, 1, 1));
    REQUIRE(s.width == 128);
    REQUIRE(s.height == 96);
    for (const int64_t frame : {0, 3}) {
        INFO("frame " << frame);
        const YuvSample grey = SampleAt(o.output, frame, 32, 48), red = SampleAt(o.output, frame, 96, 48);
        CHECK(grey.bitDepth == 10);
        INFO("grey " << grey.codes << ", red " << red.codes);
        CHECK(Near(grey.codes, YuvCodes{856, 512, 512}, 1));
        CHECK(std::abs(red.codes.y - 463) <= 1);
        CHECK(std::abs(red.codes.cb - 420) <= 2);
        CHECK(std::abs(red.codes.cr - 822) <= 2);
    }
    const Manifest m = Manifest::Load(o.passesRoot / "color_sr");
    CHECK(m.colorspace == "srgb");
    CHECK(m.primaries == "bt709");
    CHECK(m.sourceFormat == "yuv420p10+c.pq.sdr1");

    // PQ under BT.709 primaries: no gamut step
    const auto clip709 = WriteFlatClip(dir / "pq709.mkv", PqFfv1Spec({}, Tags(1, 1, 16)), FlatPicture{kGrey573, {CodePatch{32, 0, 32, 48, {172, 452, 772}}}});
    ProcessOptions o709 = OnlyStages(clip709, dir / "passes709", {"upscale"});
    o709.settingsNote = false;
    RunProcess(o709);
    CHECK(FrameColors(o709.output)[0] == Tags(1, 1, 1, 1));
    const YuvSample red709 = SampleAt(o709.output, 1, 96, 48);
    INFO("red " << red709.codes);
    CHECK(std::abs(red709.codes.y - 232) <= 1);
    CHECK(std::abs(red709.codes.cb - 419) <= 2);
    CHECK(std::abs(red709.codes.cr - 916) <= 2);
}

// I5 (tc-plan §7.2): HLG said by the ProRes frame headers over colr 14 (class HLG, raw class wide gamut: not mixed signalling) is
// processed as HLG - signal 0.75 (203 nits) at Y'10 855.
TEST_CASE("HLG from the ProRes frame header over colr 14 is processed as HLG", "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("hlg_header");
    const auto clip = WriteFlatClip(dir / "hlg.mov", HlgProResSpec(), FlatPicture{{721, 512, 512}, {}});
    {
        VideoDecoder probe(clip);
        REQUIRE(probe.Info().color.cls == SourceClass::Hlg);
        CHECK(probe.Info().color.rawCls == SourceClass::Wide);
        const ColorPlan cp = ResolveColor(probe.Info());
        CHECK(cp.process == ColourStop::None);
        CHECK(cp.ColourToken() == "c.hlg.sdr1");
    }
    ProcessOptions o = OnlyStages(clip, dir / "passes", {"upscale"});
    o.settingsNote = false;
    const ProcessPlan plan = PlanProcess(o);
    CHECK(HasKey(plan.warnings, "convert.to_sdr"));
    CHECK_FALSE(HasKey(plan.warnings, "source.layers_differ"));
    RunProcess(o);
    CHECK(FrameColors(o.output)[0] == Tags(1, 1, 1, 1));
    CHECK_FALSE(Summarize(o.output).hdr.mdcv);
    for (const int64_t frame : {0, 3}) {
        const YuvSample grey = SampleAt(o.output, frame, 64, 48);
        INFO("frame " << frame << ": " << grey.codes);
        CHECK(Near(grey.codes, YuvCodes{855, 512, 512}, 1));
    }
    CHECK(Manifest::Load(o.passesRoot / "color_sr").sourceFormat == "yuv422p10+c.hlg.sdr1");
}

// I6 (tc-plan §7.2): wide gamut (9/9/1) and a log curve (9/9/9) are processed as their codes under their tags - the colour pass holds
// the codes read by the matrix of their tag, BT.2020 (by the height a 48-line frame would read BT.601), bit for bit: a flat frame keeps
// its value through bicubic. The result is tagged as its passthrough would be (WrittenTags), the codes back within a code; an HDR
// master's records the source carries are not written - noted in the plan and the run (encode.records_dropped; review r2 of TC-2).
TEST_CASE("Wide 9/9/1 and log 9/9/9 are processed as codes under their tags", "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("codes");
    struct Case {
        const char* name;
        RawTags tags;
        SourceClass cls;
        const char* colorspace;
        const char* label;
    };
    for (const Case& c : {Case{"wide", Tags(9, 9, 1), SourceClass::Wide, "srgb", "yuv420p10+c.2020"},
                          Case{"log", Tags(9, 9, 9), SourceClass::Log, "log", "yuv420p10+c.log"}}) {
        INFO(c.name);
        ClipSpec spec = Small();
        spec.color = c.tags;
        spec.hdr.mastering = Mastering1000();
        spec.hdr.light = Cll{1000, 400};
        const YuvCodes codes{600, 400, 700};
        const auto clip = WriteFlatClip(dir / (std::string(c.name) + ".mkv"), spec, FlatPicture{codes, {}});
        REQUIRE(Summarize(clip).hdr.mdcv);
        REQUIRE(Summarize(clip).hdr.cll);
        VideoDecoder probe(clip);
        REQUIRE(probe.Info().color.cls == c.cls);
        ProcessOptions o = OnlyStages(clip, dir / (std::string(c.name) + "_passes"), {"upscale"});
        o.settingsNote = false;
        const ProcessPlan plan = PlanProcess(o);
        CHECK_FALSE(HasKey(plan.warnings, "convert.to_sdr"));
        CHECK(HasKey(plan.warnings, "encode.records_dropped"));
        const ProcessResult result = RunProcess(o);
        CHECK(Has(result.warnings, "the source is no HDR (" + std::string(ClassWords(c.cls)) + "): its mastering display, light level not written"));
        CHECK_FALSE(Summarize(o.output).hdr.mdcv);  // Matroska keeps both: none was written
        CHECK_FALSE(Summarize(o.output).hdr.cll);
        const Manifest m = Manifest::Load(o.passesRoot / "color_sr");
        CHECK(m.colorspace == c.colorspace);
        CHECK(m.primaries == "bt2020");
        CHECK(m.sourceFormat == c.label);
        const PassImage pass = PassReader::Open(o.passesRoot / "color_sr").ReadFrame(0);
        const CpuFrame decoded = DecodeAll(clip)[0];
        const PassImage byTag = YuvToRgb(decoded, ColorInfo{ColorMatrix::Bt2020, ColorRange::Limited}, PixelType::F16);
        const PassImage byHeight = YuvToRgb(decoded, ColorInfoFromStream(probe.Info()), PixelType::F16);
        bool heightDiffers = false;
        for (size_t ch = 0; ch < 3; ++ch) {
            INFO("channel " << ch);
            CHECK(pass.Get(64, 48, ch) == byTag.Get(32, 24, ch));
            heightDiffers = heightDiffers || byHeight.Get(32, 24, ch) != byTag.Get(32, 24, ch);
        }
        CHECK(heightDiffers);  // the precondition: the matrix by the height would be another pass
        const RawTags written = Tags(c.tags.matrix, c.tags.primaries, c.tags.trc, 1);
        CHECK(FrameColors(o.output)[0] == written);
        const YuvSample back = SampleAt(o.output, 2, 64, 48);
        INFO("back " << back.codes);
        CHECK(Near(back.codes, codes, 1));
    }
}

// Review r4 of TC-2: wide gamut (9/9/1) and a log curve (9/9/9) through upscale, NR and FG - every colour pass holds the colour of the
// source's reading as color_sr does (srgb / log, BT.2020) under its colour token: FG reads color_nr and the encode color_fg only in that
// colour (a color_nr or color_fg written srgb of a log source would be refused at every run); the result published under the tags its
// passthrough would have (WrittenTags).
TEST_CASE("Wide 9/9/1 and log 9/9/9 through NR and FG: every colour pass of the reading's colour, the result under its tags",
          "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("codes_nr_fg");
    struct Case {
        const char* name;
        RawTags tags;
        const char* colorspace;
        const char* label;
    };
    for (const Case& c : {Case{"wide", Tags(9, 9, 1), "srgb", "yuv420p10+c.2020"}, Case{"log", Tags(9, 9, 9), "log", "yuv420p10+c.log"}}) {
        INFO(c.name);
        ClipSpec spec = Small();
        spec.color = c.tags;
        const auto clip = WriteFlatClip(dir / (std::string(c.name) + ".mkv"), spec, FlatPicture{{600, 400, 700}, {}});
        ProcessOptions o = OnlyStages(clip, dir / (std::string(c.name) + "_passes"), {"upscale", "nr", "fg"});
        for (const char* p : {"nr.backend=stub", "fg.backend=blend", "fg.multiplier=2"}) ApplyParamSpec(o.stages, p);
        o.settingsNote = false;
        ProcessResult r;
        REQUIRE_NOTHROW(r = RunProcess(o));
        for (const char* name : {"upscale", "nr", "fg"}) {
            INFO(name << ": " << Report(r, name).reason);
            CHECK(Report(r, name).status == "ran");
        }
        for (const char* pass : {"color_sr", "color_nr", "color_fg"}) {
            INFO(pass);
            const Manifest m = Manifest::Load(o.passesRoot / pass);
            CHECK(m.colorspace == c.colorspace);
            CHECK(m.primaries == "bt2020");
            CHECK(m.sourceFormat == c.label);
        }
        CHECK(r.finalPass == o.passesRoot / "color_fg");
        CHECK(r.framesOut == 7);  // 4 frames, FG x2: none generated after the last
        REQUIRE(std::filesystem::exists(o.output));
        CHECK(FrameColors(o.output)[0] == Tags(c.tags.matrix, c.tags.primaries, c.tags.trc, 1));
    }
}

// I7 (tc-plan §7.2): every stage of a PQ project run once, the second plan reuses every pass - their labels name the role's colour
// token, the scene list's analysis too - and a new threshold goes over the stored scores without decoding.
TEST_CASE("A PQ project's second plan reuses every pass and the scene scores", "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("second_plan");
    const auto clip = PqCutsClip(dir / "pq.mkv");
    ProcessOptions o = OnlyStages(clip, dir / "passes", {"scenes", "depth", "flow", "upscale", "nr", "fg"});
    for (const char* spec : {"nr.backend=stub", "fg.backend=blend", "fg.multiplier=2"}) ApplyParamSpec(o.stages, spec);
    o.settingsNote = false;
    RunProcess(o);
    const std::filesystem::path& root = o.passesRoot;
    const Manifest scenes = Manifest::Load(root / kScenesPass);
    CHECK(scenes.sourceFormat == "yuv420p10+g.pq.sdr1");
    CHECK(scenes.stageParams.at("analysis").at("source_format") == "yuv420p10+g.pq.sdr1");
    for (const char* pass : {"depth_raw", "depth_dlss", "mv_raw", "mv_dlss"}) {
        INFO(pass);
        CHECK(Manifest::Load(root / pass).sourceFormat == "yuv420p10+g.pq.sdr1");
    }
    for (const char* pass : {"color_sr", "color_nr", "color_fg"}) {
        INFO(pass);
        CHECK(Manifest::Load(root / pass).sourceFormat == "yuv420p10+c.pq.sdr1");
    }
    const ProcessPlan again = PlanProcess(o);
    CHECK(again.runCount == 0);
    for (const auto& d : again.stages) {
        INFO(d.name << ": " << d.kind << ": " << d.detail);
        CHECK(d.action == "reuse");
        CHECK(d.sourceFormat == (StageReadsGuideColour(d.name) ? "yuv420p10+g.pq.sdr1" : "yuv420p10+c.pq.sdr1"));
    }
    // another threshold: over the scores of the SDR picture - the same cuts, no decoding; the stages below keep their passes
    ApplyParamSpec(o.stages, "scenes.threshold=0.3");
    const ProcessPlan moved = PlanProcess(o);
    CHECK(Decision(moved, "scenes").sceneCuts.rederive);
    CHECK(Decision(moved, "scenes").sceneCuts.cuts == kPqCuts);
    for (const char* name : {"depth", "flow", "upscale", "nr", "fg"}) {
        INFO(name);
        CHECK(Decision(moved, name).action == "reuse");
    }
}

// I8 (tc-plan §7.2): a PQ pass labelled without a colour token (made by `process` before TC-2, fingerprinted with that label) is of
// another reading: it goes to the history as source_changed, its diff naming both labels; an SDR source's pass under its own label stays.
TEST_CASE("A PQ pass without a colour token goes to the history as source_changed; an SDR one stays", "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("untokened");
    const auto pq = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    ProcessOptions o = OnlyStages(pq, dir / "passes", {"upscale"});
    o.settingsNote = false;
    RunProcess(o);
    const auto sr = o.passesRoot / "color_sr";
    Manifest m = Manifest::Load(sr);
    REQUIRE(m.sourceFormat == "yuv420p10+c.pq.sdr1");
    m.sourceFormat = "yuv420p10";  // as TB-2 labelled it
    m.fingerprint = ComputeFingerprint("upscale", m.sourceHash, m.paramsCanonical, m.inputs, ToolInfo::FromJson(m.tool), m.sourceFormat).value;
    m.Save(sr);
    const StageDecision d = Decision(PlanProcess(o), "upscale");
    INFO(d.kind << ": " << d.detail);
    CHECK(d.action == "run");
    CHECK(d.kind == "source_changed");
    CHECK(d.diff.at("source_format") == nlohmann::json::array({"yuv420p10", "yuv420p10+c.pq.sdr1"}));
    CHECK(d.retire);
    const ProcessResult r = RunProcess(o);
    const std::string retired = Report(r, "upscale").retired;
    CHECK_FALSE(retired.empty());
    bool inHistory = false;
    for (const auto& v : ListPassVersions(o.passesRoot, "color_sr")) inHistory = inHistory || (!v.current && v.id == retired);
    CHECK(inHistory);
    CHECK(Manifest::Load(sr).sourceFormat == "yuv420p10+c.pq.sdr1");

    // a 10-bit SDR source: its label holds no token - the pass of before is the pass of now
    const auto sdr = WriteClip(dir / "sdr.mkv", Small());
    ProcessOptions s = OnlyStages(sdr, dir / "sdr_passes", {"upscale"});
    s.settingsNote = false;
    RunProcess(s);
    CHECK(Manifest::Load(s.passesRoot / "color_sr").sourceFormat == "yuv420p10");
    CHECK(Decision(PlanProcess(s), "upscale").action == "reuse");
}

// I9 (tc-plan §7.2): a PQ source shown turned plans and encodes upright - no input read as the sideways frame, the result as shown; the
// encode reads the turn from the label (a list: the turn, then the colour token), so a label without the turn is of the stored frame.
TEST_CASE("A turned PQ source plans and encodes; the encode reads the turn from a labelled pass", "[integration][hdr][sdr1][process][orientation]") {
    const auto dir = Dir("turned");
    ClipSpec spec = PqFfv1Spec();
    spec.orientation = {90, false};
    const auto clip = WriteFlatClip(dir / "turned.mkv", spec, FlatPicture{kGrey573, {}});
    ProcessOptions o = OnlyStages(clip, dir / "passes", {"upscale"});
    o.settingsNote = false;
    const StageDecision d = Decision(PlanProcess(o), "upscale");
    CHECK(d.error.empty());
    for (const auto& w : d.warnings) CHECK_THAT(w, !ContainsSubstring("боковому кадру"));
    CHECK(d.sourceFormat == "yuv420p10+r90+c.pq.sdr1");
    const ProcessResult r = RunProcess(o);
    CHECK(r.outputFormat.width == 96);  // the shown 48x64, x2
    CHECK(r.outputFormat.height == 128);
    const auto sr = o.passesRoot / "color_sr";
    REQUIRE(Manifest::Load(sr).sourceFormat == "yuv420p10+r90+c.pq.sdr1");
    EncodeSettings es;
    es.codec = "ffv1";
    CHECK_NOTHROW(EncodePassToVideo(sr, clip, dir / "direct.mkv", es));
    Manifest m = Manifest::Load(sr);
    m.sourceFormat = "yuv420p10+c.pq.sdr1";  // the colour token, no turn: made from the stored frame
    m.Save(sr);
    CHECK_THROWS_WITH(EncodePassToVideo(sr, clip, dir / "stored.mkv", es), ContainsSubstring("made from the stored frame"));
    CHECK_FALSE(std::filesystem::exists(dir / "stored.mkv"));
}

// I13 (tc-plan §7.2): the encode takes a colour pass of the colour this source's reading gives only - export's PQ codes, a pass of another
// colour token, one labelled without a token and one made before HDR was read are refused before any file; an SDR source refuses a pass of
// a source that is not SDR and takes its own as before.
TEST_CASE("Encoding refuses a final pass of another domain before any file", "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("encode_domain");
    const auto pq = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    const auto sdr = WriteClip(dir / "sdr.mkv", Small());
    auto pass = [&](const char* folder, const char* colorspace, const char* primaries, const char* label) {
        ColourPassSpec s;
        s.colorspace = colorspace;
        s.primaries = primaries;
        s.sourceFormat = label;
        return WriteColourPass(dir / folder / "color_sr", s);
    };
    EncodeSettings es;
    es.codec = "ffv1";
    // "" when it encoded, else its error - and then no file
    auto encode = [&](const std::filesystem::path& passDir, const std::filesystem::path& clip, const char* out) {
        try {
            EncodePassToVideo(passDir, clip, dir / out, es);
        } catch (const std::exception& e) {
            CHECK_FALSE(std::filesystem::exists(dir / out));
            return std::string(e.what());
        }
        CHECK(std::filesystem::exists(dir / out));
        return std::string();
    };
    CHECK(encode(pass("codes", "pq", "bt2020", "yuv420p10+c.pq.sdr1"), pq, "codes.mkv") ==
          "process: color_sr holds pq / bt2020 colour, this source reads as srgb / bt709 - recompute it");
    CHECK(encode(pass("hlg", "srgb", "bt709", "yuv420p10+c.hlg.sdr1"), pq, "hlg.mkv") ==
          "process: color_sr was made from another colour reading of the source (c.hlg.sdr1) than this one (c.pq.sdr1) - recompute it");
    CHECK(encode(pass("untokened", "srgb", "bt709", "yuv420p10"), pq, "untokened.mkv") ==
          "process: color_sr was made from another colour reading of the source (no colour token) than this one (c.pq.sdr1) - recompute it");
    CHECK(encode(pass("before", "srgb", "", ""), pq, "before.mkv") == "process: color_sr was made before HDR and wide-gamut sources were read - recompute it");
    CHECK(encode(pass("sdr1", "srgb", "bt709", "yuv420p10+c.pq.sdr1"), pq, "sdr1.mkv").empty());
    CHECK(encode(pass("unlabelled", "srgb", "bt709", ""), pq, "unlabelled.mkv").empty());  // a standalone command's of before D23: its colour
    // an SDR source: its own pass as before, one of a source that is not SDR refused
    CHECK(encode(pass("sdr_sdr1", "srgb", "bt709", "yuv420p10+c.pq.sdr1"), sdr, "sdr_sdr1.mkv") ==
          "process: color_sr holds srgb / bt709 colour of a source that is not SDR, this source reads as SDR - recompute it");
    {  // its own, encoded as before (review r1 of TC-2: into a file of its own, not over the source): 4 frames of the pass's grey 0.5
        EncodeReport r;
        REQUIRE_NOTHROW(r = EncodePassToVideo(pass("sdr_before", "srgb", "", ""), sdr, dir / "sdr_before.mkv", es));
        CHECK(r.frames == 4);
        const YuvSample s = SampleAt(dir / "sdr_before.mkv", 3, 32, 24);
        const double unit = std::ldexp(1.0, s.bitDepth - 8);  // a code of 8 bits at the result's depth
        INFO(s.codes << " at " << s.bitDepth << " bits");
        CHECK(std::fabs(s.codes.y - (16.0 + 219.0 * 0.5) * unit) <= unit);  // limited range, Y' 0.5
        CHECK(std::fabs(s.codes.cb - 128.0 * unit) <= unit);
        CHECK(std::fabs(s.codes.cr - 128.0 * unit) <= unit);
    }
}

// I14 (tc-plan §7.2): the result of processing a PQ source is checked back for its colour as a passthrough is - a codec option that
// rewrites the primaries (BT.2020 over the bt709 written) fails the publish and the result is not replaced.
TEST_CASE("A processed PQ result is checked back", "[integration][hdr][sdr1][process][result]") {
    const auto dir = Dir("checked_back");
    const auto clip = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    ProcessOptions o = OnlyStages(clip, dir / "passes", {"upscale"});
    o.settingsNote = false;
    o.codecOptions = {{"color_primaries", "bt2020"}};  // an AVCodecContext option: avcodec_open2 sets it over the tags written
    CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring("its primaries is bt2020, bt709 was written"));
    CHECK_FALSE(std::filesystem::exists(o.output));
    o.codecOptions.clear();
    CHECK_NOTHROW(RunProcess(o));
    CHECK(std::filesystem::exists(o.output));
}

// I17 (tc-plan §7.2, ред. №1): frames of a PQ source turning SDR (ProRes headers 1/1/1 from frame 6) stop its processing at frame 6 -
// (1) every stage that decodes them, in .mov and .mkv, before a result and leaving no pass cut there, both of depth's and flow's (the same
// run stops again: reviews r1 / r2 of TC-2); (2) the encode checks only the frames of its result: a pass of 4
// or 6 frames reused for the whole clip is encoded although the decoder goes on past it for the audio, 7 frames stop the stage;
// (3) a direct encode of a full pass over such a source stops at frame 6. A legacy source keeps its warning (test_hdr_passthrough).
TEST_CASE("Frames turning SDR stop processing of a PQ source at the first SDR frame; the encode checks the result's frames only",
          "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("turning_sdr");
    ClipSpec spec = Small("prores_ks", "yuv422p10le", 10);
    spec.color = Tags(9, 9, 16);
    spec.frameColor = [](int64_t i) { return i < 6 ? Tags(9, 9, 16) : Tags(1, 1, 1); };
    // (1) each stage on its own
    for (const char* ext : {".mov", ".mkv"}) {
        const auto clip = WriteFlatClip(dir / (std::string("turning") + ext), spec, FlatPicture{kGrey573, {}});
        {
            VideoDecoder probe(clip);
            REQUIRE(ResolveColor(probe.Info()).FromHdr());
        }
        for (const char* stage : {"scenes", "upscale", "nr", "fg", "depth", "flow"}) {
            INFO(ext << " " << stage);
            ProcessOptions o = OnlyStages(clip, dir / (std::string(stage) + ext + "_passes"), {stage});
            // depth without its alignment's delay of 8 frames: frames 0-5 are written before frame 6, as flow's
            for (const char* p : {"nr.backend=stub", "fg.backend=blend", "fg.multiplier=2", "depth.stabilize=none"}) ApplyParamSpec(o.stages, p);
            for (auto& st : o.stages) st.enabled = st.name == stage;
            // the stage's ColourClassChanged, as process says a stage's error
            const std::string stops = "process: stage '" + std::string(stage) + "' failed: " + stage + ": frame 6 and on are SDR";
            CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring(stops));
            CHECK_FALSE(std::filesystem::exists(o.output));
            CHECK_FALSE(std::filesystem::exists(PartialResultPath(o.output)));
            // review r1 of TC-2: the pass cut at frame 6 is not left behind - in .mkv (no frame count) the same run again would adopt it and
            // encode a result of 6 frames; it stops again
            for (const auto& family : StageFamilyPasses(stage)) {
                INFO(family);
                CHECK_FALSE(Manifest::Exists(o.passesRoot / family));
            }
            CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring(stops));
            CHECK_FALSE(std::filesystem::exists(o.output));
        }
    }
    // (2) an MKV (no frame count): a short pass is taken whole, the encode decodes the source on for its audio
    const auto mkv = dir / "turning.mkv";
    for (const auto& [frames, stops] : {std::pair{4, false}, std::pair{6, false}, std::pair{7, true}}) {
        INFO("frames " << frames);
        ProcessOptions part = OnlyStages(mkv, dir / ("part" + std::to_string(frames)), {"upscale"});
        part.settingsNote = false;
        part.frames = frames;
        if (stops) {
            CHECK_THROWS_WITH(RunProcess(part), ContainsSubstring("upscale: frame 6 and on are SDR"));  // the stage decodes frame 6
            continue;
        }
        REQUIRE(RunProcess(part).framesOut == frames);
        ProcessOptions whole = part;
        whole.frames = -1;
        const ProcessResult w = RunProcess(whole);
        CHECK(Report(w, "upscale").status == "reused");
        CHECK(w.framesOut == frames);
        CHECK(w.framesIn == 10);  // decoded past the pass
        CHECK_FALSE(Has(w.warnings, "and on are"));
    }
    // (3) the encode's own check: a full colour pass over the turning source
    ColourPassSpec full;
    full.frames = 10;
    full.primaries = "bt709";
    const auto pass = WriteColourPass(dir / "full" / "color_sr", full);
    EncodeSettings es;
    es.codec = "ffv1";
    try {
        EncodePassToVideo(pass, dir / "turning.mov", dir / "direct.mkv", es);
        FAIL("the encode did not stop at frame 6");
    } catch (const ColourClassChanged& e) {
        CHECK(e.change.index == 6);
        CHECK_THAT(std::string(e.what()), ContainsSubstring("encode: frame 6 and on are SDR"));
    }
}

// I17 (4) (review r2 of TC-2): a standalone stage command - the GUI's «Запустить отдельно» runs them into the project's passes - stopped at
// the first SDR frame leaves no pass cut there either (its RunX removes what it wrote, saying so); `process` on that folder stops again at
// frame 6 instead of adopting a pass of 6 frames whole (an MKV: no frame count to find it short by).
TEST_CASE("A standalone stage stopped by frames turning SDR leaves no pass cut there; process on its folder stops again",
          "[integration][hdr][sdr1][cli][process]") {
    const auto dir = Dir("turning_standalone");
    ClipSpec spec = Small("prores_ks", "yuv422p10le", 10);
    spec.color = Tags(9, 9, 16);
    spec.frameColor = [](int64_t i) { return i < 6 ? Tags(9, 9, 16) : Tags(1, 1, 1); };
    const auto clip = WriteFlatClip(dir / "turning.mkv", spec, FlatPicture{kGrey573, {}});
    struct Cmd {
        const char* stage;
        std::vector<std::string> extra;
    };
    const std::vector<Cmd> cmds = {{"upscale", {"--backend", "bicubic"}},
                                   {"nr", {"--backend", "stub", "--intensity", "0"}},
                                   {"fg", {"--backend", "blend", "--multiplier", "2"}},
                                   {"depth", {"--backend", "stub", "--stabilize", "none"}},  // no delay: frames 0-5 written before frame 6
                                   {"flow", {"--backend", "stub", "--hwaccel", "none"}}};
    for (const Cmd& c : cmds) {
        INFO(c.stage);
        const std::string stage = c.stage;
        const auto root = dir / (stage + "_passes");
        std::vector<std::string> args{stage, "--warp", "-i", clip.string(), "-o", root.string()};
        args.insert(args.end(), c.extra.begin(), c.extra.end());
        const CliRun r = RunAll(args, dir / (stage + ".log"));
        INFO(r.out);
        CHECK(r.code != 0);
        CHECK_THAT(r.out, ContainsSubstring(stage + ": frame 6 and on are SDR"));
        for (const auto& pass : StageFamilyPasses(stage)) {
            INFO(pass);
            CHECK_FALSE(std::filesystem::exists(root / pass));
            CHECK_THAT(r.out, ContainsSubstring(stage + ": " + (root / pass).string() + " removed: cut at a frame of another colour class"));
        }
        ProcessOptions o = OnlyStages(clip, root, {stage});
        for (const char* p : {"nr.backend=stub", "fg.backend=blend", "fg.multiplier=2", "depth.stabilize=none"}) ApplyParamSpec(o.stages, p);
        for (auto& st : o.stages) st.enabled = st.name == stage;  // a parameter given turns its stage on
        CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring("process: stage '" + stage + "' failed: " + stage + ": frame 6 and on are SDR"));
        CHECK_FALSE(std::filesystem::exists(o.output));
    }
}

// Review r2 of TC-2: what a stage stopped at the first SDR frame removes is what its run changed - an unsigned incomplete pass it did not
// touch stays as it was: the scene list of `dlssvid scenes --frames 4` (the analysis writes its pass after its last frame) and depth of
// `dlssvid depth --frames 4`, which `process` completes in place and whose alignment delays its output by 8 frames - none written by frame 6.
TEST_CASE("A stage stopped by frames turning SDR keeps the unsigned pass its run did not touch", "[integration][hdr][sdr1][cli][process]") {
    const auto dir = Dir("turning_untouched");
    ClipSpec spec = Small("prores_ks", "yuv422p10le", 10);
    spec.color = Tags(9, 9, 16);
    spec.frameColor = [](int64_t i) { return i < 6 ? Tags(9, 9, 16) : Tags(1, 1, 1); };
    const auto clip = WriteFlatClip(dir / "turning.mov", spec, FlatPicture{kGrey573, {}});
    const auto root = dir / "passes";
    for (const std::vector<std::string>& c : std::vector<std::vector<std::string>>{{"scenes"}, {"depth", "--backend", "stub", "--warp"}}) {
        std::vector<std::string> args = c;
        args.insert(args.end(), {"-i", clip.string(), "-o", root.string(), "--frames", "4"});
        const CliRun r = RunAll(args, dir / (c[0] + ".log"));
        INFO(r.out);
        REQUIRE(r.code == 0);
    }
    for (const char* stage : {"scenes", "depth"}) {
        INFO(stage);
        std::map<std::string, std::filesystem::file_time_type> before;
        for (const auto& pass : StageFamilyPasses(stage)) {
            REQUIRE(Manifest::Exists(root / pass));
            REQUIRE(Manifest::Load(root / pass).fingerprint.empty());
            before[pass] = std::filesystem::last_write_time(root / pass / Manifest::kFileName);
        }
        const ProcessOptions o = OnlyStages(clip, root, {stage});
        REQUIRE(Decision(PlanProcess(o), stage).kind == "incomplete");  // completed in place: not retired before the run
        CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring("process: stage '" + std::string(stage) + "' failed: " + stage + ": frame 6 and on are SDR"));
        for (const auto& pass : StageFamilyPasses(stage)) {
            INFO(pass);
            REQUIRE(Manifest::Exists(root / pass));
            CHECK(std::filesystem::last_write_time(root / pass / Manifest::kFileName) == before[pass]);
            CHECK(Manifest::Load(root / pass).frameCount == 4);
        }
    }
}

// I18 (tc-plan §7.2, D11, D18): only guides on - no colour pass: a PQ source is passed through with its HDR and the as-is note, not the
// SDR notes; a wide-gamut one with its tags. Into AVI it is refused before any stage, unless no result is written (--no-encode, the
// GUI's upstream run of its preview).
TEST_CASE("Only guide stages on PQ pass it through with HDR and the as-is note; into AVI refused before any stage", "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("guides_only");
    const auto pq = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    ProcessOptions o = OnlyStages(pq, dir / "pq_passes", {"depth"});
    o.settingsNote = false;
    const ProcessPlan plan = PlanProcess(o);
    CHECK(plan.finalPass.empty());
    const PlanNote* asIs = NoteOf(plan.warnings, "encode.as_is");
    REQUIRE(asIs);
    CHECK(asIs->text == "no colour pass: the source is written as it is, with its HDR");
    CHECK_FALSE(HasConvert(plan.warnings));  // no SDR is written: no convert.to_sdr
    const ProcessResult r = RunProcess(o);
    CHECK(Report(r, "depth").status == "ran");
    CHECK(Has(r.warnings, "no colour pass: the source is written as it is, with its HDR"));
    CHECK_FALSE(Has(r.warnings, "SDR BT.709 from HDR"));
    CHECK(FrameColors(o.output)[0] == Tags(9, 9, 16, 1));  // the HDR passed through

    ClipSpec wideSpec = Small();
    wideSpec.color = Tags(9, 9, 1);
    const auto wide = WriteFlatClip(dir / "wide.mkv", wideSpec, FlatPicture{{600, 400, 700}, {}});
    const ProcessPlan widePlan = PlanProcess(OnlyStages(wide, dir / "wide_passes", {"depth"}));
    const PlanNote* wideAsIs = NoteOf(widePlan.warnings, "encode.as_is");
    REQUIRE(wideAsIs);
    CHECK(wideAsIs->text == "no colour pass: the source is written as it is, with its colour tags");

    // into AVI: refused in Prepare - no passes' folder, no result
    ProcessOptions avi = o;
    avi.output = dir / "out.avi";
    avi.passesRoot = dir / "avi_passes";
    try {
        RunProcess(avi);
        FAIL("not refused");
    } catch (const ColourUnsupported& e) {
        CHECK(e.kind == ColourStop::NoContainerTags);
    }
    CHECK_THROWS_AS(PlanProcess(avi), ColourUnsupported);
    CHECK_FALSE(std::filesystem::exists(avi.passesRoot));
    CHECK_FALSE(std::filesystem::exists(avi.output));
    // no result written: nothing to refuse
    avi.encode = false;
    CHECK_NOTHROW(PlanProcess(avi));
    const ProcessResult passes = RunProcess(avi);
    CHECK(Report(passes, "depth").status == "ran");
    CHECK(std::filesystem::exists(avi.passesRoot / "depth_raw" / Manifest::kFileName));
}

// I23 (tc-plan §7.2, ред. №2): the processing notes in the plan (API and `--plan --json`) and in the result - 4000 nits of PQ above the
// 1000-nit peak, 12 bits in half-float passes; 1000 nits make none. The 8-bit result of SDR from HDR is no HDR in 8 bits, and its tags
// are its own, not the class's assumption: neither of the passthrough's notes.
TEST_CASE("12-bit and 4000-nit PQ get their notes, 1000 nits none; an 8-bit result of SDR from HDR gets no HDR note", "[integration][hdr][sdr1][process][cli]") {
    const auto dir = Dir("notes");
    ClipHdr bright, nominal;
    bright.mastering = Mastering(4000);
    bright.light = Cll{4000, 400};
    nominal.mastering = Mastering(1000);
    nominal.light = Cll{1000, 400};
    const auto pq4000 = WriteFlatClip(dir / "pq4000.mkv", PqFfv1Spec(bright), FlatPicture{kGrey573, {}});
    const auto pq1000 = WriteFlatClip(dir / "pq1000.mkv", PqFfv1Spec(nominal), FlatPicture{kGrey573, {}});
    ClipSpec twelve = PqFfv1Spec();
    twelve.pixFmt = "yuv444p12le";
    const auto pq12 = WriteFlatClip(dir / "pq12.mkv", twelve, FlatPicture{{2292, 2048, 2048}, {}});  // 573 << 2: the 10-bit grey's level
    auto planOf = [&](const std::filesystem::path& clip, const char* root) { return PlanProcess(OnlyStages(clip, dir / root, {"upscale"})).warnings; };

    const std::vector<PlanNote> p4000 = planOf(pq4000, "p4000");
    CHECK(HasKey(p4000, "convert.to_sdr"));
    REQUIRE(HasKey(p4000, "convert.above_1000"));
    CHECK(NoteOf(p4000, "convert.above_1000")->level == "warning");
    CHECK_FALSE(HasKey(p4000, "convert.twelve_bit"));
    const std::vector<PlanNote> p1000 = planOf(pq1000, "p1000");
    CHECK(HasKey(p1000, "convert.to_sdr"));
    CHECK_FALSE(HasKey(p1000, "convert.above_1000"));
    const std::vector<PlanNote> p12 = planOf(pq12, "p12");
    REQUIRE(HasKey(p12, "convert.twelve_bit"));
    CHECK(NoteOf(p12, "convert.twelve_bit")->text == "the source has 12 bits: passes (EXR half) keep about 11 bits");
    CHECK_FALSE(HasKey(p12, "convert.above_1000"));
    {  // the CLI's plan and its JSON
        const auto json = dir / "plan.json";
        const CliRun cli = RunAll({"process", "-i", pq4000.string(), "-o", (dir / "cli.mkv").string(), "--passes", (dir / "cli_passes").string(), "--stages", "upscale",
                                   "--param", "upscale.backend=bicubic", "--codec", "ffv1", "--plan", "--json", json.string()},
                                  dir / "plan.log");
        INFO(cli.out);
        CHECK(cli.code == 0);
        CHECK_THAT(cli.out, ContainsSubstring("warning: convert: the source is brighter than 1000 nits (mastered up to 4000 nits, MaxCLL 4000)"));
        CHECK_THAT(cli.out, ContainsSubstring("note: convert: the result is SDR BT.709 from HDR PQ"));
        bool above = false;
        const nlohmann::json j = ReadJson(json);
        for (const auto& w : j.at("warnings")) above = above || (w["key"] == "convert.above_1000" && w["scope"] == "convert" && w["level"] == "warning");
        CHECK(above);
    }
    // the result says the same (and the grey stays at the 1000-nit peak's 856: I4)
    ProcessOptions run = OnlyStages(pq4000, dir / "run_passes", {"upscale"});
    run.settingsNote = false;
    CHECK(Has(RunProcess(run).warnings, "the source is brighter than 1000 nits"));

    // h264_nvenc (8 bits) of a PQ source whose matrix is unsaid: its passthrough would note both, the SDR result neither
    const auto untagged = WriteFlatClip(dir / "untagged.mkv", PqFfv1Spec({}, Tags(2, 9, 16)), FlatPicture{kGrey573, {}});
    ProcessOptions nv = OnlyStages(untagged, dir / "nv_passes", {"upscale"});
    nv.codec = "h264_nvenc";
    nv.output = dir / "nv.mp4";
    const std::vector<PlanNote> processed = PlanProcess(nv).warnings;
    CHECK(HasKey(processed, "convert.to_sdr"));
    CHECK_FALSE(HasKey(processed, "encode.hdr_8bit"));
    CHECK_FALSE(HasKey(processed, "encode.tags_filled"));
    for (auto& st : nv.stages) st.enabled = false;
    const std::vector<PlanNote> passedThrough = PlanProcess(nv).warnings;
    CHECK(HasKey(passedThrough, "encode.hdr_8bit"));
    CHECK(HasKey(passedThrough, "encode.tags_filled"));
}

// I27 (tc-plan §7.3, TASK-0083, HDR step TC-3): the colour the result is written in - in the plan (ProcessPlan::colour), in `process
// --plan`'s line `colour:` right after `encode:` and in its JSON (FFmpeg's names) - off the SDR path only. A colour pass of PQ is SDR
// BT.709 from HDR tagged bt709 with the source's range; of wide gamut and log the codes under the source's tags; no colour pass (guides
// only, every stage off, --passthrough) the source as it is under the tags passthrough writes, in HDR words for PQ only. A stopped source
// (P3 PQ) passes through as it is, and with a stage on has no plan. No result (--no-encode) and an SDR source say nothing.
TEST_CASE("process --plan prints colour for a non-legacy source only", "[integration][hdr][process][cli]") {
    using Domain = PlanColour::Domain;
    const auto dir = Dir("plan_colour");
    const auto pq = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    const auto pqFull = WriteFlatClip(dir / "pq_full.mkv", PqFfv1Spec({}, Tags(9, 9, 16, 2)), FlatPicture{kGrey573, {}});
    const auto p3 = WriteFlatClip(dir / "p3.mkv", PqFfv1Spec({}, Tags(9, 12, 16)), FlatPicture{kGrey573, {}});
    ClipSpec wideSpec = Small(), logSpec = Small();
    wideSpec.color = Tags(9, 9, 1);
    logSpec.color = Tags(9, 9, 9);
    const auto wide = WriteFlatClip(dir / "wide.mkv", wideSpec, FlatPicture{{600, 400, 700}, {}});
    const auto logClip = WriteFlatClip(dir / "log.mkv", logSpec, FlatPicture{{600, 400, 700}, {}});
    const auto sdr = WriteFlatClip(dir / "sdr.mkv", Small("ffv1", "yuv420p"), FlatPicture{{128, 128, 128}, {}});

    auto colourOf = [&](const std::filesystem::path& clip, const char* root, const std::vector<std::string>& on) {
        return PlanProcess(OnlyStages(clip, dir / root, on)).colour;
    };
    CHECK(colourOf(pq, "pq_up", {"upscale"}) == PlanColour{Domain::SdrFromHdr, ColorTags{1, 1, 1, 1}});
    CHECK(colourOf(pqFull, "full_up", {"upscale"}) == PlanColour{Domain::SdrFromHdr, ColorTags{2, 1, 1, 1}});  // the source's range
    // no colour pass is no SDR: guides only, every stage off, --passthrough - the source as it is
    const PlanColour pqAsIs{Domain::AsIs, ColorTags{1, 9, 9, 16}};
    CHECK(colourOf(pq, "pq_depth", {"depth"}) == pqAsIs);
    CHECK(colourOf(pq, "pq_off", {}) == pqAsIs);
    ProcessOptions through = OnlyStages(pq, dir / "pq_through", {"upscale"});
    through.passthrough = true;
    CHECK(PlanProcess(through).colour == pqAsIs);
    CHECK(colourOf(wide, "wide_up", {"upscale"}) == PlanColour{Domain::Codes, ColorTags{1, 9, 9, 1}});
    CHECK(colourOf(logClip, "log_up", {"upscale"}) == PlanColour{Domain::Codes, ColorTags{1, 9, 9, 9}});
    CHECK(colourOf(wide, "wide_off", {}) == PlanColour{Domain::AsIs, ColorTags{1, 9, 9, 1}});
    // P3 PQ: its processing stops - passed through as it is; with a stage on there is no plan
    CHECK(colourOf(p3, "p3_off", {}) == PlanColour{Domain::AsIs, ColorTags{1, 9, 12, 16}});
    CHECK_THROWS_AS(PlanProcess(OnlyStages(p3, dir / "p3_up", {"upscale"})), ColourUnsupported);
    // no result written (with a colour pass and without one), an SDR source: nothing
    ProcessOptions noEncode = OnlyStages(pq, dir / "pq_noenc", {"upscale"});
    noEncode.encode = false;
    CHECK_FALSE(PlanProcess(noEncode).colour);
    noEncode.stages = OnlyStages(pq, dir / "pq_noenc", {}).stages;
    CHECK_FALSE(PlanProcess(noEncode).colour);
    CHECK_FALSE(colourOf(sdr, "sdr_up", {"upscale"}));
    CHECK_FALSE(colourOf(sdr, "sdr_off", {}));
    ProcessOptions sdrThrough = OnlyStages(sdr, dir / "sdr_through", {});
    sdrThrough.passthrough = true;
    CHECK_FALSE(PlanProcess(sdrThrough).colour);

    // the CLI (--warp: --plan opens a device for the VRAM advice)
    struct CliPlan {
        int code = 0;
        std::vector<std::string> lines;  // its output's lines, without the line ends
        nlohmann::json json;             // null: none written
    };
    auto cli = [&](const std::filesystem::path& clip, const std::string& name, const std::vector<std::string>& extra) {
        const auto json = dir / (name + ".json");
        std::vector<std::string> args{"process", "-i", clip.string(), "-o", (dir / (name + ".mkv")).string(), "--passes", (dir / (name + "_passes")).string(),
                                      "--warp", "--codec", "ffv1", "--plan", "--json", json.string()};
        args.insert(args.end(), extra.begin(), extra.end());
        const CliRun r = RunAll(args, dir / (name + ".log"));
        CliPlan p{r.code, {}, std::filesystem::exists(json) ? ReadJson(json) : nlohmann::json()};
        for (size_t at = 0; at < r.out.size();) {
            const size_t end = std::min(r.out.find('\n', at), r.out.size());
            std::string line = r.out.substr(at, end - at);
            if (!line.empty() && line.back() == '\r') line.pop_back();
            p.lines.push_back(line);
            at = end + 1;
        }
        return p;
    };
    auto colourLines = [](const CliPlan& p) {
        std::vector<std::string> found;
        for (const std::string& l : p.lines)
            if (l.rfind("colour:", 0) == 0) found.push_back(l);
        return found;
    };
    auto output = [](const CliPlan& p) {  // what a failed check prints
        std::string all;
        for (const std::string& l : p.lines) all += l + "\n";
        return all;
    };
    auto tags = [](const char* m, const char* p, const char* t, const char* r) {
        return nlohmann::json{{"matrix", m}, {"primaries", p}, {"transfer", t}, {"range", r}};
    };
    const std::vector<std::string> upscale{"--stages", "upscale", "--param", "upscale.backend=bicubic"};
    const std::vector<std::string> depth{"--stages", "depth", "--param", "depth.backend=stub"};
    const std::vector<std::string> passthrough{"--passthrough"};
    struct Said {
        const char* name;
        std::filesystem::path clip;
        std::vector<std::string> args;
        std::string words;  // after "colour: "
        const char* domain;
        nlohmann::json tags;
    };
    const char* pqHdr = "the source as it is, with its HDR - matrix bt2020nc, primaries bt2020, transfer smpte2084, range tv";
    const Said said[] = {
        {"cli_pq_up", pq, upscale, "SDR BT.709 from HDR - matrix bt709, primaries bt709, transfer bt709, range tv", "sdr_from_hdr",
         tags("bt709", "bt709", "bt709", "tv")},
        {"cli_full_up", pqFull, upscale, "SDR BT.709 from HDR - matrix bt709, primaries bt709, transfer bt709, range pc", "sdr_from_hdr",
         tags("bt709", "bt709", "bt709", "pc")},
        {"cli_pq_depth", pq, depth, pqHdr, "as_is", tags("bt2020nc", "bt2020", "smpte2084", "tv")},
        {"cli_pq_through", pq, passthrough, pqHdr, "as_is", tags("bt2020nc", "bt2020", "smpte2084", "tv")},
        {"cli_wide_up", wide, upscale, "the codes as they are, under the source's tags - matrix bt2020nc, primaries bt2020, transfer bt709, range tv",
         "codes", tags("bt2020nc", "bt2020", "bt709", "tv")},
        {"cli_log_up", logClip, upscale, "the codes as they are, under the source's tags - matrix bt2020nc, primaries bt2020, transfer log100, range tv",
         "codes", tags("bt2020nc", "bt2020", "log100", "tv")},
        {"cli_wide_depth", wide, depth, "the source as it is, with its colour tags - matrix bt2020nc, primaries bt2020, transfer bt709, range tv", "as_is",
         tags("bt2020nc", "bt2020", "bt709", "tv")},
        {"cli_p3_through", p3, passthrough, "the source as it is, with its HDR - matrix bt2020nc, primaries smpte432, transfer smpte2084, range tv", "as_is",
         tags("bt2020nc", "smpte432", "smpte2084", "tv")},
    };
    for (const Said& s : said) {
        INFO(s.name);
        const CliPlan p = cli(s.clip, s.name, s.args);
        INFO(output(p));
        CHECK(p.code == 0);
        CHECK(colourLines(p) == std::vector<std::string>{"colour: " + s.words});
        const auto encode = std::find_if(p.lines.begin(), p.lines.end(), [](const std::string& l) { return l.rfind("encode: ffv1", 0) == 0; });
        REQUIRE(encode != p.lines.end());
        REQUIRE(encode + 1 != p.lines.end());
        CHECK(encode[1] == "colour: " + s.words);  // right after the encoder's line
        REQUIRE(p.json.is_object());
        CHECK(p.json.value("colour", nlohmann::json()) == nlohmann::json{{"domain", s.domain}, {"tags", s.tags}});
    }
    // P3 PQ with a stage on: refused before any plan; no result (--no-encode); an SDR source - no line, no "colour" in the JSON
    const CliPlan p3Up = cli(p3, "cli_p3_up", upscale);
    {
        INFO(output(p3Up));
        CHECK(p3Up.code != 0);
        CHECK(std::any_of(p3Up.lines.begin(), p3Up.lines.end(), [](const std::string& l) { return l.find("HDR PQ under primaries smpte432") != std::string::npos; }));
        CHECK(colourLines(p3Up).empty());
        CHECK_FALSE(p3Up.json.contains("colour"));
    }
    std::vector<std::string> noEncodeArgs = upscale;
    noEncodeArgs.push_back("--no-encode");
    for (const auto& [name, clip, args] : {std::tuple{"cli_pq_noenc", pq, noEncodeArgs}, std::tuple{"cli_sdr_up", sdr, upscale}}) {
        INFO(name);
        const CliPlan p = cli(clip, name, args);
        INFO(output(p));
        CHECK(p.code == 0);
        CHECK(colourLines(p).empty());
        REQUIRE(p.json.is_object());
        CHECK(p.json.contains("encode"));
        CHECK_FALSE(p.json.contains("colour"));
    }
}

// I25 (tc-plan §7.2, question 4 (a), ред. №6): the guides and the scene list of a stage off, read as they are, made before the source's
// colour was read - a guide labelled by `process` before TC-2 is refused (its stage remakes it), one without a label is noted (each once,
// however many stages read it), a scene list of another reading is noted; a PQ source shown turned the same. An SDR project's old guide
// is nothing.
TEST_CASE("Inputs of a stage off made before TC: an error if labelled, a note if not, a note for the scene list, nothing for SDR",
          "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("inputs_off");
    // depth_dlss of `w` x `h`, 8 frames, labelled `label` ("": none)
    auto guide = [](const std::filesystem::path& root, uint32_t w, uint32_t h, const std::string& label) {
        std::filesystem::remove_all(root / "depth_dlss");
        Manifest m = Manifest::ForPass(PassKind::DepthDlss, w, h, FileFormat::Exr);
        m.sourceFormat = label;
        PassWriter wr(root / "depth_dlss", m);
        for (int64_t f = 0; f < 8; ++f) wr.WriteFrame(f, MakePassImage(PassKind::DepthDlss, w, h));
        wr.Finish();
    };
    // the scene list of `clip` found under `label`
    auto sceneList = [](const std::filesystem::path& clip, const std::filesystem::path& root, const std::string& label) {
        VideoDecoder dec(clip);
        ScenesStageOptions s;
        s.outputDir = root;
        s.sourceFile = clip.filename().string();
        s.sourceHash = "sha256:" + Sha256File(clip);
        s.sourceFormat = label;
        AnalyseScenes(dec, s);
    };
    const std::string labelled = "Пасс depth_dlss (стадия «Глубина») сделан до учёта цвета HDR-источника: включите эту стадию или удалите пасс";
    struct Case {
        const char* name;
        DisplayOrientation turn;
        uint32_t w, h;      // the frame as shown
        const char* layout;  // the label's layout and turn
    };
    for (const Case& c : {Case{"unturned", {}, 64, 48, "yuv420p10"}, Case{"turned", {90, false}, 48, 64, "yuv420p10+r90"}}) {
        INFO(c.name);
        const auto clip = PqCutsClip(dir / (std::string(c.name) + ".mkv"), c.turn);
        const auto root = dir / (std::string(c.name) + "_passes");
        ProcessOptions o = OnlyStages(clip, root, {"nr"});  // NR reads the guides and the scene list; depth, flow and scenes off
        ApplyParamSpec(o.stages, "nr.backend=stub");
        std::filesystem::create_directories(root);
        // labelled by `process` before TC-2 (the layout and the turn, no colour token): refused, before anything runs
        guide(root, c.w, c.h, c.layout);
        const ProcessPlan refused = PlanProcess(o);
        CHECK(Decision(refused, "nr").error == labelled);
        CHECK_FALSE(HasKey(refused.warnings, "convert.guide_unlabelled"));
        CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring(labelled));
        CHECK_FALSE(std::filesystem::exists(root / "color_nr"));
        // the guide token of this reading: taken
        guide(root, c.w, c.h, std::string(c.layout) + "+g.pq.sdr1");
        const ProcessPlan taken = PlanProcess(o);
        CHECK(Decision(taken, "nr").error.empty());
        CHECK_FALSE(HasKey(taken.warnings, "convert.guide_unlabelled"));
        // no label: noted once, though DLSS reads it too
        guide(root, c.w, c.h, "");
        ProcessOptions two = o;
        ApplyParamSpec(two.stages, "upscale.backend=dlss");
        const ProcessPlan unlabelled = PlanProcess(two);
        CHECK(Decision(unlabelled, "nr").error.empty());
        CHECK(Decision(unlabelled, "upscale").inputs.count("depth_dlss") == 1);
        const auto count = std::count_if(unlabelled.warnings.begin(), unlabelled.warnings.end(), [](const PlanNote& n) { return n.key == "convert.guide_unlabelled"; });
        CHECK(count == 1);
        REQUIRE(HasKey(unlabelled.warnings, "convert.guide_unlabelled"));
        CHECK_THAT(NoteOf(unlabelled.warnings, "convert.guide_unlabelled")->text, ContainsSubstring("depth_dlss carries no label of the source's colour"));
        const ProcessResult run = RunProcess(o);  // the run says it too, and goes on
        CHECK(Report(run, "nr").status == "ran");
        CHECK(Has(run.warnings, "depth_dlss carries no label of the source's colour"));
        // the scene list found on another reading: a note, no error; under the guide token: nothing
        sceneList(clip, root, c.layout);
        const ProcessPlan before = PlanProcess(o);
        REQUIRE(Decision(before, "nr").inputs.count(kScenesPass) == 1);
        CHECK(Decision(before, "nr").error.empty());
        REQUIRE(HasKey(before.warnings, "convert.scenes_before"));
        CHECK_THAT(NoteOf(before.warnings, "convert.scenes_before")->text, ContainsSubstring("the source read as " + std::string(c.layout)));
        std::filesystem::remove_all(root / kScenesPass);
        sceneList(clip, root, std::string(c.layout) + "+g.pq.sdr1");
        CHECK_FALSE(HasKey(PlanProcess(o).warnings, "convert.scenes_before"));
    }
    // an SDR project: its old guide, with or without its label - neither an error nor a note
    const auto sdr = WriteClip(dir / "sdr.mkv", Small("ffv1", "yuv420p10le", 8));
    const auto root = dir / "sdr_passes";
    ProcessOptions o = OnlyStages(sdr, root, {"nr"});
    ApplyParamSpec(o.stages, "nr.backend=stub");
    std::filesystem::create_directories(root);
    for (const char* label : {"", "yuv420p10", "yuv420p"}) {
        INFO("label '" << label << "'");
        guide(root, 64, 48, label);
        const ProcessPlan p = PlanProcess(o);
        CHECK(Decision(p, "nr").inputs.count("depth_dlss") == 1);
        CHECK(Decision(p, "nr").error.empty());
        CHECK_FALSE(HasConvert(p.warnings));
    }
}

// I25, the other branches of the stage-off inputs (TC-2 review r3; S5's D-S5-3 / D-S5-4), by the plan alone: a guide labelled with another
// reading's colour token (made when the source read as HLG) is refused in its own words; mv_dlss of flow off is judged as depth_dlss of
// depth off; a wide-gamut or log source's guide made before its colour was read is refused without «HDR-»; fg reads the guides by DLSS-G
// only (blend: neither an error nor a note); a scene list without a label (an earlier version's) is noted as such
TEST_CASE("Inputs of a stage off: another reading's token, the vectors, wide gamut and log, fg without DLSS-G, an unlabelled scene list",
          "[integration][hdr][sdr1][process]") {
    const auto dir = Dir("inputs_off_branches");
    // the guide `pass` (depth_dlss / mv_dlss) of 64 x 48, 8 frames, labelled `label` ("": none)
    auto guide = [](const std::filesystem::path& root, const char* pass, const std::string& label) {
        const PassKind kind = std::string(pass) == "mv_dlss" ? PassKind::MvDlss : PassKind::DepthDlss;
        std::filesystem::remove_all(root / pass);
        Manifest m = Manifest::ForPass(kind, 64, 48, FileFormat::Exr);
        m.sourceFormat = label;
        PassWriter wr(root / pass, m);
        for (int64_t f = 0; f < 8; ++f) wr.WriteFrame(f, MakePassImage(kind, 64, 48));
        wr.Finish();
    };
    const auto refusal = [](const char* pass, const char* stage, const char* made) {
        return "Пасс " + std::string(pass) + " (стадия «" + stage + "») " + made + ": включите эту стадию или удалите пасс";
    };
    const auto clip = PqCutsClip(dir / "pq.mkv");
    const auto root = dir / "passes";
    std::filesystem::create_directories(root);
    ProcessOptions nr = OnlyStages(clip, root, {"nr"});  // NR reads both guides and the scene list; depth, flow and scenes off
    ApplyParamSpec(nr.stages, "nr.backend=stub");
    // another reading's token: refused, not as one made before the colour was read
    guide(root, "depth_dlss", "yuv420p10+g.hlg.sdr1");
    const ProcessPlan hlg = PlanProcess(nr);
    REQUIRE(Decision(hlg, "nr").inputs.count("depth_dlss") == 1);
    CHECK(Decision(hlg, "nr").error == refusal("depth_dlss", "Глубина", "сделан при другом чтении цвета источника"));
    CHECK_FALSE(HasKey(hlg.warnings, "convert.guide_unlabelled"));
    std::filesystem::remove_all(root / "depth_dlss");
    // the vectors of flow off: labelled before TC-2 refused, this reading's taken, unlabelled noted
    guide(root, "mv_dlss", "yuv420p10");
    const ProcessPlan mvBefore = PlanProcess(nr);
    REQUIRE(Decision(mvBefore, "nr").inputs.count("mv_dlss") == 1);
    CHECK(Decision(mvBefore, "nr").error == refusal("mv_dlss", "Векторы движения", "сделан до учёта цвета HDR-источника"));
    guide(root, "mv_dlss", "yuv420p10+g.pq.sdr1");
    CHECK(Decision(PlanProcess(nr), "nr").error.empty());
    guide(root, "mv_dlss", "");
    const ProcessPlan mvUnlabelled = PlanProcess(nr);
    CHECK(Decision(mvUnlabelled, "nr").error.empty());
    REQUIRE(HasKey(mvUnlabelled.warnings, "convert.guide_unlabelled"));
    CHECK_THAT(NoteOf(mvUnlabelled.warnings, "convert.guide_unlabelled")->text, ContainsSubstring("mv_dlss carries no label of the source's colour"));
    CHECK_THAT(NoteOf(mvUnlabelled.warnings, "convert.guide_unlabelled")->text, ContainsSubstring("switch the stage flow on"));
    std::filesystem::remove_all(root / "mv_dlss");
    // a scene list without a label: found on a source an earlier version read
    {
        VideoDecoder dec(clip);
        ScenesStageOptions s;
        s.outputDir = root;
        s.sourceFile = clip.filename().string();
        s.sourceHash = "sha256:" + Sha256File(clip);
        AnalyseScenes(dec, s);
    }
    REQUIRE(Manifest::Load(root / kScenesPass).sourceFormat.empty());
    const ProcessPlan scenes = PlanProcess(nr);
    REQUIRE(Decision(scenes, "nr").inputs.count(kScenesPass) == 1);
    CHECK(Decision(scenes, "nr").error.empty());
    REQUIRE(HasKey(scenes.warnings, "convert.scenes_before"));
    CHECK_THAT(NoteOf(scenes.warnings, "convert.scenes_before")->text, ContainsSubstring("found on a source read by an earlier version, not on the picture"));
    std::filesystem::remove_all(root / kScenesPass);

    // fg alone: blend reads no guide - an old one is neither an error nor a note; DLSS-G reads it - refused
    ProcessOptions fg = OnlyStages(clip, root, {"fg"});
    ApplyParamSpec(fg.stages, "fg.backend=blend");
    for (const char* label : {"yuv420p10", ""}) {
        INFO("fg blend, label '" << label << "'");
        guide(root, "depth_dlss", label);
        const ProcessPlan blend = PlanProcess(fg);
        REQUIRE(Decision(blend, "fg").inputs.count("depth_dlss") == 1);
        CHECK(Decision(blend, "fg").error.empty());
        CHECK_FALSE(HasKey(blend.warnings, "convert.guide_unlabelled"));
    }
    guide(root, "depth_dlss", "yuv420p10");
    ApplyParamSpec(fg.stages, "fg.backend=dlssg");
    CHECK(Decision(PlanProcess(fg), "fg").error == refusal("depth_dlss", "Глубина", "сделан до учёта цвета HDR-источника"));

    // wide gamut and log: their guide of before is refused without «HDR-»; their own token taken
    for (const auto& [name, tags, token] : {std::tuple{"wide", Tags(9, 9, 1), "+g.2020"}, std::tuple{"log", Tags(9, 9, 9), "+g.log"}}) {
        INFO(name);
        ClipSpec spec = Small("ffv1", "yuv420p10le", 8);
        spec.color = tags;
        const auto source = WriteClip(dir / (std::string(name) + ".mkv"), spec);
        const auto passes = dir / (std::string(name) + "_passes");
        std::filesystem::create_directories(passes);
        ProcessOptions o = OnlyStages(source, passes, {"nr"});
        ApplyParamSpec(o.stages, "nr.backend=stub");
        guide(passes, "depth_dlss", "yuv420p10");
        CHECK(Decision(PlanProcess(o), "nr").error == refusal("depth_dlss", "Глубина", "сделан до учёта цвета источника"));
        guide(passes, "depth_dlss", std::string("yuv420p10") + token);
        CHECK(Decision(PlanProcess(o), "nr").error.empty());
    }
}

// I31 (tc-plan §7.2, D12, D21): into AVI (no colour tags) - wide gamut codes are refused before any stage (players would show them as
// BT.709); SDR from HDR is written as any SDR video, with the note that players take the matrix there by the frame height. Into MKV, or by
// NVENC (its own tags in the stream), no such note.
TEST_CASE("Into AVI: wide gamut refused before any stage, SDR from HDR written with a note", "[integration][hdr][sdr1][process][result]") {
    const auto dir = Dir("avi");
    ClipSpec wideSpec = Small();
    wideSpec.color = Tags(9, 9, 1);
    const auto wide = WriteFlatClip(dir / "wide.mkv", wideSpec, FlatPicture{{600, 400, 700}, {}});
    ProcessOptions w = OnlyStages(wide, dir / "wide_passes", {"upscale"});
    w.output = dir / "wide.avi";
    try {
        RunProcess(w);
        FAIL("wide gamut into AVI not refused");
    } catch (const ColourUnsupported& e) {
        CHECK(e.kind == ColourStop::NoContainerTags);
        CHECK_THAT(std::string(e.what()), ContainsSubstring("wide gamut SDR needs its colour tags, and avi has no place for them"));
    }
    CHECK_THROWS_AS(PlanProcess(w), ColourUnsupported);
    CHECK_FALSE(std::filesystem::exists(w.passesRoot));
    CHECK_FALSE(std::filesystem::exists(w.output));

    const auto pq = WriteFlatClip(dir / "pq.mkv", PqFfv1Spec(), FlatPicture{kGrey573, {}});
    ProcessOptions p = OnlyStages(pq, dir / "pq_passes", {"upscale"});
    p.output = dir / "pq.avi";
    p.settingsNote = false;
    const ProcessPlan aviPlan = PlanProcess(p);
    const PlanNote* untagged = NoteOf(aviPlan.warnings, "encode.untagged_matrix");
    REQUIRE(untagged);
    CHECK(untagged->level == "warning");
    CHECK(untagged->text ==
          "avi keeps no colour tags: players take the matrix by the frame height (BT.601 below 720 lines), the result is BT.709 - write .mp4, .mov or .mkv");
    const ProcessResult r = RunProcess(p);
    CHECK(std::filesystem::exists(p.output));
    CHECK(Has(r.warnings, "avi keeps no colour tags"));
    p.output = dir / "pq_out.mkv";
    CHECK_FALSE(HasKey(PlanProcess(p).warnings, "encode.untagged_matrix"));
    p.output = dir / "nv.avi";
    p.codec = "h264_nvenc";  // writes its tags into the stream
    CHECK_FALSE(HasKey(PlanProcess(p).warnings, "encode.untagged_matrix"));
}

// ---- export and compare: an HDR source's codes as they are, SDR from HDR when asked, the domain compare measures in ----

// I21 (tc-plan §4.5, §7.2): export of a PQ clip writes its codes as they are by default and with --dynamic-range hdr (pq / bt2020: the
// frames of the codes' decode bit for bit), SDR BT.709 from HDR with --dynamic-range sdr and the comfyui preset (srgb / bt709: the frames of
// Colour()); a wide-gamut source has no SDR; --matrix bt2020 is taken; the export of a source turning SDR stops at its first SDR frame.
// A pass folder is exported as it holds: its pq or hlg codes go as they are (by default and with hdr) and are not turned into SDR (D13;
// under P3 without the hint to the video, which has no SDR of them either: review r1 of TC-2), an SDR one has no HDR codes, wide and log
// ones go as they are, with no SDR, hdr or comfyui (review r9). The SDR source's manifest is TC-1's guard I28 (test_sdr_guards.cpp).
TEST_CASE("export of PQ: codes by default, SDR for comfyui and --dynamic-range sdr, --matrix bt2020", "[integration][hdr][sdr1][cli][export]") {
    const auto dir = Dir("export");
    const auto pq = PqFfv1(dir, "pq.mkv");
    const std::string p = pq.string();
    auto exported = [&](const std::string& name, const std::string& input, std::vector<std::string> extra) {
        std::vector<std::string> args{"export", "-i", input, "-o", (dir / name).string()};
        args.insert(args.end(), extra.begin(), extra.end());
        const CliRun r = RunAll(args, dir / (name + ".log"));
        INFO(r.out);
        REQUIRE(r.code == 0);
        return ReadJson(dir / name / Manifest::kFileName);
    };
    auto refused = [&](const std::string& name, std::vector<std::string> args, const std::string& text) {
        args.insert(args.end(), {"-o", (dir / name).string()});
        const CliRun r = RunAll(args, dir / (name + ".log"));
        INFO(r.out);
        CHECK(r.code != 0);
        CHECK_THAT(r.out, ContainsSubstring(text));
        CHECK_FALSE(std::filesystem::exists(dir / name / Manifest::kFileName));
        return r.out;
    };
    // the frames of `clip` decoded by the product with `decode`, against the export in `folder`: bit for bit (both F16)
    auto sameFrames = [&](const std::filesystem::path& clip, const std::filesystem::path& folder, const ColorInfo& decode) {
        const std::vector<CpuFrame> frames = DecodeAll(clip);
        const PassReader r = PassReader::Open(folder);
        REQUIRE(r.Man().frameCount == static_cast<int64_t>(frames.size()));
        for (size_t i = 0; i < frames.size(); ++i) {
            INFO("frame " << i);
            REQUIRE(r.ReadFrame(static_cast<int64_t>(i)).data == YuvToRgb(frames[i], decode, PixelType::F16).data);
        }
    };
    VideoDecoder probe(pq);
    const ColorPlan plan = ResolveColor(probe.Info());
    const ColorInfo codes2020{ColorMatrix::Bt2020, ColorRange::Limited};
    // the codes, by default and with hdr
    for (const char* mode : {"auto", "hdr"}) {
        INFO(mode);
        const std::string name = std::string("codes_") + mode;
        nlohmann::json j = exported(name, p, {"--dynamic-range", mode});
        CHECK(j["colorspace"] == "pq");
        CHECK(j["primaries"] == "bt2020");
        CHECK(j["pixel_type"] == "f16");
        CHECK(j["stage_params"].dump() == std::string(R"({"dynamic_range":")") + mode + R"(","matrix":"bt2020","range":"limited"})");
        CHECK_FALSE(j["source"].contains("format"));  // export labels nothing
        sameFrames(pq, dir / name, codes2020);
    }
    CHECK(exported("codes", p, {})["stage_params"]["dynamic_range"] == "auto");  // the default
    // SDR BT.709 from HDR
    nlohmann::json sdr = exported("sdr", p, {"--dynamic-range", "sdr"});
    CHECK(sdr["colorspace"] == "srgb");
    CHECK(sdr["primaries"] == "bt709");
    CHECK(sdr["stage_params"].dump() == R"({"dynamic_range":"sdr","matrix":"bt2020","range":"limited"})");
    REQUIRE(plan.Colour().convert == Convert::HdrToSdr1);
    sameFrames(pq, dir / "sdr", plan.Colour());
    CHECK(PassReader::Open(dir / "sdr").ReadFrame(0).data != PassReader::Open(dir / "codes").ReadFrame(0).data);  // converted, not the codes
    nlohmann::json comfy = exported("comfy", p, {"--preset", "comfyui"});
    CHECK(comfy["colorspace"] == "srgb");
    CHECK(comfy["primaries"] == "bt709");
    CHECK(comfy["format"] == "png16");
    CHECK(comfy["stage_params"]["dynamic_range"] == "sdr");
    {
        const PassImage png = PassReader::Open(dir / "comfy").ReadFrame(2), half = PassReader::Open(dir / "sdr").ReadFrame(2);
        REQUIRE(png.type == PixelType::U16);
        double maxErr = 0.0;
        for (uint32_t y = 0; y < 48; ++y)
            for (uint32_t x = 0; x < 64; ++x)
                for (size_t c = 0; c < 3; ++c) maxErr = std::max(maxErr, std::fabs(png.Get(x, y, c) / 65535.0 - half.Get(x, y, c)));
        CHECK(maxErr <= 1.0 / 65535.0);  // the SDR frames, not the codes
    }
    // hdr with comfyui is an error of the arguments (before the video is opened); a mode that does not exist
    refused("hdr_comfy", {"export", "-i", p, "--preset", "comfyui", "--dynamic-range", "hdr"},
            "export: --dynamic-range hdr does not go with the comfyui preset: it takes SDR");
    refused("bad_mode", {"export", "-i", p, "--dynamic-range", "hdr10"}, "--dynamic-range must be auto|hdr|sdr");
    // --matrix bt2020 on an SDR clip (by the height BT.601): taken, its manifest the legacy one with that matrix
    const auto sdrClip = WriteClip(dir / "sdr.mkv", Small("ffv1", "yuv420p10le", 2));
    nlohmann::json m2020 = exported("sdr2020", sdrClip.string(), {"--matrix", "bt2020"});
    CHECK(m2020["colorspace"] == "srgb");
    CHECK_FALSE(m2020.contains("primaries"));
    CHECK(m2020["stage_params"].dump() == R"({"matrix":"bt2020","range":"limited"})");
    sameFrames(sdrClip, dir / "sdr2020", codes2020);
    refused("bad_matrix", {"export", "-i", sdrClip.string(), "--matrix", "bt2100"}, "--matrix must be bt601|bt709|bt2020|auto");
    // a wide-gamut source: its codes under its tags, no SDR of them
    const auto wide = PqFfv1(dir, "wide.mkv", {}, Tags(9, 9, 1));
    nlohmann::json w = exported("wide", wide.string(), {});
    CHECK(w["colorspace"] == "srgb");
    CHECK(w["primaries"] == "bt2020");
    CHECK(w["stage_params"].dump() == R"({"dynamic_range":"auto","matrix":"bt2020","range":"limited"})");
    sameFrames(wide, dir / "wide", codes2020);
    refused("wide_sdr", {"export", "-i", wide.string(), "--dynamic-range", "sdr"},
            "export: " + wide.string() + ": SDR is not available for wide gamut SDR: wide gamut and log curves are not converted - export its codes as "
                                         "they are without --dynamic-range sdr");
    // a pass folder exports as it holds
    const std::string codes = (dir / "codes").string();
    const std::string hint = "export: " + codes + ": the pass holds the HDR codes pq / bt2020 as they are, and a pass is not converted - SDR from HDR is "
                                                  "read from the video: export --input <video> --preset comfyui (or --dynamic-range sdr)";
    refused("from_codes_comfy", {"export", "--from-dir", codes, "--preset", "comfyui"}, hint);
    refused("from_codes_sdr", {"export", "--from-dir", codes, "--dynamic-range", "sdr"}, hint);
    {  // pq codes under other primaries (P3, export's codes of a 9/12/16 source): the video has no SDR of them either - no hint to it
        ColourPassSpec p3Spec;
        p3Spec.kind = PassKind::ColorSource;
        p3Spec.colorspace = "pq";
        p3Spec.primaries = "smpte432";
        const std::string p3 = WriteColourPass(dir / "p3_pass", p3Spec).string();
        const std::string p3Held = "export: " + p3 + ": the pass holds the HDR codes pq / smpte432 as they are, and HDR under primaries smpte432 has "
                                                      "no SDR reading yet - it comes with HDR results (a later version); export its codes as they are without ";
        // the preset alone: the advice names the preset alone, not a --dynamic-range the user did not give (review r8)
        CHECK_THAT(refused("from_p3_comfy", {"export", "--from-dir", p3, "--preset", "comfyui"}, p3Held + "the comfyui preset"),
                   !ContainsSubstring("export --input <video>") && !ContainsSubstring("the comfyui preset and --dynamic-range sdr"));
        CHECK_THAT(refused("from_p3_sdr", {"export", "--from-dir", p3, "--dynamic-range", "sdr"}, p3Held + "--dynamic-range sdr"),
                   !ContainsSubstring("export --input <video>"));
        refused("from_p3_both", {"export", "--from-dir", p3, "--preset", "comfyui", "--dynamic-range", "sdr"},
                p3Held + "the comfyui preset and --dynamic-range sdr");
        p3Spec.primaries = "bt709";  // PQ under BT.709 primaries has an SDR reading: the hint to the video
        const std::string pq709 = WriteColourPass(dir / "pq709_pass", p3Spec).string();
        refused("from_pq709_comfy", {"export", "--from-dir", pq709, "--preset", "comfyui"},
                "export: " + pq709 + ": the pass holds the HDR codes pq / bt709 as they are, and a pass is not converted - SDR from HDR is read from "
                                     "the video: export --input <video> --preset comfyui (or --dynamic-range sdr)");
    }
    {
        const CliRun r = RunAll({"export", "--from-dir", codes, "-o", (dir / "from_codes").string(), "--format", "png16"}, dir / "from_codes.log");
        INFO(r.out);
        REQUIRE(r.code == 0);
        nlohmann::json j = ReadJson(dir / "from_codes" / Manifest::kFileName);
        CHECK(j["colorspace"] == "pq");
        CHECK(j["primaries"] == "bt2020");
        CHECK(j["stage_params"]["dynamic_range"] == "auto");
    }
    {  // the SDR from HDR folder is SDR BT.709: comfyui takes it, it has no HDR codes
        const CliRun r = RunAll({"export", "--from-dir", (dir / "sdr").string(), "-o", (dir / "from_sdr").string(), "--preset", "comfyui"}, dir / "from_sdr.log");
        INFO(r.out);
        CHECK(r.code == 0);
    }
    refused("from_sdr_hdr", {"export", "--from-dir", (dir / "sdr").string(), "--dynamic-range", "hdr"},
            "export: " + (dir / "sdr").string() + ": the pass is SDR (srgb / bt709): it holds no HDR codes - export it without --dynamic-range hdr");
    refused("from_legacy_hdr", {"export", "--from-dir", (dir / "sdr2020").string(), "--dynamic-range", "hdr"},
            "export: " + (dir / "sdr2020").string() + ": the pass is SDR (srgb): it holds no HDR codes - export it without --dynamic-range hdr");
    const std::string wideDir = (dir / "wide").string();
    refused("from_wide_hdr", {"export", "--from-dir", wideDir, "--dynamic-range", "hdr"},
            "export: " + wideDir + ": the pass is not HDR (srgb / bt2020): its codes are written as they are anyway - export it without --dynamic-range hdr");
    refused("from_wide_comfy", {"export", "--from-dir", wideDir, "--preset", "comfyui"},
            "export: " + wideDir + ": the comfyui preset takes SDR BT.709, and the pass holds srgb / bt2020 codes, which are not converted - export them as "
                                   "they are without the preset");
    ColourPassSpec logSpec;
    logSpec.kind = PassKind::ColorSource;
    logSpec.colorspace = "log";
    logSpec.primaries = "bt2020";
    const std::string logDir = WriteColourPass(dir / "log_pass", logSpec).string();
    refused("from_log_sdr", {"export", "--from-dir", logDir, "--dynamic-range", "sdr"},
            "export: " + logDir + ": SDR is not available for the log / bt2020 codes of the pass: wide gamut and log curves are not converted - export them "
                                  "as they are without --dynamic-range sdr");
    // the rest of the folder grid (review r9 of TC-2): HLG codes go as pq's do, pq with hdr too; wide and log export as they hold
    auto exportedFrom = [&](const std::string& name, const std::string& folder, std::vector<std::string> extra, const char* cs, const char* primaries) {
        std::vector<std::string> args{"export", "--from-dir", folder, "-o", (dir / name).string()};
        args.insert(args.end(), extra.begin(), extra.end());
        const CliRun r = RunAll(args, dir / (name + ".log"));
        INFO(r.out);
        REQUIRE(r.code == 0);
        nlohmann::json j = ReadJson(dir / name / Manifest::kFileName);
        CHECK(j["colorspace"] == cs);
        CHECK(j["primaries"] == primaries);
    };
    REQUIRE(exported("hlg", PqFfv1(dir, "hlg.mkv", {}, Tags(9, 9, 18)).string(), {})["colorspace"] == "hlg");
    const std::string hlgDir = (dir / "hlg").string();
    exportedFrom("from_hlg_auto", hlgDir, {}, "hlg", "bt2020");
    exportedFrom("from_hlg_hdr", hlgDir, {"--dynamic-range", "hdr"}, "hlg", "bt2020");
    const std::string hlgHint = "export: " + hlgDir + ": the pass holds the HDR codes hlg / bt2020 as they are, and a pass is not converted - SDR from HDR "
                                                      "is read from the video: export --input <video> --preset comfyui (or --dynamic-range sdr)";
    refused("from_hlg_comfy", {"export", "--from-dir", hlgDir, "--preset", "comfyui"}, hlgHint);
    refused("from_hlg_sdr", {"export", "--from-dir", hlgDir, "--dynamic-range", "sdr"}, hlgHint);
    {  // hlg under P3: no SDR reading in the video either - no hint to it
        ColourPassSpec hlgP3;
        hlgP3.kind = PassKind::ColorSource;
        hlgP3.colorspace = "hlg";
        hlgP3.primaries = "smpte432";
        const std::string hlgP3Dir = WriteColourPass(dir / "hlg_p3_pass", hlgP3).string();
        CHECK_THAT(refused("from_hlg_p3_comfy", {"export", "--from-dir", hlgP3Dir, "--preset", "comfyui"},
                           "export: " + hlgP3Dir + ": the pass holds the HDR codes hlg / smpte432 as they are, and HDR under primaries smpte432 has "
                                                   "no SDR reading yet - it comes with HDR results (a later version); export its codes as they are "
                                                   "without the comfyui preset"),
                   !ContainsSubstring("export --input <video>"));
        exportedFrom("from_hlg_p3_auto", hlgP3Dir, {}, "hlg", "smpte432");  // review r11: the codes under P3 go as they are
    }
    // review r11 of TC-2: the P3 codes folder exports as it holds (auto, hdr) - only SDR from it is refused
    exportedFrom("from_p3_auto", (dir / "p3_pass").string(), {}, "pq", "smpte432");
    exportedFrom("from_p3_hdr", (dir / "p3_pass").string(), {"--dynamic-range", "hdr"}, "pq", "smpte432");
    exportedFrom("from_codes_hdr", codes, {"--dynamic-range", "hdr"}, "pq", "bt2020");
    exportedFrom("from_wide", wideDir, {}, "srgb", "bt2020");  // not turned into SDR, not refused
    exportedFrom("from_log", logDir, {}, "log", "bt2020");
    refused("from_log_hdr", {"export", "--from-dir", logDir, "--dynamic-range", "hdr"},
            "export: " + logDir + ": the pass is not HDR (log / bt2020): its codes are written as they are anyway - export it without --dynamic-range hdr");
    refused("from_log_comfy", {"export", "--from-dir", logDir, "--preset", "comfyui"},
            "export: " + logDir + ": the comfyui preset takes SDR BT.709, and the pass holds log / bt2020 codes, which are not converted - export them as "
                                  "they are without the preset");
    refused("from_wide_sdr", {"export", "--from-dir", wideDir, "--dynamic-range", "sdr"},
            "export: " + wideDir + ": SDR is not available for the srgb / bt2020 codes of the pass: wide gamut and log curves are not converted - export "
                                   "them as they are without --dynamic-range sdr");
    {  // a pass of no colour has no dynamic range
        Manifest mask = Manifest::ForPass(PassKind::Mask, 8, 4, FileFormat::Png);
        PassWriter writer(dir / "mask", mask);
        writer.WriteFrame(0, MakePassImage(PassKind::Mask, 8, 4, PixelType::U8));
        writer.Finish();
    }
    refused("from_mask_sdr", {"export", "--from-dir", (dir / "mask").string(), "--dynamic-range", "sdr"},
            "export: --dynamic-range applies to colour passes (" + (dir / "mask").string() + " holds mask)");
    // a PQ source whose frames turn SDR at frame 6: its export stops there; the frames before it are exported
    ClipSpec turning = Small("prores_ks", "yuv422p10le", 10);
    turning.color = Tags(9, 9, 16);
    turning.frameColor = [](int64_t i) { return i < 6 ? Tags(9, 9, 16) : Tags(1, 1, 1); };
    const auto turningClip = WriteFlatClip(dir / "turning.mov", turning, FlatPicture{kGrey573, {}});
    {
        const CliRun r = RunAll({"export", "-i", turningClip.string(), "-o", (dir / "turning").string()}, dir / "turning.log");
        INFO(r.out);
        CHECK(r.code != 0);
        CHECK_THAT(r.out, ContainsSubstring("export: " + turningClip.string() + ": frame 6 and on are SDR"));
        CHECK_FALSE(std::filesystem::exists(dir / "turning" / "color_source_000006.exr"));  // no SDR frame under pq
    }
    CHECK(exported("turning_head", turningClip.string(), {"--range", "0-5"})["frame_count"] == 6);
}

// I22 (tc-plan §4.5, §7.2, D9): compare reads a video in its domain - a PQ one as its codes (MeasureDecode), not as SDR from HDR. Against
// its own export (the codes in half floats) the frames agree to the rounding of F16 (PSNR >= 70 dB: compare reads the video in F32, so
// never infinite); against its SDR from HDR the domains differ - a warning and a low PSNR. Y weighs PQ codes by BT.709: said. The JSON
// names the domains (two SDR sources keep their JSON: TC-1's guard I30); SDR BT.709 from HDR and an SDR video are one domain, an SDR video
// and the codes of a wide gamut (one colorspace, other primaries) two.
TEST_CASE("compare measures codes: PQ against its exported codes agree, against SDR warns", "[integration][hdr][sdr1][cli][compare]") {
    const auto dir = Dir("compare");
    const auto pq = PqFfv1(dir, "pq.mkv");
    const std::string p = pq.string();
    REQUIRE(RunAll({"export", "-i", p, "-o", (dir / "codes").string()}, dir / "codes.log").code == 0);
    REQUIRE(RunAll({"export", "-i", p, "-o", (dir / "sdr").string(), "--dynamic-range", "sdr"}, dir / "sdr.log").code == 0);
    const std::string warning = "PSNR measures the difference of the domains";
    auto compare = [&](const std::string& ref, const std::string& test, const char* name) {
        const auto json = dir / (std::string(name) + ".json");
        const CliRun r = RunAll({"compare", "--ref", ref, "--test", test, "-q", "--json", json.string()}, dir / (std::string(name) + ".log"));
        INFO(r.out);
        REQUIRE(r.code == 0);
        return std::pair{r, ReadJson(json)};
    };
    auto domain = [](const char* cs, const char* primaries) { return nlohmann::json{{"colorspace", cs}, {"primaries", primaries}}; };
    auto domains = [&](const nlohmann::json& j, const char* ref, const char* refP, const char* test, const char* testP, bool same) {
        return j.contains("domain") && j.at("domain") == nlohmann::json{{"reference", domain(ref, refP)}, {"test", domain(test, testP)}, {"same", same}};
    };
    const auto [same, sj] = compare(p, (dir / "codes").string(), "codes");
    {
        INFO(same.out);
        CHECK(sj.at("summary").at("psnr_y_mean").get<double>() >= 70.0);
        CHECK(sj.at("summary").at("psnr_y_min").get<double>() >= 70.0);
        CHECK(sj.at("summary").at("psnr_rgb_mean").get<double>() >= 70.0);
        CHECK_THAT(same.out, !ContainsSubstring(warning));
        CHECK_THAT(same.out, ContainsSubstring("luma:        Y weighs the pq codes by BT.709 (0.2126, 0.7152, 0.0722)"));
        CHECK(domains(sj, "pq", "bt2020", "pq", "bt2020", true));
    }
    const auto [other, oj] = compare(p, (dir / "sdr").string(), "sdr");
    {
        INFO(other.out);
        CHECK(oj.at("summary").at("psnr_y_mean").get<double>() < 40.0);
        CHECK_THAT(other.out, ContainsSubstring("compare: --ref holds pq / bt2020 and --test srgb / bt709"));
        CHECK_THAT(other.out, ContainsSubstring(warning));
        CHECK_THAT(other.out, ContainsSubstring("luma:        Y weighs the pq codes by BT.709"));
        CHECK(domains(oj, "pq", "bt2020", "srgb", "bt709", false));
    }
    const auto [self, selfJ] = compare(p, p, "self");  // one video: one domain
    CHECK_THAT(self.out, !ContainsSubstring(warning));
    CHECK(domains(selfJ, "pq", "bt2020", "pq", "bt2020", true));
    // HLG (review r7 of TC-2): its codes are named hlg and weighed by BT.709 as well
    const auto hlg = PqFfv1(dir, "hlg.mkv", {}, Tags(9, 9, 18));
    REQUIRE(RunAll({"export", "-i", hlg.string(), "-o", (dir / "hlg").string()}, dir / "hlg.log").code == 0);
    const auto [hlgPair, hj] = compare(hlg.string(), (dir / "hlg").string(), "hlg_pair");
    CHECK_THAT(hlgPair.out, !ContainsSubstring(warning));
    CHECK_THAT(hlgPair.out, ContainsSubstring("luma:        Y weighs the hlg codes by BT.709 (0.2126, 0.7152, 0.0722)"));
    CHECK(domains(hj, "hlg", "bt2020", "hlg", "bt2020", true));
    // an SDR video against SDR BT.709 from HDR: one domain (unsaid primaries against bt709), no word of PQ
    const auto sdrClip = WriteClip(dir / "sdr.mkv", Small("ffv1", "yuv420p10le"));
    const auto [sdrPair, pj] = compare(sdrClip.string(), (dir / "sdr").string(), "sdr_pair");
    CHECK_THAT(sdrPair.out, !ContainsSubstring(warning));
    CHECK_THAT(sdrPair.out, !ContainsSubstring("luma:"));
    CHECK(domains(pj, "srgb", "", "srgb", "bt709", true));
    // review r11: the same pair the other way round - bt709 against unsaid is one domain from either side
    const auto [sdrPairBack, pbj] = compare((dir / "sdr").string(), sdrClip.string(), "sdr_pair_back");
    CHECK_THAT(sdrPairBack.out, !ContainsSubstring(warning));
    CHECK(domains(pbj, "srgb", "bt709", "srgb", "", true));
    // review r11: two videos, one off the SDR path (PQ against SDR): the domains are warned of, not the matrices - retagging would not help
    const auto [videos, vj] = compare(p, sdrClip.string(), "videos");
    CHECK_THAT(videos.out, ContainsSubstring(warning));
    CHECK_THAT(videos.out, !ContainsSubstring("decode with different colour matrices"));
    CHECK_THAT(videos.out, ContainsSubstring("luma:        Y weighs the pq codes by BT.709"));
    CHECK(domains(vj, "pq", "bt2020", "srgb", "", false));
    // one colorspace, other primaries (review r1 of TC-2): an SDR video against a wide-gamut export (srgb / bt2020) - two domains
    const auto wide = PqFfv1(dir, "wide.mkv", {}, Tags(9, 9, 1));
    REQUIRE(RunAll({"export", "-i", wide.string(), "-o", (dir / "wide").string()}, dir / "wide.log").code == 0);
    const auto [widePair, wj] = compare(sdrClip.string(), (dir / "wide").string(), "wide_pair");
    CHECK_THAT(widePair.out, ContainsSubstring("compare: --ref holds srgb and --test srgb / bt2020"));
    CHECK_THAT(widePair.out, ContainsSubstring(warning));
    CHECK_THAT(widePair.out, !ContainsSubstring("luma:"));  // no pq / hlg codes
    CHECK(domains(wj, "srgb", "", "srgb", "bt2020", false));
    // ICtCp: its codes nothing reads - compared as before (the SDR reading), no domain in its JSON
    const auto ictcp = PqFfv1(dir, "ictcp.mkv", {}, Tags(14, 9, 16)).string();
    const auto [ict, ij] = compare(ictcp, ictcp, "ictcp");
    CHECK_FALSE(ij.contains("domain"));
    CHECK_THAT(ict.out, !ContainsSubstring("luma:"));
}

// G2 (tc-plan §7.2) [gpu]: h264_nvenc writes the result of processing a PQ source as SDR BT.709 - 1/1/1 in its VUI and in MP4's colr -
// and the publish checks it back; no HDR record, no note of HDR in 8 bits. Run only with the user's consent and while CI is idle.
TEST_CASE("h264_nvenc result of PQ processing in MP4 is tagged 1/1/1 and published", "[integration][hdr][sdr1][process][gpu]") {
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("h264_nvenc")) SKIP("no NVIDIA GPU with h264_nvenc");
    }
    const auto dir = Dir("nvenc_sdr1");
    ClipHdr hdr;
    hdr.mastering = Mastering(1000);
    hdr.light = Cll{1000, 400};
    ClipSpec spec = PqFfv1Spec(hdr);
    spec.width = 320;  // NVENC's smallest is above 64x48
    spec.height = 192;
    const auto clip = WriteFlatClip(dir / "pq.mkv", spec, FlatPicture{kGrey573, {}});
    ProcessOptions o = OnlyStages(clip, dir / "passes", {"upscale"});
    o.codec = "h264_nvenc";
    o.output = dir / "pq.mp4";
    const ProcessResult r = RunProcess(o);
    CHECK(std::filesystem::exists(o.output));
    CHECK_FALSE(Has(r.warnings, "HDR in 8 bits"));
    const StreamSummary s = Summarize(o.output);
    CHECK(s.colorSpace == 1);
    CHECK(s.colorPrimaries == 1);
    CHECK(s.colorTrc == 1);
    CHECK(s.colorRange == 1);
    // colr, then the VUI alone (bitstreamOnly keeps the decoder from filling unsaid frame tags from MP4's colr) - tag by tag, not as a
    // RawTags: that compares the chroma location too, and FFmpeg's H.264 decoder says one (left) for every SPS with a VUI (review r9)
    CHECK(s.container.matrix == 1);
    CHECK(s.container.primaries == 1);
    CHECK(s.container.trc == 1);
    CHECK(s.container.range == 1);
    const RawTags vui = FrameColors(o.output, 1, true).at(0);
    CHECK(vui.matrix == 1);
    CHECK(vui.primaries == 1);
    CHECK(vui.trc == 1);
    CHECK(vui.range == 1);
    CHECK_FALSE(s.hdr.mdcv);
    CHECK_FALSE(s.hdr.cll);
}

#ifdef DLSSVID_WITH_CUDA
#include "io/VideoEncoder.h"
#include "stages/flow/OfaFlowEstimator.h"

// G1 (tc-plan §7.2) [gpu]: an 8-bit PQ HEVC under NVDEC hands out NV12 frames - its PQ codes. The flow of its SDR picture opens OFA for
// ABGR8 and uploads the host frames instead. The manifest shows only the drop of both halves (each alone still gives "abgr8"), the log an
// NV12 session falling back; U20 pins each half on its own.
// Run only with the user's consent and while CI is idle (tc-plan §4.8 p. 11).
TEST_CASE("OFA on 8-bit PQ HEVC with hwaccel cuda reads ABGR8", "[integration][hdr][sdr1][cli][flow][gpu]") {
    std::string reason;
    if (!OfaFlowEstimator::Available(&reason)) SKIP("OFA unavailable: " << reason);
    if (!VideoEncoder::EncoderAvailable("hevc_nvenc")) SKIP("hevc_nvenc unavailable");
    const auto dir = Dir("ofa_pq8");
    ClipSpec spec;
    spec.frames = 6;
    spec.width = 320;  // NVENC's smallest
    spec.height = 192;
    spec.codec = "hevc_nvenc";
    spec.pixFmt = "yuv420p";      // 8 bits: NV12 from NVDEC
    spec.color = Tags(9, 9, 16);  // into the VUI
    const auto clip = WriteClip(dir / "pq8.mp4", spec);
    {
        VideoDecoder probe(clip);
        REQUIRE(probe.Info().color.cls == SourceClass::Pq);
    }
    const auto out = dir / "passes";
    const CliRun r = RunAll({"flow", "--backend", "ofa", "--hwaccel", "cuda", "-i", clip.string(), "-o", out.string()}, dir / "flow.log");
    INFO(r.out);
    REQUIRE(r.code == 0);
    CHECK_THAT(r.out, !ContainsSubstring("re-initialising for ABGR8"));  // opened for ABGR8 from the start, not an NV12 session's fallback
    const Manifest raw = Manifest::Load(out / "mv_raw");
    CHECK(raw.stageParams.value("input", "") == "abgr8");
    CHECK(raw.sourceFormat == "yuv420p+g.pq.sdr1");
    CHECK(Manifest::Load(out / "mv_dlss").sourceFormat == "yuv420p+g.pq.sdr1");
}
#endif
