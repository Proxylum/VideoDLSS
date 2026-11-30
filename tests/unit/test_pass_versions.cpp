// Pass versions (stage 9, MR A) on synthetic pass folders: ids, retiring the current version to <pass>.v/, listing,
// switching versions (prefixes, errors, partial folders), gc that keeps the newest N and the referenced ones; what a stopped run
// leaves of a pass folder (PassDebris).

#include <catch2/catch_test_macros.hpp>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <stdexcept>
#include <utility>
#include <nlohmann/json.hpp>

#include "convert/ColorPlan.h"
#include "passes/Manifest.h"
#include "pipeline/PassDebris.h"
#include "pipeline/PassVersions.h"

using namespace dlssvid;

namespace {

std::filesystem::path Root(const char* name) {
    const std::filesystem::path d = std::filesystem::path(DLSSVID_TEST_TMP) / "pass_versions" / name;
    std::filesystem::remove_all(d);
    std::filesystem::create_directories(d);
    return d;
}

// A pass folder with a manifest and tiny dummy frame files (only their presence and size matter here).
void MakePass(const std::filesystem::path& root, const std::string& pass, const std::string& fp, const std::string& created, int frames,
              const std::map<std::string, std::string>& inputs = {}, const nlohmann::json& params = nlohmann::json::object()) {
    const auto kind = ParsePassKind(pass);
    Manifest m = Manifest::ForPass(kind ? *kind : PassKind::ColorSr, 4, 4, FileFormat::Raw);
    m.pass = pass;
    m.frameCount = frames;
    m.firstFrame = 0;
    m.lastFrame = frames - 1;
    m.sourceHash = "sha256:src";
    m.fingerprint = fp;
    m.created = created;
    m.inputs = inputs;
    m.paramsCanonical = params;
    m.tool = {{"backend", "stub"}};
    m.Save(root / pass);
    for (int i = 0; i < frames; ++i) std::ofstream(root / pass / m.FrameFileName(i), std::ios::binary) << std::string(16, 'x');
}

std::vector<std::string> Ids(const std::vector<PassVersionInfo>& v) {
    std::vector<std::string> out;
    for (const auto& x : v) out.push_back(x.current ? "current" : x.id);
    return out;
}

}  // namespace

TEST_CASE("PassVersionId, RetirePassVersion and ListPassVersions", "[unit][versions]") {
    const auto root = Root("retire");
    MakePass(root, "color_nr", "sha256:aaaa1111ffff", "2026-09-22T14:02:00Z", 3, {}, {{"intensity", 1}});
    CHECK(PassVersionId(Manifest::Load(root / "color_nr"), root / "color_nr") == "20260922-140200_aaaa1111");
    CHECK(PassHistoryDir(root, "color_nr") == root / "color_nr.v");
    CHECK(PassesUnderRoot(root) == std::vector<std::string>{"color_nr"});
    const auto cur = CurrentPassVersion(root, "color_nr");
    REQUIRE(cur);
    CHECK(cur->current);
    CHECK(cur->frames == 3);
    CHECK(cur->bytes > 0);
    CHECK(cur->params == nlohmann::json({{"intensity", 1}}));
    CHECK(cur->ToJson()["version"] == "current");
    CHECK(!CurrentPassVersion(root, "color_fg"));

    const auto id = RetirePassVersion(root, "color_nr");
    REQUIRE(id);
    CHECK(*id == "20260922-140200_aaaa1111");
    CHECK(!std::filesystem::exists(root / "color_nr"));
    CHECK(Manifest::Exists(root / "color_nr.v" / *id));
    CHECK(!RetirePassVersion(root, "color_nr"));  // nothing current any more
    CHECK(PassesUnderRoot(root).empty());
    CHECK(Ids(ListPassVersions(root)) == std::vector<std::string>{*id});  // a history without a current version is still listed

    MakePass(root, "color_nr", "sha256:bbbb2222ffff", "2026-09-22T14:09:00Z", 3, {}, {{"intensity", 1.4}});
    const auto all = ListPassVersions(root, "color_nr");
    REQUIRE(all.size() == 2);
    CHECK(all[0].current);
    CHECK(all[0].fingerprint == "sha256:bbbb2222ffff");
    CHECK(all[1].id == *id);
    CHECK(all[1].ToJson()["version"] == *id);
    CHECK(ListPassVersions(root).size() == 2);

    // the same time and fingerprint again: the id stays unique
    REQUIRE(RetirePassVersion(root, "color_nr") == "20260922-140900_bbbb2222");
    MakePass(root, "color_nr", "sha256:aaaa1111ffff", "2026-09-22T14:02:00Z", 3);
    CHECK(RetirePassVersion(root, "color_nr") == "20260922-140200_aaaa1111-2");
    // a legacy pass (no fingerprint, no created) gets its id from the manifest file time
    MakePass(root, "color_nr", "", "", 3);
    const auto legacy = RetirePassVersion(root, "color_nr");
    REQUIRE(legacy);
    CHECK(legacy->size() == 15 + 1 + 6);
    CHECK(legacy->substr(15) == "_legacy");
    // a folder without a manifest (an interrupted run) is moved aside as partial
    std::filesystem::create_directories(root / "color_nr");
    std::ofstream(root / "color_nr" / "stray.bin") << "x";
    const auto partial = RetirePassVersion(root, "color_nr");
    REQUIRE(partial);
    CHECK(partial->substr(15) == "_partial");
    CHECK(std::filesystem::exists(root / "color_nr.v" / *partial / "stray.bin"));
}

TEST_CASE("UsePassVersion swaps folders, resolves unique prefixes and rejects unknown or ambiguous ids", "[unit][versions]") {
    const auto root = Root("use");
    MakePass(root, "color_nr", "sha256:aaaa1111ffff", "2026-09-22T14:02:00Z", 3, {}, {{"intensity", 1}});
    RetirePassVersion(root, "color_nr");
    MakePass(root, "color_nr", "sha256:bbbb2222ffff", "2026-09-22T14:09:00Z", 3, {}, {{"intensity", 1.4}});

    const auto retired = UsePassVersion(root, "color_nr", "20260922-1402");  // prefix
    REQUIRE(retired);
    CHECK(*retired == "20260922-140900_bbbb2222");
    CHECK(CurrentPassVersion(root, "color_nr")->fingerprint == "sha256:aaaa1111ffff");
    CHECK(Ids(ListPassVersions(root, "color_nr")) == std::vector<std::string>{"current", "20260922-140900_bbbb2222"});
    CHECK(std::filesystem::exists(root / "color_nr" / Manifest::Load(root / "color_nr").FrameFileName(2)));

    CHECK_THROWS(UsePassVersion(root, "color_nr", "nope"));
    CHECK_THROWS(UsePassVersion(root, "color_fg", "20260922"));
    // two versions share a prefix
    RetirePassVersion(root, "color_nr");
    CHECK_THROWS(UsePassVersion(root, "color_nr", "20260922-140"));
    CHECK(!std::filesystem::exists(root / "color_nr"));
    // no current version: the restored one just moves in
    CHECK(!UsePassVersion(root, "color_nr", "20260922-140900_bbbb2222"));
    CHECK(CurrentPassVersion(root, "color_nr")->fingerprint == "sha256:bbbb2222ffff");
    // a partial current folder is kept aside as well
    std::filesystem::remove_all(root / "color_nr");
    std::filesystem::create_directories(root / "color_nr");
    std::ofstream(root / "color_nr" / "frame.bin") << "x";
    const auto partial = UsePassVersion(root, "color_nr", "20260922-140200_aaaa1111");
    REQUIRE(partial);
    CHECK(partial->find("_partial") != std::string::npos);
    CHECK(CurrentPassVersion(root, "color_nr")->fingerprint == "sha256:aaaa1111ffff");
}

TEST_CASE("GcPassVersions keeps the newest N per pass, referenced versions and nothing with keep 0", "[unit][versions]") {
    const auto root = Root("gc");
    const std::string n0 = "sha256:00000000n0", n1 = "sha256:11111111n1", n2 = "sha256:22222222n2", n3 = "sha256:33333333n3";
    MakePass(root, "color_nr", n0, "2026-09-22T13:50:00Z", 2);
    RetirePassVersion(root, "color_nr");
    MakePass(root, "color_nr", n1, "2026-09-22T14:00:00Z", 2);
    RetirePassVersion(root, "color_nr");
    MakePass(root, "color_nr", n2, "2026-09-22T14:10:00Z", 2);
    RetirePassVersion(root, "color_nr");
    MakePass(root, "color_nr", n3, "2026-09-22T14:20:00Z", 2);
    MakePass(root, "color_fg", "sha256:ffff0000f2", "2026-09-22T14:21:00Z", 4, {{"color_nr", n1}});
    CHECK(Ids(ListPassVersions(root, "color_nr")) == std::vector<std::string>{"current", "20260922-141000_22222222", "20260922-140000_11111111", "20260922-135000_00000000"});
    const auto refs = ReferencedFingerprints(root);
    CHECK(refs.count(n1) == 1);
    CHECK(refs.count(n0) == 0);

    CHECK(GcPassVersions(root, 0).removed.empty());
    const PassGcReport dry = GcPassVersions(root, 2, "", true);
    REQUIRE(dry.removed.size() == 1);
    CHECK(dry.removed[0].fingerprint == n0);  // n1 stays: color_fg lists it as an input
    CHECK(dry.bytes == dry.removed[0].bytes);
    CHECK(ListPassVersions(root, "color_nr").size() == 4);  // a dry run removes nothing

    const PassGcReport gc2 = GcPassVersions(root, 2);
    REQUIRE(gc2.removed.size() == 1);
    CHECK(gc2.removed[0].fingerprint == n0);
    CHECK(Ids(ListPassVersions(root, "color_nr")) == std::vector<std::string>{"current", "20260922-141000_22222222", "20260922-140000_11111111"});
    CHECK(GcPassVersions(root, 1).removed.size() == 1);  // n2 goes, n1 is referenced
    CHECK(Ids(ListPassVersions(root, "color_nr")) == std::vector<std::string>{"current", "20260922-140000_11111111"});

    // the reference moves on: color_fg's old version still points at n1 while a new current points at n3
    RetirePassVersion(root, "color_fg");
    MakePass(root, "color_fg", "sha256:ffff0000f3", "2026-09-22T14:30:00Z", 4, {{"color_nr", n3}});
    CHECK(GcPassVersions(root, 2).removed.empty());  // both histories have one entry
    const PassGcReport gc1 = GcPassVersions(root, 1);  // color_fg first: its old version goes, which releases n1
    REQUIRE(gc1.removed.size() == 2);
    CHECK(gc1.removed[0].pass == "color_fg");
    CHECK(gc1.removed[1].fingerprint == n1);
    CHECK(Ids(ListPassVersions(root, "color_nr")) == std::vector<std::string>{"current"});
    CHECK(!std::filesystem::exists(root / "color_nr.v"));  // an empty history folder is removed
    CHECK(!std::filesystem::exists(root / "color_fg.v"));

    // a pass with a history but no current version keeps `keep` entries
    MakePass(root, "color_sr", "sha256:s1", "2026-09-22T15:00:00Z", 2);
    RetirePassVersion(root, "color_sr");
    MakePass(root, "color_sr", "sha256:s2", "2026-09-22T15:10:00Z", 2);
    RetirePassVersion(root, "color_sr");
    CHECK(GcPassVersions(root, 1, "color_sr").removed.size() == 1);
    CHECK(Ids(ListPassVersions(root, "color_sr")) == std::vector<std::string>{"20260922-151000_s2"});
}

// PR-8: mask_control is no stage's pass - gc keeps a version of it while a color_nr version names it among its inputs, and the removal of
// that color_nr version releases it in the same call (passes outside the stages come last).
TEST_CASE("gc keeps a mask_control version a color_nr version refers to", "[unit][versions][mask]") {
    const auto root = Root("gc_mask");
    const std::string m1 = "sha256:11111111m1", m2 = "sha256:22222222m2";
    MakePass(root, "mask_control", m1, "2026-10-27T10:00:00Z", 1);
    RetirePassVersion(root, "mask_control");
    MakePass(root, "mask_control", m2, "2026-10-27T10:10:00Z", 1);
    MakePass(root, "color_nr", "sha256:aaaaaaaan1", "2026-10-27T10:20:00Z", 2, {{"color_sr", "sha256:sr"}, {"mask_control", m1}});
    CHECK(GcPassVersions(root, 1).removed.empty());  // the old mask: referenced by the current color_nr
    CHECK(Ids(ListPassVersions(root, "mask_control")) == std::vector<std::string>{"current", "20261027-100000_11111111"});
    RetirePassVersion(root, "color_nr");
    MakePass(root, "color_nr", "sha256:bbbbbbbbn2", "2026-10-27T10:30:00Z", 2, {{"color_sr", "sha256:sr"}, {"mask_control", m2}});
    const PassGcReport gc = GcPassVersions(root, 1);
    REQUIRE(gc.removed.size() == 2);
    CHECK(gc.removed[0].pass == "color_nr");  // first: it releases the mask it was made with
    CHECK(gc.removed[1].pass == "mask_control");
    CHECK(gc.removed[1].fingerprint == m1);
    CHECK(Ids(ListPassVersions(root, "mask_control")) == std::vector<std::string>{"current"});
}

// Review of TASK-0038: two versions created within one second (`created` has whole seconds) were ordered by their id,
// that is by the fingerprint - gc with keep 2 removed the newer one when its fingerprint sorted lower, and a switch back
// recomputed instead of restoring (the y_up test failed in a fast run). The manifest's write time orders them now.
TEST_CASE("Versions made in the same second are ordered by the manifest write time, not by the fingerprint", "[unit][versions][regression]") {
    const auto root = Root("same_second");
    const std::string older = "sha256:ffffffff01", newer = "sha256:0000000002", current = "sha256:5555555503";
    const auto t0 = std::filesystem::file_time_type::clock::now() - std::chrono::minutes(5);
    MakePass(root, "color_sr", older, "2026-10-12T10:00:00Z", 2);
    std::filesystem::last_write_time(root / "color_sr" / Manifest::kFileName, t0);
    RetirePassVersion(root, "color_sr");
    MakePass(root, "color_sr", newer, "2026-10-12T10:00:00Z", 2);
    std::filesystem::last_write_time(root / "color_sr" / Manifest::kFileName, t0 + std::chrono::milliseconds(400));
    RetirePassVersion(root, "color_sr");
    MakePass(root, "color_sr", current, "2026-10-12T10:00:01Z", 2);
    CHECK(Ids(ListPassVersions(root, "color_sr")) == std::vector<std::string>{"current", "20261012-100000_00000000", "20261012-100000_ffffffff"});
    const PassGcReport gc = GcPassVersions(root, 2);
    REQUIRE(gc.removed.size() == 1);
    CHECK(gc.removed[0].fingerprint == older);  // before: the newer one went
    CHECK(Ids(ListPassVersions(root, "color_sr")) == std::vector<std::string>{"current", "20261012-100000_00000000"});
}

// TASK-0083 (HDR step TC-3): a version carries its manifest's label of the source (source.format) - the current one and the history alike,
// for the versions panel's mark of another colour reading; `dlssvid passes list|gc --json` (ToJson) says it as "source_format" only when it
// holds a colour token, so an SDR project's JSON keeps its bytes.
TEST_CASE("A pass version keeps its source label; its JSON says it only with a colour token", "[unit][versions]") {
    const auto root = Root("source_format");
    auto label = [&](const std::string& format) {
        Manifest m = Manifest::Load(root / "color_sr");
        m.sourceFormat = format;
        m.Save(root / "color_sr");
    };
    MakePass(root, "color_sr", "sha256:aaaa1111ffff", "2026-11-30T10:00:00Z", 2);
    for (const std::string format : {"yuv420p10+c.pq.sdr1", "yuv420p10+r90+g.hlg.sdr1", "yuv444p12+c.log"}) {
        label(format);
        const auto cur = CurrentPassVersion(root, "color_sr");
        REQUIRE(cur);
        CHECK(cur->sourceFormat == format);
        CHECK(cur->ToJson().value("source_format", std::string()) == format);
    }
    for (const std::string format : {"yuv420p10", "yuv420p+r90", "yuv420p", ""}) {  // an SDR source's labels, a pass from before them
        label(format);
        const auto cur = CurrentPassVersion(root, "color_sr");
        REQUIRE(cur);
        CHECK(cur->sourceFormat == format);
        CHECK_FALSE(cur->ToJson().contains("source_format"));
    }
    // the source's hash as well (review r1 of TC-3: the versions panel tells a version of another file by it) - never in the JSON
    {
        const auto cur = CurrentPassVersion(root, "color_sr");
        REQUIRE(cur);
        CHECK(cur->sourceHash == "sha256:src");
        CHECK_FALSE(cur->ToJson().contains("source_hash"));
        CHECK(cur->ToJson().dump().find("sha256:src") == std::string::npos);
    }
    // the history keeps them, and so does gc's report of a version it removes
    label("yuv420p10+c.2020");
    {
        Manifest m = Manifest::Load(root / "color_sr");
        m.sourceHash = "sha256:other";
        m.Save(root / "color_sr");
    }
    const auto id = RetirePassVersion(root, "color_sr");
    REQUIRE(id);
    MakePass(root, "color_sr", "sha256:bbbb2222ffff", "2026-11-30T10:10:00Z", 2);
    const auto all = ListPassVersions(root, "color_sr");
    REQUIRE(all.size() == 2);
    CHECK(all[0].sourceFormat.empty());
    CHECK(all[0].sourceHash == "sha256:src");
    CHECK_FALSE(all[0].ToJson().contains("source_format"));
    CHECK(all[1].id == *id);
    CHECK(all[1].sourceHash == "sha256:other");
    CHECK(all[1].sourceFormat == "yuv420p10+c.2020");
    CHECK(all[1].ToJson().value("source_format", std::string()) == "yuv420p10+c.2020");
    const PassGcReport gc = GcPassVersions(root, 1, "color_sr");
    REQUIRE(gc.removed.size() == 1);
    CHECK(gc.removed[0].ToJson().value("source_format", std::string()) == "yuv420p10+c.2020");
}

// TASK-0082 (review r2 of TC-2): the debris of a run that stopped (pipeline/PassDebris). A stage stopped by a frame of another colour class
// removes what its run changed only (ChangedByRun) - a folder it made, a manifest it wrote, frames written after the manifest that was
// there; a pass it did not touch stays, signed or not. fg's rule of `process` (IsRunDebris) takes an unsigned pass in place for its
// run's as well.
TEST_CASE("PassDebris: a class change counts what its run changed only, fg's rule an unsigned pass in place too", "[unit][versions][debris]") {
    const auto root = Root("debris");
    const auto old = std::filesystem::file_time_type::clock::now() - std::chrono::minutes(60);
    // nothing there before: the folder the run made is its own
    const PassFolderBefore none = PassFolderBeforeOf(root / "color_sr");
    CHECK_FALSE(none.existed);
    CHECK_FALSE(ChangedByRun(none));
    MakePass(root, "color_sr", "", "2026-11-29T10:00:00Z", 2);
    CHECK(ChangedByRun(none));
    // a folder without a manifest: changed once a manifest is written into it (PassWriter's Finish)
    std::filesystem::create_directories(root / "color_nr");
    std::ofstream(root / "color_nr" / "stray.raw", std::ios::binary) << "x";
    const PassFolderBefore bare = PassFolderBeforeOf(root / "color_nr");
    CHECK(bare.existed);
    CHECK_FALSE(bare.manifest);
    CHECK_FALSE(ChangedByRun(bare));
    MakePass(root, "color_nr", "", "2026-11-29T10:00:00Z", 2);
    CHECK(ChangedByRun(bare));
    // a pass there before: an unsigned one the run did not touch stays for a class change and is fg's debris, a signed one is neither;
    // frames written after its manifest or the manifest rewritten make it this run's for both rules
    for (const auto& [fp, fgDebris] : {std::pair{std::string(), true}, std::pair{std::string("sha256:abc"), false}}) {
        INFO("fingerprint '" << fp << "'");
        MakePass(root, "color_fg", fp, "2026-11-29T10:00:00Z", 2);
        const auto dir = root / "color_fg";
        for (const auto& e : std::filesystem::directory_iterator(dir)) std::filesystem::last_write_time(e.path(), old);
        const PassFolderBefore b = PassFolderBeforeOf(dir);
        REQUIRE(b.existed);
        REQUIRE(b.manifest);
        CHECK_FALSE(ChangedByRun(b));
        CHECK(IsRunDebris(dir, b.manifest) == fgDebris);
        std::ofstream(dir / "late.raw", std::ios::binary) << "x";
        CHECK(ChangedByRun(b));
        CHECK(IsRunDebris(dir, b.manifest));
        std::filesystem::remove(dir / "late.raw");
        std::filesystem::last_write_time(dir / Manifest::kFileName, old - std::chrono::minutes(1));  // another time: no file newer tells it
        CHECK(ChangedByRun(b));
        CHECK(IsRunDebris(dir, b.manifest));
        std::filesystem::remove_all(dir);  // gone: nothing to remove
        CHECK_FALSE(ChangedByRun(b));
        CHECK_FALSE(IsRunDebris(dir, b.manifest));
    }
    const std::optional<uint64_t> bytes = RemoveRunDebris(root / "color_sr", "upscale");
    REQUIRE(bytes);
    CHECK(*bytes > 0);
    CHECK_FALSE(std::filesystem::exists(root / "color_sr"));
    // TASK-0083: a frame held open (an antivirus, the indexer) stops the removal - the manifest goes first, so what is left is no pass
    MakePass(root, "color_nr", "", "2026-11-29T10:00:00Z", 2);
    {
        std::ifstream held(root / "color_nr" / Manifest::Load(root / "color_nr").FrameFileName(0), std::ios::binary);  // no delete sharing
        REQUIRE(held);
        CHECK_FALSE(RemoveRunDebris(root / "color_nr", "nr"));
        CHECK_FALSE(Manifest::Exists(root / "color_nr"));
    }
    CHECK(RemoveRunDebris(root / "color_nr", "nr"));
    CHECK_FALSE(std::filesystem::exists(root / "color_nr"));
}

// TASK-0083: a stage's run that fails in any way - a frame of another size mid-stream, a backend's error, a frame of another colour class -
// removes what it changed of its folders (ChangedByRun: a folder it made, frames it rewrote in place of a signed pass) through
// WithoutRunDebris, and the exception goes on as it was; a folder it did not touch stays, signed or not, and a run that returns keeps
// what it wrote. Before, only a ColourClassChanged removed anything: the manifest a PassWriter wrote while unwinding stayed - an unsigned
// pass cut at the failure that `process` adopted whole in MKV.
TEST_CASE("WithoutRunDebris: any failure removes what its run changed, the exception goes on as it was", "[unit][versions][debris]") {
    const auto root = Root("run_debris");
    const auto old = std::filesystem::file_time_type::clock::now() - std::chrono::minutes(60);
    MakePass(root, "depth_raw", "sha256:signed", "2026-11-29T10:00:00Z", 2);  // signed, not touched by the run
    MakePass(root, "mv_raw", "", "2026-11-29T10:00:00Z", 2);                  // unsigned, not touched
    MakePass(root, "color_nr", "sha256:nr", "2026-11-29T10:00:00Z", 3);       // signed, a frame rewritten in place by the run
    for (const char* pass : {"depth_raw", "mv_raw", "color_nr"})
        for (const auto& e : std::filesystem::directory_iterator(root / pass)) std::filesystem::last_write_time(e.path(), old);
    const std::string nrFrame = Manifest::Load(root / "color_nr").FrameFileName(0);
    const std::vector<std::filesystem::path> dirs{root / "color_sr", root / "depth_raw", root / "mv_raw", root / "color_nr"};
    try {
        (void)WithoutRunDebris("upscale", dirs, [&]() -> int {
            MakePass(root, "color_sr", "", "", 6);  // what a PassWriter leaves when it Finishes while unwinding
            std::ofstream(root / "color_nr" / nrFrame, std::ios::binary) << "y";
            throw std::runtime_error("upscale: frame size changed mid-stream");
        });
        FAIL("the failure did not go on");
    } catch (const std::runtime_error& e) {
        CHECK(std::string(e.what()) == "upscale: frame size changed mid-stream");
    }
    CHECK_FALSE(std::filesystem::exists(root / "color_sr"));
    CHECK_FALSE(std::filesystem::exists(root / "color_nr"));
    REQUIRE(Manifest::Exists(root / "depth_raw"));
    CHECK(Manifest::Load(root / "depth_raw").fingerprint == "sha256:signed");
    CHECK(std::filesystem::exists(root / "depth_raw" / Manifest::Load(root / "depth_raw").FrameFileName(1)));
    CHECK(Manifest::Exists(root / "mv_raw"));
    // a frame of another colour class (TC-2) and an exception that is no std::exception: removed, rethrown as they were
    ColorClassChange change;
    change.index = 6;
    CHECK_THROWS_AS(WithoutRunDebris("nr", {root / "color_nr"},
                                     [&](RunWrites&) -> int {
                                         MakePass(root, "color_nr", "", "", 6);
                                         throw ColourClassChanged(change, "nr: frame 6 and on are SDR");
                                     }),
                    ColourClassChanged);
    CHECK_FALSE(std::filesystem::exists(root / "color_nr"));
    CHECK_THROWS_AS(WithoutRunDebris("fg", {root / "color_fg"},
                                     [&]() -> int {
                                         MakePass(root, "color_fg", "", "", 1);
                                         throw 42;
                                     }),
                    int);
    CHECK_FALSE(std::filesystem::exists(root / "color_fg"));
    // a run that returns: what it wrote stays, its result comes back
    CHECK(WithoutRunDebris("upscale", {root / "color_sr"}, [&] {
              MakePass(root, "color_sr", "", "", 2);
              return 7;
          }) == 7);
    CHECK(Manifest::Exists(root / "color_sr"));
    // nothing written before the failure: the folders stay as they were (MakePass writes its frames after the manifest - a PassWriter
    // never does: the times of another run's pass, as for the folders above)
    for (const auto& e : std::filesystem::directory_iterator(root / "color_sr")) std::filesystem::last_write_time(e.path(), old);
    CHECK_THROWS_AS(WithoutRunDebris("depth", {root / "depth_raw", root / "mv_raw", root / "color_sr"}, []() -> int { throw std::runtime_error("init"); }),
                    std::runtime_error);
    CHECK(Manifest::Exists(root / "depth_raw"));
    CHECK(Manifest::Exists(root / "mv_raw"));
    CHECK(Manifest::Exists(root / "color_sr"));
    // a run that says its passes complete (RunFg: the pipeline's Finish through RunWrites): a failure after it - its result handed on,
    // the backend released - leaves them; a Finish that throws does not count
    struct FakePipeline {
        std::function<void()> finish;
        void Finish() { finish(); }
    };
    FakePipeline writesPass{[&] { MakePass(root, "color_fg", "", "", 3); }};
    CHECK_THROWS_AS(WithoutRunDebris("fg", {root / "color_fg"},
                                     [&](RunWrites& writes) -> int {
                                         writes.Finish(writesPass);
                                         CHECK(writes.Complete());
                                         throw std::runtime_error("device removed");
                                     }),
                    std::runtime_error);
    REQUIRE(Manifest::Exists(root / "color_fg"));
    CHECK(Manifest::Load(root / "color_fg").frameCount == 3);
    std::filesystem::remove_all(root / "color_fg");
    FakePipeline failsToFinish{[&] {
        MakePass(root, "color_fg", "", "", 2);
        throw std::runtime_error("depth: 1 frame(s) left in the temporal alignment buffer");
    }};
    CHECK_THROWS_AS(WithoutRunDebris("fg", {root / "color_fg"},
                                     [&](RunWrites& writes) -> int {
                                         writes.Finish(failsToFinish);
                                         return 0;
                                     }),
                    std::runtime_error);
    CHECK_FALSE(std::filesystem::exists(root / "color_fg"));
}
