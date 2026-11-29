// Stage 9, MR A: pass fingerprints and versions in RunProcess / PlanProcess with the deterministic backends on WARP —
// a pass is reused only when its fingerprint matches, a changed parameter recomputes the stage and everything below
// it (regression for the stage-8 gap), replaced versions go to <pass>.v/ and come back without recomputing, gc keeps
// two, passes made before fingerprints are adopted, a changed source recomputes everything.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <nlohmann/json.hpp>

#include "TestClips.h"
#include "io/VideoDecoder.h"
#include "passes/Manifest.h"
#include "passes/ScenesPass.h"
#include "pipeline/PassFingerprint.h"
#include "pipeline/PassVersions.h"
#include "pipeline/ProcessRunner.h"

using namespace dlssvid;
using namespace dlssvid::test;
using Catch::Matchers::ContainsSubstring;

namespace {

std::filesystem::path Dir(const char* name) {
    const auto d = TempDir() / "versions" / name;
    std::filesystem::remove_all(d);
    std::filesystem::create_directories(d);
    return d;
}

std::vector<ProcessStage> StubStages() {
    std::vector<ProcessStage> s = DefaultProcessStages();
    for (const char* spec : {"depth.backend=stub", "flow.backend=stub", "upscale.backend=nis", "upscale.scale=2", "nr.backend=stub", "fg.backend=blend", "fg.multiplier=2"})
        ApplyParamSpec(s, spec);
    return s;
}

ProcessOptions Options(const std::filesystem::path& dir, const std::filesystem::path& clip) {
    ProcessOptions o;
    o.input = clip;
    o.output = dir / "result.mkv";
    o.passesRoot = dir / "passes";
    o.stages = StubStages();
    o.codec = "ffv1";
    o.warp = true;
    return o;
}

const ProcessStageReport& Report(const ProcessResult& r, const std::string& name) {
    for (const auto& s : r.stages)
        if (s.name == name) return s;
    throw std::runtime_error("no report for " + name);
}

const StageDecision& Decision(const ProcessPlan& p, const std::string& name) {
    for (const auto& s : p.stages)
        if (s.name == name) return s;
    throw std::runtime_error("no decision for " + name);
}

std::vector<std::string> Actions(const ProcessPlan& p) {
    std::vector<std::string> out;
    for (const auto& s : p.stages) out.push_back(s.action);
    return out;
}

std::vector<std::string> Statuses(const ProcessResult& r) {
    std::vector<std::string> out;
    for (const auto& s : r.stages)
        if (s.name != "encode") out.push_back(s.status);
    return out;
}

const std::vector<std::string> kStages{"scenes", "depth", "flow", "upscale", "nr", "fg"};  // PR-13: the scene-cut list first

}  // namespace

TEST_CASE("RunProcess stamps every pass with its fingerprint; PlanProcess predicts the run and then a full reuse", "[integration][process][versions]") {
    ClipSpec spec;
    spec.frames = 5;
    spec.width = 64;
    spec.height = 36;
    const auto dir = Dir("stamp");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);

    const ProcessPlan plan0 = PlanProcess(o);
    REQUIRE(plan0.stages.size() == 6);
    CHECK(Actions(plan0) == std::vector<std::string>(6, "run"));
    for (const auto& s : plan0.stages) {
        CHECK(s.kind == "missing");
        CHECK(!s.current);
        CHECK(s.fingerprint.rfind("sha256:", 0) == 0);
        CHECK(!s.retire);
    }
    CHECK(plan0.runCount == 6);
    CHECK(plan0.reuseCount == 0);
    CHECK(plan0.finalPass == "color_fg");
    CHECK(plan0.frames == -1);  // MKV carries no frame count: the run covers the whole source
    // color_sr, depth_dlss, mv_dlss - as the run will produce them - and the scene list, not analysed yet (PR-13): the fingerprints of
    // flow and nr, which read it, and fg's above them are provisional in this plan; the clip has no cut, so the run's have no input scenes
    CHECK(Decision(plan0, "nr").inputs.size() == 4);
    CHECK(Decision(plan0, "nr").inputs.at("scenes") == kScenesPendingId);
    CHECK(Decision(plan0, "nr").inputs.at("color_sr") == Decision(plan0, "upscale").fingerprint);
    CHECK(Decision(plan0, "fg").inputs.at("color_nr") == Decision(plan0, "nr").fingerprint);
    CHECK(Decision(plan0, "nr").params["intensity"] == 1);
    CHECK(Decision(plan0, "nr").tool["backend"] == "stub");
    CHECK(!std::filesystem::exists(o.passesRoot));  // planning writes nothing
    CHECK(plan0.ToJson()["stages"].size() == 6);

    const ProcessResult r = RunProcess(o);
    CHECK(Statuses(r) == std::vector<std::string>(6, "ran"));
    for (const auto& name : kStages) {
        const ProcessStageReport& s = Report(r, name);
        if (name == "flow" || name == "nr" || name == "fg") CHECK(s.fingerprint != Decision(plan0, name).fingerprint);  // provisional: the list was pending
        else CHECK(s.fingerprint == Decision(plan0, name).fingerprint);  // the plan and the run agree
        CHECK(s.decision["kind"] == "missing");
        CHECK(s.retired.empty());
        CHECK_THAT(s.reason, ContainsSubstring("missing"));
    }
    const Manifest nr = Manifest::Load(o.passesRoot / "color_nr");
    CHECK(nr.fingerprint == Report(r, "nr").fingerprint);
    CHECK(nr.inputs.at("color_sr") == Report(r, "upscale").fingerprint);
    CHECK(nr.inputs.at("depth_dlss") == Report(r, "depth").fingerprint);
    CHECK(nr.inputs.at("mv_dlss") == Report(r, "flow").fingerprint);
    CHECK(nr.tool["backend"] == "stub");
    CHECK(!nr.tool["app"].get<std::string>().empty());
    CHECK(nr.paramsCanonical["intensity"] == 1);
    CHECK(nr.paramsCanonical["backend"] == "stub");
    CHECK(nr.created.size() == 20);
    CHECK(Manifest::Load(o.passesRoot / "depth_raw").fingerprint == Manifest::Load(o.passesRoot / "depth_dlss").fingerprint);
    CHECK(Manifest::Load(o.passesRoot / "mv_raw").fingerprint == Manifest::Load(o.passesRoot / "mv_dlss").fingerprint);
    CHECK(Manifest::Load(o.passesRoot / "color_fg").inputs.at("color_nr") == nr.fingerprint);
    CHECK(Report(r, "encode").fingerprint == Report(r, "fg").fingerprint);
    CHECK(r.ToJson()["stages"][4]["fingerprint"] == nr.fingerprint);  // scenes, depth, flow, upscale, nr
    CHECK(r.ToJson()["stages"][4]["decision"]["kind"] == "missing");

    const ProcessPlan plan1 = PlanProcess(o);
    CHECK(Actions(plan1) == std::vector<std::string>(6, "reuse"));
    for (const auto& s : plan1.stages) {
        CHECK(s.kind == "exact");
        CHECK(s.current);
        CHECK(s.currentFingerprint == s.fingerprint);
    }
    CHECK(plan1.runCount == 0);
    CHECK(plan1.reuseCount == 6);
    const ProcessResult again = RunProcess(o);
    CHECK(Statuses(again) == std::vector<std::string>(6, "reused"));
    for (const auto& name : kStages) {
        CHECK(Report(again, name).reason.empty());
        CHECK(Report(again, name).fingerprint == Report(r, name).fingerprint);
    }
    CHECK(ListPassVersions(o.passesRoot).size() == 8);  // eight current passes (the list scenes among them), no history
}

TEST_CASE("Regression (stage-8 gap): a changed NR parameter recomputes nr and fg, keeps the stages above and the old versions", "[integration][process][versions]") {
    ClipSpec spec;
    spec.frames = 4;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("params");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    const ProcessResult base = RunProcess(o);
    const std::string oldNr = Report(base, "nr").fingerprint, oldFg = Report(base, "fg").fingerprint;

    ApplyParamSpec(o.stages, "nr.intensity=1.4");
    const ProcessPlan plan = PlanProcess(o);
    CHECK(Actions(plan) == std::vector<std::string>{"reuse", "reuse", "reuse", "reuse", "run", "run"});
    const StageDecision& nr = Decision(plan, "nr");
    CHECK(nr.kind == "params_changed");
    CHECK(nr.diff["params"]["intensity"] == nlohmann::json({1, 1.4}));
    CHECK_THAT(nr.detail, ContainsSubstring("intensity: 1 -> 1.4"));
    CHECK(nr.retire);
    CHECK(nr.currentFingerprint == oldNr);
    CHECK(nr.fingerprint != oldNr);
    const StageDecision& fg = Decision(plan, "fg");
    CHECK(fg.kind == "input_changed");
    CHECK(fg.diff["inputs"] == nlohmann::json({"color_nr"}));
    CHECK(fg.inputs.at("color_nr") == nr.fingerprint);
    CHECK(plan.runCount == 2);

    const ProcessResult r = RunProcess(o);
    CHECK(Statuses(r) == std::vector<std::string>{"reused", "reused", "reused", "reused", "ran", "ran"});
    CHECK(Report(r, "nr").status == "ran");  // before MR A this was "reused": the parameter change went unnoticed
    CHECK_THAT(Report(r, "nr").reason, ContainsSubstring("params_changed"));
    CHECK(Report(r, "nr").fingerprint == nr.fingerprint);
    CHECK(!Report(r, "nr").retired.empty());
    CHECK(!Report(r, "fg").retired.empty());
    CHECK(Report(r, "depth").retired.empty());
    CHECK(Manifest::Load(o.passesRoot / "color_nr").paramsCanonical["intensity"] == 1.4);
    const auto nrVersions = ListPassVersions(o.passesRoot, "color_nr");
    REQUIRE(nrVersions.size() == 2);
    CHECK(nrVersions[0].current);
    CHECK(nrVersions[1].id == Report(r, "nr").retired);
    CHECK(nrVersions[1].fingerprint == oldNr);
    CHECK(nrVersions[1].params["intensity"] == 1);
    CHECK(Manifest::Exists(o.passesRoot / "color_nr.v" / Report(r, "nr").retired));
    const auto fgVersions = ListPassVersions(o.passesRoot, "color_fg");
    REQUIRE(fgVersions.size() == 2);
    CHECK(fgVersions[1].fingerprint == oldFg);
    CHECK(fgVersions[1].inputs.at("color_nr") == oldNr);
    CHECK(ListPassVersions(o.passesRoot, "color_sr").size() == 1);
    CHECK(DecodeAll(o.output).size() == 7);
}

TEST_CASE("Switching a parameter back restores the previous version instead of recomputing; gc keeps two versions", "[integration][process][versions]") {
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("restore");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    const ProcessResult base = RunProcess(o);
    const std::string nr10 = Report(base, "nr").fingerprint, fg10 = Report(base, "fg").fingerprint;
    ApplyParamSpec(o.stages, "nr.intensity=1.4");
    const ProcessResult run14 = RunProcess(o);
    const std::string nr14 = Report(run14, "nr").fingerprint;
    REQUIRE(nr14 != nr10);

    ApplyParamSpec(o.stages, "nr.intensity=1.0");
    const ProcessPlan plan = PlanProcess(o);
    CHECK(Actions(plan) == std::vector<std::string>{"reuse", "reuse", "reuse", "reuse", "restore", "restore"});
    CHECK(Decision(plan, "nr").kind == "restored");
    CHECK(Decision(plan, "nr").version == Report(run14, "nr").retired);
    CHECK(Decision(plan, "nr").fingerprint == nr10);
    CHECK(Decision(plan, "fg").fingerprint == fg10);
    CHECK(plan.runCount == 0);
    CHECK(plan.reuseCount == 6);
    const ProcessResult back = RunProcess(o);
    CHECK(Statuses(back) == std::vector<std::string>(6, "reused"));
    CHECK(Report(back, "nr").restored == Report(run14, "nr").retired);
    CHECK(Report(back, "fg").restored == Report(run14, "fg").retired);
    CHECK_THAT(Report(back, "nr").reason, ContainsSubstring("restored"));
    CHECK(Manifest::Load(o.passesRoot / "color_nr").fingerprint == nr10);
    CHECK(Manifest::Load(o.passesRoot / "color_nr").paramsCanonical["intensity"] == 1);
    auto versions = ListPassVersions(o.passesRoot, "color_nr");
    REQUIRE(versions.size() == 2);
    CHECK(versions[1].fingerprint == nr14);  // the 1.4 version waits in the history
    CHECK(PlanProcess(o).runCount == 0);

    // a third value: the run keeps two versions per pass (the current one included)
    ApplyParamSpec(o.stages, "nr.intensity=1.8");
    CHECK(o.keepVersions == 2);
    const ProcessResult run18 = RunProcess(o);
    CHECK(Report(run18, "nr").status == "ran");
    CHECK(ListPassVersions(o.passesRoot, "color_fg").size() == 2);  // nobody refers to color_fg versions: current + 1
    versions = ListPassVersions(o.passesRoot, "color_nr");
    REQUIRE((versions.size() == 2 || versions.size() == 3));  // + the version the kept color_fg one lists as its input
    CHECK(versions[0].current);
    if (versions.size() == 3) CHECK(ReferencedFingerprints(o.passesRoot).count(versions[2].fingerprint) == 1);
    CHECK(ListPassVersions(o.passesRoot, "depth_dlss").size() == 1);

    // keepVersions = 0 keeps everything
    o.keepVersions = 0;
    const size_t before = ListPassVersions(o.passesRoot, "color_nr").size();
    ApplyParamSpec(o.stages, "nr.intensity=1.6");  // within the schema range (0..2): the runner validates parameters now
    RunProcess(o);
    CHECK(ListPassVersions(o.passesRoot, "color_nr").size() == before + 1);
}

TEST_CASE("Passes made before fingerprints are adopted on the first run; another source recomputes everything", "[integration][process][versions]") {
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("legacy");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    const ProcessResult base = RunProcess(o);
    // strip the version block the way a pass written by stage 8 (or a standalone `dlssvid nr`) looks
    for (const auto& name : PassesUnderRoot(o.passesRoot)) {
        const auto file = o.passesRoot / name / Manifest::kFileName;
        nlohmann::json j;
        std::ifstream(file) >> j;
        for (const char* key : {"fingerprint", "inputs", "tool", "params_canonical", "created"}) j.erase(key);
        std::ofstream(file) << j.dump(2);
        CHECK(Manifest::Load(o.passesRoot / name).fingerprint.empty());
    }
    const ProcessPlan plan = PlanProcess(o);
    CHECK(Actions(plan) == std::vector<std::string>(6, "reuse"));
    for (const auto& s : plan.stages) {
        CHECK(s.kind == "legacy");
        CHECK(s.current);
        CHECK(s.currentFingerprint.empty());
    }
    CHECK(Decision(plan, "nr").inputs.at("color_sr") == Decision(plan, "upscale").fingerprint);  // adopted passes count with their new fingerprint
    const ProcessResult adopted = RunProcess(o);
    CHECK(Statuses(adopted) == std::vector<std::string>(6, "reused"));
    for (const auto& name : kStages) {
        CHECK_THAT(Report(adopted, name).reason, ContainsSubstring("adopted"));
        CHECK(Report(adopted, name).fingerprint == Report(base, name).fingerprint);  // the same parameters -> the same fingerprint as the original run
    }
    const Manifest nr = Manifest::Load(o.passesRoot / "color_nr");
    CHECK(nr.fingerprint == Report(base, "nr").fingerprint);
    CHECK(nr.created.size() == 20);
    CHECK(nr.paramsCanonical["intensity"] == 1);
    CHECK(PlanProcess(o).runCount == 0);
    CHECK(ListPassVersions(o.passesRoot).size() == 8);  // adoption creates no history

    // another source: every stage runs again, the old versions are kept aside
    spec.frames = 4;
    o.input = WriteClip(dir / "clip2.mkv", spec);
    const ProcessPlan plan2 = PlanProcess(o);
    CHECK(Actions(plan2) == std::vector<std::string>(6, "run"));
    for (const auto& s : plan2.stages) {
        CHECK(s.kind == "source_changed");
        CHECK(s.retire);
    }
    const ProcessResult other = RunProcess(o);
    CHECK(Statuses(other) == std::vector<std::string>(6, "ran"));
    CHECK(!Report(other, "depth").retired.empty());
    CHECK(ListPassVersions(o.passesRoot, "depth_dlss").size() == 2);
    CHECK(other.framesIn == 4);
}

TEST_CASE("Forced runs, incomplete passes completed in place, a disabled stage leaves no fingerprint", "[integration][process][versions]") {
    ClipSpec spec;
    spec.frames = 5;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("forced");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    o.frames = 3;
    const ProcessResult base = RunProcess(o);
    CHECK(base.framesIn == 3);

    SECTION("--no-skip-existing recomputes in place when the fingerprint is the same") {
        o.skipExisting = false;
        const ProcessPlan plan = PlanProcess(o);
        CHECK(Actions(plan) == std::vector<std::string>(6, "run"));
        CHECK(Decision(plan, "depth").kind == "forced");
        CHECK(!Decision(plan, "depth").retire);
        const ProcessResult r = RunProcess(o);
        CHECK(Statuses(r) == std::vector<std::string>(6, "ran"));
        CHECK(Report(r, "nr").retired.empty());
        CHECK(ListPassVersions(o.passesRoot).size() == 8);
        CHECK(!std::filesystem::exists(o.passesRoot / "color_nr.v"));
    }
    SECTION("more frames of the same source: the passes are incomplete and completed in place") {
        o.frames = 5;
        const ProcessPlan plan = PlanProcess(o);
        CHECK(Actions(plan) == std::vector<std::string>(6, "run"));
        CHECK(Decision(plan, "depth").kind == "incomplete");
        CHECK_THAT(Decision(plan, "depth").detail, ContainsSubstring("3 of 5 frames"));
        CHECK(!Decision(plan, "depth").retire);
        CHECK(Decision(plan, "depth").fingerprint == Report(base, "depth").fingerprint);  // the frame count is not part of the fingerprint
        const ProcessResult r = RunProcess(o);
        CHECK(Statuses(r) == std::vector<std::string>(6, "ran"));
        CHECK(r.framesIn == 5);
        CHECK(ListPassVersions(o.passesRoot).size() == 8);
        CHECK(PlanProcess(o).runCount == 0);
    }
    SECTION("nr ngx on WARP is disabled: the retired version stays in the history, fg follows color_sr") {
        ApplyParamSpec(o.stages, "nr.backend=ngx");
        o.disableUnavailable = true;
        const ProcessPlan plan = PlanProcess(o);
        CHECK(Decision(plan, "nr").kind == "params_changed");
        CHECK_THAT(Decision(plan, "nr").detail, ContainsSubstring("backend: stub -> ngx"));
        const ProcessResult r = RunProcess(o);
        CHECK(Report(r, "nr").status == "disabled");
        CHECK(Report(r, "nr").fingerprint.empty());
        CHECK(!Report(r, "nr").retired.empty());
        CHECK(!Manifest::Exists(o.passesRoot / "color_nr"));
        CHECK(ListPassVersions(o.passesRoot, "color_nr").size() == 1);  // the stub version, in the history
        CHECK(Report(r, "fg").status == "ran");
        CHECK(Report(r, "fg").decision["kind"] == "input_changed");
        CHECK(Manifest::Load(o.passesRoot / "color_fg").inputs.count("color_nr") == 0);
        CHECK(Manifest::Load(o.passesRoot / "color_fg").inputs.at("color_sr") == Report(r, "upscale").fingerprint);
        CHECK(r.finalPass == o.passesRoot / "color_fg");
    }
}

TEST_CASE("Schema defaults are the same run; --force recomputes one stage in place; bad parameters are refused", "[integration][process][versions]") {
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("schema");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    const ProcessResult base = RunProcess(o);
    CHECK(Statuses(base) == std::vector<std::string>(6, "ran"));
    const Manifest nr = Manifest::Load(o.passesRoot / "color_nr");
    CHECK(nr.stageParams["ms_per_frame"].get<double>() > 0);  // recorded for the estimates
    CHECK(nr.stageParams["ms_per_frame"].get<double>() >= nr.stageParams["ms_per_frame_gpu"].get<double>());  // the wall time beside the stage's (D8)
    CHECK(Manifest::Load(o.passesRoot / "depth_dlss").stageParams["ms_per_frame"].get<double>() > 0);
    CHECK(Manifest::Load(o.passesRoot / "color_nr").paramsCanonical["style"] == "natural");  // the defaults are part of the fingerprint

    // an explicit default is not a change (before MR D: params_changed, the keys were absent when the pass was made)
    ApplyParamSpec(o.stages, "nr.intensity=1.0");
    ApplyParamSpec(o.stages, "nr.passes=1");
    ApplyParamSpec(o.stages, "fg.multiplier=2");
    CHECK(PlanProcess(o).runCount == 0);

    // --force: the stage alone, in place (same fingerprint), the stages below stay reused
    o.forceStages = {"nr"};
    const ProcessPlan plan = PlanProcess(o);
    CHECK(Decision(plan, "nr").action == "run");
    CHECK(Decision(plan, "nr").kind == "forced");
    CHECK(!Decision(plan, "nr").retire);
    CHECK(Decision(plan, "fg").action == "reuse");
    const ProcessResult forced = RunProcess(o);
    CHECK(Statuses(forced) == std::vector<std::string>{"reused", "reused", "reused", "reused", "ran", "reused"});
    CHECK(Report(forced, "nr").retired.empty());
    CHECK(ListPassVersions(o.passesRoot, "color_nr").size() == 1);
    o.forceStages = {"bogus"};
    CHECK_THROWS_WITH(PlanProcess(o), ContainsSubstring("--force"));
    o.forceStages.clear();

    // validation against the schema, before anything runs
    ApplyParamSpec(o.stages, "nr.intensity=5");
    CHECK_THROWS_WITH(PlanProcess(o), ContainsSubstring("nr.intensity must be within"));
    CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring("nr.intensity must be within"));
    ApplyParamSpec(o.stages, "nr.intensity=1.0");
    ApplyParamSpec(o.stages, "fg.multiplier=7");
    CHECK_THROWS_WITH(PlanProcess(o), ContainsSubstring("fg.multiplier must be one of"));
    ApplyParamSpec(o.stages, "fg.multiplier=2");
    CHECK(PlanProcess(o).runCount == 0);

    // a hash the caller knows is used as given (the project's cache): another value means another source
    o.sourceHash = "sha256:not-the-same-file";
    const ProcessPlan other = PlanProcess(o);
    CHECK(other.sourceHash == "sha256:not-the-same-file");
    CHECK(Decision(other, "depth").kind == "source_changed");
    o.sourceHash = "garbage";  // not a hash: ignored, the file is hashed
    CHECK(PlanProcess(o).sourceHash == plan.sourceHash);
}

// Audit pass-mv-yup (TASK-0038): PassReader negates v of a y-up motion-vector pass, so toggling mv.y_up of an external
// (legacy, unfingerprinted) mv_dlss changes what nr / fg (and a DLSS upscale) read - the plan must recompute them, and the run agree.
TEST_CASE("Regression (pass-mv-yup): toggling mv.y_up of a legacy mv_dlss recomputes the stages that read it", "[integration][process][versions][mv][y_up]") {
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("legacy_yup");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    RunProcess(o);
    // mv_dlss becomes an external pass: no version block, and flow is off so nothing adopts it
    const auto mvDir = o.passesRoot / "mv_dlss";
    {
        const auto file = mvDir / Manifest::kFileName;
        nlohmann::json j;
        std::ifstream(file) >> j;
        for (const char* key : {"fingerprint", "inputs", "tool", "params_canonical", "created"}) j.erase(key);
        std::ofstream(file) << j.dump(2);
    }
    for (auto& s : o.stages)
        if (s.name == "flow") s.enabled = false;
    RunProcess(o);
    REQUIRE(PlanProcess(o).runCount == 0);
    const std::string legacy = Manifest::Load(o.passesRoot / "color_nr").inputs.at("mv_dlss");
    CHECK(legacy.rfind("legacy:", 0) == 0);
    CHECK(Manifest::Load(o.passesRoot / "color_sr").inputs.count("mv_dlss") == 0);  // nis reads no vectors (PR-13)

    Manifest m = Manifest::Load(mvDir);
    m.mv.yUp = true;
    m.Save(mvDir);
    const ProcessPlan plan = PlanProcess(o);
    const StageDecision& nr = Decision(plan, "nr");
    CHECK(nr.action == "run");  // before the fix the pseudo-fingerprint ignored y_up: "reuse" with flipped vectors
    CHECK(nr.kind == "input_changed");
    CHECK(nr.inputs.at("mv_dlss") == legacy + ":y_up");
    CHECK(Decision(plan, "upscale").action == "reuse");  // nis: the vectors are no input of its colour (PR-13)
    CHECK(Decision(plan, "fg").action == "run");
    // fg reads mv_dlss itself, not only through color_nr (review of TASK-0038, yup-4)
    CHECK(Decision(plan, "fg").inputs.at("mv_dlss") == legacy + ":y_up");

    const ProcessResult r = RunProcess(o);
    CHECK(Report(r, "nr").status == "ran");
    CHECK(Manifest::Load(o.passesRoot / "color_nr").inputs.at("mv_dlss") == legacy + ":y_up");
    CHECK(PlanProcess(o).runCount == 0);  // the plan and the run agree

    m.mv.yUp = false;
    m.Save(mvDir);
    CHECK(Decision(PlanProcess(o), "nr").action == "restore");  // the version made without the flag comes back
    // a DLSS upscale reads the vectors too: the flag reaches its inputs (the plan alone: no DLL on WARP)
    m.mv.yUp = true;
    m.Save(mvDir);
    ApplyParamSpec(o.stages, "upscale.backend=dlss");
    CHECK(Decision(PlanProcess(o), "upscale").inputs.at("mv_dlss") == legacy + ":y_up");
}

// TASK-0045: process loads the NVIDIA DLL from DLSSVID_NVIDIA_DLL_DIR / <exe>/nvidia / <exe>, a dll_dir in the stage's
// parameters is not used - the plan says so instead of keeping quiet.
TEST_CASE("PlanProcess: dll_dir of an NVIDIA stage is reported as ignored", "[integration][process][versions]") {
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("dll_dir");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    CHECK(Decision(PlanProcess(o), "nr").warnings.empty());
    for (auto& s : o.stages)
        if (s.name == "nr") s.params["dll_dir"] = (dir / "elsewhere").string();
    const StageDecision d = Decision(PlanProcess(o), "nr");
    REQUIRE(d.warnings.size() == 1);
    CHECK_THAT(d.warnings[0], ContainsSubstring("nr.dll_dir is ignored by process"));
}

// Audit fg-2 (TASK-0038): an fg process that dies while it rewrites color_fg in place (a forced or incomplete pass is not
// moved to the history first) has already overwritten frames of the signed version - one of them possibly cut short by
// the crash - so the folder is removed rather than left current (review of TASK-0038, fg-iso-3); the run encodes color_nr.
TEST_CASE("RunProcess: an fg process that dies while rewriting color_fg in place leaves no half-rewritten pass", "[integration][process][versions][fg][isolation]") {
    ClipSpec spec;
    spec.frames = 5;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("fg_in_place_crash");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    o.frames = 3;
    const ProcessResult base = RunProcess(o);
    o.frames = -1;
    o.forceStages = {"fg"};  // a rerun in place (the MKV has no frame count, so the 3-frame pass counts as complete)
    o.fgExecutable = DLSSVID_CLI_PATH;
    o.fgCrashAfter = 1;
    o.disableUnavailable = true;
    const ProcessResult r = RunProcess(o);
    const ProcessStageReport& fg = Report(r, "fg");
    CHECK(fg.status == "failed");
    CHECK(fg.details["crashed"] == true);
    CHECK(fg.details["partial"] == "removed");  // the child had rewritten frames 0 and 1 of the signed version
    CHECK(!std::filesystem::exists(o.passesRoot / "color_fg"));
    CHECK(!std::filesystem::exists(o.passesRoot / "color_fg.v"));
    CHECK(r.finalPass == o.passesRoot / "color_nr");
    o.forceStages.clear();
    o.fgCrashAfter = -1;
    const StageDecision next = Decision(PlanProcess(o), "fg");
    CHECK(next.action == "run");  // recomputed next time, never reused half-written
    CHECK(next.kind == "missing");
    CHECK(next.fingerprint == Report(base, "fg").fingerprint);
}

// Audit depth-7 (TASK-0038): the depth stage's own revision (tool.app "0.1.0+depth.2") recomputes depth passes made
// before the centred alignment, and the stages that read them; with stabilize=none the depth is what it was.
TEST_CASE("Depth passes made before the centred alignment are recomputed once (regression TASK-0038 depth-7)", "[integration][process][versions][depth]") {
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("depth_rev");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    RunProcess(o);
    const std::string rev = std::string(kPassToolVersion) + "+depth.2";
    CHECK(Manifest::Load(o.passesRoot / "depth_raw").tool["app"] == rev);
    CHECK(Manifest::Load(o.passesRoot / "depth_dlss").tool["app"] == rev);

    // a project from before: depth stamped with the plain version, flow made from that depth
    std::string oldDepth;
    for (const char* pass : {"depth_raw", "depth_dlss"}) {
        Manifest m = Manifest::Load(o.passesRoot / pass);
        m.tool["app"] = kPassToolVersion;
        m.fingerprint = ComputeFingerprint("depth", m.sourceHash, m.paramsCanonical, m.inputs, ToolInfo::FromJson(m.tool), m.sourceFormat).value;
        oldDepth = m.fingerprint;
        m.Save(o.passesRoot / pass);
    }
    for (const char* pass : {"mv_raw", "mv_dlss"}) {
        Manifest m = Manifest::Load(o.passesRoot / pass);
        REQUIRE(m.inputs.count("depth_raw") == 1);
        m.inputs["depth_raw"] = oldDepth;
        m.fingerprint = ComputeFingerprint("flow", m.sourceHash, m.paramsCanonical, m.inputs, ToolInfo::FromJson(m.tool), m.sourceFormat).value;
        m.Save(o.passesRoot / pass);
    }
    const ProcessPlan plan = PlanProcess(o);
    const StageDecision& depth = Decision(plan, "depth");
    CHECK(depth.action == "run");
    CHECK(depth.kind == "tool_changed");  // before the fix: reuse - the old unaligned depth stayed
    CHECK(depth.diff["tool"]["app"] == nlohmann::json::array({kPassToolVersion, rev}));
    CHECK(Decision(plan, "flow").kind == "input_changed");

    // unaligned depth keeps the plain version: its passes are not recomputed
    const auto dir2 = Dir("depth_rev_none");
    ProcessOptions o2 = Options(dir2, WriteClip(dir2 / "clip.mkv", spec));
    ApplyParamSpec(o2.stages, "depth.stabilize=none");
    RunProcess(o2);
    CHECK(Manifest::Load(o2.passesRoot / "depth_raw").tool["app"] == kPassToolVersion);
}

// Review of TASK-0038 (depth-legacy-adopt): a depth pass without fingerprints (a standalone `dlssvid depth` from before
// the centred alignment - no stage_params.stabilize_requested) was adopted as is and stamped with the depth.2 revision,
// so the unaligned metric depth stayed for good. It is recomputed; with stabilize=none it is still adopted.
TEST_CASE("Unfingerprinted depth from before the alignment is recomputed, not adopted (review of TASK-0038)", "[integration][process][versions][depth][regression]") {
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("depth_legacy");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    ProcessOptions o = Options(dir, clip);
    RunProcess(o);
    const auto strip = [&](bool oldDepth) {
        for (const auto& name : PassesUnderRoot(o.passesRoot)) {
            const auto file = o.passesRoot / name / Manifest::kFileName;
            nlohmann::json j;
            std::ifstream(file) >> j;
            for (const char* key : {"fingerprint", "inputs", "tool", "params_canonical", "created"}) j.erase(key);
            if (oldDepth && (name == "depth_raw" || name == "depth_dlss")) j["stage_params"].erase("stabilize_requested");
            std::ofstream(file) << j.dump(2);
        }
    };
    strip(true);
    ProcessPlan plan = PlanProcess(o);
    const StageDecision& depth = Decision(plan, "depth");
    CHECK(depth.action == "run");  // before: reuse, kind legacy
    CHECK(depth.kind == "tool_changed");
    CHECK(depth.retire);
    CHECK(depth.diff["tool"]["app"] == nlohmann::json::array({kPassToolVersion, std::string(kPassToolVersion) + "+depth.2"}));
    CHECK(Decision(plan, "flow").kind == "input_changed");
    ProcessOptions none = o;
    ApplyParamSpec(none.stages, "depth.stabilize=none");
    CHECK(Decision(PlanProcess(none), "depth").kind == "legacy");  // unaligned then, unaligned now: adopted
    const ProcessResult r = RunProcess(o);
    CHECK(Report(r, "depth").status == "ran");
    CHECK(Manifest::Load(o.passesRoot / "depth_dlss").stageParams["stabilize_requested"] == "auto");
    CHECK(PlanProcess(o).runCount == 0);

    strip(false);  // the version block alone is missing: made by the current depth stage, adopted
    plan = PlanProcess(o);
    CHECK(Decision(plan, "depth").action == "reuse");
    CHECK(Decision(plan, "depth").kind == "legacy");
}

// TASK-0039: the VDA model in the plan. Large is a new version with a licence warning and a pinned model hash; Small by
// default keeps the fingerprint of the passes made before; window 0 is the registry's (the same run); a foreign model is
// refused by the plan; too little VRAM makes a run an error - the plan says so, the run refuses before retiring - while
// a pass already made is reused whatever the GPU.
TEST_CASE("VDA model choice in the plan: versions, licence, foreign model, VRAM", "[integration][process][versions][models]") {
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto dir = Dir("vda_models");
    const auto clip = WriteClip(dir / "clip.mkv", spec);
    const std::string models = (std::filesystem::path(DLSSVID_SOURCE_DIR) / "models").string();
    ProcessOptions o = Options(dir, clip);
    for (auto& s : o.stages) s.enabled = s.name == "depth";
    const auto plan = [&](const nlohmann::json& depth, uint64_t vram = 0) {
        ProcessOptions p = o;
        p.vramBytes = vram;
        for (auto& s : p.stages)
            if (s.name == "depth") s.params = depth;
        return Decision(PlanProcess(p), "depth");
    };
    const nlohmann::json small = {{"backend", "vda"}, {"models_dir", models}};
    const StageDecision s = plan(small);
    CHECK(s.action == "run");
    CHECK(s.warnings.empty());
    CHECK(s.tool["model"] == "metric-vda-small");
    CHECK(s.tool["model_hash"] == "");  // not pinned: the VDA-Small passes made before keep their fingerprint
    nlohmann::json large = small;
    large["model"] = "metric-vda-large";
    const StageDecision l = plan(large);
    CHECK(l.fingerprint != s.fingerprint);
    REQUIRE(!l.warnings.empty());
    CHECK_THAT(l.warnings[0], ContainsSubstring("CC-BY-NC-4.0"));
    CHECK(l.tool["model_hash"] == "24eba25342e7ee0f054be25da6a852ebd7cfa40cd6bf41a353ecb6abfe24e620");
    nlohmann::json w = small;
    w["window"] = 0;
    CHECK(plan(w).fingerprint == s.fingerprint);
    w["window"] = 16;
    CHECK(plan(w).fingerprint != s.fingerprint);
    nlohmann::json foreign = small;
    foreign["model"] = "da3metric-large";
    CHECK_THROWS_WITH(plan(foreign), ContainsSubstring("not a VDA model"));
    w["window"] = 10;
    CHECK_THROWS_WITH(plan(w), ContainsSubstring("multiple of 4"));

    // VRAM: a registry whose Large needs 100 GB; the GPU has 4 GiB
    const auto measured = dir / "models";
    std::filesystem::create_directories(measured);
    nlohmann::json reg;
    std::ifstream(std::filesystem::path(models) / "registry.json") >> reg;
    for (auto& m : reg["models"])
        if (m["id"] == "metric-vda-large") m["params"]["vram"] = {{"points", {{{"window", 32}, {"input", {924, 518}}, {"mib", 100000}}}}};
    std::ofstream(measured / "registry.json") << reg.dump(2);
    nlohmann::json heavy = large;
    heavy["models_dir"] = measured.string();
    const uint64_t gib = uint64_t{1} << 30;
    const StageDecision tooBig = plan(heavy, 4 * gib);  // the plan itself does not throw: the GUI shows it on the card
    CHECK(tooBig.action == "run");
    CHECK_THAT(tooBig.error, ContainsSubstring("видеопамяти"));
    CHECK(plan(heavy, 0).error.empty());  // unknown memory (WARP): no error
    ProcessOptions run = o;
    run.vramBytes = 4 * gib;
    for (auto& st : run.stages)
        if (st.name == "depth") st.params = heavy;
    CHECK_THROWS_WITH(RunProcess(run), ContainsSubstring("видеопамяти"));
    CHECK(!std::filesystem::exists(o.passesRoot / "depth_raw"));

    // a pass that is there already: reused, no error (stub depth stamped with the fingerprint the Large run needs)
    ProcessOptions stub = o;
    RunProcess(stub);
    for (const char* pass : {"depth_raw", "depth_dlss"}) {
        Manifest m = Manifest::Load(o.passesRoot / pass);
        m.fingerprint = tooBig.fingerprint;
        m.Save(o.passesRoot / pass);
    }
    const StageDecision reused = plan(heavy, 4 * gib);
    CHECK(reused.action == "reuse");
    CHECK(reused.error.empty());
    CHECK(RunProcess(run).stages.front().status == "reused");
    run.forceStages = {"depth"};
    CHECK_THROWS_WITH(RunProcess(run), ContainsSubstring("видеопамяти"));  // a forced run is a run
    CHECK(Manifest::Load(o.passesRoot / "depth_dlss").fingerprint == tooBig.fingerprint);  // refused before retiring it
}

// ---- TASK-0083: a stage failing mid-video leaves no pass cut at the failure ----

namespace {

// An MKV (no frame count: PassComplete looks at the last frame and the source hash only) whose frame size changes mid-stream: frames
// 0-5 are 64x48, 6-9 80x48 - ProRes packets of a clip of the wider size put in from packet 6 on (each packet a whole picture with its
// own size; the decoder gives the frames as they are). Every stage fails at frame 6: upscale, nr and fg «frame size changed
// mid-stream», depth and flow at their pass writer - after frames before it went to their passes.
std::filesystem::path SizeChangeClip(const std::filesystem::path& dir) {
    ClipSpec wide;
    wide.codec = "prores_ks";
    wide.pixFmt = "yuv422p10le";
    wide.width = 80;
    wide.height = 48;
    wide.frames = 10;
    std::vector<std::string> widePackets;
    wide.videoPacket = [&](int64_t, const std::string& bytes) {
        widePackets.push_back(bytes);
        return bytes;
    };
    WriteClip(dir / "wide.mkv", wide);
    ClipSpec spec = wide;
    spec.width = 64;
    spec.videoPacket = [&](int64_t i, const std::string& bytes) { return i < 6 ? bytes : widePackets.at(static_cast<size_t>(i)); };
    const auto clip = WriteClip(dir / "sizes.mkv", spec);
    const std::vector<CpuFrame> frames = DecodeAll(clip);
    REQUIRE(frames.size() == 10);
    REQUIRE(frames[5].desc.width == 64);
    REQUIRE(frames[6].desc.width == 80);
    REQUIRE(VideoDecoder(clip, VideoDecoder::Probe()).Info().frameCount <= 0);
    return clip;
}

// `process` over `dir` with only `stage` on (StubStages; depth without the temporal alignment: its delay would hold the frames back)
ProcessOptions OnlyStage(const std::filesystem::path& dir, const std::filesystem::path& clip, const std::string& stage) {
    ProcessOptions o = Options(dir, clip);
    ApplyParamSpec(o.stages, "depth.stabilize=none");
    for (auto& st : o.stages) st.enabled = st.name == stage;
    return o;
}

struct CliRun {
    int code = 0;
    std::string out;  // stdout and stderr (the log)
};
CliRun RunCliLogged(const std::vector<std::string>& args, const std::filesystem::path& log) {
    std::string cmd = "\"\"" DLSSVID_CLI_PATH "\"";
    for (const auto& a : args) cmd += " \"" + a + "\"";
    cmd += " > \"" + log.string() + "\" 2>&1\"";
    CliRun r;
    r.code = std::system(cmd.c_str());
    std::ifstream in(log, std::ios::binary);
    r.out.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    return r;
}

}  // namespace

// Regression (TASK-0083, found by the review of TC-2): a stage of `process` that failed mid-video - here at a frame of another size -
// left its pass with a manifest (the PassWriter Finishes while unwinding): unsigned, the frames before the failure. In MKV the next
// identical run adopted it (legacy), stamped it and encoded a result cut there without a word. Now what the failed run wrote is removed:
// the run again fails again.
TEST_CASE("A stage failing mid-video leaves no pass cut there: process on the MKV again fails again, not reuses (regression TASK-0083)",
          "[integration][process][versions][regression]") {
    const auto dir = Dir("size_change");
    const auto clip = SizeChangeClip(dir);
    for (const std::string stage : {"upscale", "nr", "fg", "depth", "flow"}) {
        INFO(stage);
        std::filesystem::create_directories(dir / stage);
        const ProcessOptions o = OnlyStage(dir / stage, clip, stage);
        const std::string fails = "process: stage '" + stage + "' failed: ";
        CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring(fails));
        CHECK_FALSE(std::filesystem::exists(o.output));
        for (const auto& pass : StageFamilyPasses(stage)) {
            INFO(pass);
            CHECK_FALSE(std::filesystem::exists(o.passesRoot / pass));  // before the fix: an unsigned manifest of the frames before 6
        }
        CHECK(Decision(PlanProcess(o), stage).kind == "missing");  // before: reuse (legacy) - «pass predates fingerprints; adopted»
        CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring(fails));
        CHECK_FALSE(std::filesystem::exists(o.output));
        for (const auto& pass : StageFamilyPasses(stage)) CHECK_FALSE(std::filesystem::exists(o.passesRoot / pass));
    }
}

// TASK-0083: what a failed stage removes is what its run changed. A signed version it retired first (other settings) stays in the history
// as it was - the run of those settings fails again, it is not restored; a signed pass it rewrote in place (--force with the same
// fingerprint: nothing retired first) is removed, never left half-rewritten (as fg's rerun in place, fg-iso-3).
TEST_CASE("A stage failing mid-video keeps the history and removes a signed pass it rewrote in place (TASK-0083)", "[integration][process][versions]") {
    const auto dir = Dir("size_change_versions");
    const auto clip = SizeChangeClip(dir);
    ProcessOptions o = OnlyStage(dir, clip, "upscale");
    o.frames = 4;  // before the size change: a signed color_sr of 4 frames (in MKV it stands for the clip, as TC-2's test (2) says)
    const std::string signedFp = Report(RunProcess(o), "upscale").fingerprint;
    REQUIRE(Manifest::Load(o.passesRoot / "color_sr").fingerprint == signedFp);
    const std::string fails = "process: stage 'upscale' failed: upscale: frame size changed mid-stream";

    o.frames = -1;
    ApplyParamSpec(o.stages, "upscale.scale=3");
    REQUIRE(Decision(PlanProcess(o), "upscale").retire);
    CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring(fails));
    CHECK_FALSE(std::filesystem::exists(o.passesRoot / "color_sr"));
    const std::vector<PassVersionInfo> versions = ListPassVersions(o.passesRoot, "color_sr");
    REQUIRE(versions.size() == 1);
    CHECK_FALSE(versions[0].current);
    CHECK(versions[0].fingerprint == signedFp);
    CHECK(versions[0].frames == 4);
    CHECK(Decision(PlanProcess(o), "upscale").kind == "missing");
    CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring(fails));
    CHECK(ListPassVersions(o.passesRoot, "color_sr").size() == 1);

    ApplyParamSpec(o.stages, "upscale.scale=2");
    o.frames = 4;
    REQUIRE(Report(RunProcess(o), "upscale").restored == versions[0].id);  // the signed version back in place
    o.frames = -1;
    o.forceStages = {"upscale"};
    const StageDecision forced = Decision(PlanProcess(o), "upscale");
    REQUIRE(forced.kind == "forced");
    REQUIRE_FALSE(forced.retire);  // rewritten in place
    CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring(fails));
    CHECK_FALSE(std::filesystem::exists(o.passesRoot / "color_sr"));
    CHECK(ListPassVersions(o.passesRoot, "color_sr").empty());
    o.forceStages.clear();
    CHECK(Decision(PlanProcess(o), "upscale").kind == "missing");
}

// TASK-0083: a standalone stage command failing mid-video - the GUI's «Запустить отдельно» runs them into the project's passes - leaves no
// pass cut there either (its RunX removes what it wrote, saying so in the log); `process` on that folder fails again at frame 6 instead of
// adopting the pass of the frames before it whole.
TEST_CASE("A standalone stage failing mid-video leaves no pass cut there; process on its folder fails again (TASK-0083)",
          "[integration][cli][process][versions][regression]") {
    const auto dir = Dir("size_change_standalone");
    const auto clip = SizeChangeClip(dir);
    struct Cmd {
        const char* stage;
        std::vector<std::string> extra;
    };
    const std::vector<Cmd> cmds = {{"upscale", {"--backend", "nis", "--scale", "2"}},
                                   {"nr", {"--backend", "stub"}},
                                   {"fg", {"--backend", "blend", "--multiplier", "2"}},
                                   {"depth", {"--backend", "stub", "--stabilize", "none"}},
                                   {"flow", {"--backend", "stub", "--hwaccel", "none"}}};
    for (const Cmd& c : cmds) {
        INFO(c.stage);
        const std::string stage = c.stage;
        const auto root = dir / (stage + "_passes");
        std::vector<std::string> args{stage, "--warp", "-i", clip.string(), "-o", root.string()};
        args.insert(args.end(), c.extra.begin(), c.extra.end());
        const CliRun r = RunCliLogged(args, dir / (stage + ".log"));
        INFO(r.out);
        CHECK(r.code != 0);
        for (const auto& pass : StageFamilyPasses(stage)) {
            INFO(pass);
            CHECK_FALSE(std::filesystem::exists(root / pass));
            CHECK_THAT(r.out, ContainsSubstring(stage + ": " + (root / pass).string() + " removed: cut short by the failure"));
        }
        ProcessOptions o = OnlyStage(dir, clip, stage);
        o.passesRoot = root;
        o.output = dir / (stage + ".mkv");
        CHECK_THROWS_WITH(RunProcess(o), ContainsSubstring("process: stage '" + stage + "' failed: "));
        CHECK_FALSE(std::filesystem::exists(o.output));
    }
}
