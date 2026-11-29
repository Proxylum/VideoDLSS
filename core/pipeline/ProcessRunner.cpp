#include "pipeline/ProcessRunner.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <optional>
#include <set>

#include "convert/ColorConvert.h"
#include "convert/ColorPlan.h"
#include "convert/YuvConvert.h"
#include "gpu/D3D12Device.h"
#include "io/EncodeDefaults.h"
#include "io/NvdecSupport.h"
#include "io/OutputFormat.h"
#include "io/ResultFile.h"
#include "io/VideoEncoder.h"
#include "passes/PassSequence.h"
#include "pipeline/ControlMask.h"
#include "pipeline/Estimates.h"
#include "pipeline/FgProcess.h"
#include "pipeline/PassFingerprint.h"
#include "pipeline/PassVersions.h"
#include "pipeline/Pipeline.h"
#include "pipeline/ResultColour.h"
#include "pipeline/ScenesPlan.h"
#include "pipeline/SettingsNote.h"
#include "stages/ParamSchema.h"
#include "ml/ModelRegistry.h"
#include "stages/depth/DepthModels.h"
#include "stages/depth/DepthPreprocess.h"
#include "stages/depth/DepthStage.h"
#include "stages/fg/FgStage.h"
#include "stages/flow/FlowStage.h"
#include "stages/nr/NrLowpass.h"
#include "stages/nr/NrStage.h"
#include "stages/passthrough/PassthroughStage.h"
#include "stages/scenes/ScenesStage.h"
#include "stages/upscale/UpscaleStage.h"
#include "util/Error.h"
#include "util/Log.h"
#include "util/Sha256.h"
#include "viewport/Project.h"

namespace dlssvid {

namespace {

using Clock = std::chrono::steady_clock;

double Seconds(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

template <typename T>
T Get(const nlohmann::json& p, const char* key, const T& def) {
    if (!p.contains(key)) return def;
    try {
        return p[key].get<T>();
    } catch (...) {
        Throw(std::string("process: stage parameter '") + key + "' has the wrong type");
    }
}

HwAccel ParseHwaccel(const std::string& s) {
    if (s == "cuda") return HwAccel::Cuda;
    if (s == "none" || s.empty()) return HwAccel::None;
    Throw("--hwaccel must be none|cuda");
}

FileFormat ParsePassFormat(const std::string& s, bool allowPng) {
    const auto fmt = ParseFileFormat(s);
    if (!fmt || (!allowPng && *fmt == FileFormat::Png)) Throw("process: format '" + s + "' is not valid for this stage");
    return *fmt;
}

DepthStageOptions DepthOptions(const nlohmann::json& p, const std::filesystem::path& passesRoot) {
    DepthStageOptions o;
    o.backend = Get<std::string>(p, "backend", "da3");
    o.estimator.modelId = Get<std::string>(p, "model", "");
    o.estimator.inputSize = Get<int>(p, "input_size", 518);
    o.estimator.maxInputRes = Get<int>(p, "max_res", 1080);
    o.estimator.fp16 = !Get<bool>(p, "fp32", false);
    o.estimator.modelsDir = Get<std::string>(p, "models_dir", "");
    // "" is the schema's default: the interpreter is found as without the key (DLSSVID_PYTHON, the venv, python)
    if (const std::string python = Get<std::string>(p, "python", ""); !python.empty()) o.estimator.extra["python"] = python;
    // a project keeps depth.window after a switch from VDA: only a VDA backend reads it (the plan's parameters drop it too)
    o.estimator.window = DepthFamilyOf(o.backend) == "vda" ? Get<int>(p, "window", 0) : 0;
    o.outputDir = passesRoot;
    o.writeDlss = !Get<bool>(p, "no_dlss", false);
    o.dlss.zNear = Get<float>(p, "z_near", 0.1f);
    o.dlss.zFar = Get<float>(p, "z_far", 1000.f);
    o.stabilize = ParseDepthStabilize(Get<std::string>(p, "stabilize", "auto"));
    o.stabilizeWindow = std::clamp(Get<int>(p, "stabilize_window", 8), 1, 64);  // the schema's range: the buffer holds N+1 frames
    o.fillHoles = !Get<bool>(p, "no_fill", false);
    o.format = ParsePassFormat(Get<std::string>(p, "format", "exr"), false);
    return o;
}

FlowStageOptions FlowOptions(const nlohmann::json& p, const std::filesystem::path& passesRoot) {
    FlowStageOptions o;
    o.backend = Get<std::string>(p, "backend", "ofa");
    o.estimator.modelId = Get<std::string>(p, "model", "");
    o.estimator.maxRes = Get<int>(p, "max_res", 720);
    o.estimator.fp16 = !Get<bool>(p, "fp32", false);
    o.estimator.modelsDir = Get<std::string>(p, "models_dir", "");
    o.estimator.extra["perf_level"] = Get<std::string>(p, "perf", "slow");
    o.estimator.extra["grid"] = Get<int>(p, "grid", 1);
    if (p.contains("dx")) o.estimator.extra["dx"] = p["dx"];
    if (p.contains("dy")) o.estimator.extra["dy"] = p["dy"];
    o.outputDir = passesRoot;
    o.writeDlss = !Get<bool>(p, "no_dlss", false);
    const std::string target = Get<std::string>(p, "target", "");
    if (!target.empty()) {
        const size_t x = target.find('x');
        if (x == std::string::npos) Throw("process: flow.target expects WxH");
        o.targetWidth = static_cast<uint32_t>(std::stoul(target.substr(0, x)));
        o.targetHeight = static_cast<uint32_t>(std::stoul(target.substr(x + 1)));
    }
    o.convert.dilateRadius = Get<int>(p, "dilate", 1);
    if (std::filesystem::exists(passesRoot / "depth_raw" / Manifest::kFileName)) o.depthDir = passesRoot / "depth_raw";
    o.format = ParsePassFormat(Get<std::string>(p, "format", "exr"), false);
    return o;
}

// A pass a standalone run made with the A/B switches of dlssvid nr (stage_params.ab, TASK-0048): not the project's run.
bool AbPassManifest(const Manifest& m) { return m.stageParams.is_object() && m.stageParams.contains("ab"); }

// A pass that stands for the clip's run of its stage: it starts at frame 0 - a part of the clip (dlssvid nr --start, export
// --range) does not (review of TASK-0047: fg read frames F..L, «has no frame 0», the encode put frame F at t=0) - and it is
// no A/B run (review of TASK-0048). Anything else is no stage's input and not the result.
bool PassOfClip(const Manifest& m) { return m.firstFrame == 0 && !AbPassManifest(m); }
bool PassOfClip(const std::filesystem::path& dir) {
    try {
        return PassOfClip(Manifest::Load(dir));
    } catch (const std::exception&) {
        return true;  // unreadable: the stage that reads it says so, as before
    }
}

std::filesystem::path ExistingPass(const std::filesystem::path& root, std::initializer_list<const char*> names) {
    for (const char* n : names)
        if (std::filesystem::exists(root / n / Manifest::kFileName) && PassOfClip(root / n)) return root / n;
    return {};
}

// ---- planning (stage 9, MR A) ----------------------------------------------------------------------------------

// TASK-0072: whether a pass on disk was made from the stored frame of a source shown turned `o` - its label names another
// orientation; one without a label (a standalone command) by its proportions: those of the stored frame, not the shown one (90 / 270)
bool MadeFromStoredFrame(const Manifest& m, DisplayOrientation o, uint32_t shownW, uint32_t shownH, uint32_t codedW, uint32_t codedH,
                         PixelAspect codedSar = {}) {
    if (o.Identity()) return false;
    if (!m.sourceFormat.empty()) return OrientationOfSourceFormat(m.sourceFormat) != o;
    if (!o.SwapsAxes() || !m.width || !m.height || !shownW || !shownH || !codedW || !codedH) return false;
    const double aspect = static_cast<double>(m.width) / m.height;
    // the stored frame: its grid, or as players show it unturned - an anamorphic one stretched (720x480 at 32:27 - 854x480, review of
    // TASK-0073)
    const auto [cw, ch] = codedSar.DisplaySize(codedW, codedH);
    const bool stored = std::fabs(aspect / (static_cast<double>(codedW) / codedH) - 1.0) <= 0.01 || std::fabs(aspect / (static_cast<double>(cw) / ch) - 1.0) <= 0.01;
    return stored && std::fabs(aspect / (static_cast<double>(shownW) / shownH) - 1.0) > 0.01;
}

// "повёрнут на 90°", "отражён", "повёрнут на 180° и отражён": a turn in the Russian texts of the cards
std::string TurnRu(DisplayOrientation o) {
    if (!o.rotate) return o.hflip ? "отражён" : "";
    return "повёрнут на " + std::to_string(o.rotate) + "°" + (o.hflip ? " и отражён" : "");
}

// The stage that makes a pass, as the cards name it: " (стадия «Апскейл»)"; "" for another pass
std::string StageRu(const std::string& pass) {
    const char* title = pass == "color_sr"                             ? "Апскейл"
                        : pass == "color_nr"                           ? "Улучшение"
                        : pass == "color_fg"                           ? "Генерация кадров"
                        : pass == "depth_raw" || pass == "depth_dlss" ? "Глубина"
                        : pass == "mv_raw" || pass == "mv_dlss"       ? "Векторы движения"
                                                                       : nullptr;
    return title ? std::string(" (стадия «") + title + "»)" : std::string();
}

// "сделан по боковому кадру, а источник повёрнут на 90°" (90 / 270: the stored frame is the sideways one), "сделан без учёта поворота
// источника, а источник повёрнут на 180°"
std::string MadeFromStoredRu(DisplayOrientation o) {
    return std::string(o.SwapsAxes() ? "сделан по боковому кадру" : "сделан без учёта поворота источника") + ", а источник " + TurnRu(o);
}


struct RunContext {
    std::filesystem::path root;
    std::string sourceHash;
    // the layout the source decodes into (SourceFormatLabel: "yuv420p", "yuv420p+r90"): part of the fingerprints. TASK-0082 (TC-2): with the
    // colour token of the stage's role - the colour stages' (upscale, nr, fg: "yuv420p10+c.pq.sdr1") and the guides' (scenes, depth,
    // flow: "+g.pq.sdr1"; StageReadsGuideColour); an SDR source's two are the same, without a token. No label without a role
    std::string colourLabel, guideLabel;
    bool legacy = true;   // TC-2: the source is on the SDR (legacy) path (ColorPlan::legacy) - the colour of a stage off's inputs is checked off it only
    int64_t needed = -1;  // source frames the run covers (-1: unknown)
    uint32_t sourceWidth = 0, sourceHeight = 0;  // as shown; the model input of depth follows from them (VRAM advice)
    uint32_t codedWidth = 0, codedHeight = 0;    // as stored (TASK-0072: a phone video kept landscape, shown turned)
    DisplayOrientation orientation;
    PixelAspect sar, codedSar;                   // TASK-0073: the pixels as shown / as stored (an anamorphic source: the grid is stretched)
    uint64_t vramBytes = 0;                      // 0: unknown, no VRAM error
    bool skipExisting = true;
    std::set<std::string> force;  // stages recomputed on request
    // TASK-0074: the colour passes of the colour stages switched off (color_sr, color_nr, color_fg) - no input of the stages below and
    // not the result: a stage off is out of the result. They stay on disk and count again when the stage is on. Depth, flow and the scene
    // list of a stage off are still read (an external pass: «действует список с диска», a depth_dlss imported)
    std::set<std::string> switchedOff;
};

// The colour stages whose pass is out of the run while they are off (TASK-0074)
constexpr const char* kColourStages[] = {"upscale", "nr", "fg"};

std::filesystem::path ExistingPass(const RunContext& ctx, std::initializer_list<const char*> names) {
    for (const char* n : names)
        if (!ctx.switchedOff.count(n))
            if (auto p = ExistingPass(ctx.root, {n}); !p.empty()) return p;
    return {};
}

// The passes on disk (or, while planning, as they will be after the stages decided so far): pass -> fingerprint;
// legacy passes get a stable pseudo-fingerprint. `ran` lists the passes this plan (re)writes.
struct PlanState {
    std::map<std::string, std::string> fp;
    std::set<std::string> ran;
    std::set<std::string> staleRan;  // passes rerun because they were stale (StageDecision::stale): a later stage built on
                                     // them is stale too although every fingerprint matches
    std::set<std::string> discarded;  // stale passes removed (StageDecision::stale): a pass made from one is discarded too, whether
                                      // its stage ran again or was disabled after the removal (review of PR-7)
    std::set<std::string> pending;  // passes whose content the plan does not know yet (PR-13: scenes before its first analysis)
    // passes planned with such a pass: what they would be if the list came out as the passes on disk were made with (DecidePending)
    struct Provisional {
        std::string fingerprint;
        bool reused = false;     // reused or restored in that case: the stage reruns for the list alone
        bool rewritten = true;   // run or restored: the pass is rewritten (a reuse is not)
        std::string list;        // the list that case assumes ("cuts:…" | "" | "mixed": its inputs assumed different ones)
    };
    std::map<std::string, Provisional> provisional;
    std::string scenesNote;         // what the stages that read the scene list should know about it (unreadable, partial)
};

void RefreshFromDisk(PlanState& s, const RunContext& ctx) {
    const std::filesystem::path& root = ctx.root;
    s.fp.clear();
    s.scenesNote.clear();
    for (const auto& name : PassesUnderRoot(root)) {
        if (name == kScenesPass) {  // the stages below read the list, not the pass: no input while empty, off, foreign or unreadable (spec §2d)
            std::string why;
            if (const auto l = ReadSceneList(root / name, ctx.sourceHash, &why)) {
                if (!l->cuts.empty()) s.fp[name] = l->id;
                if (!l->off && !l->reachedEnd && (ctx.needed <= 0 || l->frames < ctx.needed))  // the length unknown (mkv): the end not reached
                    s.scenesNote = "scene cuts are known for frames 0.." + std::to_string(l->frames - 1) +
                                   (ctx.needed > 0 ? " of " + std::to_string(ctx.needed) : std::string()) + " only; cuts after them are unknown";
            } else if (!why.empty() && why != "absent") {
                s.scenesNote = "the scene list is not used: " + why + "; no reset at cuts";
            }
            continue;
        }
        if (ctx.switchedOff.count(name)) continue;  // TASK-0074: its stage is off - no input of the stages below, not the result
        try {
            const Manifest m = Manifest::Load(root / name);
            if (!PassOfClip(m)) {  // a part of the clip or an A/B run: no input of the stages below (its own stage still sees it)
                Log()->info("process: {} is not used as the clip's pass ({})", (root / name).string(),
                            m.firstFrame != 0 ? "frames " + std::to_string(m.firstFrame) + ".." + std::to_string(m.lastFrame) + " only" : std::string("A/B switches, stage_params.ab"));
                continue;
            }
            s.fp[name] = PassInputId(m);  // PassVersions.h: also the id NR records of the masks it read (TASK-0064)
        } catch (const std::exception& e) {
            Log()->warn("process: {} skipped: {}", (root / name).string(), e.what());
        }
    }
}

StageDecision DecideStage(const RunContext& ctx, const ProcessStage& stage, const PlanState& state);

// A stage that reads what the plan does not know yet (PR-13: the scene list before its first analysis, the passes of the stages
// planned with it) is decided again as if the list came out as the one its pass on disk was made with, the stages above as they
// would then be. Reused (or restored) so: it reruns only for the list - pending, and pendingRule says when it is reused after all.
// Run so: it reruns whatever the list, and that decision's reason (incomplete, another tool, PR-6...) is the one the plan shows.
// Either way its outputs are provisional: the stages below are decided again with what they would be.
void DecidePending(const RunContext& ctx, const ProcessStage& stage, PlanState& state, StageDecision& d) {
    if (d.action != "run") return;
    bool waits = false;
    for (const auto& [input, fp] : d.inputs) waits = waits || state.pending.count(input) > 0 || state.provisional.count(input) > 0;
    if (!waits) return;
    const bool have = Manifest::Exists(d.outDir);
    std::string made;  // the list the pass on disk was made with: its input (stamped) or its label (standalone)
    if (have) try {
            const Manifest m = Manifest::Load(d.outDir);
            if (m.fingerprint.empty()) made = SceneLabelOf(m);
            else if (const auto it = m.inputs.find(kScenesPass); it != m.inputs.end()) made = it->second;
        } catch (const std::exception&) {
        }
    if (made.rfind("cuts:", 0) != 0) made.clear();  // none (or NR's own detector of PR-6): the case of no list
    // the one list the case assumes: this stage's own when it reads it, else the one its provisional inputs assumed - a stage above
    // planned with another list is not what it would be in this case, and stays as the plan has it (rewritten)
    std::string list = made;
    if (!d.inputs.count(kScenesPass)) {
        std::optional<std::string> common;
        for (const auto& [input, fp] : d.inputs)
            if (const auto it = state.provisional.find(input); it != state.provisional.end()) {
                if (!common) common = it->second.list;
                else if (*common != it->second.list) common = std::string("mixed");
            }
        list = common.value_or(std::string());
    }
    PlanState alt = state;
    for (const auto& [pass, pv] : state.provisional) {
        if (pv.list != list) continue;
        alt.fp[pass] = pv.fingerprint;
        if (!pv.rewritten) {
            alt.ran.erase(pass);
            alt.staleRan.erase(pass);
        }
    }
    alt.pending.clear();
    alt.provisional.clear();
    if (!made.empty()) alt.fp[kScenesPass] = made;
    else alt.fp.erase(kScenesPass);
    const StageDecision a = list == "mixed" ? d : DecideStage(ctx, stage, alt);  // mixed: no one case - it reruns as planned
    const bool reused = a.action != "run";
    for (const auto& out : d.outputs) state.provisional[out] = {a.fingerprint, reused, a.action != "reuse", list};
    if (reused) {
        d.pending = true;
        d.pendingRule = !d.inputs.count(kScenesPass) ? "unchanged" : made.rfind("cuts:", 0) == 0 ? "same_list" : "no_cut";
        return;
    }
    if (!have) return;  // no pass yet: «missing» says it
    d.kind = a.kind;
    d.detail = a.detail;
    d.diff = a.diff;
    d.retire = a.retire;
    d.stale = a.stale;
}

// After a decision, what the passes look like: the stage's outputs carry the planned fingerprint.
void Advance(PlanState& s, const StageDecision& d) {
    if (d.name == kScenesPass) {  // the stages below see the list's id, not the pass's fingerprint (PR-13)
        s.scenesNote.clear();  // the list on disk before is not the one they read: this decision's is (a reuse is complete and readable)
        s.fp.erase(kScenesPass);
        if (!d.sceneCuts.id.empty()) s.fp[kScenesPass] = d.sceneCuts.id;  // "cuts:…" | "pending:scenes"; empty: no input
        if (!d.sceneCuts.known) s.pending.insert(kScenesPass);
        else s.pending.erase(kScenesPass);
        if (d.action != "reuse") s.ran.insert(kScenesPass);  // for the record: DecideStage does not take it for a changed input
        return;
    }
    if (d.pending)
        for (const auto& out : d.outputs) s.pending.insert(out);
    if (d.action == "reuse") {
        if (d.kind == "legacy")
            for (const auto& out : d.outputs)
                if (s.fp.count(out)) s.fp[out] = d.fingerprint;  // adopted: stamped with this fingerprint
        return;
    }
    for (const auto& fam : StageFamilyPasses(d.name)) {
        s.fp.erase(fam);  // retired or rewritten
        if (d.stale && d.current) s.discarded.insert(fam);
    }
    for (const auto& out : d.outputs) {
        s.fp[out] = d.fingerprint;
        s.ran.insert(out);
        if (d.stale) s.staleRan.insert(out);
    }
}

int64_t NeededFor(const std::string& name, const nlohmann::json& p, int64_t needed) {
    const int fgMult = name == "fg" ? Get<int>(p, "multiplier", 2) : 1;
    return needed > 0 ? (name == "fg" ? FgFrameCount(needed, fgMult) : needed) : -1;
}

std::string Brief(const nlohmann::json& v) {
    if (v.is_null()) return "(none)";
    return v.is_string() ? v.get<std::string>() : v.dump();
}

std::string Join(const std::vector<std::string>& v) {
    std::string s;
    for (const auto& x : v) s += (s.empty() ? "" : ", ") + x;
    return s;
}

// A colour pass written as PNG16 before TASK-0042 - unscaled, so black: in PNG on disk while its tool lacks the "+png.2"
// revision every PNG colour pass made since carries. Judged by the file, not by the parameters (a standalone
// `--format png16` pass adopted under exr parameters is PNG all the same), and also when the pass has no fingerprint
// (adopting it would stamp the black frames with the current revision). Not reused, restored or adopted.
bool OldPngColourPass(const std::string& stage, const Manifest& m) {
    if ((stage != "upscale" && stage != "nr" && stage != "fg") || m.format != FileFormat::Png) return false;
    return m.tool.value("app", std::string()).find("+png.2") == std::string::npos;
}
constexpr const char* kOldPng = "PNG16 colour pass written before TASK-0042 (unscaled, black)";

// An nr pass made while exposure was a linear multiplier (before TASK-0043) with a value other than 1. An explicit 0 -
// the default the schema showed - gave black frames under the fingerprint of the identity run: such a pass is not
// reused, restored or adopted. Passes made with the old default (multiplier 1) stay valid.
bool OldExposurePass(const std::string& stage, const Manifest& m) {
    if (stage != "nr" || !m.stageParams.is_object() || !m.stageParams.contains("tonemap")) return false;
    const nlohmann::json& t = m.stageParams["tonemap"];
    if (!t.is_object() || t.contains("exposure_ev") || !t.contains("exposure") || !t["exposure"].is_number()) return false;
    return t["exposure"].get<double>() != 1.0;
}
constexpr const char* kOldExposure = "made with the old linear exposure (TASK-0043: exposure is in stops now)";

// An nr pass made before PR-7, when nr.intensity went to NGX as DLSSNR.Intensity: any value but 1 is another picture now (0 was a
// black frame, PR-2 E2). A pass of PR-7 carries model_intensity or bypass. Discarded like the old exposure: not reused, restored,
// adopted or kept as a version (its fingerprint differs - +nr.gain / +nr.i0 - and DecideStage discards it in that branch too).
bool OldIntensityPass(const std::string& stage, const Manifest& m) {
    if (stage != "nr" || !m.stageParams.is_object()) return false;
    const nlohmann::json& sp = m.stageParams;
    if (sp.contains("model_intensity") || sp.contains("bypass") || !sp.contains("intensity") || !sp["intensity"].is_number()) return false;
    return sp["intensity"].get<double>() != 1.0;
}
constexpr const char* kOldIntensity = "made before PR-7, when nr.intensity went to the model (it is the edit strength after the model now)";

// An nr pass a standalone `dlssvid nr` made with its A/B switches (spec §2e: --mv-scale auto, --create-with-mv, --no-depth-guide):
// the switches are not parameters, so adopting it - it has no fingerprint - would claim the default run (TASK-0048). It is a
// real result of an experiment, not a broken pass: it goes to the history (kind ab_pass), the stages below are not stale.
bool AbNrPass(const std::string& stage, const Manifest& m) { return stage == "nr" && AbPassManifest(m); }
constexpr const char* kAbPass = "made with the A/B switches of a standalone dlssvid nr (stage_params.ab)";

// A pass wrong under its own fingerprint: discarded (not kept as a version), and what was made from it is stale too.
const char* BrokenPassReason(const std::string& stage, const Manifest& m) {
    if (OldPngColourPass(stage, m)) return kOldPng;
    if (OldExposurePass(stage, m)) return kOldExposure;
    if (OldIntensityPass(stage, m)) return kOldIntensity;
    return nullptr;
}

// A pass the planner must not reuse, restore or adopt although its fingerprint may match: the reason, else nullptr.
const char* StalePassReason(const std::string& stage, const Manifest& m) {
    if (const char* broken = BrokenPassReason(stage, m)) return broken;
    if (AbNrPass(stage, m)) return kAbPass;
    return nullptr;
}

// The colour a pass of nr or fg was made from by its own record (stage_params.color_source, written by NrStage / FgStage): "color_sr",
// "color_nr" or "video"; empty when the record does not tell (no field, fg's bare "pass" of before PR-11, a folder of another name).
std::string RecordedColourInput(const std::string& stage, const Manifest& m) {
    if ((stage != "nr" && stage != "fg") || !m.stageParams.is_object()) return {};
    const auto it = m.stageParams.find("color_source");
    if (it == m.stageParams.end() || !it->is_string()) return {};
    std::string s = it->get<std::string>();
    if (s == "video") return s;
    if (stage == "nr") return s == "color_sr" || s == "slot" ? "color_sr" : std::string();  // "slot": the cache's color_sr
    if (s.rfind("pass:", 0) == 0 || s.rfind("slot:", 0) == 0) s = s.substr(5);
    return s == "color_nr" || s == "color_sr" ? s : std::string();
}

// The colour the plan's nr or fg reads: its colour input, else the decoded frame
std::string PlannedColourInput(const std::string& stage, const std::map<std::string, std::string>& inputs) {
    if (stage == "fg" && inputs.count("color_nr")) return "color_nr";
    return inputs.count("color_sr") ? "color_sr" : "video";
}

// A complete history version of `pass` with this fingerprint, if any.
std::optional<PassVersionInfo> RestorableVersion(const RunContext& ctx, const std::string& stage, const std::string& pass, const std::string& fp, int64_t frames) {
    for (const auto& v : ListPassVersions(ctx.root, pass)) {
        if (v.current || v.fingerprint != fp || !PassComplete(v.dir, frames, ctx.sourceHash)) continue;
        try {
            if (StalePassReason(stage, Manifest::Load(v.dir))) continue;
        } catch (const std::exception&) {
            continue;
        }
        return v;
    }
    return std::nullopt;
}

// Whether NR's protect masks (mask_ui, mask_ignore) and skin masks (mask_face, mask_skin) among the inputs have different sizes: the case
// the shared texture size of before PR-8 handled wrongly (the UI unprotected on every frame).
bool NrMaskSizesDiffer(const std::filesystem::path& root, const std::map<std::string, std::string>& inputs) {
    std::set<std::pair<uint32_t, uint32_t>> protect, skin;
    for (const auto& [pass, group] : {std::pair<const char*, int>{"mask_ui", 0}, {"mask_ignore", 0}, {"mask_face", 1}, {"mask_skin", 1}}) {
        if (!inputs.count(pass)) continue;
        try {
            const Manifest m = Manifest::Load(root / pass);
            (group == 0 ? protect : skin).insert({m.width, m.height});
        } catch (const std::exception&) {
        }
    }
    for (const auto& p : protect)
        for (const auto& s : skin)
            if (p != s) return true;
    return false;
}

// NR's protect masks (mask_ui, mask_ignore) and skin masks (mask_face, mask_skin), in the order NR reads them
constexpr const char* kNrMaskPasses[] = {"mask_ui", "mask_ignore", "mask_face", "mask_skin"};

// The protect and skin masks an NR pass read, as pass names: stage_params.masks (written by NR since stage 6), none in the bypass
std::set<std::string> NrMasksRead(const Manifest& m) {
    std::set<std::string> read;
    const nlohmann::json& sp = m.stageParams;
    if (!sp.is_object() || (sp.contains("bypass") && sp["bypass"] == true) || !sp.contains("masks") || !sp["masks"].is_array()) return read;
    for (const auto& n : sp["masks"])
        for (const char* pass : kNrMaskPasses)
            if (n.is_string() && "mask_" + n.get<std::string>() == pass) read.insert(pass);
    return read;
}

// An NR pass that read a protect mask (ui / ignore) and a skin mask (face / skin): stage_params.masks, written by NR since before PR-8.
bool NrReadBothMaskGroups(const Manifest& m) {
    const std::set<std::string> read = NrMasksRead(m);
    return (read.count("mask_ui") || read.count("mask_ignore")) && (read.count("mask_face") || read.count("mask_skin"));
}

// The protect and skin masks an NR pass read and the plan's NR does not, or the other way round, or read under another id than the
// input's (stage_params.mask_ids, TASK-0064: another --masks-dir with masks of the same names): empty when the pass read the masks NR
// reads now. A pass from before TASK-0064 has no ids and is judged by the names; an id missing or of another type is another mask
nlohmann::json NrMasksDiffer(const Manifest& m, const std::map<std::string, std::string>& inputs) {
    const std::set<std::string> read = NrMasksRead(m);
    const auto ids = m.stageParams.find("mask_ids");
    const bool hasIds = ids != m.stageParams.end() && ids->is_object();
    nlohmann::json differ = nlohmann::json::array();
    for (const char* pass : kNrMaskPasses) {
        const bool wasRead = read.count(pass) > 0;
        if (wasRead != (inputs.count(pass) > 0)) {
            differ.push_back(pass);
        } else if (wasRead && hasIds) {
            const auto id = ids->find(pass);
            if (id == ids->end() || !id->is_string() || id->get<std::string>() != inputs.at(pass)) differ.push_back(pass);
        }
    }
    return differ;
}

// TASK-0082 (TC-2, tc-plan §4.3, question 4 (a)): the guides and the scene list a stage reads but this plan does not remake (their stage
// off; a stage on remakes or labels its own), off the SDR path - made before the source's colour was read, they are of another picture
// than the stages read now (a PQ source's depth made from its codes, not from the SDR picture). A guide labelled without the guide token
// (made by `process` before TC-2) is refused: its stage remakes it. One without a label (an earlier standalone command's, imported) is
// noted, as is a scene list of another reading - not refused (D27): the user's own passes. Nothing for an SDR source (its labels hold no
// token).
void CheckInputsColour(const RunContext& ctx, const std::string& name, const nlohmann::json& p, const PlanState& state, StageDecision& d) {
    if (ctx.legacy) return;
    const std::string want = ColourOfSourceFormat(ctx.guideLabel);
    const bool hdr = want.find(std::string(".") + kHdrToSdrToken) != std::string::npos;  // g.pq.sdr1, g.hlg.sdr1: SDR from HDR
    auto note = [&](std::string key, std::string text) { d.notes.push_back(PlanNote{std::move(key), "note", "convert", std::move(text)}); };
    for (const auto& [input, id] : d.inputs) {
        if (state.ran.count(input)) continue;  // remade by this plan: labelled with this reading
        Manifest m;
        try {
            m = Manifest::Load(ctx.root / input);
        } catch (const std::exception&) {
            continue;  // unreadable: the stage that reads it says so
        }
        if (input == kScenesPass) {
            if (ColourOfSourceFormat(m.sourceFormat) != want)
                note("convert.scenes_before", "the scene list was found on " + (m.sourceFormat.empty() ? std::string("a source read by an earlier version") : "the source read as " + m.sourceFormat) +
                                                  ", not on the picture the stages read now (" + ctx.guideLabel + "): switch the stage scenes on to find its cuts again");
            continue;
        }
        if (input.rfind("depth_", 0) != 0 && input.rfind("mv_", 0) != 0) continue;  // colour passes: their stage is on; the masks: the user's
        // fg lists the guides whatever its backend (its fingerprints keep them); only DLSS-G reads them (UsesGuides)
        if (name == "fg" && Get<std::string>(p, "backend", "dlssg") != "dlssg") continue;
        if (m.sourceFormat.empty()) {  // the text starts with the pass: the GUI names it from there (ColourText's PlanNoteText)
            note("convert.guide_unlabelled", input + " carries no label of the source's colour (an earlier version's or imported): if it was made from this source, "
                                             "switch the stage " + StageForPass(input) + " on to remake it from the picture the stages read now");
            continue;
        }
        if (ColourOfSourceFormat(m.sourceFormat) == want || !d.error.empty()) continue;
        d.error = "Пасс " + input + StageRu(input) +
                  (ColourOfSourceFormat(m.sourceFormat).empty() ? std::string(" сделан до учёта цвета ") + (hdr ? "HDR-источника" : "источника")
                                                                 : std::string(" сделан при другом чтении цвета источника")) +
                  ": включите эту стадию или удалите пасс";
    }
}

StageDecision DecideStage(const RunContext& ctx, const ProcessStage& stage, const PlanState& state) {
    const std::string& name = stage.name;
    const nlohmann::json p = EffectiveStageParams(name, stage.params);  // schema defaults filled in: the run's real parameters
    StageDecision d;
    d.name = name;
    d.frames = NeededFor(name, p, ctx.needed);
    d.outputs = StageOutputPasses(name, p);
    d.outDir = ctx.root / d.outputs.back();
    std::vector<std::string> inputsRan;
    for (const auto& group : StageInputCandidates(name, p))
        for (const auto& cand : group) {
            const auto it = state.fp.find(cand);
            if (it == state.fp.end()) continue;
            d.inputs[cand] = it->second;
            // the scene list's id is its content: rewritten is not changed (a rederive with the same list, PR-13)
            if (state.ran.count(cand) && cand != kScenesPass) inputsRan.push_back(cand);
            break;
        }
    if (!state.scenesNote.empty() && StageReadsSceneCuts(name, p)) d.warnings.push_back(name + ": " + state.scenesNote);
    // TASK-0072: an input this plan does not remake (its stage off; a pass of the build before or of a standalone command) made from the
    // stored frame of a source shown turned: the stage would read the sideways picture and its own pass carry the turn's label - refused
    if (!ctx.orientation.Identity())
        for (const auto& [input, id] : d.inputs) {
            if (state.ran.count(input) || input == kScenesPass || input.rfind("mask_", 0) == 0) continue;  // the masks: the user's (advised)
            // fg lists the guides whatever its backend (its fingerprints keep them); only DLSS-G reads them (UsesGuides)
            if (name == "fg" && Get<std::string>(p, "backend", "dlssg") != "dlssg" && (input == "depth_dlss" || input == "mv_dlss")) continue;
            try {
                if (MadeFromStoredFrame(Manifest::Load(ctx.root / input), ctx.orientation, ctx.sourceWidth, ctx.sourceHeight, ctx.codedWidth, ctx.codedHeight, ctx.codedSar)) {
                    d.error = "Пасс " + input + StageRu(input) + " " + MadeFromStoredRu(ctx.orientation) + ": включите эту стадию или удалите пасс";
                    break;
                }
            } catch (const std::exception&) {
            }
        }
    CheckInputsColour(ctx, name, p, state, d);  // TC-2: and made from this source's colour, turned or not
    std::vector<std::string> inputsStale;  // inputs rerun in this plan because they were stale (PlanState::staleRan)
    for (const auto& [input, inputFp] : d.inputs)
        if (state.staleRan.count(input)) inputsStale.push_back(input);
    ToolInfo stageTool = ToolForStage(name, p);
    // PR-8: a revision of the control mask's code goes only into passes made with a mask - PassToolVersionFor sees the parameters,
    // not the inputs, and a token there would recompute every NR pass (and in the input's id gc would no longer match the mask)
    if (name == "nr" && d.inputs.count(kControlMaskPass)) stageTool.app += kNrControlMaskRevision;
    // TASK-0060 (C0): protect and skin / face masks of different sizes lost the UI protection before PR-8 - those NR passes are another
    // picture now; passes with masks of one size (or one group only) keep their fingerprint
    if (name == "nr" && NrMaskSizesDiffer(ctx.root, d.inputs)) stageTool.app += "+nr.msize";
    // TASK-0072: the 4K cap of a portrait output is by its long side now - an upscale pass whose size that changes is another pass
    // (1080x1920 x2: 2160x3840, was 1216x2160); every other one keeps its fingerprint
    bool srCap = false;
    UpscaleTarget capBefore;
    if (name == "upscale" && ctx.sourceWidth && ctx.sourceHeight) {
        const UpscaleTarget now = UpscaleOutputFor(ctx.sourceWidth, ctx.sourceHeight, p);
        capBefore = UpscaleOutputFor(ctx.sourceWidth, ctx.sourceHeight, p, false);
        srCap = now.width != capBefore.width || now.height != capBefore.height;
        if (srCap) stageTool.app += "+sr.cap";
    }
    // TASK-0073: an anamorphic source's target and 4K cap are of the frame as shown - an upscale pass whose grid that changes (a target,
    // the cap) is another pass, one by the scale alone keeps its fingerprint; DLSS-G's camera takes the shown proportions - another picture
    bool srSar = false;
    if (name == "upscale" && ctx.sourceWidth && ctx.sourceHeight && !ctx.sar.Square()) {
        const UpscaleTarget square = UpscaleOutputFor(ctx.sourceWidth, ctx.sourceHeight, p);
        const UpscaleTarget shown = UpscaleOutputFor(ctx.sourceWidth, ctx.sourceHeight, p, true, ctx.sar);
        srSar = shown.width != square.width || shown.height != square.height;
        if (srSar) stageTool.app += "+sr.sar";
    }
    // FG takes the pixels of the colour it reads (review of TASK-0073): a pass this run makes is the grid, one on disk says (a pass of the
    // build before stretched by an explicit target is square already), the source's frames are the source's
    PixelAspect fgAspect = ctx.sar;
    if (name == "fg" && !ctx.sar.Square())
        for (const char* colour : {"color_nr", "color_sr"})
            if (d.inputs.count(colour)) {
                if (!state.ran.count(colour)) fgAspect = ColourPixelAspect(ctx.root / colour, ctx.sar, ctx.sourceWidth, ctx.sourceHeight);
                // color_nr remade in this run takes NR's own colour: a color_sr on disk this run keeps (one of the build before may be
                // square already), else the grid (review of TASK-0073)
                else if (std::string(colour) == "color_nr" && state.fp.count("color_sr") && !state.ran.count("color_sr"))
                    fgAspect = ColourPixelAspect(ctx.root / "color_sr", ctx.sar, ctx.sourceWidth, ctx.sourceHeight);
                break;
            }
    const bool fgSar = name == "fg" && !fgAspect.Square() && Get<std::string>(p, "backend", "dlssg") == "dlssg";
    if (fgSar) stageTool.app += "+fg.sar";
    // TASK-0082 (TC-2): the label of the stage's role - a guide reads an HDR source otherwise than a colour stage (g. / c. token)
    const std::string& label = StageReadsGuideColour(name) ? ctx.guideLabel : ctx.colourLabel;
    const PassFingerprint fp = ComputeFingerprint(name, ctx.sourceHash, p, d.inputs, stageTool, label);
    d.fingerprint = fp.value;
    d.sourceFormat = label;
    d.params = fp.params;
    d.tool = fp.tool.ToJson();
    // the layout a pass on disk was made from: manifests from before the field come from the 8-bit 4:2:0 decode
    const std::string sourceFormatNow = label.empty() ? kLegacySourceFormat : label;

    Manifest m;
    bool have = false;
    std::string unreadable;
    if (Manifest::Exists(d.outDir)) {
        try {
            m = Manifest::Load(d.outDir);
            have = true;
        } catch (const std::exception& e) {
            unreadable = e.what();
        }
    }
    d.current = have;
    if (have) {
        d.currentFingerprint = m.fingerprint;
        d.currentCreated = m.created;
    }
    // the current pass was made from a broken pass this run removed (PlanState::discarded): it is broken too, even when that stage
    // was disabled since and no longer feeds this one (no nr DLL: fg reads color_sr - the color_fg of the black nr went to the history)
    std::vector<std::string> inputsDiscarded;
    if (have)
        for (const auto& [input, inputFp] : m.inputs)
            if (state.discarded.count(input)) inputsDiscarded.push_back(input);
    const bool complete = have && PassComplete(d.outDir, d.frames, ctx.sourceHash);
    auto run = [&](const char* kind, std::string detail, bool retire) {
        d.action = "run";
        d.kind = kind;
        d.detail = std::move(detail);
        d.retire = retire;
    };
    auto restore = [&]() {
        const auto v = RestorableVersion(ctx, name, d.outputs.back(), fp.value, d.frames);
        if (!v) return false;
        d.action = "restore";
        d.kind = "restored";
        d.version = v->id;
        d.detail = "version " + v->id + " from the history";
        d.retire = have;
        return true;
    };
    const std::string incomplete =
        have && m.firstFrame != 0 ? "frames " + std::to_string(m.firstFrame) + ".." + std::to_string(m.lastFrame) + " only, a part of the clip"
                                  : (have ? std::to_string(m.frameCount) : std::string("0")) + " of " + (d.frames > 0 ? std::to_string(d.frames) : std::string("all")) + " frames";

    if (!ctx.skipExisting || ctx.force.count(name)) {
        // a stale pass is discarded, never kept as a version: the card would promise «vN останется на диске» (review of PR-7)
        const bool stale = !inputsStale.empty() || !inputsDiscarded.empty() || (have && BrokenPassReason(name, m));
        run("forced", ctx.skipExisting ? "recomputed on request (--force)" : "every stage recomputed (--no-skip-existing)", have && m.fingerprint != fp.value && !stale);
        d.stale = stale;
        return d;
    }
    // Every fingerprint may match, yet an input was stale when this pass (or a history version under the same fingerprint)
    // was made from it: a black color_fg from a black color_nr stayed after nr was recomputed (review of TASK-0043).
    if (!inputsStale.empty()) {
        d.diff["inputs"] = inputsStale;
        run("input_changed", "built on a stale pass that is recomputed: " + Join(inputsStale), false);
        d.stale = true;
        return d;
    }
    if (!inputsDiscarded.empty()) {
        d.diff["inputs"] = inputsDiscarded;
        run("input_changed", "built on a discarded pass: " + Join(inputsDiscarded), false);
        d.stale = true;
        return d;
    }
    if (!have) {
        if (restore()) return d;
        run("missing", unreadable.empty() ? "no pass yet" : "manifest unreadable: " + unreadable, std::filesystem::exists(d.outDir));
        return d;
    }
    if (m.fingerprint == fp.value) {
        if (const char* broken = BrokenPassReason(name, m)) {
            run("tool_changed", broken, false);
            d.stale = true;
        } else if (AbNrPass(name, m)) {
            run("ab_pass", kAbPass, true);
        } else if (complete) {
            d.action = "reuse";
            d.kind = "exact";
            d.detail = "fingerprint matches";
        } else {
            run("incomplete", incomplete, false);
        }
        return d;
    }
    const std::string madeFrom = m.sourceFormat.empty() ? kLegacySourceFormat : m.sourceFormat;
    const std::string sceneWant = d.inputs.count(kScenesPass) ? d.inputs.at(kScenesPass) : std::string();  // the list this run reads (PR-13)
    const std::string controlWant = d.inputs.count(kControlMaskPass) ? d.inputs.at(kControlMaskPass) : std::string();  // the mask NR reads (PR-8)
    if (m.fingerprint.empty()) {  // made before fingerprints (or by a standalone `dlssvid <stage>`)
        if (!inputsRan.empty()) {
            d.diff["inputs"] = inputsRan;
            run("input_changed", "input recomputed: " + Join(inputsRan), true);
        } else if (m.sourceHash != ctx.sourceHash) {
            run("source_changed", m.sourceHash.empty() ? "the pass has no source hash" : "the pass was made from another source", true);
        } else if (madeFrom != sourceFormatNow) {
            d.diff["source_format"] = {madeFrom, sourceFormatNow};  // the card names a turn (TASK-0072)
            run("source_changed", "the pass was made from the source decoded as " + madeFrom + " (now " + sourceFormatNow + ")", true);
        } else if (name == kScenesPass && (!m.stageParams.is_object() || !m.stageParams.contains("threshold") || !m.stageParams["threshold"].is_number() ||
                                           m.stageParams["threshold"].get<double>() != p.value("threshold", 0.24) ||
                                           !m.stageParams.contains("analysis") || !m.stageParams["analysis"].is_object() ||
                                           (!(m.stageParams.contains("off") && m.stageParams["off"].is_boolean() && m.stageParams["off"].get<bool>()) &&
                                            !(m.stageParams["analysis"].contains("algorithm") && m.stageParams["analysis"]["algorithm"] == kScenesAlgorithm)))) {
            // a standalone `dlssvid scenes` under another threshold: adopted it would carry this one's fingerprint (PR-13)
            const nlohmann::json was = m.stageParams.is_object() && m.stageParams.contains("threshold") ? m.stageParams["threshold"] : nlohmann::json();
            d.diff["params"] = {{"threshold", {was, p.value("threshold", 0.24)}}};
            run("params_changed", "made with threshold " + Brief(was), true);
        } else if (name == "depth" && p.value("stabilize", std::string("auto")) != "none" && !m.stageParams.contains("stabilize_requested")) {
            // a standalone `dlssvid depth` from before the centred alignment (TASK-0038): metric depth was not aligned
            // then - adopting it would stamp the old depth with the depth.2 revision
            d.diff["tool"]["app"] = nlohmann::json::array({kPassToolVersion, PassToolVersionFor(name, p)});
            run("tool_changed", "depth made before the temporal alignment of TASK-0038", true);
        } else if (AbNrPass(name, m)) {  // kept in the history to compare; the run of the project is restored or recomputed
            if (restore()) return d;
            run("ab_pass", kAbPass, true);
        } else if (const char* broken = BrokenPassReason(name, m)) {
            run("tool_changed", broken, false);
            d.stale = true;
        } else if (name != kScenesPass && name != "depth" && SceneLabelOf(m) != sceneWant) {
            // PR-13: a standalone pass made with another list than the one the stage reads now (none, another threshold, NR's own
            // detector of PR-6) is another picture: kept in the history, not adopted under this fingerprint. Without a list a pass of
            // before PR-13 is the same run. After the A/B and the broken checks: a broken pass is discarded, not kept
            const std::string made = SceneLabelOf(m);
            d.diff["inputs"] = nlohmann::json::array({kScenesPass});
            run("input_changed", sceneWant == kScenesPendingId ? (made.empty() ? "the scene list is analysed first; reused if no cut is found"
                                                                                : "the scene list is analysed first; reused if the same cuts are found")
                                 : made == "pr6"              ? "nr made with its own scene-cut detector (PR-6)"
                                 : made.empty()               ? "made without the scene list"
                                                              : "made with another scene list",
                true);
        } else if (const std::string colourMade = RecordedColourInput(name, m), colourWant = PlannedColourInput(name, d.inputs);
                   !colourMade.empty() && colourMade != colourWant) {
            // TASK-0074: a standalone nr / fg pass made from another colour than the stage reads now (fg over color_nr with nr switched off)
            // would bring that stage back into the result: kept in the history, not adopted
            nlohmann::json passes = nlohmann::json::array();
            for (const std::string& pass : {colourMade, colourWant})
                if (pass != "video") passes.push_back(pass);
            d.diff["inputs"] = passes;
            run("input_changed", "made from " + colourMade + ", the stage reads " + colourWant + " now", true);
        } else if (name == "nr" && ControlMaskLabelOf(m) != controlWant) {
            // PR-8: a standalone NR pass made without the control mask NR reads now (or with another, or with one that is gone) is
            // another picture: kept in the history, not adopted under this fingerprint
            const std::string made = ControlMaskLabelOf(m);
            d.diff["inputs"] = nlohmann::json::array({kControlMaskPass});
            run("input_changed", made.empty() ? "made without the control mask" : controlWant.empty() ? "made with a control mask" : "made with another control mask",
                true);
        } else if (name == "nr" && NrMaskSizesDiffer(ctx.root, d.inputs) && !NrReadBothMaskGroups(m)) {
            // made without the protect or the skin masks NR reads now (bypass, --no-auto, another --masks-dir): the C0 defect could not
            // touch it, and adopted it would carry the masks' fingerprint
            nlohmann::json masks = nlohmann::json::array();
            for (const char* pass : kNrMaskPasses)
                if (d.inputs.count(pass)) masks.push_back(pass);
            d.diff["inputs"] = masks;
            run("input_changed", "made without the protect or skin masks NR reads now", true);
        } else if (name == "nr" && NrMaskSizesDiffer(ctx.root, d.inputs) && !(m.stageParams.is_object() && m.stageParams.contains("mask_textures"))) {
            // TASK-0060 (C0): a standalone NR pass made before the fix, with protect and skin masks of different sizes, left the UI
            // unprotected - adopted it would carry the +nr.msize fingerprint of the fixed picture
            d.diff["tool"]["app"] = nlohmann::json::array({kPassToolVersion, fp.tool.app});
            run("tool_changed", "nr made before the fix of protect and skin masks of different sizes (TASK-0060)", true);
        } else if (const nlohmann::json masks = name == "nr" ? NrMasksDiffer(m, d.inputs) : nlohmann::json::array(); !masks.empty()) {
            // TASK-0062: a standalone NR pass made with other protect or skin masks than NR reads now (bypass, --no-auto, another
            // --masks-dir, masks added or removed since) is another picture - the UI unprotected, say: kept in the history, not adopted
            // under the masks' fingerprint. Masks of different sizes are judged above
            d.diff["inputs"] = masks;
            run("input_changed", NrMasksRead(m).empty() ? "made without the masks NR reads now" : "made with other masks", true);
        } else if (srCap && m.width == capBefore.width && m.height == capBefore.height) {
            // TASK-0072: a standalone upscale pass made under the 4K cap by the axes (a portrait frame 2160 high) - adopted it would carry
            // the +sr.cap fingerprint of the long-side size
            d.diff["tool"]["app"] = nlohmann::json::array({kPassToolVersion, fp.tool.app});
            run("tool_changed", "upscale made under the 4K cap by the axes, before TASK-0072", true);
        } else if ((srSar || (fgSar && StageParamText(m, "backend") == "dlssg")) &&
                   StageParamText(m, "pixel_aspect") != (name == "fg" ? fgAspect : ctx.sar).Token()) {
            // TASK-0073: a standalone upscale pass with its target in the source's pixels, or a DLSS-G pass with the camera of the grid's
            // proportions - made before the pixels' proportions were applied: adopted it would carry the +sr.sar / +fg.sar fingerprint
            d.diff["tool"]["app"] = nlohmann::json::array({kPassToolVersion, fp.tool.app});
            run("tool_changed",
                name == "fg" ? "dlssg made with the camera of the stored grid's proportions, before TASK-0073"
                             : "upscale made with its target in the source's pixels, before TASK-0073",
                true);
        } else if (!complete) {
            run("incomplete", incomplete, false);
        } else {
            d.action = "reuse";
            d.kind = "legacy";
            d.detail = "pass predates fingerprints; adopted with the current parameters";
        }
        return d;
    }
    // another fingerprinted version is current. A broken one is discarded, not kept as a version: a revision that fixes it changes the
    // fingerprint (+png.2, +nr.gain / +nr.i0), so it lands here, and «Вернуть» in the versions panel would bring the black frames back
    // (review of PR-7). The card names the added revision.
    if (const char* broken = BrokenPassReason(name, m)) {
        const std::string oldApp = ToolInfo::FromJson(m.tool).app;
        if (oldApp != fp.tool.app) d.diff["tool"]["app"] = nlohmann::json::array({oldApp, fp.tool.app});
        run("tool_changed", broken, false);
        d.stale = true;
        return d;
    }
    // restore a matching one, else say what changed
    if (restore()) return d;
    if (m.sourceHash != ctx.sourceHash) {
        run("source_changed", "the pass was made from another source", true);
        return d;
    }
    if (madeFrom != sourceFormatNow) {
        d.diff["source_format"] = {madeFrom, sourceFormatNow};  // the card names a turn (TASK-0072)
        run("source_changed", "the pass was made from the source decoded as " + madeFrom + " (now " + sourceFormatNow + ")", true);
        return d;
    }
    const nlohmann::json oldP = CanonicalizeJson(m.paramsCanonical);
    nlohmann::json pdiff = nlohmann::json::object();
    std::vector<std::string> ptext;
    std::set<std::string> keys;
    for (const auto& [k, v] : oldP.items()) keys.insert(k);
    for (const auto& [k, v] : fp.params.items()) keys.insert(k);
    for (const auto& k : keys) {
        const nlohmann::json o = oldP.contains(k) ? oldP[k] : nlohmann::json(), n = fp.params.contains(k) ? fp.params[k] : nlohmann::json();
        if (o != n) {
            pdiff[k] = {o, n};
            ptext.push_back(k + ": " + Brief(o) + " -> " + Brief(n));
        }
    }
    if (!pdiff.empty()) {
        d.diff["params"] = pdiff;
        run("params_changed", Join(ptext), true);
        return d;
    }
    std::vector<std::string> changedInputs;
    std::set<std::string> inputNames;
    for (const auto& [k, v] : m.inputs) inputNames.insert(k);
    for (const auto& [k, v] : d.inputs) inputNames.insert(k);
    for (const auto& k : inputNames) {
        const auto o = m.inputs.find(k), n = d.inputs.find(k);
        if ((o == m.inputs.end()) != (n == d.inputs.end()) || (o != m.inputs.end() && o->second != n->second)) changedInputs.push_back(k);
    }
    if (!changedInputs.empty()) {
        d.diff["inputs"] = changedInputs;
        run("input_changed", "input changed: " + Join(changedInputs), true);
        return d;
    }
    const ToolInfo oldT = ToolInfo::FromJson(m.tool);
    nlohmann::json tdiff = nlohmann::json::object();
    std::vector<std::string> tfields;
    auto tool = [&](const char* field, const std::string& o, const std::string& n) {
        if (o == n) return;
        tdiff[field] = {o, n};
        tfields.push_back(field);
    };
    tool("app", oldT.app, fp.tool.app);
    tool("backend", oldT.backend, fp.tool.backend);
    tool("model", oldT.model, fp.tool.model);
    tool("model_hash", oldT.modelHash, fp.tool.modelHash);
    tool("dll_file", oldT.dllFile, fp.tool.dllFile);
    tool("dll", oldT.dll, fp.tool.dll);
    if (!tdiff.empty()) {
        d.diff["tool"] = tdiff;
        run("tool_changed", "tool changed: " + Join(tfields), true);
        return d;
    }
    run("changed", "fingerprint differs", true);
    return d;
}

void StampPass(const std::filesystem::path& dir, const StageDecision& d, const std::string& created, double msPerFrame = 0.0, bool adopted = false) {
    for (const auto& [input, id] : d.inputs)  // PR-13: a plan's placeholder never reaches the disk (RunProcess decides from the disk)
        if (id.rfind("pending:", 0) == 0) Throw("process: internal: " + input + " still pending when " + dir.string() + " was stamped");
    Manifest m = Manifest::Load(dir);
    if (adopted) m.stageParams["adopted"] = true;  // made before fingerprints: the settings note says so (PR-11)
    // the wall time of this run (decode, pass I/O, init and the stage) on this machine: the only time the estimates use; a stage's
    // own timer is ms_per_frame_gpu (nr D8, upscale) or ms_per_frame_backend (fg, TASK-0051)
    if (msPerFrame > 0) m.stageParams["ms_per_frame"] = msPerFrame;
    m.fingerprint = d.fingerprint;
    m.inputs = d.inputs;
    m.tool = d.tool;
    m.paramsCanonical = d.params;
    m.sourceFormat = d.sourceFormat;
    m.created = created;
    m.Save(dir);
}

struct Prepared {
    VideoStreamInfo info;
    ColorPlan colour;  // TASK-0082: how the source is read (ResolveColor(info))
    int64_t sourceFrames = -1;
    RunContext ctx;
    std::map<std::string, ProcessStage> wanted;
    std::string sourceFile;
};

Prepared Prepare(const ProcessOptions& options) {
    Prepared r;
    if (options.input.empty() || !std::filesystem::exists(options.input)) Throw("process: input video not found: " + options.input.string());
    {
        VideoDecoder probe(options.input, VideoDecoder::Probe());
        r.info = probe.Info();
    }
    // TASK-0076: a stream this machine cannot decode (AV1 without NVDEC AV1) is refused before a stage starts, with the reason
    if (const DecodeSupport s = CheckDecodeSupport(r.info); !s.Ok()) throw DecodeUnavailable(s, "process: " + options.input.string() + ": " + s.why);
    // frame count of the source: containers without one (MKV) report 0 -> unknown (-1)
    r.sourceFrames = r.info.frameCount > 0 ? r.info.frameCount : -1;
    r.ctx.needed = options.frames > 0 ? (r.sourceFrames > 0 ? std::min<int64_t>(options.frames, r.sourceFrames) : options.frames) : r.sourceFrames;
    r.ctx.skipExisting = options.skipExisting;
    r.ctx.force = options.forceStages;
    if (options.passesRoot.empty() && options.output.empty()) Throw("process: --passes or -o/--output is needed to locate the passes");
    r.ctx.root = options.passesRoot.empty() ? options.output.parent_path() / (options.output.stem().string() + "_passes") : options.passesRoot;
    for (const auto& s : options.stages) {
        if (std::find(ProcessStageOrder().begin(), ProcessStageOrder().end(), s.name) == ProcessStageOrder().end())
            Throw("process: unknown stage '" + s.name + "' " + PipelineStageNamesText());
        if (s.enabled) r.wanted[s.name] = s;
    }
    // TASK-0079: a source this version cannot process (ICtCp, another gamut, layers that disagree ...) - or with no stage on, pass through
    // (an IPT base, RGB HDR; a non-SDR source into a container without colour tags) - is refused before the hash and the stages, with what
    // still works. TASK-0082 (TC-2): with no colour stage on the result is the source passed through - its container is checked whatever
    // guides run (D11; only when a result is written: an upstream run of the GUI's preview writes none); with one on, the processed result's
    // (wide gamut / log codes into a container without colour tags). The same plan gives the labels of the two roles (below)
    r.colour = ResolveColor(r.info);
    const ColorPlan& colourPlan = r.colour;
    const std::string where = "process: " + options.input.string();
    const bool colourStage = std::any_of(std::begin(kColourStages), std::end(kColourStages), [&](const char* s) { return r.wanted.count(s) > 0; });
    const bool writesResult = options.encode && !options.output.empty();
    if (!r.wanted.empty()) RequireColour(colourPlan, ColourUse::Process, where);
    if (!colourStage && writesResult)
        (void)PlanPassthroughColour(r.info, options.codec, options.outputFormat, options.output, where);
    else if (r.wanted.empty())
        RequireColour(colourPlan, ColourUse::Passthrough, where);
    if (colourStage && writesResult && !colourPlan.legacy) (void)PlanResultColour(r.info, options.codec, options.outputFormat, options.output, where);
    r.ctx.legacy = colourPlan.legacy;
    for (const char* stage : kColourStages)
        if (!r.wanted.count(stage))
            for (const auto& pass : StageFamilyPasses(stage)) r.ctx.switchedOff.insert(pass);
    std::vector<std::string> problems;
    for (const auto& [name, s] : r.wanted)
        for (const auto& p : ValidateStageParams(name, s.params)) problems.push_back(p);
    // the depth model against the registry (TASK-0039): a foreign or unknown id, a bad window - before anything runs
    if (const auto it = r.wanted.find("depth"); it != r.wanted.end() && problems.empty()) {
        const nlohmann::json p = EffectiveStageParams("depth", it->second.params);
        const std::string backend = Get<std::string>(p, "backend", "da3");
        if (!DepthFamilyOf(backend).empty()) {
            std::optional<ModelRegistry> registry;
            try {
                registry.emplace(ModelRegistry::Load(DepthRegistryPath(Get<std::string>(p, "models_dir", ""))));
            } catch (const std::exception&) {  // no registry here: the estimator checks the model when it runs
            }
            if (registry) {
                try {
                    ResolveDepthModel(*registry, backend, Get<std::string>(p, "model", ""), Get<int>(p, "window", 0), backend == "worker:vda");
                } catch (const std::exception& e) {
                    problems.push_back(e.what());
                }
            }
        }
    }
    if (!problems.empty()) Throw("process: " + Join(problems));
    for (const auto& f : options.forceStages)
        if (std::find(ProcessStageOrder().begin(), ProcessStageOrder().end(), f) == ProcessStageOrder().end())
            Throw("process: --force: unknown stage '" + f + "' " + PipelineStageNamesText());
    r.sourceFile = options.input.filename().string();
    r.ctx.sourceHash = options.sourceHash.rfind("sha256:", 0) == 0 ? options.sourceHash : "sha256:" + Sha256FileCached(options.input);
    r.ctx.colourLabel = SourceFormatLabel(r.info.decoded, r.info.orientation, colourPlan.ColourToken());
    r.ctx.guideLabel = SourceFormatLabel(r.info.decoded, r.info.orientation, colourPlan.GuideToken());
    r.ctx.sourceWidth = r.info.width;
    r.ctx.sourceHeight = r.info.height;
    r.ctx.codedWidth = r.info.codedWidth;
    r.ctx.codedHeight = r.info.codedHeight;
    r.ctx.orientation = r.info.orientation;
    r.ctx.sar = r.info.sar;
    r.ctx.codedSar = r.info.codedSar;
    r.ctx.vramBytes = options.vramBytes;
    return r;
}

// Licence and VRAM advice of a depth decision (TASK-0039). An error only for a run: a reused or restored pass needs no GPU.
// scenes (PR-13): the list this decision leaves - known for a reuse, a restore, threshold 0 and a run over stored scores (the
// threshold applied to them, no decoding); pending when the source has to be decoded first. Returns the scores a run applies its
// threshold to, read now: the current folder is retired before the run. A reuse of a list that does not read becomes a run.
// The list DecideStage counted as the stage's input (PR-13): none, or exactly that one - another one on disk now throws (the list
// changed under the run); the plan's placeholder never reaches a run (RefreshFromDisk reads the disk before every stage)
SceneList CutsFor(const StageDecision& d, const RunContext& ctx) {
    const auto it = d.inputs.find(kScenesPass);
    if (it == d.inputs.end()) return {};
    return ReadSceneListExpect(ctx.root / kScenesPass, it->second, ctx.sourceHash);
}

std::optional<ScenesSource> ProjectScenes(const RunContext& ctx, StageDecision& d) {
    if (d.name != kScenesPass) return std::nullopt;
    SceneCutsPlan& sc = d.sceneCuts;
    sc.threshold = d.params.value("threshold", 0.24);
    std::string why;
    const auto current = ReadSceneList(d.outDir, ctx.sourceHash, &why);
    if (current) {
        sc.before = static_cast<int64_t>(current->cuts.size());
        sc.beforeId = current->id;
    }
    auto fill = [&](const SceneList& l) {
        sc.known = true;
        sc.off = l.off;
        sc.frames = l.frames;
        sc.cuts = l.cuts;
        sc.id = l.id;
        sc.count = static_cast<int64_t>(l.cuts.size());
        sc.nearMisses = l.nearMisses;
    };
    if (d.action == "reuse") {
        if (current) {
            fill(*current);
            return std::nullopt;
        }
        d.action = "run";  // complete, but not a list the stages can read: analysed again in place
        d.kind = "incomplete";
        d.detail = "the scene list does not read: " + why;
        d.retire = false;
    } else if (d.action == "restore") {
        for (const auto& v : ListPassVersions(ctx.root, kScenesPass))
            if (!v.current && v.id == d.version)
                if (const auto l = ReadSceneList(v.dir, ctx.sourceHash)) {
                    fill(*l);
                    return std::nullopt;
                }
        d.action = "run";  // the version does not read either
        d.kind = "incomplete";
        d.detail = "the scene list of version " + d.version + " does not read";
        d.retire = d.current;
    }
    // a run: over stored scores when they stand for this source (not when asked to recompute)
    std::optional<ScenesSource> scores;
    // forced: decoded again - but threshold 0 has nothing to recompute, and writing it without the scores would lose them. TC-2: the scores
    // of the guide colour (a PQ source's SDR picture), found by the guide label
    if (d.kind != "forced" || sc.threshold <= 0.0) scores = FindSceneScores(ctx.root, ctx.sourceHash, ctx.guideLabel, ctx.needed);
    if (sc.threshold <= 0.0) {  // off: no cut; the scores (when any) are kept for the way back
        sc.known = true;
        sc.off = true;
        sc.rederive = scores.has_value();
        sc.id.clear();
        sc.count = 0;
        return scores;
    }
    if (scores) {
        SceneList l;
        l.frames = static_cast<int64_t>(scores->scores.scores.size());
        l.cuts = CutsFromScores(scores->scores.scores, sc.threshold);
        l.id = SceneCutsId(l.cuts);
        l.nearMisses = NearCuts(scores->scores.scores, sc.threshold);
        fill(l);
        sc.rederive = true;
        d.detail += (d.detail.empty() ? "" : " - ") + std::string("over the stored scores, no decoding");
        return scores;
    }
    sc.known = false;
    sc.id = kScenesPendingId;
    return std::nullopt;
}

// PR-8: the control mask NR will read. Unreadable stops NR before it runs (the plan would otherwise reuse a pass of the old stamp: the
// mask's fingerprint comes from its manifest, RefreshFromDisk does not reread the file); a mask file edited in place stops it at reuse
// too. Proportions more than 1 % off the frame: a warning - the mask stretches. Texts in Russian: they go to the card as they are.
void AdviseControlMask(const RunContext& ctx, StageDecision& d) {
    std::string why;
    const auto info = ReadControlMaskInfo(ctx.root / kControlMaskPass, &why);
    if (!info) {
        if (why == "changed outside dlssvid")
            d.error = "файл маски управления изменён вне программы: загрузите маску заново или уберите её";
        else if (d.action == "run")
            d.error = "маска управления не читается (" + why + "): загрузите её заново или уберите";
        else
            d.warnings.push_back("маска управления не читается (" + why + ") и не применяется");
        return;
    }
    // the frame NR runs at: color_sr of the clip (the upscale's --target included), else the source - also with the upscale off (TASK-0074);
    // a color_sr of the stored frame of a turned source is no input of NR (DecideStage refuses it)
    uint32_t fw = ctx.sourceWidth, fh = ctx.sourceHeight;
    PixelAspect colourSar = ctx.sar;  // the pixels of that frame: a color_sr of the build before may be square already (review of TASK-0073)
    std::optional<std::pair<uint32_t, uint32_t>> colourShown;  // ... and as shown: the upscale's target it records
    try {
        if (!ctx.switchedOff.count("color_sr") && Manifest::Exists(ctx.root / "color_sr"))
            if (const Manifest sr = Manifest::Load(ctx.root / "color_sr");
                PassOfClip(sr) && !MadeFromStoredFrame(sr, ctx.orientation, ctx.sourceWidth, ctx.sourceHeight, ctx.codedWidth, ctx.codedHeight, ctx.codedSar)) {
                fw = sr.width;
                fh = sr.height;
                colourSar = PassPixelAspect(sr, ctx.sar, ctx.sourceWidth, ctx.sourceHeight);
                colourShown = PassShownSize(sr, colourSar);
            }
    } catch (const std::exception&) {
    }
    if (fw == 0 || fh == 0 || info->width == 0 || info->height == 0) return;
    const double mask = static_cast<double>(info->width) / info->height;
    double off = mask / (static_cast<double>(fw) / fh) - 1.0;
    // TASK-0073: an anamorphic source is shown (and its masks drawn) stretched - a mask of the frame as shown fits as well: NR lays it on
    // its grid; the warning names the frame as shown
    if (!colourSar.Square()) {
        const auto [sw, sh] = colourShown ? *colourShown : colourSar.DisplaySize(fw, fh);
        const double shownOff = mask / (static_cast<double>(sw) / sh) - 1.0;
        if (std::fabs(off) > 0.01) {
            off = shownOff;
            fw = sw;
            fh = sh;
        }
    }
    if (std::fabs(off) > 0.01)
        d.warnings.push_back("Маска управления " + std::to_string(info->width) + "×" + std::to_string(info->height) + " растянется на кадр " +
                             std::to_string(fw) + "×" + std::to_string(fh) + " без сохранения пропорций (разница " +
                             std::to_string(static_cast<int>(std::lround(std::fabs(off) * 100.0))) + " %)");
}

// TASK-0072: a source shown turned (a phone video) is processed as shown - a mask drawn over its stored (sideways) frame does not fit:
// NR's masks of the proportions of the stored frame, or any mask of a project whose passes were made before the turn was applied.
// A warning in the card (the user's masks stay as they are). Texts in Russian: they go to the card.
void AdviseTurnedMasks(const RunContext& ctx, StageDecision& d) {
    if (ctx.orientation.Identity()) return;
    std::vector<std::string> sideways;
    bool any = false;
    for (const char* pass : {kControlMaskPass, "mask_ui", "mask_ignore", "mask_face", "mask_skin"}) {
        uint32_t mw = 0, mh = 0;
        try {
            if (std::string(pass) == kControlMaskPass) {
                if (!Manifest::Exists(ctx.root / pass)) continue;
                if (const auto info = ReadControlMaskInfo(ctx.root / pass)) {
                    mw = info->width;
                    mh = info->height;
                }
            } else if (d.inputs.count(pass)) {
                const Manifest m = Manifest::Load(ctx.root / pass);
                mw = m.width;
                mh = m.height;
            } else {
                continue;
            }
        } catch (const std::exception&) {
            continue;
        }
        any = true;
        if (!ctx.orientation.SwapsAxes() || !mw || !mh || !ctx.codedWidth || !ctx.codedHeight) continue;
        const double aspect = static_cast<double>(mw) / mh;
        const double stored = static_cast<double>(ctx.codedWidth) / ctx.codedHeight, shown = static_cast<double>(ctx.sourceWidth) / ctx.sourceHeight;
        // ... or the stored frame as players show it unturned: an anamorphic one stretched (720x480 at 32:27 - 854x480, review of TASK-0073)
        const auto [cw, ch] = ctx.codedSar.DisplaySize(ctx.codedWidth, ctx.codedHeight);
        const double storedShown = static_cast<double>(cw) / ch;
        if ((std::fabs(aspect / stored - 1.0) <= 0.01 || std::fabs(aspect / storedShown - 1.0) <= 0.01) && std::fabs(aspect / shown - 1.0) > 0.01)
            sideways.push_back(pass);
    }
    if (!sideways.empty()) {
        std::vector<std::string> names;  // as the GUI names them: «маска управления», «маска ui»
        for (const std::string& pass : sideways) names.push_back(pass == kControlMaskPass ? "маска управления" : "маска " + pass.substr(5));
        const bool one = names.size() == 1;
        d.warnings.push_back(std::string(one ? "Сделана по боковому кадру: " : "Сделаны по боковому кадру: ") + Join(names) + ". Источник " +
                             TurnRu(ctx.orientation) +
                             (one ? " — маска ляжет неправильно, сделайте её заново по повёрнутому кадру"
                                  : " — маски лягут неправильно, сделайте их заново по повёрнутому кадру"));
        return;
    }
    if (!any) return;
    // 180 deg and mirrors keep the proportions: the passes on disk tell whether the project was processed before the turn was applied
    for (const char* pass : {"color_sr", "color_nr"})
        try {
            // judged as the plan judges an input: the label, or (no label) the stored frame's proportions (review of TASK-0072)
            if (Manifest::Exists(ctx.root / pass) &&
                MadeFromStoredFrame(Manifest::Load(ctx.root / pass), ctx.orientation, ctx.sourceWidth, ctx.sourceHeight, ctx.codedWidth, ctx.codedHeight, ctx.codedSar)) {
                const char* shown = ctx.orientation.rotate ? (ctx.orientation.hflip ? "повёрнутому и отражённому" : "повёрнутому") : "отражённому";
                d.warnings.push_back("Проект обработан до учёта поворота источника (источник " + TurnRu(ctx.orientation) +
                                     "): маски, сделанные по прежнему кадру, лягут неправильно — проверьте их по " + shown + " кадру");
                return;
            }
        } catch (const std::exception&) {
        }
}

// TASK-0072: an explicit target of the stored frame's proportions for a source shown turned stretches the picture. TASK-0073: an anamorphic
// source's target is of the frame as shown - one of the proportions of its grid distorts it.
void AdviseTargetProportions(const RunContext& ctx, StageDecision& d) {
    if (!ctx.codedWidth || !ctx.codedHeight || !ctx.sourceWidth || !ctx.sourceHeight) return;
    if (Get<bool>(d.params, "artifact_reduction_only", false)) return;  // x1: the target is not used (UpscaleStage::Setup, UpscaleOutputFor)
    const uint32_t tw = Get<uint32_t>(d.params, "target_width", 0u), th = Get<uint32_t>(d.params, "target_height", 0u);
    if (!tw || !th) return;
    const double aspect = static_cast<double>(tw) / th;
    const std::string target = "Целевой размер " + std::to_string(tw) + "×" + std::to_string(th);
    const double grid = static_cast<double>(ctx.sourceWidth) / ctx.sourceHeight;
    const auto [sw, sh] = ctx.sar.DisplaySize(ctx.sourceWidth, ctx.sourceHeight);  // the frame as shown (the grid when square)
    const double shown = static_cast<double>(sw) / sh;
    if (ctx.orientation.SwapsAxes()) {
        // the stored frame - its grid, or as players show it unturned (an anamorphic one: 720x480 at 32:27 is 854x480, review of TASK-0073)
        const auto [cw, ch] = ctx.codedSar.DisplaySize(ctx.codedWidth, ctx.codedHeight);
        const double stored = static_cast<double>(ctx.codedWidth) / ctx.codedHeight, storedShown = static_cast<double>(cw) / ch;
        if ((std::fabs(aspect / stored - 1.0) <= 0.01 || std::fabs(aspect / storedShown - 1.0) <= 0.01) && std::fabs(aspect / shown - 1.0) > 0.01) {
            d.warnings.push_back(target + " — пропорции бокового кадра, а источник показывается повёрнутым (" + std::to_string(sw) + "×" +
                                 std::to_string(sh) + "): картинка растянется");
            return;
        }
    }
    if (ctx.sar.Square()) return;
    if (std::fabs(aspect / grid - 1.0) <= 0.01 && std::fabs(aspect / shown - 1.0) > 0.01)
        d.warnings.push_back(target + " — пропорции кадра в пикселях источника, а у источника пиксели " + ctx.sar.Token() + ": он показывается " +
                             std::to_string(sw) + "×" + std::to_string(sh) + ". Цель задаётся в пикселях показа — картинка исказится");
}

void AdviseStage(const RunContext& ctx, StageDecision& d) {
    if (d.name == kScenesPass) {
        const SceneCutsPlan& sc = d.sceneCuts;
        if (!sc.known) {
            d.info = "список склеек посчитается при обработке";
        } else if (sc.off) {
            d.info = "порог 0: без сбросов на склейках";
        } else {
            const int64_t frames = ctx.needed > 0 ? ctx.needed : sc.frames;  // the length unknown (mkv): the frames the list covers
            // the cuts the run meets: a list of the whole film over a --frames preview has most of them after it
            const int64_t inRun = frames > 0 ? std::count_if(sc.cuts.begin(), sc.cuts.end(), [frames](int64_t c) { return c < frames; }) : sc.count;
            d.info = sc.count == 0 ? "склеек не найдено" : "склеек: " + std::to_string(sc.count);
            if (sc.count > 0 && inRun != sc.count) d.info += " (в прогоне: " + std::to_string(inRun) + ")";
            if (frames > 0 && inRun > std::max<int64_t>(10, frames / 12))  // more than one cut a half-second at 24 fps
                d.warnings.push_back("scenes: a low threshold: " + std::to_string(inRun) + " cuts in " + std::to_string(frames) +
                                     " frames - the temporal stages often lose their history, frame generation repeats frames");
        }
        return;
    }
    if ((d.name == "upscale" || d.name == "nr" || d.name == "fg") && d.params.contains("dll_dir"))
        d.warnings.push_back(d.name + ".dll_dir is ignored by process: the DLL comes from DLSSVID_NVIDIA_DLL_DIR, <exe>/nvidia or <exe>");
    if (d.name == "nr") {
        // PR-5 (spec §2c): above 2 the model reworks its own output again - the picture turns synthetic; each pass is a feature of its own
        const int passes = Get<int>(d.params, "passes", 1);
        if (passes >= 3 && !NrBypassParams(d.params))
            d.info = std::to_string(passes) + " прохода: модель повторно обрабатывает свой результат — картинка заметно синтетичнее; каждый проход — "
                     "своя копия модели (≈ 0.5 ГБ видеопамяти на 1440p, 0.9 ГБ на 4K) и её время";
        if (!NrBypassParams(d.params) && Manifest::Exists(ctx.root / kControlMaskPass)) AdviseControlMask(ctx, d);
        if (!NrBypassParams(d.params)) AdviseTurnedMasks(ctx, d);
        return;
    }
    if (d.name == "upscale") AdviseTargetProportions(ctx, d);
    if (d.name != "depth") return;
    const std::string backend = Get<std::string>(d.params, "backend", "da3");
    if (DepthFamilyOf(backend).empty()) return;
    DepthModelChoice choice;
    try {
        choice = ResolveDepthModel(Get<std::string>(d.params, "models_dir", ""), backend, Get<std::string>(d.params, "model", ""),
                                   Get<int>(d.params, "window", 0), backend == "worker:vda");
    } catch (const std::exception&) {  // no registry: nothing to advise (a bad model was refused by Prepare)
        return;
    }
    const ModelInputSize in = ComputeModelInputSize(ctx.sourceWidth, ctx.sourceHeight, EffectiveDepthInputSize(choice, Get<int>(d.params, "input_size", 518)));
    const auto need = EstimateDepthVramMiB(choice, backend == "worker:vda", in.width, in.height, !Get<bool>(d.params, "fp32", false));
    DepthAdvice a = AdviseDepth(choice, need, ctx.vramBytes, in.width, in.height);
    d.warnings = std::move(a.warnings);
    d.info = std::move(a.info);
    if (d.action == "run") d.error = std::move(a.error);
}

std::string ProjectedFinalPass(const PlanState& s) {
    for (const char* n : {"color_fg", "color_nr", "color_sr"})
        if (s.fp.count(n)) return n;
    return {};
}

}  // namespace

nlohmann::json ProcessStageReport::ToJson() const {
    return {{"name", name},         {"status", status},         {"reason", reason},     {"out_dir", outDir.string()}, {"frames", frames},
            {"seconds", seconds},   {"ms_per_frame", msPerFrame}, {"details", details}, {"fingerprint", fingerprint},  {"retired", retired},
            {"restored", restored}, {"decision", decision}};
}

nlohmann::json ProcessResult::ToJson() const {
    nlohmann::json st = nlohmann::json::array();
    for (const auto& s : stages) st.push_back(s.ToJson());
    return {{"stages", st},         {"final_pass", finalPass.string()}, {"output", output.string()}, {"frames_in", framesIn}, {"frames_out", framesOut},
            {"output_fps", outputFps.ToDouble()}, {"audio", audio},   {"seconds", seconds}, {"warnings", warnings},
            {"output_format", {{"codec", codec}, {"pix_fmt", outputPixelFormat}, {"name", outputFormat.Name()}, {"bit_depth", outputFormat.HighBitDepth() ? outputFormat.bitDepth : 8},
                               {"chroma", std::string(ChromaName(outputFormat.format))}, {"description", outputFormat.Describe()}}}};
}

nlohmann::json SceneCutsPlan::ToJson() const {
    nlohmann::json n = nlohmann::json::array();
    for (const auto& [f, s] : nearMisses) n.push_back({f, s});
    return {{"known", known}, {"rederive", rederive}, {"off", off}, {"id", id}, {"count", count}, {"before", before}, {"before_id", beforeId}, {"cuts", cuts}, {"near", n}, {"threshold", threshold}};
}

nlohmann::json StageDecision::ToJson() const {
    nlohmann::json j = {{"name", name},       {"action", action},   {"kind", kind},         {"detail", detail},   {"diff", diff},
            {"fingerprint", fingerprint}, {"source_format", sourceFormat}, {"current", current}, {"current_fingerprint", currentFingerprint}, {"version", version},
            {"outputs", outputs}, {"out_dir", outDir.string()}, {"frames", frames}, {"retire", retire}, {"stale", stale}, {"params", params}, {"inputs", inputs}, {"tool", tool},
            {"warnings", warnings}, {"info", info}, {"error", error}, {"pending", pending}, {"pending_rule", pendingRule}, {"current_created", currentCreated}};
    if (name == kScenesPass) j["scene_cuts"] = sceneCuts.ToJson();
    return j;
}

nlohmann::json ProcessPlan::ToJson() const {
    nlohmann::json st = nlohmann::json::array();
    for (const auto& s : stages) st.push_back(s.ToJson());
    nlohmann::json j = {{"passes_root", passesRoot.string()}, {"source_hash", sourceHash}, {"frames", frames},       {"stages", st},
                        {"final_pass", finalPass},            {"run_count", runCount},    {"reuse_count", reuseCount}};
    if (scenesOnDisk)
        j["scenes_on_disk"] = {{"count", scenesOnDisk->count}, {"frames", scenesOnDisk->frames}, {"threshold", scenesOnDisk->threshold}, {"off", scenesOnDisk->off}};
    nlohmann::json w = nlohmann::json::array();
    for (const PlanNote& n : warnings) w.push_back({{"key", n.key}, {"level", n.level}, {"scope", n.scope}, {"text", n.text}});
    j["warnings"] = w;
    return j;
}

const std::vector<std::string>& ProcessStageOrder() { return PipelineStageNames(); }

std::vector<ProcessStage> DefaultProcessStages() {
    std::vector<ProcessStage> out;
    for (const StageEntry& e : Project::DefaultStages()) out.push_back(ProcessStage{e.name, e.enabled, e.params});
    return out;
}

std::vector<ProcessStage> StagesFromProject(const Project& project) {
    std::vector<ProcessStage> out;
    for (const StageEntry& e : project.stages) out.push_back(ProcessStage{e.name, e.enabled, e.params});
    return out;
}

void ApplyParamSpec(std::vector<ProcessStage>& stages, const std::string& spec) {
    const size_t dot = spec.find('.'), eq = spec.find('=');
    if (dot == std::string::npos || eq == std::string::npos || dot > eq || dot == 0 || eq == dot + 1) Throw("--param expects stage.key=value (got '" + spec + "')");
    const std::string stage = spec.substr(0, dot), key = spec.substr(dot + 1, eq - dot - 1), value = spec.substr(eq + 1);
    const auto& order = ProcessStageOrder();
    if (std::find(order.begin(), order.end(), stage) == order.end()) Throw("--param: unknown stage '" + stage + "' " + PipelineStageNamesText());
    nlohmann::json v;
    // a key the schema knows as text stays text: --param nr.style=4 is the style "4", not the number 4 (TASK-0044)
    const StageSchema* schema = FindStageSchema(stage);
    const ParamSpec* keySpec = schema ? schema->Find(key) : nullptr;
    if (keySpec && (keySpec->type == ParamType::Enum || keySpec->type == ParamType::String)) {
        v = value;
    } else {
        try {
            v = nlohmann::json::parse(value);
            if (!(v.is_number() || v.is_boolean())) v = value;
        } catch (...) {
            v = value;
        }
    }
    for (auto& s : stages)
        if (s.name == stage) {
            // another backend: a model from the old backend's list goes (vda + metric-vda-large -> da3)
            if (key == "backend" && v.is_string()) s.params = ParamsForBackendChange(stage, s.params, v.get<std::string>());
            s.params[key] = v;
            s.enabled = true;
            return;
        }
    stages.push_back(ProcessStage{stage, true, {{key, v}}});
}

bool PassComplete(const std::filesystem::path& dir, int64_t neededFrames, const std::string& sourceHash) {
    if (!std::filesystem::exists(dir / Manifest::kFileName)) return false;
    try {
        if (const Manifest m = Manifest::Load(dir); m.IsDataPass()) {  // scenes (PR-13): the manifest is the content, no frame files
            if (m.firstFrame != 0) return false;
            if (!sourceHash.empty() && m.sourceHash != sourceHash) return false;  // data of the source: checked always
            if (m.stageParams.value("off", false)) return true;                    // threshold 0: the length does not matter
            if (neededFrames > 0) return m.frameCount >= neededFrames;
            const nlohmann::json a = m.stageParams.value("analysis", nlohmann::json::object());
            return m.frameCount > 0 && a.is_object() && a.value("reached_end", false);
        }
        const PassReader r = PassReader::Open(dir);
        const Manifest& m = r.Man();
        // a pass of the clip starts at frame 0 - a part of it (dlssvid nr --start, export --range) never stands for the clip:
        // with the source's frame count unknown (mkv) only the last frame was looked at, and frames F..L were adopted (TASK-0047)
        if (m.firstFrame != 0) return false;
        if (neededFrames > 0) return m.frameCount >= neededFrames && r.HasFrame(m.firstFrame + neededFrames - 1);
        return m.frameCount > 0 && r.HasFrame(m.firstFrame + m.frameCount - 1) && (sourceHash.empty() || m.sourceHash == sourceHash);
    } catch (...) {
        return false;
    }
}

EncodeReport EncodePassToVideo(const std::filesystem::path& passDir, const std::filesystem::path& source, const std::filesystem::path& output, const EncodeSettings& encode,
                               int64_t maxSourceFrames, const std::function<void(int64_t, int64_t)>& progress, const std::string& hwaccel) {
    const auto t0 = Clock::now();
    const PassReader pass = PassReader::Open(passDir);
    const Manifest& m = pass.Man();
    if (m.channels.size() < 3) Throw("process: " + passDir.string() + " is not a colour pass");
    VideoDecoder::Options dopt;
    dopt.hwaccel = ParseHwaccel(hwaccel);
    VideoDecoder decoder(source, dopt);
    const VideoStreamInfo& info = decoder.Info();
    const Rational sourceFps = info.frameRate;
    Rational fps = m.fps.num > 0 ? m.fps : sourceFps;
    int mult = 1;
    if (sourceFps.num > 0 && fps.num > 0) mult = std::max(1, static_cast<int>(std::lround(fps.ToDouble() / sourceFps.ToDouble())));
    // TASK-0072: a source shown turned - a colour pass made from its stored (sideways) frame would give a sideways result: refused. RunProcess
    // does not hand one over (a colour pass of a stage off is not the result, TASK-0074; the stages on remake theirs) - the last line for a
    // color_nr an NR skipped at run time could not move aside (TASK-0071) and for direct callers
    if (MadeFromStoredFrame(m, info.orientation, info.width, info.height, info.codedWidth, info.codedHeight, info.codedSar))
        Throw("process: " + passDir.string() + " was made from the stored frame of a source shown " + info.orientation.Describe() +
              ": the result would not be shown so - enable the stage that makes it or remove the pass");
    // TASK-0082 (TC-2): the pass holds the colour this source's reading gives - export's codes, a pass made before HDR was read or under
    // another colour token (PQ read as HLG) would be written as the wrong colour: refused before any file. An SDR source refuses only a
    // pass of a source that is not SDR (PassColourMismatch)
    const ColorPlan color = ResolveColor(info);
    const std::string passName = m.pass.empty() ? passDir.filename().string() : m.pass;
    if (const std::string why = PassColourMismatch(m, color.ColourPass(), passName); !why.empty()) Throw("process: " + why);
    if (const std::string made = ColourOfSourceFormat(m.sourceFormat); !m.sourceFormat.empty() && made != color.ColourToken()) {
        auto token = [](const std::string& t) { return t.empty() ? std::string("no colour token") : t; };
        Throw("process: " + passName + " was made from another colour reading of the source (" + token(made) + ") than this one (" +
              token(color.ColourToken()) + ") - recompute it");
    }
    const OutputFormat of = ResolveOutputFormat(encode.codec, encode.format, SourceLayout(info));  // the stream's chroma, not a turn's 4:4:4
    // TASK-0073: a pass of an anamorphic source is its grid - stretched to square pixels here (Lanczos: the stretched axis, both when fit
    // into the cap), so that every player
    // shows the result in its proportions; `grid` is the frame converted, `target` the one written
    const PixelAspect sar = PassPixelAspect(m, info.sar, info.width, info.height);
    const auto [rw, rh] = PassResultSize(m, info.sar, info.width, info.height);
    FrameDesc grid = of.desc;
    grid.width = m.width;
    grid.height = m.height;
    FrameDesc target = grid;
    target.width = rw;
    target.height = rh;
    if (!sar.Square()) Log()->info("encode: the pass {}x{} has pixels {} - stretched to {}x{} square ones", m.width, m.height, sar.Token(), rw, rh);
    // the result's colour (an SDR source's as before; SDR BT.709 from HDR tagged 1/1/1 without HDR records; wide / log codes under their
    // tags) - and, off the SDR path, what is checked back when it is published
    const ResultColourPlan rc = PlanResultColour(info, encode.codec, encode.format, output, "process: " + source.string());
    const ColorInfo ci = rc.encode;
    VideoEncoder::Options eo;
    eo.codec = encode.codec;
    eo.frameRate = fps.num > 0 ? fps : Rational{30, 1};
    eo.timeBase = Rational{eo.frameRate.den, eo.frameRate.num};
    eo.color = rc.tags;
    eo.metadata = encode.metadata;
    // no `b` given: the bitrate for this output (NVENC's own default is far too low for 4K)
    eo.codecOptions = EffectiveCodecOptions(encode.codec, encode.codecOptions, rw, rh, eo.frameRate.ToDouble());
    if (!encode.codecOptions.count("b") && eo.codecOptions.count("b"))
        Log()->info("encode: bitrate {} chosen for {}x{} at {:.3g} fps ({}); --codec-opt b=... overrides", eo.codecOptions.at("b"), rw, rh,
                    eo.frameRate.ToDouble(), encode.codec);
    VideoEncoder encoder(output, target, eo);
    Log()->info("encode: {} as {} ({}) from a {} source{}", encode.codec, target.Describe(), encoder.PixelFormatName(), info.decoded.Describe(),
                of.reason.empty() ? "" : " — " + of.reason);
    EncodeReport r;
    r.fps = eo.frameRate;
    r.format = target;
    r.pixelFormat = encoder.PixelFormatName();
    r.codecOptions = eo.codecOptions;
    r.expectColor = rc.expect;
    if (decoder.HasAudio()) {
        encoder.AddAudioStreamCopy(decoder.AudioCodecParameters(), decoder.AudioTimeBase());
        decoder.SetAudioPacketSink([&encoder](AVPacket* pkt) { encoder.WriteAudioPacket(pkt); });
    }
    // MKV keeps no frame count: the pass's, in source frames, so that the GUI shows how far the step is. The GUI knows the encode step
    // by its progress line, with a total or without (TASK-0070: it lets the old result go then, and removes the file a cancel leaves);
    // frame 0 is reported before the file is made.
    int64_t total = info.frameCount > 0 ? info.frameCount : (m.frameCount + mult - 1) / mult;
    if (maxSourceFrames > 0) total = std::min<int64_t>(maxSourceFrames, total);
    if (progress) progress(0, total);
    encoder.Open();
    CpuFrame src;
    YuvResizer stretch;
    int64_t s = 0;
    int64_t used = 0;  // the source frames the result holds (one pass frame written at least): a class change past them is not the result's
    while ((maxSourceFrames < 0 || s < maxSourceFrames) && decoder.NextFrame(src)) {  // decoding the source pumps its audio packets
        for (int k = 0; k < mult; ++k) {
            const int64_t idx = s * mult + k;
            if (!pass.HasFrame(m.firstFrame + idx)) break;
            used = s + 1;
            // TC-2: a result frame of another colour class than the source is processed as (an SDR stretch of a PQ source) stops the
            // encode - its colour pass was read with the wrong colour; the frames decoded past the pass for the audio are no result's
            RequireOneColourClass(decoder, color, "encode");
            const PassImage rgb = pass.ReadFrame(m.firstFrame + idx);
            CpuFrame yuv;
            RgbToYuv(rgb, ci, grid, yuv);
            if (!sar.Square()) {
                CpuFrame wide;
                stretch.Resize(yuv, rw, rh, wide);
                yuv = std::move(wide);
            }
            yuv.index = idx;
            yuv.pts = idx;
            encoder.WriteFrame(yuv);
            ++r.frames;
        }
        ++s;
        if (progress) progress(s, total);
    }
    encoder.Close();
    r.audio = encoder.AudioPacketsWritten() > 0;  // a source track without packets in the range: MP4 and MOV leave the track out
    r.sourceFrames = s;
    if (const auto ch = decoder.ClassChange(); ch && ch->index < used) r.classChange = ch;  // TASK-0079: a legacy source's warning
    r.seconds = Seconds(t0);
    return r;
}

namespace {
// TASK-0079: notes into a result's warnings, each once (the fallback passthrough's inner run repeats the source's)
void AddWarnings(std::vector<std::string>& to, const std::vector<PlanNote>& notes) {
    for (const PlanNote& n : notes)
        if (std::find(to.begin(), to.end(), n.text) == to.end()) to.push_back(n.text);
}
void AddWarnings(std::vector<std::string>& to, const std::vector<std::string>& texts) {
    for (const std::string& t : texts)
        if (std::find(to.begin(), to.end(), t) == to.end()) to.push_back(t);
}
// TASK-0082: notes into a plan's, each once (one guide without a label is read by upscale, nr and fg)
void AddNotes(std::vector<PlanNote>& to, const std::vector<PlanNote>& notes) {
    for (const PlanNote& n : notes)
        if (std::find(to.begin(), to.end(), n) == to.end()) to.push_back(n);
}

// TASK-0082 (TC-2, D18): stages on and no colour pass (guides only, or fg / nr skipped at run time) - a source off the SDR path is
// written as it is, an HDR one with its HDR, not as the SDR the colour stages read
PlanNote AsIsNote(const ColorPlan& plan) {
    const bool hdr = plan.cls == SourceClass::Pq || plan.cls == SourceClass::Hlg;
    return PlanNote{"encode.as_is", "note", "encode", std::string("no colour pass: the source is written as it is, with its ") + (hdr ? "HDR" : "colour tags")};
}

// TASK-0082 (TC-2): a colour pass encoded of a source off the SDR path - what processing did to it (ProcessingNotes: SDR from HDR, the
// highlights above 1000 nits ...) and what its result's encoding keeps (PlanResultColour); none for an SDR source
std::vector<PlanNote> ResultNotes(const Prepared& pr, const ProcessOptions& options) {
    if (pr.colour.legacy) return {};
    const auto nr = pr.wanted.find("nr");
    const nlohmann::json nrParams = nr != pr.wanted.end() ? EffectiveStageParams("nr", nr->second.params) : nlohmann::json();
    std::vector<PlanNote> notes = ProcessingNotes(pr.colour, pr.info.color, nr != pr.wanted.end() ? &nrParams : nullptr);
    AddNotes(notes, PlanResultColour(pr.info, options.codec, options.outputFormat, options.output, "process: " + options.input.string()).encodeNotes);
    return notes;
}

// What a pass folder holds before a stage runs: the time of its manifest (nullopt: none) - after a failure, IsRunDebris tells this run's
// debris from a signed version the run did not touch.
std::optional<std::filesystem::file_time_type> ManifestTimeOf(const std::filesystem::path& dir) {
    if (!Manifest::Exists(dir)) return std::nullopt;
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(dir / Manifest::kFileName, ec);
    if (ec) return std::nullopt;
    return t;
}

// A pass folder a failed stage left is this run's debris - it must not stay the current pass nor go to the history: no manifest (the stage
// died before Finish), a manifest this run wrote (no fingerprint, or not the one that was there), or frames newer than the manifest that was
// there (a rerun in place - forced, incomplete - cut short). A signed version the run did not touch is not.
bool IsRunDebris(const std::filesystem::path& dir, const std::optional<std::filesystem::file_time_type>& manifestBefore) {
    if (!std::filesystem::exists(dir)) return false;
    if (!manifestBefore || !Manifest::Exists(dir)) return true;
    std::error_code ec;
    const auto now = std::filesystem::last_write_time(dir / Manifest::kFileName, ec);
    try {
        if (ec || now != *manifestBefore || Manifest::Load(dir).fingerprint.empty()) return true;
    } catch (const std::exception&) {
        return true;
    }
    for (auto entry = std::filesystem::directory_iterator(dir, ec); !ec && entry != std::filesystem::directory_iterator(); entry.increment(ec)) {
        std::error_code tec;
        const auto t = std::filesystem::last_write_time(entry->path(), tec);
        if (!tec && t > *manifestBefore) return true;
    }
    return false;
}

// Removes the debris `dir`: its bytes, nullopt when it could not be removed (said in the log)
std::optional<uint64_t> RemoveRunDebris(const std::filesystem::path& dir) {
    const uint64_t bytes = DirectoryBytes(dir);
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    if (!ec) return bytes;
    Log()->warn("process: cannot remove the partial {} {}: {}", dir.filename().string(), dir.string(), ec.message());
    return std::nullopt;
}
}  // namespace

ProcessPlan PlanProcess(const ProcessOptions& options) {
    ProcessPlan plan;
    if (options.passthrough) {  // nothing to decide: the source goes straight to the encoder - with what its colour loses (TASK-0079)
        if (options.input.empty() || !std::filesystem::exists(options.input)) Throw("process: input video not found: " + options.input.string());
        VideoStreamInfo info;
        {
            VideoDecoder probe(options.input, VideoDecoder::Probe());
            info = probe.Info();
        }
        if (const DecodeSupport s = CheckDecodeSupport(info); !s.Ok()) throw DecodeUnavailable(s, "process: " + options.input.string() + ": " + s.why);
        plan.warnings = ResolveColor(info).notes;
        const PassthroughColour pc = PlanPassthroughColour(info, options.codec, options.outputFormat, options.output, "process: " + options.input.string());
        plan.warnings.insert(plan.warnings.end(), pc.encodeNotes.begin(), pc.encodeNotes.end());
        return plan;
    }
    const Prepared pr = Prepare(options);
    plan.warnings = pr.colour.notes;  // TASK-0079: of any class - an SDR base's Dolby Vision is dropped too
    plan.passesRoot = pr.ctx.root;
    plan.sourceHash = pr.ctx.sourceHash;
    plan.frames = pr.ctx.needed;
    if (const auto l = ReadSceneList(pr.ctx.root / kScenesPass, pr.ctx.sourceHash))
        plan.scenesOnDisk = SceneListOnDisk{static_cast<int64_t>(l->cuts.size()), l->frames, l->threshold, l->off};
    PlanState state;
    RefreshFromDisk(state, pr.ctx);
    for (const std::string& name : ProcessStageOrder()) {
        const auto it = pr.wanted.find(name);
        if (it == pr.wanted.end()) continue;
        StageDecision d = DecideStage(pr.ctx, it->second, state);
        DecidePending(pr.ctx, it->second, state, d);
        ProjectScenes(pr.ctx, d);
        AdviseStage(pr.ctx, d);
        if (d.action == "run" && options.planSkipped.count(name)) {
            // as the run: its pass retired or removed (the disabled stage's block), a stale one discarded first - what was made from it
            // goes too (review of TASK-0071); the pass planned with the scene list is no case of the stages below either
            for (const auto& fam : StageFamilyPasses(name)) {
                state.fp.erase(fam);
                state.provisional.erase(fam);
                if (d.stale && d.current) state.discarded.insert(fam);
            }
        } else {
            Advance(state, d);
        }
        (d.action == "run" ? plan.runCount : plan.reuseCount)++;
        AddNotes(plan.warnings, d.notes);  // TASK-0082: its inputs' notes
        plan.stages.push_back(std::move(d));
    }
    // TASK-0074: a colour pass of a stage off is not the result - also not one of a turned source's stored frame (TASK-0072 refused that)
    plan.finalPass = ProjectedFinalPass(state);
    if (plan.finalPass.empty() && options.encode) {  // TASK-0079: no colour pass - the source is passed through: what its encoding loses
        const PassthroughColour pc = PlanPassthroughColour(pr.info, options.codec, options.outputFormat, options.output, "process: " + options.input.string());
        plan.warnings.insert(plan.warnings.end(), pc.encodeNotes.begin(), pc.encodeNotes.end());
        if (!pr.wanted.empty() && !pr.colour.legacy) plan.warnings.push_back(AsIsNote(pr.colour));  // TASK-0082: and not as SDR
    } else if (options.encode) {  // TASK-0082: the colour pass encoded - what processing did and what the result's encoding keeps
        AddNotes(plan.warnings, ResultNotes(pr, options));
    }
    return plan;
}

ProcessResult RunProcess(const ProcessOptions& options) {
    const auto tAll = Clock::now();
    ProcessResult result;
    result.output = options.output;
    if (options.input.empty() || !std::filesystem::exists(options.input)) Throw("process: input video not found: " + options.input.string());
    if (options.passthrough && !options.encode) Throw("process: --no-encode and --passthrough exclude each other");
    if (options.output.empty() && options.encode) Throw("process: -o/--output is required");
    if (options.encode) std::filesystem::create_directories(std::filesystem::absolute(options.output).parent_path());
    // the new result is renamed over the old one at the end (TASK-0070): a read-only one would fail it only after the whole run
    if (options.encode && ReadOnlyFile(options.output))
        Throw("process: " + options.output.string() + " is read-only - the new result could not replace it; clear the attribute or choose another file");

    VideoStreamInfo info;
    {
        VideoDecoder probe(options.input, VideoDecoder::Probe());
        info = probe.Info();
    }
    if (const DecodeSupport s = CheckDecodeSupport(info); !s.Ok())  // TASK-0076: before the part file and the stages (passthrough skips Prepare)
        throw DecodeUnavailable(s, "process: " + options.input.string() + ": " + s.why);
    // frame count of the source: containers without one (MKV) report 0 -> unknown (-1)
    const int64_t sourceFrames = info.frameCount > 0 ? info.frameCount : -1;
    const int64_t needed = options.frames > 0 ? (sourceFrames > 0 ? std::min<int64_t>(options.frames, sourceFrames) : options.frames) : sourceFrames;

    // ---- passthrough (stage 0) ----
    if (options.passthrough) {
        // TASK-0079: its colour as it is - refused before the part file when no output can carry it right
        const PassthroughColour pc = PlanPassthroughColour(info, options.codec, options.outputFormat, options.output, "process: " + options.input.string());
        AddWarnings(result.warnings, ResolveColor(info).notes);
        AddWarnings(result.warnings, pc.encodeNotes);
        // TASK-0070: written next to the result, put in its place only when complete - a cancel or a failure keeps the previous one
        const PartialResult partial(PartialResultPath(options.output));
        ResultExpectation expect;
        try {
            VideoDecoder::Options dopt;
            dopt.hwaccel = ParseHwaccel(options.hwaccel);
            VideoDecoder decoder(options.input, dopt);
            VideoEncoder::Options eopt;
            eopt.codec = options.codec;
            eopt.frameRate = info.frameRate;
            eopt.timeBase = info.timeBase;
            eopt.codecOptions = EffectiveCodecOptions(options.codec, options.codecOptions, info.width, info.height, info.frameRate.ToDouble());
            eopt.color = pc.tags;
            eopt.hdr = pc.meta;
            eopt.sar = info.sar;  // TASK-0073: the grid passes through as it is, its pixels' proportions with it (turned with the frames)
            const OutputFormat of = ResolveOutputFormat(options.codec, options.outputFormat, SourceLayout(info));  // the stream's chroma (TASK-0072)
            FrameDesc target = of.desc;
            target.width = info.width;
            target.height = info.height;
            VideoEncoder encoder(partial.Path(), target, eopt);
            Log()->info("passthrough: {} as {} ({}) from a {} source{}{}{}{}", options.codec, target.Describe(), encoder.PixelFormatName(),
                        info.decoded.Describe(), target == info.decoded ? ", bit-exact" : ", converted",
                        info.orientation.Identity() ? "" : ", " + info.orientation.Describe(), info.sar.Square() ? "" : ", pixels " + info.sar.Token() + " kept",
                        of.reason.empty() ? "" : " — " + of.reason);
            result.codec = options.codec;
            result.outputFormat = target;
            result.outputPixelFormat = encoder.PixelFormatName();
            D3D12Device device({options.warp, false});
            Pipeline pipeline(device, 4);
            StageConfig cfg;
            cfg.name = "passthrough";
            cfg.params["gpu_roundtrip"] = options.gpuRoundtrip;
            pipeline.AddStage(std::make_unique<PassthroughStage>(), cfg);
            pipeline.Init();
            const auto t0 = Clock::now();
            // MKV keeps no frame count: estimated from the duration, never below the frames done, so that the GUI shows how far it is (the
            // fallback below reports these as its encode step, TASK-0070); frame 0 is reported before the file is made
            int64_t total = needed;
            if (total <= 0 && info.durationUs > 0 && info.frameRate.num > 0) {
                total = std::llround(static_cast<double>(info.durationUs) * 1e-6 * info.frameRate.ToDouble());
                if (options.frames > 0) total = std::min<int64_t>(total, options.frames);
            }
            const auto report = [&](int64_t n) {
                if (options.progress) options.progress("passthrough", n, total > 0 ? std::max(total, n) : total);
            };
            report(0);
            const RunStats stats = RunPipeline(pipeline, decoder, encoder, report, options.frames);
            pipeline.Shutdown();
            ProcessStageReport rep;
            rep.name = "passthrough";
            rep.status = "passthrough";
            rep.frames = stats.framesOut;
            rep.seconds = Seconds(t0);
            rep.msPerFrame = rep.frames ? 1000.0 * rep.seconds / static_cast<double>(rep.frames) : 0.0;
            result.stages.push_back(rep);
            result.framesOut = stats.framesOut;
            result.framesIn = stats.framesOut;
            result.outputFps = info.frameRate;
            result.audio = encoder.AudioPacketsWritten() > 0;  // a source track without packets: MP4 and MOV leave the track out
            if (const auto& ch = decoder.ClassChange()) {  // TASK-0079: a part of the video in another colour
                Log()->warn("passthrough: {}", ClassChangeText(*ch));
                AddWarnings(result.warnings, std::vector<std::string>{ClassChangeText(*ch)});
            }
            expect = ResultExpectation{target.width, target.height, stats.framesOut, result.audio, info.sar, pc.expect};
        } catch (...) {
            partial.DiscardIfWritten();  // the encoder is gone with its scope: the file is closed
            throw;
        }
        PublishResult(partial.Path(), options.output, expect);
        result.seconds = Seconds(tAll);
        return result;
    }

    // ---- stages over the pass cache ----
    Prepared pr = Prepare(options);
    AddWarnings(result.warnings, pr.colour.notes);  // TASK-0079: what the source loses (an SDR base's Dolby Vision ...)
    D3D12Device device({options.warp, false});
    if (!pr.ctx.vramBytes && !device.IsWarp()) pr.ctx.vramBytes = device.DedicatedVideoMemory();
    const RunContext& ctx = pr.ctx;
    const std::filesystem::path& root = ctx.root;
    std::filesystem::create_directories(root);
    for (const auto& pass : ctx.switchedOff)  // TASK-0074: kept, not used - it counts again when its stage is switched on
        if (Manifest::Exists(root / pass))
            Log()->info("process: {} is off — {} stays on disk, neither an input of the stages below nor the result", StageForPass(pass), pass);
    const std::string& sourceFile = pr.sourceFile;
    const std::string& sourceHash = ctx.sourceHash;
    auto progressFor = [&](const std::string& stage) {
        return [&, stage](int64_t n) {
            if (options.progress) options.progress(stage, n, needed);
        };
    };

    PlanState state;
    bool retiredAny = false;
    // TASK-0071: a color_sr made by NIS because DLSS could not run is stamped with the fingerprint of the settings asked for - a later
    // run that reuses it says so too, not only the run that fell back
    auto sayReusedFallback = [&](const std::string& name, const nlohmann::json& p, ProcessStageReport& rep) {
        if (name != "upscale" || rep.outDir.empty()) return;
        // nis asked now: the pass is what was asked (a pass without a fingerprint is adopted whatever it was made for - a standalone
        // `dlssvid upscale` that fell back; review of TASK-0071)
        if (Get<std::string>(p, "backend", "dlss") == "nis") return;
        try {
            const Manifest m = Manifest::Load(rep.outDir);
            if (!m.stageParams.is_object() || !m.stageParams.value("fallback", false)) return;
            const std::string why = m.stageParams.value("fallback_reason", std::string("the backend asked for could not run"));
            rep.details["fallback"] = true;
            rep.details["fallback_reason"] = why;
            result.warnings.push_back("upscale: " + why + "; nis used instead (the color_sr reused was made so)");
            Log()->warn("process: upscale fell back to nis — the color_sr reused was made so: {}", why);  // TaskQueue parses this line
        } catch (const std::exception&) {
        }
    };
    bool fgSkipped = false;           // fg was wanted but failed or is disabled: the result comes from its input, not color_fg
    std::filesystem::path fgColorDir;  // that input (color_nr / color_sr; empty: the source)
    for (const std::string& name : ProcessStageOrder()) {
        const auto it = pr.wanted.find(name);
        if (it == pr.wanted.end()) continue;
        // what the fingerprint hashes is what the stage runs with: defaults filled, aliases normalised (TASK-0043)
        const nlohmann::json p = EffectiveStageParams(name, it->second.params);
        RefreshFromDisk(state, ctx);  // the decision looks at what is really on disk now (a stage may have been disabled)
        StageDecision d = DecideStage(ctx, it->second, state);
        const std::optional<ScenesSource> sceneScores = ProjectScenes(ctx, d);  // read before the current pass is retired
        AdviseStage(ctx, d);
        if (!d.error.empty()) Throw("process: " + d.error);  // before anything is retired
        if (options.beforeStage) options.beforeStage(name);
        for (const auto& w : d.warnings) {
            Log()->warn("process: {}", w);
            result.warnings.push_back(w);
        }
        for (const PlanNote& n : d.notes)  // TASK-0082: its inputs' notes (a guide read by three stages: said once)
            if (std::find(result.warnings.begin(), result.warnings.end(), n.text) == result.warnings.end()) Log()->info("process: {}", n.text);
        AddWarnings(result.warnings, d.notes);
        ProcessStageReport rep;
        rep.name = name;
        rep.decision = d.ToJson();
        rep.fingerprint = d.fingerprint;
        auto framesOf = [&]() { return d.frames > 0 ? d.frames : Manifest::Load(d.outDir).frameCount; };  // scenes has no frame files
        if (d.action == "reuse") {
            rep.status = "reused";
            rep.outDir = d.outDir;
            rep.frames = framesOf();
            if (d.kind == "legacy") {
                rep.reason = "adopted: " + d.detail;
                for (const auto& pass : StageFamilyPasses(name))
                    if (Manifest::Exists(root / pass)) StampPass(root / pass, d, FileTimeIso8601(root / pass / Manifest::kFileName), 0.0, true);
            }
            Log()->info("process: {} — {} is complete, reused{}", name, d.outDir.string(), d.kind == "legacy" ? " (adopted)" : "");
            sayReusedFallback(name, p, rep);
            result.stages.push_back(rep);
            continue;
        }
        if (d.action == "restore") {
            for (const auto& pass : StageFamilyPasses(name)) {
                bool has = false;
                for (const auto& v : ListPassVersions(root, pass)) has = has || (!v.current && v.id == d.version);
                if (has && UsePassVersion(root, pass, d.version)) retiredAny = true;
            }
            rep.status = "reused";
            rep.outDir = d.outDir;
            rep.restored = d.version;
            rep.reason = "restored: " + d.detail;
            rep.frames = framesOf();
            state.ran.insert(d.outputs.begin(), d.outputs.end());
            Log()->info("process: {} — version {} restored from the history", name, d.version);
            sayReusedFallback(name, p, rep);
            result.stages.push_back(rep);
            continue;
        }
        if (d.stale) {  // wrong under its own fingerprint: discarded, not kept as a version a later run would restore
            for (const auto& pass : StageFamilyPasses(name)) {
                if (Manifest::Exists(root / pass)) state.discarded.insert(pass);  // what was made from it goes too, however this stage ends
                std::error_code ec;
                std::filesystem::remove_all(root / pass, ec);
                if (ec) Throw("process: cannot remove the stale pass " + (root / pass).string() + ": " + ec.message());
            }
        } else if (d.retire)
            for (const auto& pass : StageFamilyPasses(name))
                if (const auto id = RetirePassVersion(root, pass)) {
                    if (pass == d.outputs.back() || rep.retired.empty()) rep.retired = *id;
                    retiredAny = true;
                }
        std::map<std::string, std::optional<std::filesystem::file_time_type>> manifestsBefore;  // what the stage's passes are before it runs
        for (const auto& pass : StageFamilyPasses(name)) manifestsBefore[pass] = ManifestTimeOf(root / pass);
        const auto t0 = Clock::now();
        double childMsPerFrame = 0.0, childSeconds = 0.0;  // fg in its own process: its own timing, without the start-up
        try {
            if (name == kScenesPass) {
                ScenesStageOptions o;
                o.threshold = d.params.value("threshold", 0.24);  // the canonical threshold: the one the decision derived with
                o.backend = Get<std::string>(p, "backend", "luma");
                o.outputDir = root;
                o.sourceFile = sourceFile;
                o.sourceHash = sourceHash;
                o.sourceFormat = d.sourceFormat;  // TC-2: the guide label, as StampPass writes it - the stored scores are looked up by it
                ScenesRunResult r;
                if (sceneScores) {
                    r = RederiveScenes(sceneScores->manifest, sceneScores->scores, o);
                } else if (o.threshold <= 0.0) {
                    VideoDecoder::Options probe;
                    probe.probe = true;
                    VideoDecoder decoder(options.input, probe);
                    r = WriteOffScenes(o, decoder.Info().width, decoder.Info().height, decoder.Info().frameRate, ctx.needed);
                } else {
                    VideoDecoder decoder(options.input);
                    r = AnalyseScenes(decoder, o, options.frames, progressFor(name));
                }
                rep.frames = r.list.frames;
                rep.outDir = r.outDir;
                rep.details = {{"cuts", r.list.cuts.size()}, {"threshold", o.threshold}, {"rederived", r.rederived}, {"id", r.list.id}};
            } else if (name == "depth") {
                VideoDecoder decoder(options.input);
                DepthStageOptions o = DepthOptions(p, root);
                o.sourceFile = sourceFile;
                o.sourceHash = sourceHash;
                const DepthRunResult r = RunDepth(decoder, device, o, options.frames, progressFor(name));
                rep.frames = r.stats.frames;
                rep.outDir = o.writeDlss ? r.dlssDir : r.rawDir;
                rep.details = {{"estimator", r.estimator}, {"mean_tae", r.stats.MeanTae()}, {"stabilize", r.stabilize}};
            } else if (name == "flow") {
                VideoDecoder::Options dopt;
                const std::string backend = Get<std::string>(p, "backend", "ofa");
                dopt.hwaccel = ParseHwaccel(Get<std::string>(p, "hwaccel", backend == "ofa" ? "cuda" : "none"));
                VideoDecoder decoder(options.input, dopt);
                FlowStageOptions o = FlowOptions(p, root);
                o.sourceFile = sourceFile;
                o.sourceHash = sourceHash;
                o.sceneCuts = CutsFor(d, ctx);
                const FlowRunResult r = RunFlow(decoder, device, o, options.frames, progressFor(name));
                rep.frames = r.stats.frames;
                rep.outDir = o.writeDlss ? r.dlssDir : r.rawDir;
                rep.details = {{"estimator", r.estimator}, {"warp_psnr", r.stats.MeanWarpPsnr()}};
            } else if (name == "upscale") {
                VideoDecoder decoder(options.input);
                UpscaleStageOptions o;
                o.outputDir = root;
                // the guides by the backend asked for, as StageInputCandidates: a fallback dlss -> nis keeps them, nis never opens them
                if (UpscaleReadsGuides(p)) {
                    o.depthDir = ExistingPass(root, {"depth_dlss"});
                    o.mvDir = ExistingPass(root, {"mv_dlss"});
                }
                o.allowFallback = !Get<bool>(p, "no_fallback", false);
                o.format = ParsePassFormat(Get<std::string>(p, "format", "exr"), true);
                o.sourceFile = sourceFile;
                o.sourceHash = sourceHash;
                o.sceneCuts = CutsFor(d, ctx);
                const UpscaleRunResult r = RunUpscale(decoder, device, o, options.frames, progressFor(name), p);
                rep.frames = r.stats.frames;
                rep.outDir = r.outDir;
                rep.details = {{"upscaler", r.upscaler}, {"fallback", r.stats.fellBack}, {"size", {r.stats.outputWidth, r.stats.outputHeight}}};
                if (r.stats.fellBack) {  // TASK-0071: the result is made with another upscaler than the one asked for - said, not only logged
                    rep.details["fallback_reason"] = r.stats.fallbackReason;
                    result.warnings.push_back("upscale: " + r.stats.fallbackReason + "; nis used instead");
                    Log()->warn("process: upscale fell back to nis — {}", r.stats.fallbackReason);  // TaskQueue parses this line
                }
            } else if (name == "nr") {
                VideoDecoder decoder(options.input);
                NrStageOptions o;
                o.outputDir = root;
                o.colorDir = ExistingPass(ctx, {"color_sr"});  // the upscale off: the decoded frame (TASK-0074)
                o.depthDir = ExistingPass(root, {"depth_dlss"});
                o.mvDir = ExistingPass(root, {"mv_dlss"});
                o.masksDir = root;
                o.disableWhenUnavailable = options.disableUnavailable;
                o.format = ParsePassFormat(Get<std::string>(p, "format", "exr"), true);
                o.sourceFile = sourceFile;
                o.sourceHash = sourceHash;
                o.sceneCuts = CutsFor(d, ctx);
                const NrRunResult r = RunNr(decoder, device, o, options.frames, progressFor(name), p);
                if (r.stats.disabled) {
                    rep.status = "disabled";
                    rep.reason = r.stats.disabledReason;
                } else {
                    rep.frames = r.stats.frames;
                    rep.outDir = r.outDir;
                }
                rep.details = {{"backend", r.backend}, {"diagnostics", r.diagnostics}};
            } else if (name == "fg") {
                FgStageOptions o;
                o.outputDir = root;
                o.colorDir = ExistingPass(ctx, {"color_nr", "color_sr"});  // as StageInputCandidates, without a stage switched off (TASK-0074)
                o.depthDir = ExistingPass(root, {"depth_dlss"});
                o.mvDir = ExistingPass(root, {"mv_dlss"});
                o.disableWhenUnavailable = options.disableUnavailable;
                o.format = ParsePassFormat(Get<std::string>(p, "format", "exr"), true);
                o.sourceFile = sourceFile;
                o.sourceHash = sourceHash;
                o.crashAfter = options.fgCrashAfter;
                fgColorDir = o.colorDir;
                const auto sceneInput = d.inputs.find(kScenesPass);
                // What is on disk before the run: after a failure, the debris of this run is removed, while a signed version
                // the run did not touch (an in-place completion that died early) stays current.
                const std::filesystem::path fgDir = root / "color_fg";
                const std::optional<std::filesystem::file_time_type> manifestBefore = ManifestTimeOf(fgDir);
                std::optional<std::string> failure;
                nlohmann::json failDetails = nlohmann::json::object();
                if (!options.fgExecutable.empty()) {
                    // audit fg-2: DLSS-G (a driver DLL) in its own process - its crash ends only that process
                    FgProcessSpec spec;
                    spec.exe = options.fgExecutable;
                    spec.input = options.input;
                    spec.passesRoot = root;
                    spec.colorDir = o.colorDir;
                    spec.depthDir = o.depthDir;
                    spec.mvDir = o.mvDir;
                    if (sceneInput != d.inputs.end()) {  // the child reads and checks the list itself (ReadSceneListExpect)
                        spec.scenesDir = root / kScenesPass;
                        spec.sceneCutsId = sceneInput->second;
                    }
                    spec.sourceFormat = d.sourceFormat;  // TASK-0082 (D24): the label StampPass gives color_fg - the child checks its colour token
                    spec.params = p;
                    spec.format = Get<std::string>(p, "format", "exr");
                    spec.sourceHash = sourceHash;
                    spec.frames = options.frames;
                    spec.warp = options.warp;
                    spec.disableUnavailable = options.disableUnavailable;
                    spec.verbose = Log()->should_log(spdlog::level::debug);
                    spec.crashAfter = options.fgCrashAfter;
                    spec.crashOnExit = options.fgCrashOnExit;
                    spec.stall = options.fgStall;
                    const FgProcessOutcome c = RunFgProcess(spec, progressFor(name));
                    const nlohmann::json& res = c.result;
                    const nlohmann::json stats = res.contains("stats") && res["stats"].is_object() ? res["stats"] : nlohmann::json::object();
                    if (c.ok) {
                        if (c.disabled) {
                            rep.status = "disabled";
                            rep.reason = c.disabledReason;
                        } else {
                            rep.frames = stats.value("frames", int64_t{0});
                            rep.outDir = fgDir;
                            childMsPerFrame = stats.value("ms_per_frame_wall", 0.0);
                            childSeconds = res.value("seconds", 0.0);
                        }
                        rep.details = {{"backend", res.value("backend", nlohmann::json::object())},
                                       {"diagnostics", res.value("diagnostics", nlohmann::json::object())},
                                       {"generated", stats.value("generated", int64_t{0})},
                                       {"duplicated", stats.value("duplicated", int64_t{0})},
                                       {"isolated", true},
                                       {"pid", c.pid}};
                        if (!c.warning.empty()) {
                            rep.details["warning"] = c.warning;
                            result.warnings.push_back("fg: " + c.warning);
                            Log()->warn("process: fg — {}", c.warning);
                        }
                    } else {
                        failure = c.error;
                        failDetails = {{"isolated", true},          {"pid", c.pid},         {"exit_code", c.exitCode}, {"exit", DescribeExitCode(c.exitCode)},
                                       {"crashed", c.crashed},      {"frames_done", c.framesDone}, {"error", c.error}};
                    }
                } else {
                    try {
                        VideoDecoder decoder(options.input);
                        o.sceneCuts = CutsFor(d, ctx);
                        const FgRunResult r = RunFg(decoder, device, o, options.frames, progressFor(name), p);
                        if (r.stats.disabled) {
                            rep.status = "disabled";
                            rep.reason = r.stats.disabledReason;
                        } else {
                            rep.frames = r.stats.frames;
                            rep.outDir = r.outDir;
                        }
                        rep.details = {{"backend", r.backend}, {"diagnostics", r.diagnostics}, {"generated", r.stats.generated}, {"duplicated", r.stats.duplicated},
                                       {"isolated", false}};
                    } catch (const std::exception& e) {
                        failure = e.what();
                        failDetails = {{"isolated", false}, {"error", *failure}};
                    }
                }
                if (failure) {
                    // Debris (IsRunDebris: no manifest - the process died before Finish -, a manifest this run wrote, frames of a
                    // rerun in place cut short by the crash) must not stay the current color_fg nor go to the history.
                    if (IsRunDebris(fgDir, manifestBefore)) {
                        const std::optional<uint64_t> bytes = RemoveRunDebris(fgDir);
                        failDetails["partial"] = bytes ? "removed" : "kept";
                        failDetails["removed_bytes"] = bytes ? *bytes : 0;
                    } else if (std::filesystem::exists(fgDir)) {
                        failDetails["partial"] = "kept";  // the previous signed version, untouched by this run
                    }
                    if (!options.disableUnavailable) Throw(*failure);  // -> "process: stage 'fg' failed: ..."
                    rep.status = "failed";
                    rep.reason = *failure;
                    rep.details = failDetails;
                    const std::string from = fgColorDir.empty() ? "the source" : fgColorDir.filename().string();
                    result.warnings.push_back("fg failed: " + *failure + "; the result is encoded from " + from + " without frame generation");
                    Log()->warn("process: fg failed — {}; the result is encoded from {}", *failure, from);  // TaskQueue parses this line
                }
                fgSkipped = rep.status == "failed" || rep.status == "disabled";
            }
        } catch (const ColourClassChanged& e) {
            // TASK-0082 (review r1 of TC-2): a stage stopped at a frame of another colour class leaves its pass cut there (PassWriter's
            // Finish while unwinding); in MKV (no frame count to check it by) the next run would adopt it whole and encode a result cut at
            // that frame. This run's debris goes, as fg's; a signed version the run did not touch stays. Other failures leave theirs as before.
            for (const auto& pass : StageFamilyPasses(name))
                if (IsRunDebris(root / pass, manifestsBefore[pass])) RemoveRunDebris(root / pass);
            Throw("process: stage '" + name + "' failed: " + e.what());
        } catch (const std::exception& e) {
            Throw("process: stage '" + name + "' failed: " + e.what());
        }
        rep.seconds = Seconds(t0);
        rep.msPerFrame = rep.frames ? 1000.0 * rep.seconds / static_cast<double>(rep.frames) : 0.0;
        if (childMsPerFrame > 0.0) {
            // the fg process timed itself: the estimates (Estimates.cpp) must not count its start-up per frame
            rep.msPerFrame = childMsPerFrame;
            rep.details["startup_seconds"] = std::max(0.0, rep.seconds - childSeconds);
        }
        if (rep.status.empty() && StageReadsSceneCuts(name, p)) {
            // the pass carries the list it was made with; another one than planned would be stamped under a wrong fingerprint (PR-13)
            const std::string want = d.inputs.count(kScenesPass) ? d.inputs.at(kScenesPass) : std::string();
            if (const std::string made = SceneLabelOf(Manifest::Load(d.outDir)); made != want)
                Throw("process: internal: " + name + " used the scene list '" + made + "', planned '" + want + "'");
            // the list counts the frames of the software decoder; a stage that decoded another number of them (NVDEC on a broken
            // stream) has its cuts on other frames - said, not repaired. fg counts its own frames: not compared
            if (!want.empty() && name != "fg" && options.frames <= 0)
                if (const auto l = ReadSceneList(root / kScenesPass, sourceHash); l && l->reachedEnd)
                    if (const int64_t got = Manifest::Load(d.outDir).frameCount; got > 0 && got != l->frames) {
                        const std::string w = name + ": decoded " + std::to_string(got) + " frames, the scene list has " + std::to_string(l->frames) +
                                              " - the decoders disagree, the cuts may sit on other frames";
                        Log()->warn("process: {}", w);
                        result.warnings.push_back(w);
                    }
        }
        if (rep.status.empty() && name == "nr") {
            // PR-8: the pass names the control mask NR read at Init; another one than planned (replaced from the CLI between the plan and
            // the stage) would be stamped under a wrong fingerprint - the stage fails before the stamp, the next run recomputes NR
            const std::string want = d.inputs.count(kControlMaskPass) ? d.inputs.at(kControlMaskPass) : std::string();
            auto label = [](const std::string& fp) { return fp.empty() ? std::string("none") : ShortFingerprint(fp); };
            if (const std::string made = ControlMaskLabelOf(Manifest::Load(d.outDir)); made != want)
                Throw("process: the control mask changed while nr ran (planned " + label(want) + ", read " + label(made) + "): run process again");
        }
        if (rep.status.empty()) {
            rep.status = "ran";
            rep.reason = d.kind + ": " + d.detail;
            const std::string created = NowIso8601();
            for (const auto& pass : StageFamilyPasses(name))
                if (Manifest::Exists(root / pass)) StampPass(root / pass, d, created, rep.msPerFrame);
            state.ran.insert(d.outputs.begin(), d.outputs.end());
            if (d.stale) state.staleRan.insert(d.outputs.begin(), d.outputs.end());
        } else {
            rep.fingerprint.clear();  // disabled / failed: no pass of this run
        }
        if (rep.status == "disabled") {
            // TASK-0071: a stage skipped as unavailable (no DLL, an old driver, no NVIDIA GPU, NGX refused it) made the run «done» in the GUI
            // with nothing said: a line the GUI parses, after the stage's progress lines, and the warnings of the report
            std::string why = rep.reason;
            if (why.rfind(name + ": ", 0) == 0) why.erase(0, name.size() + 2);
            const std::string without = name == "nr" ? "without Neural Rendering" : name == "fg" ? "without frame generation" : "without " + name;
            bool kept = false;
            if (name == "nr") {
                // a color_nr left in place - a forced run with the same fingerprint, an incomplete one - is not this run's: fg and the encode
                // would read it (fg's skipped pass is left out by fgSkipped)
                const std::filesystem::path cur = root / "color_nr";
                std::error_code ec;
                if (std::filesystem::exists(cur, ec)) {
                    // a finished pass to the history (a later run without --force restores it); an unfinished one (no fingerprint, no
                    // manifest) would never be restored: removed
                    bool finished = false;
                    try {
                        finished = Manifest::Exists(cur) && !Manifest::Load(cur).fingerprint.empty();
                    } catch (const std::exception&) {
                    }
                    if (finished && RetirePassVersion(root, "color_nr", ec)) retiredAny = true;
                    else if (!ec) std::filesystem::remove_all(cur, ec);
                    if (std::filesystem::exists(cur)) Log()->warn("process: cannot move the earlier color_nr aside ({})", ec.message());
                    kept = !ExistingPass(root, {"color_nr"}).empty();  // what fg and the encode read: a folder without a manifest is not
                }
            }
            if (kept) {  // NR's earlier output is in the result after all: not «without» it
                result.warnings.push_back("nr disabled: " + why + "; the earlier color_nr is used");
                Log()->warn("process: nr could not run — {}; the earlier color_nr is used", why);
            } else {
                result.warnings.push_back(name + " disabled: " + why + "; the result is made " + without);
                Log()->warn("process: {} disabled — {}; the result is made {}", name, why, without);  // TaskQueue parses this line
            }
        }
        if (rep.status == "ran")
            Log()->info("process: {} done — {} frames in {:.1f} s ({:.1f} ms/frame), {} ({})", name, rep.frames, rep.seconds, rep.msPerFrame, ShortFingerprint(d.fingerprint),
                        rep.reason);
        result.stages.push_back(rep);
    }
    if (retiredAny && options.keepVersions > 0) {
        const PassGcReport gc = GcPassVersions(root, options.keepVersions);
        if (!gc.removed.empty()) Log()->info("process: {} old pass version(s) removed ({} MB), {} kept per pass", gc.removed.size(), gc.bytes / (1024 * 1024), options.keepVersions);
    }

    if (!options.encode) {  // PR-10: the passes only (the preview's stages before NR) - the result is left as it is
        ProcessStageReport enc;
        enc.name = "encode";
        enc.status = "skipped";
        enc.reason = "--no-encode: the result is not written";
        result.stages.push_back(enc);
        result.output.clear();
        result.seconds = Seconds(tAll);
        Log()->info("process: passes done in {:.1f} s, the result is not encoded (--no-encode)", result.seconds);
        return result;
    }

    // ---- encode the last colour pass, or pass the source through ----
    // fg failed or disabled: its input, not a color_fg left from an older run (an incomplete one would cut the result short); a colour
    // stage switched off in the project is not in the result, its pass stays on disk (TASK-0074)
    result.finalPass = fgSkipped ? fgColorDir : ExistingPass(ctx, {"color_fg", "color_nr", "color_sr"});
    ProcessStageReport enc;
    enc.name = "encode";
    if (fgSkipped) enc.reason = "fg skipped: encoded from " + (result.finalPass.empty() ? std::string("the source") : result.finalPass.filename().string());
    const auto t0 = Clock::now();
    if (result.finalPass.empty()) {
        Log()->warn("process: no colour pass was produced — encoding the source frames unchanged");
        if (!pr.wanted.empty() && !pr.colour.legacy) {  // TASK-0082: off the SDR path - as it is, not as the SDR the colour stages read
            const PlanNote asIs = AsIsNote(pr.colour);
            Log()->warn("process: {}", asIs.text);
            AddWarnings(result.warnings, std::vector<PlanNote>{asIs});
        }
        ProcessOptions pt = options;
        pt.passthrough = true;
        pt.progress = nullptr;
        if (options.progress)  // it is this run's encode step: the GUI lets the old result go on its progress (TASK-0070)
            pt.progress = [&options](const std::string&, int64_t n, int64_t total) { options.progress("encode", n, total); };
        const ProcessResult r = RunProcess(pt);
        AddWarnings(result.warnings, r.warnings);  // TASK-0079: its encoding's notes, the source's once
        enc.status = "passthrough";
        enc.frames = r.framesOut;
        result.framesOut = r.framesOut;
        result.framesIn = r.framesIn;
        result.outputFps = r.outputFps;
        result.audio = r.audio;
        result.codec = r.codec;
        result.outputFormat = r.outputFormat;
        result.outputPixelFormat = r.outputPixelFormat;
    } else {
        EncodeSettings es;
        es.codec = options.codec;
        es.codecOptions = options.codecOptions;
        es.format = options.outputFormat;
        if (options.settingsNote) {
            // PR-11 (spec §2g): what made the result, from the stages' own records - the result is not a pass, no fingerprint changes
            const nlohmann::json settings = BuildSettingsJson(root, result.finalPass.filename().string(), ctx.orientation, ctx.codedSar);
            es.metadata["comment"] = SettingsNoteText(settings);
            std::string ext = options.output.extension().string();
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            if (ext == ".mkv") es.metadata["DLSSVID_SETTINGS"] = settings.dump();
            Log()->info("encode: settings note: {}", es.metadata["comment"]);
        }
        // TASK-0070: written next to the result, put in its place only when complete - a cancel or a failure keeps the previous one
        const PartialResult partial(PartialResultPath(options.output));
        EncodeReport r;
        try {
            r = EncodePassToVideo(result.finalPass, options.input, partial.Path(), es, options.frames,
                                  [&](int64_t n, int64_t total) {
                                      if (options.progress) options.progress("encode", n, total);
                                  },
                                  options.hwaccel);
        } catch (...) {
            partial.DiscardIfWritten();  // the encoder is gone with its scope: the file is closed
            throw;
        }
        // TASK-0082: off the SDR path the colour written is checked back too (PlanResultColour's expectation)
        PublishResult(partial.Path(), options.output, {r.format.width, r.format.height, r.frames, r.audio, {}, r.expectColor});
        AddWarnings(result.warnings, ResultNotes(pr, options));  // TASK-0082: what processing did and what the encoding kept
        if (r.classChange) {  // TASK-0079: a part of the source in another colour, processed as the rest
            Log()->warn("encode: {}", ClassChangeText(*r.classChange));
            AddWarnings(result.warnings, std::vector<std::string>{ClassChangeText(*r.classChange)});
        }
        enc.status = "ran";
        enc.outDir = result.finalPass;
        enc.frames = r.frames;
        try {
            enc.fingerprint = Manifest::Load(result.finalPass).fingerprint;
        } catch (...) {
        }
        result.framesOut = r.frames;
        result.framesIn = r.sourceFrames;
        result.outputFps = r.fps;
        result.audio = r.audio;
        result.codec = options.codec;
        result.outputFormat = r.format;
        result.outputPixelFormat = r.pixelFormat;
    }
    enc.details = {{"codec", result.codec}, {"pix_fmt", result.outputPixelFormat}, {"format", result.outputFormat.Describe()}};
    enc.seconds = Seconds(t0);
    enc.msPerFrame = enc.frames ? 1000.0 * enc.seconds / static_cast<double>(enc.frames) : 0.0;
    result.stages.push_back(enc);
    result.seconds = Seconds(tAll);
    Log()->info("process: {} -> {} ({} frames at {:.3f} fps, {} {}{}) in {:.1f} s", options.input.filename().string(), options.output.string(), result.framesOut,
                result.outputFps.ToDouble(), result.codec, result.outputFormat.Describe(), result.audio ? ", audio copied" : "", result.seconds);
    return result;
}

}  // namespace dlssvid
