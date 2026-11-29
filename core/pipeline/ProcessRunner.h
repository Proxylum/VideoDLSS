#pragma once

#include <filesystem>
#include <functional>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <vector>

#include "convert/ColorPlan.h"
#include "io/OutputFormat.h"
#include "io/ResultFile.h"
#include "io/VideoDecoder.h"
#include "io/VideoEncoder.h"

namespace dlssvid {

struct Project;

// The whole pipeline as one command (stage 8, ТЗ §4 / §7 / §9): the stages run one after another over the disk
// cache of passes under `passesRoot` (depth -> flow -> upscale -> nr -> fg; each reads what the previous ones wrote),
// then the last colour pass (color_fg > color_nr > color_sr) is encoded into `output` with the source's audio copied. A colour stage
// switched off (enabled false) is out of the result: its pass is neither an input of the stages below nor encoded, and stays on disk
// (TASK-0074); depth, flow and the scene list of a stage off are read as they are.
// Stage parameters are the JSON the project file and the GUI hold. Frame Generation runs in its own process
// (`dlssvid fg --as-stage`, FgProcess.h) when `fgExecutable` is set: a crash of DLSS-G ends only that process, and with
// `disableUnavailable` the stage is reported `failed` and the result is encoded from color_nr / color_sr (audit fg-2).
//
// Stage 9 (MR A): a pass is reused only when its fingerprint (PassFingerprint.h: source, parameters, input passes,
// tool) equals the one the run needs; a pass that would be replaced by another version is moved aside first
// (PassVersions.h) and a matching version found in the history is restored instead of recomputed. `PlanProcess`
// makes exactly these decisions without running anything.
struct ProcessStage {
    std::string name;  // scenes | depth | flow | upscale | nr | fg
    bool enabled = true;
    nlohmann::json params = nlohmann::json::object();
};

struct ProcessOptions {
    std::filesystem::path input, output;
    std::filesystem::path passesRoot;  // default: <output stem>_passes next to the output
    std::vector<ProcessStage> stages;  // any order; run in the canonical one
    bool skipExisting = true;          // false: every enabled stage runs (a version with the same fingerprint is overwritten in place)
    bool disableUnavailable = false;   // nr / fg without DLL or GPU, or an fg process that fails: skip the stage (fg: encode
                                       // color_nr) with a message instead of failing the run
    std::string codec = "h264_nvenc";
    std::map<std::string, std::string> codecOptions;
    OutputFormatRequest outputFormat;  // bit depth and chroma of the result (auto: the source's, within the codec)
    int64_t frames = -1;               // at most N source frames
    bool warp = false;
    std::string hwaccel = "none";      // source decode for the encode / passthrough step
    bool passthrough = false;          // stage 0 behaviour: decode -> GPU -> encode, no stages
    bool gpuRoundtrip = true;          // passthrough: upload / readback each frame
    int keepVersions = 2;              // pass versions kept per pass after the run, the current one included; 0 = keep all
    bool settingsNote = true;          // the result carries what made it (PR-11, SettingsNote): `comment`, in .mkv also DLSSVID_SETTINGS
    bool encode = true;                // false (process --no-encode, PR-10: the stages before NR for the preview): the passes only, the
                                       // result is neither written nor created; -o then only locates the passes
    std::set<std::string> forceStages;  // recompute these stages even when their pass matches (a per-stage --no-skip-existing)
    // PlanProcess only (TASK-0071): these stages, where the plan runs them, are taken as skipped by --disable-unavailable - as the run does,
    // their pass on disk is moved aside and the stages below are decided without it (the GUI's card of FG after an NR that cannot run here)
    std::set<std::string> planSkipped;
    std::string sourceHash;             // "sha256:<hex>" of the input when the caller knows it (Project::SourceHash); empty = hash the file
    uint64_t vramBytes = 0;             // GPU memory for the VRAM advice of the plan (TASK-0039); 0: RunProcess takes the device's, a
                                        // plan without it has no VRAM error (WARP, unknown)
    std::function<void(const std::string& stage, int64_t done, int64_t total)> progress;
    std::filesystem::path fgExecutable;  // dlssvid.exe: FG runs as `<exe> fg --as-stage` (its crash ends only that process); empty: in this process
    int64_t fgCrashAfter = -1;           // test hooks of the fg process (isolation tests): die after N real frames,
    bool fgCrashOnExit = false;          // die after printing its result,
    bool fgStall = false;                // hang before reading the input
    // test hook (PR-8): called with a stage's name after its plan (AdviseStage) and before it retires its pass and runs - a mask replaced
    // here is one replaced between the plan and the stage
    std::function<void(const std::string& stage)> beforeStage;
};

struct ProcessStageReport {
    std::string name;
    std::string status;  // ran | reused | disabled | failed (fg: its process failed, the run went on) | passthrough | skipped (encode, --no-encode)
    std::string reason;  // why it ran or was reused ("params_changed: intensity: 1 -> 1.4"), or why it is disabled
    std::filesystem::path outDir;
    int64_t frames = 0;
    double seconds = 0.0;
    double msPerFrame = 0.0;
    nlohmann::json details = nlohmann::json::object();
    std::string fingerprint;  // of the pass produced or reused (PassFingerprint.h)
    std::string retired;      // history id the previous version of the pass was moved to
    std::string restored;     // history id the current version was taken from instead of recomputing
    nlohmann::json decision = nlohmann::json::object();  // StageDecision::ToJson() the run acted on
    nlohmann::json ToJson() const;
};

struct ProcessResult {
    std::vector<ProcessStageReport> stages;  // stages in run order, then "encode"
    std::filesystem::path finalPass;         // colour pass that was encoded (empty for passthrough)
    std::filesystem::path output;
    int64_t framesIn = 0, framesOut = 0;
    Rational outputFps{0, 1};
    bool audio = false;
    double seconds = 0.0;
    std::string codec;              // the encoder used
    FrameDesc outputFormat;         // the result's layout (bit depth, chroma)
    std::string outputPixelFormat;  // the encoder's input format ("p010le", "yuv422p10le" ...)
    std::vector<std::string> warnings;  // e.g. "fg failed: ...; the result is encoded from color_nr without frame generation"
    nlohmann::json ToJson() const;
};

// What RunProcess will do for one stage, decided from the passes on disk without running anything.
// The scene-cut list after a decision of the stage scenes (PR-13): known for a reuse, a restore, threshold 0 and a run over stored
// scores; not known (pending) when the source has to be decoded first.
struct SceneCutsPlan {
    bool known = false, rederive = false, off = false;
    std::string id;      // "cuts:…" | "pending:scenes" (not known) | "" (no cut: no input of the stages below)
    int64_t count = 0;   // cuts after the decision
    int64_t before = -1;  // cuts of the current pass (-1: none or unreadable)
    std::string beforeId;  // its list's id: the same as `id` - the list does not change
    std::vector<int64_t> cuts;
    std::vector<std::pair<int64_t, float>> nearMisses;
    double threshold = 0.0;
    int64_t frames = 0;  // the frames the list covers (the density of a clip of unknown length)
    nlohmann::json ToJson() const;
};

struct StageDecision {
    std::string name;
    std::string action;  // run | reuse | restore
    std::string kind;    // exact | legacy | missing | incomplete | params_changed | input_changed | source_changed | tool_changed | ab_pass | forced | restored | changed
    std::string detail;  // human-readable: "intensity: 1 -> 1.4", "input changed: color_nr", ...
    nlohmann::json diff = nlohmann::json::object();  // {"params": {key: [old, new]}, "inputs": [pass...], "tool": {field: [old, new]}}
    std::string fingerprint;                         // the pass this run needs ("sha256:<hex>")
    std::string sourceFormat;                        // the decoded source layout the fingerprint stands for ("yuv444p10", "yuv420p+r90" for a
                                                     // source shown turned: SourceFormatLabel, PassFingerprint.h), with the colour token
                                                     // of the stage's role (TC-2: "yuv420p10+c.pq.sdr1", a guide's "+g.pq.sdr1")
    bool current = false;                            // a pass folder with a manifest is on disk
    std::string currentFingerprint;                  // its fingerprint (empty for a legacy pass)
    std::string version;                             // restore: the history id that becomes current
    std::vector<std::string> outputs;                // pass folders the stage writes (depth: depth_raw, depth_dlss)
    std::filesystem::path outDir;                    // the last of them, the one checked for completeness
    int64_t frames = -1;                             // frames the pass needs (-1: every frame of a source of unknown length)
    bool retire = false;                             // the folder on disk goes to the history before the run
    // The pass on disk - or an input it was built from - is wrong under an unchanged fingerprint (a PNG16 colour pass
    // from before TASK-0042, nr with the old linear exposure, TASK-0043): the run discards it instead of retiring it
    // (a history version under this fingerprint would be restored later), and the stages built on it rerun too.
    bool stale = false;
    nlohmann::json params = nlohmann::json::object();   // canonical parameters the fingerprint hashed
    std::map<std::string, std::string> inputs;          // input pass -> fingerprint the fingerprint hashed
    nlohmann::json tool = nlohmann::json::object();     // ToolInfo::ToJson()
    // advice (TASK-0039, depth): licence and VRAM warnings, «≈ 5.2 ГБ видеопамяти из 16», and an error when a run does
    // not fit the GPU - a run with an error is refused before anything is retired (a reuse or a restore never errs)
    std::vector<std::string> warnings;
    std::string info;
    std::string error;
    // TASK-0082 (TC-2): notes of the inputs of a stage off read by this one, off the SDR path - a guide without a label, a scene list
    // found on another colour (convert.guide_unlabelled, convert.scenes_before); PlanProcess merges them into ProcessPlan::warnings
    std::vector<PlanNote> notes;
    SceneCutsPlan sceneCuts;     // scenes only: the list after this decision (PR-13)
    bool pending = false;        // a stage that reruns only because the scene list is not known yet (a plan only, PR-13)
    // when a pending stage is reused after all: "no_cut" (made without a list: if none is found), "same_list" (made with one: if the
    // analysis gives it again), "unchanged" (it reads a pending stage: if that one is reused)
    std::string pendingRule;
    std::string currentCreated;  // the current pass's manifest.created (the card's «посчитано …» of a pass without frames)
    nlohmann::json ToJson() const;
};

// The scene list on disk when the plan was made (PR-13): what the stages below read while the stage scenes is off.
struct SceneListOnDisk {
    int64_t count = 0, frames = 0;
    double threshold = 0.0;
    bool off = false;
};

struct ProcessPlan {
    std::filesystem::path passesRoot;
    std::string sourceHash;
    int64_t frames = -1;                // source frames the run covers (-1: unknown)
    std::vector<StageDecision> stages;  // enabled stages in run order
    std::string finalPass;              // colour pass the encode step would use ("" -> the source is passed through)
    int runCount = 0, reuseCount = 0;   // reuseCount includes restores
    std::optional<SceneListOnDisk> scenesOnDisk;  // a readable list of this source under the root (PR-13)
    // TASK-0079: what the source and (passing it through) the output lose or assume - the source's notes of plan level (Dolby Vision
    // dropped, HDR10+ not carried, BT.2020 assumed ...), and with no colour stage the encoding's (8 bits of HDR, a range or a record the
    // container cannot keep, the tags filled). Notes, not errors: the run goes on. TASK-0082 (TC-2), off the SDR path: the stages' notes
    // of their inputs (StageDecision::notes, each once), with a colour pass encoded what processing does and the result's encoding keeps
    // (scope "convert": SDR from HDR ...; "encode": the result's tags), without one that the source is written as it is (encode.as_is)
    std::vector<PlanNote> warnings;
    // TASK-0083 (TC-3): the colour the result is written in (PlanColourOf: SDR from HDR, the codes, the source as it is) - nullopt for an
    // SDR source on the legacy path and when no result is written (--no-encode); ToJson writes "colour" only when it is set
    std::optional<PlanColour> colour;
    nlohmann::json ToJson() const;
};

// Decides every enabled stage the way RunProcess would, from the manifests under the passes root; hashes the source
// but writes nothing (the passes root is not even created). Parameters are validated against the stage schema
// (stages/ParamSchema.h) and fingerprinted with the schema defaults filled in: an explicit default and an absent
// key are the same run.
ProcessPlan PlanProcess(const ProcessOptions& options);
ProcessResult RunProcess(const ProcessOptions& options);

// Canonical stage order and defaults (the same as Project::DefaultStages).
const std::vector<std::string>& ProcessStageOrder();
std::vector<ProcessStage> DefaultProcessStages();
std::vector<ProcessStage> StagesFromProject(const Project& project);
// "stage.key=value" -> params: a key the schema types as Enum / String stays text ("nr.style=4" is the style "4"), other
// values are parsed as JSON when possible, else kept as a string; throws on a bad spec.
void ApplyParamSpec(std::vector<ProcessStage>& stages, const std::string& spec);

// A pass folder is complete when its manifest lists at least `neededFrames` frames and the last one exists. With an
// unknown source length (neededFrames <= 0: containers without a frame count) a pass counts as complete when it was
// written for the same source (`sourceHash`) and its last listed frame exists.
bool PassComplete(const std::filesystem::path& dir, int64_t neededFrames, const std::string& sourceHash = {});

// Encodes a colour pass (RGB frames, sRGB) into a video at the pass fps, copying the source's audio; pass frames
// are paced against the source frames (mult = round(pass fps / source fps)) so audio stays interleaved. The result's
// bit depth and chroma come from ResolveOutputFormat (the request against the codec and the source's decoded layout);
// the stream is tagged with the matrix and range the conversion used and the source's primaries and transfer. TASK-0082 (TC-2): off the
// SDR path the result's colour (PlanResultColour: SDR BT.709 from HDR tagged 1/1/1, wide gamut / log under their tags), checked back
// when published; a pass of another colour than the source's reading gives (export's codes, a pass made before HDR was read, another
// colour token) is refused before any file, a result frame of another colour class stops the encode (ColourClassChanged).
struct EncodeSettings {
    std::string codec = "h264_nvenc";
    std::map<std::string, std::string> codecOptions;
    OutputFormatRequest format;
    std::map<std::string, std::string> metadata;  // container tags (the settings note, PR-11)
};
struct EncodeReport {
    int64_t frames = 0;
    int64_t sourceFrames = 0;  // source frames decoded while encoding (audio pacing)
    Rational fps{0, 1};
    double seconds = 0.0;
    bool audio = false;
    FrameDesc format;         // the result's layout: width / height of the pass, stretched to square pixels for an anamorphic source (TASK-0073)
    std::string pixelFormat;  // the encoder's input format
    std::map<std::string, std::string> codecOptions;  // what the encoder was given: the bitrate chosen for the frame written (TASK-0073)
    std::optional<ColorClassChange> classChange;      // TASK-0079: the source's frames turned another colour class on the way
    std::optional<ResultColor> expectColor;           // TASK-0082: the colour to check back off the SDR path (nullopt: as before)
};
EncodeReport EncodePassToVideo(const std::filesystem::path& passDir, const std::filesystem::path& source, const std::filesystem::path& output,
                               const EncodeSettings& encode, int64_t maxSourceFrames = -1, const std::function<void(int64_t done, int64_t total)>& progress = {},
                               const std::string& hwaccel = "none");
}  // namespace dlssvid
