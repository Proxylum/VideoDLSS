// Qt application model without a window (QT_QPA_PLATFORM=offscreen): project handling,
// frame navigation, playback over computed frames and the task queue.

#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_string.hpp>

#include <QAction>
#include <QApplication>
#include <QCheckBox>
#include <QDoubleSpinBox>
#include <QLocale>
#include <QMouseEvent>
#include <QElapsedTimer>
#include <QFontInfo>
#include <QFormLayout>
#include <QHelpEvent>
#include <QLabel>
#include <QComboBox>
#include <QDir>
#include <QPushButton>
#include <QLineEdit>
#include <QMenu>
#include <QMessageBox>
#include <QScrollArea>
#include <QShortcut>
#include <QTextDocument>
#include <QTimer>
#include <QScrollBar>
#include <QPointer>
#include <QSignalSpy>
#include <QSlider>
#include <QStatusBar>
#include <QTest>
#include <QToolButton>
#include <QToolTip>
#include <QPalette>
#include <QStyle>
#include <QVBoxLayout>
#include <QWheelEvent>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <type_traits>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/base_sink.h>
#include <spdlog/sinks/ostream_sink.h>
#include <sstream>

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <QCryptographicHash>
#include <QFileInfo>
#include <QImage>
#include <QSettings>

#include <catch2/catch_approx.hpp>

#include "AppModel.h"
#include "CompareBar.h"
#include "ControlMaskRow.h"
#include "ColourText.h"
#include "ControlMaskText.h"
#include "SourceNames.h"
#include "PlaybackClock.h"
#include "ParamText.h"
#include "PresetMenu.h"
#include "PresetStore.h"
#include "FlowLayout.h"
#include "NrPreviewBar.h"
#include "PreviewRunner.h"
#include "ProcessingPanel.h"
#include "ProjectPanel.h"
#include "ProjectTasks.h"
#include "RecentPreviews.h"
#include "ResultBar.h"
#include "SceneCutsView.h"
#include "StageAvailability.h"
#include "stages/ParamSchema.h"
#include "stages/nr/NrStage.h"
#include "StageCard.h"
#include "StartPage.h"
#include "Theme.h"
#include "TaskQueue.h"
#include "TestClips.h"
#include "io/ResultFile.h"
#include "io/VideoDecoder.h"
#include "util/Log.h"
#include "util/Sha256.h"
#include "util/Subprocess.h"
#include "pipeline/PassVersions.h"
#include "pipeline/ControlMask.h"
#include "pipeline/PassFingerprint.h"
#include "passes/formats/PngIO.h"
#include "viewport/ViewportState.h"
#include "passes/PassSequence.h"
#include "viewport/Project.h"
#include "viewport/ViewportProxy.h"
#include "DecodeText.h"
#include "MainWindow.h"
#include "InspectorPanel.h"
#include "TimelineWidget.h"
#include "ViewportWindow.h"
#include "gpu/D3D12Device.h"
#include "io/NvdecSupport.h"
#include "io/VideoEncoder.h"
#ifdef DLSSVID_WITH_CUDA
#include <cuda.h>
#endif

using namespace dlssvid;
using namespace dlssvid::test;
using Catch::Approx;

namespace {

QApplication& App() {
    static int argc = 1;
    static char name[] = "dlssvid_app_tests";
    static char* argv[] = {name, nullptr};
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    // A missing platform plugin makes Qt on Windows show a modal message box (no console) and
    // abort — an automated run would hang on it. Fall back to the Qt SDK plugin folder the
    // tests were built against and fail with a message instead of a dialog.
    QCoreApplication::addLibraryPath(QStringLiteral(DLSSVID_QT_PLUGINS));
    QString platform = qEnvironmentVariable("QT_QPA_PLATFORM", QStringLiteral("windows"));
    platform = platform.section(QLatin1Char(':'), 0, 0);
    wchar_t exe[MAX_PATH];
    GetModuleFileNameW(nullptr, exe, MAX_PATH);
    const std::filesystem::path exeDir = std::filesystem::path(exe).parent_path();
    const std::string dll = "q" + platform.toStdString() + ".dll";
    const std::filesystem::path candidates[] = {exeDir / "platforms" / dll, std::filesystem::path(DLSSVID_QT_PLUGINS) / "platforms" / dll};
    bool found = false;
    for (const auto& c : candidates) found = found || std::filesystem::exists(c);
    if (!found) {
        std::fprintf(stderr, "dlssvid_app_tests: Qt platform plugin %s not found (looked in %s and %s)\n", dll.c_str(),
                     candidates[0].parent_path().string().c_str(), candidates[1].parent_path().string().c_str());
        std::exit(1);
    }
    static QApplication app(argc, argv);
    // QSettings of the tests, not the user's: an INI file per test process under the build tree, so that the test
    // cases ctest runs in parallel (recents, dialog folders, engineer mode) do not see each other's settings
    QSettings::setDefaultFormat(QSettings::IniFormat);
    QSettings::setPath(QSettings::IniFormat, QSettings::UserScope, QString::fromStdWString((std::filesystem::path(DLSSVID_TEST_TMP) / "app" / "settings").wstring()));
    QCoreApplication::setOrganizationName("dlssvid-tests");
    QCoreApplication::setApplicationName(QString("dlssvid-tests-%1").arg(QCoreApplication::applicationPid()));
    // the presets of the tests, not the user's AppData (PR-9): a folder per test process
    PresetStore::SetDir(QString::fromStdWString((std::filesystem::path(DLSSVID_TEST_TMP) / "app" / ("presets-" + std::to_string(QCoreApplication::applicationPid()))).wstring()));
    // the thumbnails of the recent videos, not the user's cache: a folder per test process - once (a case that sets its own keeps it)
    static const bool previews = [] {
        RecentPreviews::SetCacheDir(QString::fromStdWString(
            (std::filesystem::path(DLSSVID_TEST_TMP) / "app" / ("previews-" + std::to_string(QCoreApplication::applicationPid()))).wstring()));
        return true;
    }();
    (void)previews;
    return app;
}

std::filesystem::path Dir(const char* name) {
    const auto d = std::filesystem::path(DLSSVID_TEST_TMP) / "app" / name;
    std::filesystem::remove_all(d);
    std::filesystem::create_directories(d);
    return d;
}

void WriteDepth(const std::filesystem::path& dir, int frames) {
    PassWriter w(dir, Manifest::ForPass(PassKind::DepthRaw, 16, 8, FileFormat::Exr));
    for (int f = 0; f < frames; ++f) w.WriteFrame(f, MakePassImage(PassKind::DepthRaw, 16, 8));
    w.Finish();
}

void WritePassFps(const std::filesystem::path& dir, PassKind kind, int frames, int fps) {
    Manifest m = Manifest::ForPass(kind, 16, 8, FileFormat::Png);
    m.fps = Rational{fps, 1};
    PassWriter w(dir, m);
    for (int f = 0; f < frames; ++f) w.WriteFrame(f, MakePassImage(kind, 16, 8));
    w.Finish();
}

void Pump(const std::function<bool()>& done, int ms) {
    QElapsedTimer t;
    t.start();
    while (!done() && t.elapsed() < ms) QCoreApplication::processEvents(QEventLoop::AllEvents, 50);
}

QString Q(const std::filesystem::path& p) { return QString::fromStdWString(p.wstring()); }

// PR-9: the presets of this test process start empty, without a new-projects mark
void ClearPresets() {
    std::filesystem::remove_all(PresetStore::Path(PresetStore::Dir()));
    QSettings().remove("presets/newProject");
}

std::filesystem::path PresetSlotFile(PresetSlot slot, const std::string& target) { return PresetStore::Library().SlotPath(slot, target); }

QString WritePreset(const std::filesystem::path& file, const nlohmann::json& j) {
    std::filesystem::create_directories(file.parent_path());
    std::ofstream(file, std::ios::binary) << j.dump(2);
    return Q(file);
}

nlohmann::json CardPresetJson(const char* name, const nlohmann::json& params, const char* stage = "nr") {
    nlohmann::json stages = nlohmann::json::object();
    stages[stage] = {{"params", params}};
    return {{"format", "dlssvid-preset"}, {"schema", 1}, {"scope", "stage"}, {"name", name}, {"stages", stages}};
}

// a project of the stub methods without its video (the plan says «видео не найдено» at once)
void StubProjectFile(const std::filesystem::path& file, const std::filesystem::path& video) {
    Project p = Project::Create(video, file.parent_path() / "passes");
    for (auto& st : p.stages) {
        if (st.name == "depth" || st.name == "flow" || st.name == "nr") st.params["backend"] = "stub";
        if (st.name == "upscale") st.params["backend"] = "nis";
        if (st.name == "fg") st.params["backend"] = "blend";
    }
    p.resultVideo = file.parent_path() / "clip_result.mp4";
    p.Save(file);
}

QString LastMessage(const QSignalSpy& spy) { return spy.isEmpty() ? QString() : spy.last().at(0).toString(); }

// the next widget Tab reaches from `w` inside `root`
QWidget* NextTab(QWidget* w, QWidget* root) {
    for (QWidget* n = w->nextInFocusChain(); n && n != w; n = n->nextInFocusChain())
        if ((n->focusPolicy() & Qt::TabFocus) && n->isVisibleTo(root) && n->isEnabled()) return n;
    return nullptr;
}

QAction* ActionStarting(QMenu* menu, const QString& text) {
    for (QAction* a : menu->actions())
        if (a->text().startsWith(text)) return a;
    return nullptr;
}

// dialogs that answer as told and count what was asked
struct StubDialogs {
    int confirms = 0, warnings = 0, infos = 0;
    bool answer = false;
    std::optional<PresetSaveDialog::Setup> lastSetup;
    std::optional<PresetSaveDialog::Answer> saveAnswer;
    QString open, save;
    PresetDialogs::Clash clash = PresetDialogs::Clash::Cancel;
    QString clashName, clashCopy;
    QStringList texts;
    PresetDialogs Make() {
        PresetDialogs d;
        d.saveName = [this](QWidget*, const PresetSaveDialog::Setup& s) {
            lastSetup = s;
            return saveAnswer;
        };
        d.openFile = [this](QWidget*, const QString&, const QString&, const QString&) { return open; };
        d.saveFile = [this](QWidget*, const QString&, const QString&, const QString&) { return save; };
        d.confirm = [this](QWidget*, const QString&, const QString& text, const QString&) {
            ++confirms;
            texts << text;
            return answer;
        };
        d.clash = [this](QWidget*, const QString& name, const QString& copy) {
            clashName = name;
            clashCopy = copy;
            return clash;
        };
        d.warn = [this](QWidget*, const QString&, const QString& text) {
            ++warnings;
            texts << text;
        };
        d.inform = [this](QWidget*, const QString&, const QString& text) {
            ++infos;
            texts << text;
        };
        return d;
    }
};

}  // namespace

namespace {
// a control mask image: grey or RGB U16 of w x h
QString MaskPng(const std::filesystem::path& file, uint32_t w, uint32_t h, bool rgb, uint16_t v = 40000) {
    PassImage img;
    img.Allocate(w, h, PixelType::U16, rgb ? std::vector<std::string>{"R", "G", "B"} : std::vector<std::string>{"A"});
    for (uint32_t y = 0; y < h; ++y)
        for (uint32_t x = 0; x < w; ++x)
            for (size_t c = 0; c < img.channels.size(); ++c) img.Set(x, y, c, static_cast<float>(rgb ? (v + 3000 * c + x) % 65536 : v));
    WritePng(file, img);
    return Q(file);
}
// a project of the stub methods on a short clip, its NR card with the test's dialogs
struct MaskCard {
    std::filesystem::path dir;
    std::unique_ptr<AppModel> model;
    StubDialogs dialogs;
    std::unique_ptr<dlssvid::StageCard> card;
    MaskCard(const char* name) : dir(Dir(name)) {
        ClipSpec spec;
        spec.frames = 2;
        spec.width = 48;
        spec.height = 32;
        Project p = Project::Create(WriteClip(dir / "clip.mkv", spec), dir / "passes");
        for (auto& st : p.stages)
            if (st.name == "nr") st.params["backend"] = "stub";
        p.Save(dir / "proj.dlssvid.json");
        model = std::make_unique<AppModel>(true);
        model->openProject(Q(dir / "proj.dlssvid.json"));
        card = std::make_unique<dlssvid::StageCard>(*model, "nr");
        card->setDialogs(dialogs.Make());
        card->refresh();
    }
    ControlMaskRow* row() const { return card->controlMaskRow(); }
    bool load(const QString& file) {  // through the card's «Загрузить…»: the dialog, the thread, the end
        dialogs.open = file;
        QSignalSpy done(model.get(), &AppModel::controlMaskFinished);
        row()->loadButton()->click();
        if (done.isEmpty() && !done.wait(20000)) return false;
        return done.last().at(0).toBool();
    }
    QLabel* label(const char* text) const {
        for (QLabel* l : card->findChildren<QLabel*>())
            if (l->text() == QString::fromUtf8(text)) return l;
        return nullptr;
    }
};
}  // namespace

TEST_CASE("AppModel opens a project, navigates frames and saves the viewport state", "[app][model][gpu]") {
    App();
    const auto d = Dir("model");
    WriteDepth(d / "passes" / "depth_raw", 5);
    Project p = Project::Create(d / "missing.mp4", d / "passes");
    p.Save(d / "proj.dlssvid.json");

    AppModel model(true);
    QSignalSpy opened(&model, &AppModel::projectChanged);
    QSignalSpy frames(&model, &AppModel::timeChanged);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(opened.count() == 1);
    CHECK(model.sourceNames() == QStringList{"depth_raw"});
    CHECK(model.store().FrameCount() == 5);
    CHECK(model.hasProject());

    model.setSingleSource("depth_raw");
    CHECK(model.state().layers[0].display == DisplayMode::Turbo);
    model.setFrame(99);
    CHECK(model.baseFrame() == 4);
    model.stepFrame(-10);
    CHECK(model.baseFrame() == 0);
    model.stepFrame(2);
    CHECK(model.baseFrame() == 2);
    CHECK(frames.count() == 3);
    model.store().WaitForCurrent();
    CHECK(model.store().GetStatus(2, "depth_raw") == FrameStore::Status::Ready);

    model.setMode(ViewMode::Grid);
    CHECK(model.neededSources().size() == 4);
    model.setMode(ViewMode::Single);
    CHECK(model.neededSources() == std::vector<std::string>{"depth_raw"});

    // playback runs only over frames that exist and stops at the end
    model.setFrame(3);
    model.setPlaying(true);
    CHECK(model.playing());
    Pump([&] { return !model.playing(); }, 3000);
    CHECK(!model.playing());
    CHECK(model.baseFrame() == 4);

    model.state().wipe.enabled = true;
    model.state().time = 1.0;  // fps-less passes: the base rate is 1 fps, a second per frame
    REQUIRE(model.saveProject());
    const Project q = Project::Load(d / "proj.dlssvid.json");
    CHECK(q.viewport.wipe.enabled);
    CHECK(q.viewport.time == 1.0);
    CHECK(q.viewport.layers[0].source == "depth_raw");

    // a bad file reports a message instead of throwing
    QSignalSpy messages(&model, &AppModel::message);
    model.openProject(Q(d / "nope.json"));
    CHECK(messages.count() == 1);
}

TEST_CASE("TaskQueue runs commands one after another and parses progress", "[app][tasks]") {
    App();
    TaskQueue queue;
    QSignalSpy finished(&queue, &TaskQueue::taskFinished);
    QSignalSpy output(&queue, &TaskQueue::taskOutput);
    const int a = queue.enqueue("ok", "cmd", {"/c", "echo", "3/10", "frames", "&&", "echo", "hello"});
    const int b = queue.enqueue("fail", "cmd", {"/c", "exit", "3"});
    CHECK(queue.busy());
    Pump([&] { return finished.count() >= 2; }, 15000);
    REQUIRE(finished.count() == 2);
    CHECK(finished[0][0].toInt() == a);
    CHECK(finished[0][1].toBool());
    CHECK(finished[1][0].toInt() == b);
    CHECK(!finished[1][1].toBool());
    CHECK(!queue.busy());
    bool sawHello = false;
    for (int i = 0; i < output.count(); ++i) sawHello = sawHello || output[i][1].toString().contains("hello");
    CHECK(sawHello);
}

TEST_CASE("TaskQueue survives a crashing stage process and runs the next task", "[app][tasks]") {
    App();
    TaskQueue queue;
    QSignalSpy finished(&queue, &TaskQueue::taskFinished);
    // `dlssvid fg --crash-after 0` terminates itself with an access-violation status before touching any input:
    // the stage process dies the way a runtime fault would, the queue reports it and moves on (ТЗ §9).
    const int crash = queue.enqueue("crash", DLSSVID_CLI_PATH, {"fg", "--crash-after", "0"});
    const int next = queue.enqueue("next", "cmd", {"/c", "echo", "alive"});
    Pump([&] { return finished.count() >= 2; }, 30000);
    REQUIRE(finished.count() == 2);
    CHECK(finished[0][0].toInt() == crash);
    CHECK(!finished[0][1].toBool());
    CHECK(finished[1][0].toInt() == next);
    CHECK(finished[1][1].toBool());
    CHECK(!queue.busy());
}

TEST_CASE("AppModel time axis: 24 and 48 fps sources, steps by the base layer, timeline rate, legacy frame", "[app][model][gpu]") {
    App();
    const auto d = Dir("time");
    WritePassFps(d / "passes" / "color_sr", PassKind::ColorSr, 6, 24);
    WritePassFps(d / "passes" / "color_fg", PassKind::ColorFg, 11, 48);
    // a project written before stage 9 stores a frame index instead of a time
    nlohmann::json j = Project::Create(d / "missing.mp4", d / "passes").ToJson(d);
    j["viewport"].erase("time");
    j["viewport"]["frame"] = 4;
    j["viewport"]["layers"][0]["source"] = "color_sr";
    std::ofstream(d / "proj.dlssvid.json") << j.dump(2);

    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    CHECK(model.baseSource() == "color_sr");
    CHECK(std::abs(model.time() - 4.0 / 24.0) < 1e-9);  // resolved at the base rate
    CHECK(model.state().legacyFrame == -1);
    CHECK(model.baseFrame() == 4);
    CHECK(model.timelineFps().num == 24);
    CHECK(model.timelineFrameCount() == 6);
    CHECK(std::abs(model.lastTime() - 5.0 / 24.0) < 1e-9);
    REQUIRE(model.fpsChoices().size() == 2);
    CHECK(model.fpsChoices()[0].num == 24);
    CHECK(model.fpsChoices()[1].num == 48);

    QSignalSpy times(&model, &AppModel::timeChanged);
    model.stepFrame(+1);
    CHECK(model.baseFrame() == 5);
    model.stepFrame(+1);  // past the end: clamped, no signal
    CHECK(model.baseFrame() == 5);
    CHECK(times.count() == 1);
    model.setTimelineFps(model.fpsChoices()[1]);
    CHECK(model.timelineFps().num == 48);
    CHECK(model.timelineFrameCount() == 12);
    model.setFrame(3);  // 48 fps frames
    CHECK(std::abs(model.time() - 3.0 / 48.0) < 1e-9);
    CHECK(model.timelineFrame() == 3);
    CHECK(model.baseFrame() == 2);  // round(1.5)
    CHECK(model.store().FrameAt("color_fg", model.time()) == 3);
    model.stepFrame(-1);  // by the base layer: one 24 fps frame
    CHECK(model.baseFrame() == 1);
    CHECK(std::abs(model.time() - 1.0 / 24.0) < 1e-9);

    // frame states drive the plates and the labels
    model.store().WaitForCurrent();
    CHECK(model.frameStateOf("color_sr") == FrameState::Ready);
    CHECK(model.frameStateOf("nope") == FrameState::Missing);
    model.state().mode = ViewMode::Grid;
    model.state().gridSources = {"color_fg", "color_sr", "color_fg", "color_sr"};
    model.notifyStateChanged();
    CHECK(model.baseSource() == "color_fg");
    CHECK(model.frameStates().size() == 2);

    // playback runs at the fastest shown rate (48 fps), visits every color_fg frame and stops where the base source ends
    model.setTime(0.0);
    std::vector<int64_t> visited;
    const auto conn = QObject::connect(&model, &AppModel::timeChanged, [&] { visited.push_back(model.store().FrameAt("color_fg", model.time())); });
    QElapsedTimer played;
    played.start();
    model.setPlaying(true);
    Pump([&] { return !model.playing(); }, 5000);
    const double seconds = static_cast<double>(played.nsecsElapsed()) / 1e9;
    QObject::disconnect(conn);
    CHECK(!model.playing());
    CHECK(visited == std::vector<int64_t>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10});  // steps of 1/48 s, not 1/24
    CHECK(seconds >= 11.0 / 48.0 - 0.005);  // by the clock; the old 20 ms timer took 11 x 20 = 0.22 s
    CHECK(model.timelineFrame() == 10);  // the last color_fg frame; the timeline itself runs to 11 (0.25 s of color_sr)
    REQUIRE(model.saveProject());
    CHECK(std::abs(Project::Load(d / "proj.dlssvid.json").viewport.time - 10.0 / 48.0) < 1e-9);  // saved as a time
}

TEST_CASE("AppModel compares in one action: views, presets, chips with versions, engineer mode", "[app][model][gpu]") {
    App();
    QSettings().clear();
    const auto d = Dir("compare");
    WritePassFps(d / "passes" / "color_sr", PassKind::ColorSr, 4, 24);
    WritePassFps(d / "passes" / "color_nr", PassKind::ColorNr, 4, 24);
    const auto old = RetirePassVersion(d / "passes", "color_nr");
    REQUIRE(old);
    WritePassFps(d / "passes" / "color_nr", PassKind::ColorNr, 4, 24);
    WritePassFps(d / "passes" / "depth_dlss", PassKind::DepthDlss, 4, 24);
    Project p = Project::Create(d / "missing.mp4", d / "passes");
    p.Save(d / "proj.dlssvid.json");

    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    CHECK(model.compareView() == AppModel::CompareView::AfterOnly);
    CHECK(model.beforeSource() == "color_sr");  // no source video: the first colour pass
    CHECK(model.afterSource() == "color_nr");

    // W sets up «before | after», then toggles the wipe of the configured comparison
    model.toggleWipe();
    CHECK(model.compareView() == AppModel::CompareView::BeforeAfter);
    REQUIRE(model.state().layers.size() == 2);
    CHECK(model.state().layers[0].source == "color_sr");
    CHECK(model.state().layers[1].source == "color_nr");
    CHECK(model.state().wipe.position == 0.5f);
    CHECK(model.state().selectedLayer == 1);
    model.toggleWipe();
    CHECK(!model.state().wipe.enabled);
    CHECK(model.compareView() == AppModel::CompareView::AfterOnly);
    model.toggleWipe();
    CHECK(model.state().wipe.enabled);
    CHECK(model.compareView() == AppModel::CompareView::BeforeAfter);

    // a chip changes the «after» side; in the single view it is the view itself; from the grid it returns to a single view
    model.showSource("depth_dlss");
    CHECK(model.state().layers[1].source == "depth_dlss");
    CHECK(model.state().layers[1].display == DisplayMode::Turbo);
    CHECK(model.state().layers[0].source == "color_sr");
    model.setCompareView(AppModel::CompareView::AfterOnly);
    CHECK(model.state().mode == ViewMode::Single);
    REQUIRE(model.state().layers.size() == 1);
    CHECK(model.state().layers[0].source == "depth_dlss");  // what the «after» side showed
    model.showSource("color_nr");
    CHECK(model.state().layers[0].source == "color_nr");
    model.setCompareView(AppModel::CompareView::Grid);
    CHECK(model.compareView() == AppModel::CompareView::Grid);
    model.showSource("color_sr");
    CHECK(model.compareView() == AppModel::CompareView::AfterOnly);
    CHECK(model.state().layers[0].source == "color_sr");
    model.setCompareView(AppModel::CompareView::BeforeAfter);  // the shown source equals the before side: the after side is the default
    CHECK(model.state().layers[0].source == "color_sr");
    CHECK(model.state().layers[1].source == "color_nr");

    // presets
    QSignalSpy messages(&model, &AppModel::message);
    CHECK(model.applyPreset(AppModel::ComparePreset::SrVsNr));
    CHECK(model.state().layers[0].source == "color_sr");
    CHECK(model.state().layers[1].source == "color_nr");
    CHECK(!model.applyPreset(AppModel::ComparePreset::SourceVsDepth));  // no source video here
    CHECK(messages.count() == 1);
    CHECK(model.applyPreset(AppModel::ComparePreset::BeforeAfter));

    // chips: one per current source in pipeline order, the previous color_nr version in its menu
    const auto chips = model.chips();
    REQUIRE(chips.size() == 3);
    CHECK(chips[0].source == "depth_dlss");
    CHECK(chips[1].source == "color_sr");
    CHECK(chips[2].source == "color_nr");
    CHECK(chips[2].label == QString::fromUtf8("Улучшение"));
    CHECK(chips[1].label == QString::fromUtf8("Апскейл"));
    CHECK(chips[0].versions.empty());
    REQUIRE(chips[2].versions.size() == 1);
    const std::string versionName = chips[2].versions[0].name;
    CHECK(versionName == "color_nr@" + *old);
    CHECK(chips[2].tooltip.contains("color_nr"));
    CHECK(HumanSourceName(versionName).startsWith(QString::fromUtf8("Улучшение · ")));
    CHECK(VersionLabel("20260922-140200_3f2a9c1d") == QString::fromUtf8("22.09 14:02 · 3f2a9c1d"));
    CHECK(HumanSourceName("color_nr@preview") == QString::fromUtf8("Улучшение · превью"));  // PR-10
    CHECK(SourceRank("source") < SourceRank("depth_raw"));
    CHECK(SourceRank("color_fg") < SourceRank("result"));
    CHECK(SourceRank("mask_face") > SourceRank("result"));
    // a previous version on the «after» side, saved and loaded back
    model.showSource(versionName);
    CHECK(model.state().layers[1].source == versionName);
    CHECK(model.compareView() == AppModel::CompareView::BeforeAfter);
    model.store().WaitForCurrent();
    CHECK(model.frameStateOf(versionName) == FrameState::Ready);
    REQUIRE(model.saveProject());
    CHECK(Project::Load(d / "proj.dlssvid.json").viewport.layers[1].source == versionName);

    // the engineer mode is remembered
    QSignalSpy engineer(&model, &AppModel::engineerModeChanged);
    CHECK(!model.engineerMode());
    model.setEngineerMode(true);
    model.setEngineerMode(true);
    CHECK(engineer.count() == 1);
    {
        AppModel other(true);
        CHECK(other.engineerMode());
    }
    model.setEngineerMode(false);
    CHECK(!AppModel(true).engineerMode());
}

TEST_CASE("AppModel plans the project screen: card states, outcome, forced stages, source hash, validation", "[app][model][gpu]") {
    App();
    const auto d = Dir("plan");
    ClipSpec spec;
    spec.frames = 4;
    spec.width = 48;
    spec.height = 32;
    spec.audio = true;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    Project p = Project::Create(clip, d / "passes");
    for (auto& st : p.stages) {
        if (st.name == "depth" || st.name == "flow" || st.name == "nr") st.params["backend"] = "stub";
        if (st.name == "upscale") st.params["backend"] = "nis";
        if (st.name == "fg") st.params["backend"] = "blend";
    }
    p.resultVideo = d / "result.mkv";
    p.codec = "ffv1";
    p.Save(d / "proj.dlssvid.json");

    AppModel model(true);
    QSignalSpy plans(&model, &AppModel::planChanged);
    model.openProject(Q(d / "proj.dlssvid.json"));
    CHECK(plans.count() >= 1);
    CHECK(model.planError().isEmpty());
    CHECK(model.sourceInfo().width == 48);
    CHECK(model.sourceInfo().frames == 4);
    CHECK(model.sourceInfo().audio);
    REQUIRE(model.plan().stages.size() == 6);
    CHECK(model.outcome().width == 96);
    CHECK(model.outcome().fps == Approx(48.0));
    CHECK(model.outcome().stagesToRun == 7);  // scenes .. fg + the encode
    CHECK(model.outcome().seconds > 0.0);
    CHECK(model.cardState("depth").state == QString::fromUtf8("будет посчитано"));
    CHECK(model.cardState("depth").tone == "run");
    CHECK(model.cardState("depth").version == "v1");
    CHECK(model.cardState("nr").runs);
    CHECK(model.cardState("nr").warning.isEmpty());  // depth and flow run first: the guides will be there
    // TASK-0045: with the guides off the card says nr works frame by frame
    model.setStageParam("nr", "guides", false);
    model.refreshPlan();
    CHECK(model.cardState("nr").warning == QString::fromUtf8("глубина и векторы выключены: каждый кадр обрабатывается отдельно"));
    model.setStageParam("nr", "guides", true);
    model.refreshPlan();
    CHECK(model.cardState("nr").warning.isEmpty());
    // PR-13: nis reads no depth and vectors - without depth and flow only nr warns
    model.setStageEnabled("depth", false);
    model.setStageEnabled("flow", false);
    model.refreshPlan();
    CHECK(model.cardState("upscale").warning.isEmpty());
    CHECK(model.cardState("nr").warning == QString::fromUtf8("без глубины и векторов: качество ниже"));
    model.setStageEnabled("depth", true);
    model.setStageEnabled("flow", true);
    model.refreshPlan();
    CHECK(model.cardState("upscale").warning.isEmpty());
    CHECK(model.sourceHashStatus() == QString::fromUtf8("пассов пока нет"));
    CHECK(!model.plan().sourceHash.empty());
    CHECK(model.project().sourceHash == model.plan().sourceHash);  // cached in the project

    // the pipeline as the GUI runs it (dlssvid process --project), then everything is reused
    REQUIRE(model.saveProject());
    QStringList args = model.processArgs();
    CHECK(args.size() == 5);
    CHECK(args.last() == "--warp");  // the adapter the model runs on (TASK-0071: the cards' availability is of it)
    std::vector<std::string> cmd{DLSSVID_CLI_PATH};
    for (const QString& a : args) cmd.push_back(a.toStdString());
    std::string out;
    REQUIRE(Subprocess::Run(cmd, &out) == 0);
    model.reloadSources();
    CHECK(model.cardState("depth").state == QString::fromUtf8("переиспользуется"));
    CHECK(model.cardState("depth").tone == "ok");
    CHECK(model.cardState("depth").version == "v1");
    CHECK(model.cardState("depth").sub.startsWith(QString::fromUtf8("0 мин")));
    CHECK(model.cardState("scenes").state == QString::fromUtf8("переиспользуется"));  // PR-13: the list, a pass without frames
    CHECK(model.cardState("scenes").sub.startsWith(QString::fromUtf8("0 мин · посчитано")));
    CHECK(model.outcome().stagesToRun == 1);  // only the encode
    CHECK(model.outcome().reused.size() == 6);
    CHECK(model.sourceHashStatus() == QString::fromUtf8("совпадает с пассами"));

    // PR-9: a preset of the current settings changes nothing - the pass stays reused; one with another intensity shows the recompute
    // right after it is applied, without the sliders' timer
    {
        ClearPresets();
        const auto same = model.saveStagePreset("nr", QString::fromUtf8("Как есть"));
        REQUIRE(same.ok);
        CHECK(model.applyStagePreset("nr", same.file).message.contains(QString::fromUtf8("уже совпадают")));
        CHECK(model.cardState("nr").state == QString::fromUtf8("переиспользуется"));
        model.setStageParam("nr", "intensity", 0.7);
        const auto soft = model.saveStagePreset("nr", QString::fromUtf8("Мягче"));
        REQUIRE(soft.ok);
        model.setStageParam("nr", "intensity", 1.0);
        model.refreshPlan();
        CHECK(model.cardState("nr").state == QString::fromUtf8("переиспользуется"));
        REQUIRE(model.applyStagePreset("nr", soft.file).ok);
        CHECK(model.cardState("nr").state == QString::fromUtf8("пересчёт: Интенсивность 1 → 0.7"));
        REQUIRE(model.applyStagePreset("nr", Q(PresetSlotFile(PresetSlot::BeforeApply, "nr"))).ok);  // back: reused again
        CHECK(model.cardState("nr").state == QString::fromUtf8("переиспользуется"));
    }

    // PR-7 (review): an nr pass of before PR-7 with intensity != 1 is recomputed and discarded - the card names the revision, not
    // the guides dropped at 0, and promises no version on disk
    {
        const auto manifestPath = d / "passes" / "color_nr" / "manifest.json";
        std::string saved;
        {
            std::ifstream f(manifestPath, std::ios::binary);
            saved.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        }
        auto stampOld = [&](double intensity) {
            nlohmann::json j = nlohmann::json::parse(saved);
            j["stage_params"].erase("model_intensity");
            j["stage_params"]["intensity"] = intensity;
            j["params_canonical"]["intensity"] = intensity;
            std::ofstream(manifestPath, std::ios::binary) << j.dump(2);
            model.setStageParam("nr", "intensity", intensity);
            model.reloadSources();
        };
        stampOld(0.5);
        CHECK(model.cardState("nr").state == QString::fromUtf8("пересчёт: сила правки теперь после модели"));
        CHECK_FALSE(model.cardState("nr").sub.contains(QString::fromUtf8("останется")));
        model.setForce("nr", true);  // forced: discarded all the same, no version promised
        model.refreshPlan();
        CHECK(model.cardState("nr").state == QString::fromUtf8("пересчёт (принудительно)"));
        CHECK_FALSE(model.cardState("nr").sub.contains(QString::fromUtf8("останется")));
        model.clearForce();
        stampOld(0.0);
        CHECK(model.cardState("nr").state == QString::fromUtf8("пересчёт: при силе 0 модель не вызывается"));
        CHECK(model.cardState("nr").warning.isEmpty());  // no guides read at 0: no «без глубины и векторов»
        // PR-6 (review): a pass of before the key - «новая настройка», not «null → 0.1»
        {
            nlohmann::json j = nlohmann::json::parse(saved);
            j["params_canonical"].erase("temporal_threshold");
            j["fingerprint"] = "sha256:" + std::string(64, '1');
            std::ofstream(manifestPath, std::ios::binary) << j.dump(2);
            model.setStageParam("nr", "intensity", 1.0);
            model.reloadSources();
            CHECK(model.cardState("nr").state == QString::fromUtf8("пересчёт: Порог подавления мерцания: новая настройка, 0.1"));
            CHECK_FALSE(model.cardState("nr").state.contains("null"));
        }
        // PR-13: an nr pass of PR-6 hashed its own threshold - the card says where it went, not «scene_cut 0.24 → null»
        {
            nlohmann::json j = nlohmann::json::parse(saved);
            j["params_canonical"]["scene_cut"] = 0.24;
            j["fingerprint"] = "sha256:" + std::string(64, '2');
            std::ofstream(manifestPath, std::ios::binary) << j.dump(2);
            model.setStageParam("nr", "intensity", 1.0);
            model.reloadSources();
            CHECK(model.cardState("nr").state == QString::fromUtf8("пересчёт: сброс на склейках перенесён в «Склейки»"));
        }
        std::ofstream(manifestPath, std::ios::binary) << saved;
        model.setStageParam("nr", "intensity", 1.0);
        model.reloadSources();
        CHECK(model.cardState("nr").state == QString::fromUtf8("переиспользуется"));
    }

    // a changed parameter: nr recomputes, fg follows, the rest stays
    model.setStageParam("nr", "intensity", 1.4);
    model.refreshPlan();
    CHECK(model.cardState("nr").state.startsWith(QString::fromUtf8("пересчёт: Интенсивность")));
    CHECK(model.cardState("nr").state.contains("1.4"));
    CHECK(model.cardState("nr").version == "v2");
    CHECK(model.cardState("nr").sub.contains(QString::fromUtf8("v1 останется")));
    CHECK(model.cardState("fg").state == QString::fromUtf8("пересчёт: изменился вход"));
    CHECK(model.cardState("fg").sub.contains(QString::fromUtf8("Улучшение")));
    CHECK(model.cardState("upscale").state == QString::fromUtf8("переиспользуется"));
    CHECK(model.outcome().stagesToRun == 3);
    CHECK(model.outcome().newBytes > 0);
    model.setStageParam("nr", "intensity", 1.0);
    model.setForce("fg", true);
    model.refreshPlan();
    CHECK(model.cardState("fg").state == QString::fromUtf8("пересчёт (принудительно)"));
    CHECK(model.processArgs().contains("--force"));
    CHECK(model.processArgs().contains("fg"));
    model.clearForce();
    model.refreshPlan();
    CHECK(model.outcome().stagesToRun == 1);

    model.setStageEnabled("depth", false);
    model.refreshPlan();
    CHECK(model.cardState("depth").state == QString::fromUtf8("выключена"));
    CHECK(model.cardState("depth").tone == "off");
    model.setStageEnabled("depth", true);

    // a parameter outside the schema: the plan says what is wrong instead of failing later
    model.setStageParams("nr", nlohmann::json{{"backend", "stub"}, {"intensity", 9}});
    model.refreshPlan();
    CHECK(model.planError().contains("nr.intensity"));
    CHECK(model.cardState("nr").state.contains("nr.intensity"));
    model.setStageParams("nr", nlohmann::json{{"backend", "stub"}});
    model.refreshPlan();
    CHECK(model.planError().isEmpty());
    model.setEncode("hevc_nvenc", {{"b", "50M"}});
    CHECK(model.project().codec == "hevc_nvenc");
    CHECK(model.project().codecOptions.at("b") == "50M");
    // TASK-0034: the result's bit depth and chroma, the container of the codec, the layout in the outcome
    model.refreshPlan();
    CHECK(model.sourceInfo().codec == "ffv1");
    CHECK(model.sourceInfo().decoded == FrameDesc{48, 32, PixelFormat::Yuv420p, 8});
    CHECK(model.outcome().codec == "hevc_nvenc");
    CHECK(model.outcome().format.format == PixelFormat::Yuv420p);  // an 8-bit source: 8-bit 4:2:0
    CHECK(model.outcome().format.width == 96);
    CHECK(AppModel::formatLabel("hevc_nvenc", model.outcome().format) == QString::fromUtf8("HEVC 8 бит 4:2:0"));
    model.setEncode("prores_ks", {}, OutputFormatRequest{0, "444"});
    CHECK(model.project().outputFormat.chroma == "444");
    CHECK(model.project().resultVideo.extension() == ".mov");  // ProRes lives in .mov
    model.refreshPlan();
    CHECK(model.planError().isEmpty());
    CHECK(model.outcome().format == FrameDesc{96, 64, PixelFormat::Yuv444p16, 10});
    CHECK(AppModel::formatLabel("prores_ks", model.outcome().format) == QString::fromUtf8("ProRes 10 бит 4:4:4"));
    model.setEncode("h264_nvenc", {}, OutputFormatRequest{10, "auto"});  // what the codec cannot do is a plan error, not a failed run
    CHECK(model.project().resultVideo.extension() == ".mp4");
    model.refreshPlan();
    CHECK(model.planError().contains("8-bit only"));
    model.setEncode("ffv1", {}, OutputFormatRequest{});
    CHECK(model.project().resultVideo.extension() == ".mkv");
    model.refreshPlan();
    CHECK(model.planError().isEmpty());
}

TEST_CASE("AppModel remembers recents and dialog folders, tracks unsaved changes and reports the GPU readiness", "[app][model][gpu]") {
    App();
    QSettings().clear();
    const auto d = Dir("recent");
    AppModel model(true);
    CHECK(model.recents().empty());
    CHECK(!model.dirty());
    CHECK(model.closeAction() == AppModel::CloseAction::Nothing);
    CHECK(model.readiness().contains("WARP"));  // the tests run on the software adapter

    // a project from its file: clean, first in the recents with its state
    WriteDepth(d / "passes" / "depth_raw", 3);
    Project p = Project::Create(d / "missing.mp4", d / "passes");
    p.Save(d / "proj.dlssvid.json");
    QSignalSpy dirtySpy(&model, &AppModel::dirtyChanged);
    QSignalSpy recentsSpy(&model, &AppModel::recentsChanged);
    model.openProject(Q(d / "proj.dlssvid.json"));
    CHECK(!model.dirty());
    CHECK(model.closeAction() == AppModel::CloseAction::Nothing);
    REQUIRE(model.recents().size() == 1);
    CHECK(model.recents()[0].title == "proj");
    CHECK(model.recents()[0].isProject);
    CHECK(model.recents()[0].exists);
    CHECK(model.recents()[0].info.startsWith(QString::fromUtf8("1 пасс")));
    // the start screen's card: «proj — глубина посчитана» over «1 из 6 стадий · сегодня …»; no source video, no preview
    CHECK(model.recents()[0].state == QString::fromUtf8("глубина посчитана"));
    CHECK(model.recents()[0].progress == QString::fromUtf8("1 из 6 стадий"));
    CHECK(!model.recents()[0].when.isEmpty());
    CHECK(model.recents()[0].video.isEmpty());
    CHECK(model.recents()[0].result.isEmpty());
    CHECK(recentsSpy.count() == 1);

    // edits mark the project unsaved, a view change does not, saving cleans it
    model.setStageParam("nr", "intensity", 1.2);
    CHECK(model.dirty());
    CHECK(model.closeAction() == AppModel::CloseAction::AutoSave);
    REQUIRE(model.saveProject());
    CHECK(!model.dirty());
    model.notifyStateChanged(false);
    CHECK(!model.dirty());
    model.setMode(ViewMode::Grid);
    CHECK(model.dirty());
    CHECK(dirtySpy.count() == 4);  // open: false; edit: true; save: false; mode: true
    REQUIRE(model.saveProject());

    // a video without a project file: a new project, unsaved, saved next to the video on close
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    model.openVideo(Q(clip));
    CHECK(model.hasProject());
    CHECK(model.dirty());
    CHECK(model.closeAction() == AppModel::CloseAction::AutoSave);
    CHECK(model.project().file == std::filesystem::path(clip).replace_extension(".dlssvid.json"));
    REQUIRE(model.recents().size() == 2);
    CHECK(model.recents()[0].path == Q(clip));
    CHECK(!model.recents()[0].isProject);
    CHECK(model.recents()[0].title == "clip");
    CHECK(model.recents()[0].info.startsWith(QString::fromUtf8("видео · не обработан")));
    CHECK(model.recents()[0].video == Q(clip));  // the card previews the video itself
    CHECK(model.recents()[0].state.isEmpty());
    CHECK(model.recents()[0].progress == QString::fromUtf8("не обработан"));
    REQUIRE(model.saveProject());
    CHECK(!model.dirty());
    model.openVideo(Q(clip));  // the project file next to the video is picked up: clean
    CHECK(!model.dirty());
    CHECK(model.recents()[0].info.startsWith(QString::fromUtf8("видео · есть проект")));

    // the list dedupes, keeps ten entries, marks missing files and survives another model
    for (int i = 0; i < 12; ++i) model.addRecent(Q(d / ("gone" + std::to_string(i) + ".mkv")));
    CHECK(model.recents().size() == 10);
    CHECK(!model.recents()[0].exists);
    CHECK(model.recents()[0].info == QString::fromUtf8("файл не найден"));
    model.addRecent(Q(clip));
    CHECK(model.recents().size() == 10);
    CHECK(model.recents()[0].path == Q(clip));
    CHECK(model.recents()[0].exists);
    {
        AppModel other(true);
        CHECK(other.recents().size() == 10);
    }
    model.clearRecents();
    CHECK(model.recents().empty());

    // dialog folders
    CHECK(model.lastDir("video").isEmpty());
    model.rememberDir("video", Q(clip));
    CHECK(model.lastDir("video") == QFileInfo(Q(clip)).absolutePath());
    model.rememberDir("video", QString());
    CHECK(model.lastDir("video") == QFileInfo(Q(clip)).absolutePath());
}

TEST_CASE("TaskQueue cancels the running task, drops a queued one and keeps the order of events", "[app][tasks]") {
    App();
    TaskQueue queue;
    QStringList events;
    QObject::connect(&queue, &TaskQueue::taskStarted, [&](int id) { events << QString("start %1").arg(id); });
    QObject::connect(&queue, &TaskQueue::taskFinished, [&](int id, bool ok) { events << QString("finish %1 %2").arg(id).arg(ok ? "ok" : "fail"); });
    int progressOfLong = 0;
    // ping waits ~60 s between its echoes: the run that gets cancelled, a follow-up, and one dropped before it starts
    const int longTask = queue.enqueue("long", "ping", {"-n", "60", "127.0.0.1"});
    const int next = queue.enqueue("next", "cmd", {"/c", "echo", "alive"});
    const int dropped = queue.enqueue("dropped", "cmd", {"/c", "echo", "never"});
    QObject::connect(&queue, &TaskQueue::taskProgress, [&](int id, const TaskQueue::Progress&) { progressOfLong += id == longTask; });
    REQUIRE(queue.busy());
    CHECK(queue.currentId() == longTask);
    QElapsedTimer clock;
    clock.start();
    Pump([] { return false; }, 300);
    CHECK(queue.elapsed(longTask) >= 0.25);
    queue.cancel(dropped);
    CHECK(queue.cancelled(dropped));
    CHECK(queue.finished(dropped));
    CHECK(!queue.succeeded(dropped));
    CHECK(queue.busy());  // the running task is untouched by dropping a queued one
    queue.cancel(longTask);
    Pump([&] { return queue.finished(next); }, 20000);
    REQUIRE(queue.finished(next));
    CHECK(clock.elapsed() < 15000);  // the ping did not run its minute
    CHECK(queue.cancelled(longTask));
    CHECK(!queue.succeeded(longTask));
    CHECK(queue.succeeded(next));
    CHECK(!queue.cancelled(next));
    CHECK(!queue.busy());
    // the long task started first; the dropped one finished at once; the cancelled one finished before the next started
    const QStringList expected{QString("start %1").arg(longTask), QString("finish %1 fail").arg(dropped), QString("finish %1 fail").arg(longTask),
                               QString("start %1").arg(next), QString("finish %1 ok").arg(next)};
    CHECK(events == expected);
    CHECK(progressOfLong >= 1);  // the final progress of the cancelled task was published
    const TaskQueue::Progress p = queue.progress(longTask);
    CHECK(p.stages.empty());
    CHECK(p.eta == -1.0);
    CHECK(p.elapsed >= 0.25);
    CHECK(queue.progress(next).fraction == 1.0);
    CHECK(queue.progress(dropped).elapsed == 0.0);
}

// PR-10: the preview's lane. Processing preempts a preview and starts once its process has exited; a preview waits for nothing and is
// refused while processing runs or waits; the previews' events are their own signals (MainWindow::onTaskFinished follows processing
// only); one table row serves every preview.
TEST_CASE("TaskQueue lanes: a Main task preempts a running preview; a preview is refused while Main runs or waits; previews share one table row; preview events stay off the Main signals", "[app][tasks][preview]") {
    App();
    TaskQueue queue;
    QStringList main, preview;
    QObject::connect(&queue, &TaskQueue::taskStarted, [&](int id) { main << QString("start %1").arg(id); });
    QObject::connect(&queue, &TaskQueue::taskFinished, [&](int id, bool ok) { main << QString("finish %1 %2").arg(id).arg(ok ? "ok" : "fail"); });
    QObject::connect(&queue, &TaskQueue::taskOutput, [&](int id, const QString&) { main << QString("output %1").arg(id); });
    QObject::connect(&queue, &TaskQueue::previewStarted, [&](int id) { preview << QString("start %1").arg(id); });
    QObject::connect(&queue, &TaskQueue::previewFinished, [&](int id, bool ok) { preview << QString("finish %1 %2").arg(id).arg(ok ? "ok" : "fail"); });
    QObject::connect(&queue, &TaskQueue::previewPreempted, [&](int id) { preview << QString("preempted %1").arg(id); });
    auto* table = queue.findChild<QTableWidget*>();
    REQUIRE(table);

    // a preview alone: its own signals, one row; a second one waits behind it, a third replaces the second (only the last waits)
    const int p1 = queue.enqueue("p1", "ping", {"-n", "60", "127.0.0.1"}, {}, TaskQueue::Lane::Preview);
    REQUIRE(p1 > 0);
    CHECK(queue.previewBusy());
    CHECK_FALSE(queue.mainBusy());
    CHECK(queue.busy());
    CHECK(queue.laneOf(p1) == TaskQueue::Lane::Preview);
    const int p2 = queue.enqueue("p2", "cmd", {"/c", "echo", "never"}, {}, TaskQueue::Lane::Preview);
    const int p3 = queue.enqueue("p3", "ping", {"-n", "60", "127.0.0.1"}, {}, TaskQueue::Lane::Preview);
    CHECK(queue.cancelled(p2));
    CHECK_FALSE(queue.finished(p3));
    CHECK(table->rowCount() == 1);
    CHECK(table->item(0, 0)->text() == "p3");
    CHECK(main.isEmpty());

    // processing arrives: both previews preempted (the running one killed), processing starts after the kill
    const int m = queue.enqueue("main", "cmd", {"/c", "echo", "3/10 frames"});
    bool p1DoneAtMainStart = false;
    QObject::connect(&queue, &TaskQueue::taskStarted, [&](int id) {
        if (id == m) p1DoneAtMainStart = queue.finished(p1);
    });
    CHECK(queue.mainBusy());
    CHECK(queue.enqueue("p4", "cmd", {"/c", "echo", "x"}, {}, TaskQueue::Lane::Preview) == -1);  // refused while processing waits
    Pump([&] { return queue.finished(m); }, 20000);
    REQUIRE(queue.succeeded(m));
    CHECK(queue.cancelled(p1));
    CHECK(queue.cancelled(p3));
    CHECK(preview.contains(QString("preempted %1").arg(p1)));
    CHECK(preview.contains(QString("preempted %1").arg(p3)));
    CHECK(main.first() == QString("start %1").arg(m));
    CHECK(p1DoneAtMainStart);  // after the preview's process exited and let its files go
    CHECK(preview.indexOf(QString("finish %1 fail").arg(p1)) >= 0);
    for (const QString& e : main) CHECK_FALSE(e.contains(QString(" %1").arg(p1)));  // no preview on the Main signals
    CHECK(table->rowCount() == 2);  // the previews' row and the processing's
    CHECK_FALSE(queue.mainBusy());

    // after processing a preview runs again, in the same row
    const int p5 = queue.enqueue("p5", "cmd", {"/c", "echo", "1/1 frames"}, {}, TaskQueue::Lane::Preview);
    REQUIRE(p5 > 0);
    Pump([&] { return queue.finished(p5); }, 20000);
    CHECK(queue.succeeded(p5));
    CHECK(table->rowCount() == 2);
    CHECK(queue.progress(p5).fraction == 1.0);
}

TEST_CASE("TaskQueue counts reused stages at once and takes the time left from the plan and the measured rate", "[app][tasks]") {
    App();
    TaskQueue queue;
    std::vector<TaskQueue::Progress> seen;
    QObject::connect(&queue, &TaskQueue::taskProgress, [&](int, const TaskQueue::Progress& p) { seen.push_back(p); });
    const std::vector<TaskQueue::StagePlan> plan{{"depth", "Глубина", 8.0, false}, {"flow", "Векторы движения", 0.0, true}, {"upscale", "Апскейл ×2", 20.0, false}};
    // the "stage" reports two frames about a second apart (ping -n 2 waits ~1 s), says it is done the way the runner
    // does, then the next stage starts
    const int id = queue.enqueue("Обработка", "cmd",
                                 {"/c", "echo", "depth:", "1/4", "frames", "&", "ping", "-n", "2", "127.0.0.1", ">nul", "&", "echo", "depth:", "3/4", "frames", "&",
                                  "echo", "process:", "depth", "done", "-", "3", "frames", "in", "1.0", "s", "&", "echo", "upscale:", "1/8", "frames"},
                                 plan);
    REQUIRE(!seen.empty());
    // before any output: the reused stage is done, the rest is the plan
    CHECK(seen[0].stagesTotal == 3);
    CHECK(seen[0].stagesDone == 1);
    CHECK(seen[0].fraction == Approx(1.0 / 3));
    CHECK(seen[0].eta == Approx(28.0));
    CHECK(seen[0].stages[1].state == "reused");
    Pump([&] { return queue.finished(id); }, 20000);
    REQUIRE(queue.succeeded(id));
    auto snapshot = [&](const QString& stage, int done) -> const TaskQueue::Progress* {
        for (const auto& p : seen)
            if (p.stage == stage && p.done == done) return &p;
        return nullptr;
    };
    // the first frame line: the running stage still uses the estimate (8 s × 3/4) plus the queued stage
    const TaskQueue::Progress* first = snapshot("depth", 1);
    REQUIRE(first);
    CHECK(first->total == 4);
    CHECK(first->fraction == Approx((1.0 + 0.25) / 3));
    CHECK(first->eta == Approx(26.0));
    CHECK(first->stages[0].state == "running");
    CHECK(first->stages[0].percent == 25);
    // two frames measured in ~1 s: the stage's own rate (≈ 0.5 s for the last frame) replaces the estimate (2 s)
    const TaskQueue::Progress* measured = snapshot("depth", 3);
    REQUIRE(measured);
    CHECK(measured->fraction == Approx((1.0 + 0.75) / 3));
    CHECK(measured->eta >= 20.0);
    CHECK(measured->eta < 21.6);
    // the runner's "done" line: the stage's time is what it printed, nothing runs, the queued estimate remains
    const TaskQueue::Progress* next = snapshot("upscale", 1);
    REQUIRE(next);
    CHECK(next->stages[0].state == "done");
    CHECK(next->stages[0].seconds == Approx(1.0));
    CHECK(next->stagesDone == 2);
    CHECK(next->stages[2].state == "running");
    CHECK(next->stages[2].percent == 12);
    CHECK(next->eta == Approx(20.0 * 7 / 8));
    CHECK(next->fraction == Approx((2.0 + 0.12) / 3));  // the percent is an integer: 1/8 -> 12
    // the process exited 0: everything is done
    const TaskQueue::Progress last = queue.progress(id);
    CHECK(last.stagesDone == 3);
    CHECK(last.fraction == 1.0);
    CHECK(last.eta == 0.0);
    CHECK(last.stages[2].state == "done");
    CHECK(last.elapsed >= 0.9);
}

TEST_CASE("ProcessingPanel shows the stages, the time, the log tail and offers the result or the way back", "[app][tasks]") {
    App();
    TaskQueue queue;
    ProcessingPanel panel(queue);
    QSignalSpy result(&panel, &ProcessingPanel::showResultRequested);
    QSignalSpy back(&panel, &ProcessingPanel::backRequested);
    const std::vector<TaskQueue::StagePlan> plan{{"depth", "Глубина", 8.0, false}, {"flow", "Векторы движения", 0.0, true}, {"encode", "Кодирование", 4.0, false}};
    const int id = queue.enqueue("Обработка", "cmd", {"/c", "echo", "depth:", "2/4", "frames", "&", "echo", "[2026-09-22", "10:00:00.000]", "[info]", "hello", "from", "the", "stage"}, plan);
    panel.watch(id, "face.mp4 → face_result.mp4");
    CHECK(panel.headline().startsWith("Обработка"));
    Pump([&] { return queue.finished(id); }, 20000);
    REQUIRE(queue.succeeded(id));
    CHECK(panel.headline().startsWith("Готово за"));
    const QStringList lines = panel.stageLines();
    REQUIRE(lines.size() == 3);
    CHECK(lines[0].startsWith("Глубина · готово"));
    CHECK(lines[1] == "Векторы движения · переиспользуется · —");
    CHECK(lines[2].startsWith("Кодирование · готово"));
    CHECK(panel.logTail().contains("[info] hello from the stage"));
    CHECK(!panel.logTail().contains("2026-09-22"));  // the timestamp is stripped from the tail
    auto* showResult = panel.findChild<QPushButton*>("showResult");
    auto* cancel = panel.findChild<QPushButton*>("cancel");
    auto* backButton = panel.findChild<QPushButton*>("back");
    REQUIRE((showResult && cancel && backButton));
    CHECK(!showResult->isHidden());
    CHECK(cancel->isHidden());
    CHECK(backButton->isHidden());
    showResult->click();
    CHECK(result.count() == 1);

    // a cancelled run: the page says so, the stages that did not run are marked, the way back is offered
    const int slow = queue.enqueue("Обработка", "ping", {"-n", "60", "127.0.0.1"}, plan);
    panel.watch(slow, "face.mp4 → face_result.mp4");
    Pump([] { return false; }, 200);
    CHECK(panel.headline().startsWith("Обработка · Прошло"));
    CHECK(panel.headline().contains("Осталось ≈"));  // the plan's estimate: 12 s
    CHECK(!cancel->isHidden());
    CHECK(showResult->isHidden());
    cancel->click();
    Pump([&] { return queue.finished(slow); }, 20000);
    REQUIRE(queue.cancelled(slow));
    CHECK(panel.headline().startsWith("Отменено через"));
    const QStringList after = panel.stageLines();
    REQUIRE(after.size() == 3);
    CHECK(after[0].toStdString() == "Глубина · отменена · —");
    CHECK(after[1] == "Векторы движения · переиспользуется · —");
    CHECK(!backButton->isHidden());
    CHECK(cancel->isHidden());
    backButton->click();
    CHECK(back.count() == 1);

    // a failed run: the stage that was running is the one in error, the stages after it never ran
    const int failing = queue.enqueue("Обработка", "cmd", {"/c", "echo", "depth:", "1/4", "frames", "&", "exit", "3"}, plan);
    panel.watch(failing, "face.mp4 → face_result.mp4");
    Pump([&] { return queue.finished(failing); }, 20000);
    REQUIRE(queue.finished(failing));
    CHECK(!queue.succeeded(failing));
    CHECK(!queue.cancelled(failing));
    CHECK(panel.headline().startsWith(QString::fromUtf8("Ошибка через")));
    const QStringList failed = panel.stageLines();
    REQUIRE(failed.size() == 3);
    CHECK(failed[0].toStdString().rfind("Глубина · ошибка · ", 0) == 0);
    CHECK(failed[1].toStdString() == "Векторы движения · переиспользуется · —");
    CHECK(failed[2].toStdString() == "Кодирование · не запускалась · —");
    CHECK(!backButton->isHidden());
}

TEST_CASE("AppModel result: summary and bar, export copy, exportable passes, chip hotkeys, free space, close project", "[app][model][gpu]") {
    App();
    const auto d = Dir("result");
    ClipSpec spec;
    spec.width = 32;
    spec.height = 16;
    spec.frames = 8;
    spec.fpsNum = 48;
    spec.audio = true;
    const auto result = WriteClip(d / "res.mkv", spec);
    WritePassFps(d / "passes" / "color_sr", PassKind::ColorSr, 4, 24);
    WritePassFps(d / "passes" / "depth_dlss", PassKind::DepthDlss, 4, 24);
    Project p = Project::Create(d / "missing.mp4", d / "passes");
    p.resultVideo = result;
    p.Save(d / "proj.dlssvid.json");

    AppModel model(true);
    ResultBar bar(model);
    CHECK(model.resultSummary().isEmpty());
    CHECK(bar.isHidden());
    model.openProject(Q(d / "proj.dlssvid.json"));
    const AppModel::ResultInfo info = model.resultInfo();
    REQUIRE(info.exists);
    CHECK(info.width == 32);
    CHECK(info.height == 16);
    CHECK(info.fps == Approx(48.0));
    CHECK(info.frames == 8);
    CHECK(info.audio);
    CHECK(!info.modified.isEmpty());
    CHECK(info.runSeconds == 0.0);
    CHECK(info.codec == "ffv1");
    CHECK(info.format == FrameDesc{32, 16, PixelFormat::Yuv420p, 8});
    QString summary = model.resultSummary();
    CHECK(summary.startsWith(QString::fromUtf8("32×16 · 48 fps · 8 кадров · FFV1 8 бит 4:2:0 · со звуком · обновлён ")));
    CHECK(!summary.contains(QString::fromUtf8("готов за")));
    model.setLastRun(683.0);
    summary = model.resultSummary();
    CHECK(summary.endsWith(QString::fromUtf8("готов за 11:23")));
    CHECK(!bar.isHidden());
    CHECK(bar.text().contains(QString::fromUtf8("<b>Результат</b> · 32×16")));

    // export = a copy of the result file; the result itself is refused
    QSignalSpy messages(&model, &AppModel::message);
    REQUIRE(model.exportResult(Q(d / "out" / "copy.mp4")));
    CHECK(std::filesystem::file_size(d / "out" / "copy.mp4") == std::filesystem::file_size(result));
    CHECK(!model.exportResult(Q(result)));
    CHECK(messages.count() == 2);

    // the passes on disk, in pipeline order; keys 1..9 follow the chips
    const std::vector<std::string> passes = model.exportablePasses();
    REQUIRE(passes.size() == 2);
    CHECK(passes[0] == "depth_dlss");
    CHECK(passes[1] == "color_sr");
    const auto chips = model.chips();
    REQUIRE(chips.size() == 3);
    CHECK(chips[0].hotkey == 1);
    CHECK(chips[2].hotkey == 3);
    CHECK(chips[2].source == "result");
    CHECK(model.freeSpace() > 0);

    // another passes folder: the project points there, the passes come from there, the file remembers it
    WritePassFps(d / "passes2" / "color_sr", PassKind::ColorSr, 4, 24);
    QSignalSpy projectChanges(&model, &AppModel::projectChanged);
    model.setPassesRoot(Q(d / "passes2"));
    CHECK(model.dirty());
    CHECK(projectChanges.count() == 1);
    CHECK(model.project().passesRoot == d / "passes2");
    CHECK(model.exportablePasses() == std::vector<std::string>{"color_sr"});
    model.setPassesRoot(Q(d / "passes2"));  // the same folder again: nothing happens
    CHECK(projectChanges.count() == 1);
    REQUIRE(model.saveProject());
    CHECK(Project::Load(d / "proj.dlssvid.json").passesRoot == d / "passes2");
    CHECK(!model.dirty());

    // closing the project: nothing is shown, the recents keep it
    QSignalSpy closed(&model, &AppModel::projectChanged);
    REQUIRE(model.closeProject());
    CHECK(!model.hasProject());
    CHECK(closed.count() == 1);
    CHECK(model.resultSummary().isEmpty());
    CHECK(model.chips().empty());
    CHECK(model.exportablePasses().empty());
    CHECK(model.freeSpace() == 0);
    CHECK(!model.dirty());
    CHECK(bar.isHidden());
    REQUIRE(!model.recents().empty());
    CHECK(QFileInfo(model.recents()[0].path) == QFileInfo(Q(d / "proj.dlssvid.json")));
    CHECK(!model.closeProject());
}

// Regression (TASK-0063, review of PR-8): the NR mask folders (manifest pass "mask") were one source "mask"; «Экспорт пассов»
// listed "mask" and queued `dlssvid export --from-dir <root>/mask`, a folder that does not exist - the task failed.
TEST_CASE("AppModel: every NR mask folder is a chip and an exportable pass, and its export task runs", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("mask_folders");
    WritePassFps(d / "passes" / "color_sr", PassKind::ColorSr, 4, 24);
    for (const char* mask : {"mask_ui", "mask_skin"}) WritePassFps(d / "passes" / mask, PassKind::Mask, 4, 24);
    Project p = Project::Create(d / "missing.mp4", d / "passes");
    p.Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.hasProject());

    CHECK(model.exportablePasses() == std::vector<std::string>{"color_sr", "mask_skin", "mask_ui"});
    const auto chips = model.chips();
    REQUIRE(chips.size() == 3);
    CHECK(chips[1].source == "mask_skin");
    CHECK(chips[1].label == QString::fromUtf8("Маска skin"));
    CHECK(chips[2].source == "mask_ui");
    CHECK(chips[2].label == QString::fromUtf8("Маска ui"));
    // the versions panel names a current pass by its folder: «Сравнить» shows that source
    for (const auto& v : ListPassVersions(d / "passes")) CHECK(model.store().FindSource(v.pass) != nullptr);
    model.showSource("mask_ui");
    model.store().WaitForCurrent();
    CHECK(model.frameStateOf("mask_ui") == FrameState::Ready);

    // the tasks «Экспорт пассов» queues, one per folder: each runs
    for (const std::string pass : {"mask_ui", "mask_skin"}) {
        INFO(pass);
        const QStringList args = model.exportPassArgs(pass, Q(d / "export"));
        const qsizetype from = args.indexOf("--from-dir");
        REQUIRE(from >= 0);
        CHECK(std::filesystem::equivalent(std::filesystem::path(args[from + 1].toStdWString()), d / "passes" / pass));
        std::vector<std::string> cmd{DLSSVID_CLI_PATH};
        for (const QString& a : args) cmd.push_back(a.toStdString());
        std::string out;
        REQUIRE(Subprocess::Run(cmd, &out) == 0);
        const Manifest m = Manifest::Load(d / "export" / pass);
        CHECK(m.pass == "mask");
        CHECK(m.format == FileFormat::Exr);
        CHECK(m.frameCount == 4);
    }
}

// Regression (TASK-0017): a wheel over the project panel used to change the backend of a stage when the pointer happened
// to be over a combo box; unfocused value controls now pass the wheel on to the page.
TEST_CASE("Theme: the wheel over a combo box in a scrolling page scrolls the page; outside it changes the value", "[app][theme]") {
    QApplication& app = App();
    ApplyTheme(app);
    CHECK(app.styleSheet().contains("#4aa3df"));
    CHECK(app.palette().color(QPalette::Window) == QColor("#17181b"));

    QScrollArea area;
    auto* content = new QWidget(&area);
    auto* layout = new QVBoxLayout(content);
    auto* combo = new QComboBox(content);
    combo->addItems({"a", "b", "c"});
    layout->addWidget(combo);
    auto* filler = new QWidget(content);
    filler->setMinimumHeight(3000);
    layout->addWidget(filler);
    area.setWidget(content);
    area.resize(300, 200);
    area.show();
    Pump([] { return false; }, 100);
    REQUIRE(area.verticalScrollBar()->maximum() > 0);
    CHECK(combo->currentIndex() == 0);
    // the page (the combo's parent) must receive the wheel the combo gave up
    struct WheelSpy : QObject {
        int wheels = 0;
        bool eventFilter(QObject*, QEvent* e) override {
            if (e->type() == QEvent::Wheel) ++wheels;
            return false;
        }
    } spy;
    content->installEventFilter(&spy);

    auto wheel = [&](QWidget* target) {
        const QPointF pos(10, 10);
        QWheelEvent e(pos, target->mapToGlobal(pos.toPoint()), QPoint(0, -120), QPoint(0, -120), Qt::NoButton, Qt::NoModifier, Qt::NoScrollPhase, false);
        QApplication::sendEvent(target, &e);
    };
    // inside the page: the combo keeps its value, the page scrolls — focused or not
    wheel(combo);
    Pump([] { return false; }, 50);
    CHECK(combo->currentIndex() == 0);
    CHECK(spy.wheels >= 1);
    combo->setFocus();
    wheel(combo);
    CHECK(combo->currentIndex() == 0);
    CHECK(spy.wheels >= 2);
    // outside a scrolling page the wheel still changes the value (the timeline's frame box)
    QComboBox loose;
    loose.addItems({"a", "b", "c"});
    loose.show();
    Pump([] { return false; }, 50);
    wheel(&loose);
    CHECK(loose.currentIndex() == 1);
}

TEST_CASE("AppModel loops playback back to the start when the loop toggle is on", "[app][model][gpu]") {
    App();
    const auto d = Dir("loop");
    WritePassFps(d / "passes" / "color_sr", PassKind::ColorSr, 6, 24);
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setSingleSource("color_sr");
    REQUIRE(model.lastTime() > 0.0);
    QSignalSpy loops(&model, &AppModel::loopChanged);
    model.setLoop(true);
    CHECK(model.loop());
    CHECK(loops.count() == 1);
    model.setLoop(true);
    CHECK(loops.count() == 1);  // no change, no signal
    // from the last frame: the next tick wraps to the start and keeps playing
    model.setTime(model.lastTime());
    model.setPlaying(true);
    Pump([&] { return model.time() < model.lastTime() / 2; }, 3000);
    CHECK(model.playing());
    CHECK(model.time() < model.lastTime() / 2);
    // without the loop the same run stops at the end
    model.setLoop(false);
    Pump([&] { return !model.playing(); }, 5000);
    CHECK(!model.playing());
    CHECK(model.time() == Approx(model.lastTime()));
    AppModel again(true);
    CHECK(!again.loop());  // the setting was left off
}

// Incident 2026-09-23 (user report): the «До | После» split screen flickered during playback — on the ticks where a
// source's frame had not decoded yet the cell fell to a plate or an empty background (a 3840×1600 result decodes on the
// CPU slower than its 48 fps). Now the store holds the previous frame (test_frame_store.cpp), the model reports it as
// Stale (drawn as is, the label says «загрузка…»), and playback steps only onto frames every shown source has resident,
// uploading finished loads itself: a slow decode plays slower than real time instead of skipping frames.
TEST_CASE("AppModel reports held frames as stale and plays only over resident frames (regression: split-screen flicker)",
          "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("stale");
    WritePassFps(d / "passes" / "color_sr", PassKind::ColorSr, 40, 24);
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setSingleSource("color_sr");
    model.setTime(0.0);
    model.store().WaitForCurrent();
    REQUIRE(model.frameStateOf("color_sr") == FrameState::Ready);
    // a jump beyond the prefetch window: frame 30 is not resident yet (nothing uploads until WaitForCurrent), a resident
    // frame stands in for it — Stale for the renderer (no plate) and for the label
    model.setFrame(30);
    REQUIRE(model.store().GetStatus(30, "color_sr") != FrameStore::Status::Ready);
    CHECK(model.frameStateOf("color_sr") == FrameState::Stale);
    CHECK(model.frameStates().at("color_sr") == FrameState::Stale);
    const auto held = model.store().HeldFrameAt(model.time(), "color_sr");
    REQUIRE(held.has_value());
    CHECK(*held < 30);
    model.store().WaitForCurrent();
    CHECK(model.frameStateOf("color_sr") == FrameState::Ready);
    CHECK(!model.store().HeldFrameAt(model.time(), "color_sr").has_value());
    // playback from the start visits every frame in order, and each one is resident when the time lands on it
    model.setTime(0.0);
    std::vector<int64_t> visited;
    bool resident = true;
    QObject::connect(&model, &AppModel::timeChanged, &model, [&](double) {
        visited.push_back(model.baseFrame());
        resident = resident && model.store().StatusAt(model.time(), "color_sr") == FrameStore::Status::Ready;
    });
    model.setPlaying(true);
    Pump([&] { return !model.playing(); }, 15000);
    CHECK(!model.playing());
    std::vector<int64_t> expected;
    for (int64_t f = 1; f < 40; ++f) expected.push_back(f);
    CHECK(visited == expected);
    CHECK(resident);
}

// ---- TASK-0072: a source shown turned (a phone video kept landscape with a display matrix) -----------------------------------------

TEST_CASE("AppModel opens a turned clip as shown: the viewport, the source info, the panel's line", "[app][orientation]") {
    App();
    const auto d = Dir("turned_open");
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    spec.orientation = {90, false};
    AppModel model(true);
    model.openVideo(Q(WriteClip(d / "clip.mkv", spec)));
    model.refreshPlan();
    CHECK(model.store().ImageWidth() == 32);  // the viewport's frame: as shown
    CHECK(model.store().ImageHeight() == 48);
    const SourceInfo& src = model.sourceInfo();
    CHECK(src.width == 32);
    CHECK(src.height == 48);
    CHECK(src.orientation == DisplayOrientation{90, false});
    CHECK(src.codedWidth == 48);
    CHECK(src.codedHeight == 32);
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    auto* label = panel.findChild<QLabel*>("sourceFrame");
    REQUIRE(label);
    CHECK(label->text().startsWith(QString::fromUtf8("32×48")));
    CHECK(label->text().contains(QString::fromUtf8(" · повёрнут на 90°")));
    CHECK(label->toolTip().contains(QString::fromUtf8("Хранится 48×32, показывается повёрнутым по матрице дисплея")));
    // a zoomed view saved over the stored frame: its centre back on the shown one when the project is opened (review of TASK-0072)
    model.state().view = ViewTransform{2.f, 46.f, 30.f};
    REQUIRE(model.saveProject());
    model.openProject(Q(model.project().file));
    CHECK(model.state().view.centerX == 32.f);
    CHECK(model.state().view.centerY == 30.f);
    // ... once: a centre the user pans off the image later stays at the end of a task
    model.state().view.centerX = -10.f;
    model.reloadSources();
    CHECK(model.state().view.centerX == -10.f);
    model.state().view = ViewTransform{};
    // the old rotate tag, a mirror: the tooltip says where the turn comes from and what it is (review of TASK-0072)
    spec.orientation = {};
    spec.rotateTag = "90";
    model.openVideo(Q(WriteClip(d / "tagged.mkv", spec)));
    model.refreshPlan();
    panel.refresh();
    CHECK(label->toolTip().contains(QString::fromUtf8("показывается повёрнутым по тегу rotate")));
    spec.rotateTag.clear();
    spec.orientation = {0, true};
    model.openVideo(Q(WriteClip(d / "mirrored.mkv", spec)));
    model.refreshPlan();
    panel.refresh();
    CHECK(label->text().contains(QString::fromUtf8(" · отражён")));
    CHECK(label->toolTip().contains(QString::fromUtf8("показывается отражённым по матрице дисплея")));
    spec.orientation = {};
    // an unturned clip: no word of a turn
    spec.orientation = {};
    model.openVideo(Q(WriteClip(d / "plain.mkv", spec)));
    model.refreshPlan();
    panel.refresh();
    CHECK_FALSE(label->text().contains(QString::fromUtf8("повёрнут")));
    CHECK_FALSE(label->toolTip().contains(QString::fromUtf8("Хранится")));
    // «Что получится» of a turned 4:2:2 stream: the stream's 4:2:2 (FFV1 «auto» keeps the source's subsampling), not the 4:4:4 it decodes as
    spec.orientation = {90, false};
    spec.pixFmt = "yuv422p10le";
    model.openVideo(Q(WriteClip(d / "clip422.mkv", spec)));
    model.setEncode("ffv1", {});
    model.refreshPlan();
    CHECK(model.sourceInfo().decoded.format == PixelFormat::Yuv444p16);
    CHECK(model.outcome().format.format == PixelFormat::Yuv422p16);
    panel.refresh();
    CHECK(label->text().contains(QString::fromUtf8("4:2:2")));
}

TEST_CASE("A turned source's stored-frame pass of a stage that is off neither blocks the run nor is its result", "[app][orientation][regression]") {
    // review of TASK-0072: the plan refused it and the GUI blocked the run. TASK-0074: a colour pass of a stage off is not the result at all -
    // the source passes through upright, nothing to block
    App();
    const auto d = Dir("turned_blocker");
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    spec.orientation = {90, false};
    AppModel model(true);
    model.openVideo(Q(WriteClip(d / "clip.mkv", spec)));
    for (const char* stage : {"scenes", "depth", "flow", "upscale", "nr", "fg"}) model.setStageEnabled(stage, false);
    const auto sr = model.project().passesRoot / "color_sr";
    Manifest m = Manifest::ForPass(PassKind::ColorSr, 96, 64, FileFormat::Exr);  // the build before: the stored frame x2
    m.sourceFormat = "yuv420p";
    PassWriter wr(sr, m);
    for (int64_t f = 0; f < 3; ++f) wr.WriteFrame(f, MakePassImage(PassKind::ColorSr, 96, 64));
    wr.Finish();
    model.refreshPlan();
    CHECK(model.planBlocker().isEmpty());
    CHECK(model.plan().finalPass.empty());  // the source, not the sideways color_sr
    model.setStageEnabled("upscale", true);  // it remakes its pass: that is the result
    model.setStageParam("upscale", "backend", "nis");
    model.refreshPlan();
    CHECK(model.planBlocker().isEmpty());
    CHECK(model.plan().finalPass == "color_sr");
    CHECK(model.cardState("upscale").runs);
}

TEST_CASE("RecentPreviews: a turned clip's thumbnail and line as shown; one the build before cached is not reused", "[app][orientation][previews][regression]") {
    App();
    const auto d = Dir("previews_turned");
    RecentPreviews::SetCacheDir(Q(d / "cache"));
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 48;
    spec.height = 32;
    spec.orientation = {90, false};
    const QString clip = Q(WriteClip(d / "clip.mkv", spec));
    // what the build before cached under its key (the file's stamp only): the stored frame and its line
    const QFileInfo fi(clip);
    const QString stamp = clip + "|" + QString::number(fi.size()) + "|" + QString::number(fi.lastModified().toMSecsSinceEpoch());
    const QString old = Q(d / "cache") + "/" + QString::fromLatin1(QCryptographicHash::hash((stamp + "\n").toUtf8(), QCryptographicHash::Sha1).toHex()) + ".png";
    QDir().mkpath(Q(d / "cache"));
    QImage sideways(96, 40, QImage::Format_RGB32);
    sideways.fill(Qt::red);
    sideways.setText("meta", QString::fromUtf8("48×32 24 fps"));
    REQUIRE(sideways.save(old));
    CHECK(RecentPreviews::CacheFile(clip, {}) != old);
    const RecentPreviews::Preview p = RecentPreviews::Make(clip);
    CHECK(p.meta == QString::fromUtf8("32×48 24 fps"));
}

// TASK-0080 (TC-1, guard of the SDR path): the thumbnail key of an SDR video is the "v3" formula of the file stamps - HDR sources have a
// colour token after them since TC-3 (A7 below), an SDR one keeps its cached PNG. The stamp is computed here, not taken from RecentPreviews.
TEST_CASE("RecentPreviews: the thumbnail key of an SDR video is the v3 formula", "[app][previews][hdr][regression]") {
    App();
    const auto d = Dir("previews_sdr_key");
    RecentPreviews::SetCacheDir(Q(d / "cache"));
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 48;
    spec.height = 32;
    const QString clip = Q(WriteClip(d / "clip.mkv", spec));
    const QString result = Q(WriteClip(d / "result.mkv", spec));
    auto stamp = [](const QString& f) {
        const QFileInfo fi(f);
        return f + "|" + QString::number(fi.size()) + "|" + QString::number(fi.lastModified().toMSecsSinceEpoch());
    };
    auto file = [&](const QString& text) {
        return Q(d / "cache") + "/" + QString::fromLatin1(QCryptographicHash::hash(text.toUtf8(), QCryptographicHash::Sha1).toHex()) + ".png";
    };
    CHECK(RecentPreviews::CacheFile(clip, {}) == file("v3\n" + stamp(clip) + "\n"));
    CHECK(RecentPreviews::CacheFile(clip, result) == file("v3\n" + stamp(clip) + "\n" + stamp(result)));
}

// TASK-0083 (HDR step TC-3, A7): a thumbnail reads the shown file (the result when there is one) as ColorPlan::Thumbnail() says - PQ and
// HLG as SDR BT.709 from HDR (the guides' reading; HLG of a ProRes whose colr says 9/9/14 by its first look), a stopped source as the
// viewport shows it (ICtCp, a Dolby Vision IPT base, mixed signalling by its first frame) - and its cache key has that reading's token
// after the stamps (D28: a stopped one's "stop.<kind>"), so the PNG the build before cached under "v3" is not reused; an SDR video keeps
// "v3". One probe gives both, its look the only one at the file; a file it cannot open reads no PNG. Flat frames: after Cover every
// pixel is alike, R = G = B (tc-plan §6: PQ 573 -> 230.50, HLG 721 -> 230.38; the codes untranslated 573 -> 148, 721 -> 191).
TEST_CASE("Thumbnails of HDR sources are translated and keyed with the token; SDR keeps v3", "[app][previews][hdr][regression]") {
    App();
    const auto d = Dir("previews_hdr");
    const QString cache = Q(d / "cache");
    RecentPreviews::SetCacheDir(cache);
    QDir().mkpath(cache);
    auto stamp = [](const QString& f) {
        const QFileInfo fi(f);
        return f + "|" + QString::number(fi.size()) + "|" + QString::number(fi.lastModified().toMSecsSinceEpoch());
    };
    auto file = [&](const QString& text) {
        return cache + "/" + QString::fromLatin1(QCryptographicHash::hash(text.toUtf8(), QCryptographicHash::Sha1).toHex()) + ".png";
    };
    // a thumbnail cached under `png` before: one colour, its own line
    auto cached = [](const QString& png, Qt::GlobalColor colour, const char* meta) {
        QImage old(RecentPreviews::kWidth * RecentPreviews::kScale, RecentPreviews::kHeight * RecentPreviews::kScale, QImage::Format_RGB32);
        old.fill(colour);
        old.setText("meta", meta);
        REQUIRE(old.save(png));
    };
    auto greyIn = [](const RecentPreviews::Preview& p, int lo, int hi) {
        REQUIRE_FALSE(p.image.isNull());
        const QRgb px = p.image.convertToFormat(QImage::Format_RGB32).pixel(96, 40);
        INFO("R/G/B " << qRed(px) << "/" << qGreen(px) << "/" << qBlue(px));
        for (const int v : {qRed(px), qGreen(px), qBlue(px)}) {
            CHECK(v >= lo);
            CHECK(v <= hi);
        }
    };
    const FlatPicture pqGrey{{573, 512, 512}, {}};   // 10-bit: 203.70 nits PQ, the same level as HLG 721
    const FlatPicture hlgGrey{{721, 512, 512}, {}};
    ClipSpec sdrSpec = Small();  // SDR BT.709, 10-bit FFV1: the legacy path
    sdrSpec.color = Tags(1, 1, 1);
    {
        INFO("PQ in FFV1: SDR BT.709 from HDR under the token g.pq.sdr1; the PNG of the v3 key not reused, the token's read back");
        const QString pq = Q(WriteFlatClip(d / "pq.mkv", PqFfv1Spec(), pqGrey));
        const QString v3 = file("v3\n" + stamp(pq) + "\n");
        REQUIRE(RecentPreviews::CacheFile(pq, {}) == v3);
        cached(v3, Qt::red, "old");
        const RecentPreviews::Preview p = RecentPreviews::Make(pq);
        CHECK(p.meta == QString::fromUtf8("64×48 24 fps"));
        greyIn(p, 230, 231);  // not 148: the codes untranslated
        const QString keyed = file("v3\n" + stamp(pq) + "\n\ng.pq.sdr1");
        CHECK(RecentPreviews::CacheFile(pq, {}, "g.pq.sdr1") == keyed);
        CHECK(QFileInfo::exists(keyed));
        cached(keyed, Qt::blue, "keyed");  // the PNG Make reads is the token's
        CHECK(RecentPreviews::Make(pq).meta == "keyed");
    }
    {
        INFO("ProRes HLG (colr 9/9/14, frame headers 9/9/18), just written: HLG by the first look, the file looked at once");
        const auto clip = WriteFlatClip(d / "hlg.mov", HlgProResSpec(), hlgGrey);
        const QString hlg = Q(clip);
        const int64_t looks = FirstFrameDecodes();
        const RecentPreviews::Preview p = RecentPreviews::Make(hlg);
        // the probe's look only - the frames read with its colour (a look at a file written in the last 2 s is not cached: a reader of
        // the frames looking itself would decode it again)
        CHECK(FirstFrameDecodes() == looks + 1);
        greyIn(p, 229, 231);  // not 191: its codes by colr 9/9/14 alone (wide gamut)
        CHECK(QFileInfo::exists(file("v3\n" + stamp(hlg) + "\n\ng.hlg.sdr1")));
        // after Make, so that its probe met no look cached: the class is the first look's, the tags alone say wide gamut
        CHECK(ResolveColor(VideoDecoder(clip, VideoDecoder::Probe()).Info()).GuideToken() == "g.hlg.sdr1");
        VideoDecoder::Options tagsOnly = VideoDecoder::Probe();
        tagsOnly.colorProbe = false;
        CHECK(VideoDecoder(clip, tagsOnly).Info().color.cls == SourceClass::Wide);
    }
    {
        INFO("ProRes HLG of an hour ago: its look cached by the first make, a make from the PNG decodes no frame for it");
        const auto clip = WriteFlatClip(d / "hlg_aged.mov", HlgProResSpec(), hlgGrey);
        std::filesystem::last_write_time(clip, std::filesystem::file_time_type::clock::now() - std::chrono::minutes(60));
        const QString hlg = Q(clip);  // the stamp after the ageing
        const int64_t first = FirstFrameDecodes();
        const RecentPreviews::Preview p = RecentPreviews::Make(hlg);
        CHECK(FirstFrameDecodes() == first + 1);
        greyIn(p, 229, 231);
        CHECK(QFileInfo::exists(file("v3\n" + stamp(hlg) + "\n\ng.hlg.sdr1")));
        const int64_t second = FirstFrameDecodes();
        CHECK(RecentPreviews::Make(hlg).meta == p.meta);
        CHECK(FirstFrameDecodes() == second);
    }
    {
        INFO("stopped sources give a thumbnail read as the viewport does (View()), keyed by their stop: ICtCp, a Dolby Vision IPT base");
        ClipSpec ictcpSpec = Small();
        ictcpSpec.color = Tags(14, 9, 16);
        const auto ictcp = WriteFlatClip(d / "ictcp.mkv", ictcpSpec, pqGrey);
        const RecentPreviews::Preview p = RecentPreviews::Make(Q(ictcp));
        greyIn(p, 147, 149);  // its codes by the reading of before (ColorInfoFromStream): no SDR from HDR
        CHECK(QFileInfo::exists(file("v3\n" + stamp(Q(ictcp)) + "\n\nstop.matrix")));
        const ColorPlan ictcpPlan = ResolveColor(VideoDecoder(ictcp, VideoDecoder::Probe()).Info());
        CHECK_FALSE(ictcpPlan.legacy);
        CHECK(ictcpPlan.process == ColourStop::Matrix);
        ClipSpec dvSpec = Small("ffv1", "yuv420p");
        DoviConf p5;
        p5.profile = 5;
        dvSpec.hdr.dovi = p5;
        dvSpec.color = Tags(2, 2, 2, 2);
        const auto dv = WriteFlatClip(d / "dv5.mkv", dvSpec, FlatPicture{{128, 128, 128}, {}});
        const RecentPreviews::Preview q = RecentPreviews::Make(Q(dv));
        CHECK_FALSE(q.image.isNull());
        CHECK(QFileInfo::exists(file("v3\n" + stamp(Q(dv)) + "\n\nstop.dolby vision ipt")));
        const ColorPlan dvPlan = ResolveColor(VideoDecoder(dv, VideoDecoder::Probe()).Info());
        CHECK_FALSE(dvPlan.legacy);
        CHECK(dvPlan.process == ColourStop::DolbyVisionIpt);
    }
    {
        INFO("mixed signalling (colr PQ BT.2020, frames SDR BT.709): read by its first frame as the viewport does; the v3 PNG not reused");
        ClipSpec mixedSpec = Small("prores_ks", "yuv422p10le", 2);
        mixedSpec.color = Tags(9, 9, 16);
        mixedSpec.frameColor = [](int64_t) { return Tags(1, 1, 1); };
        const auto clip = WriteFlatClip(d / "mixed.mov", mixedSpec, pqGrey);
        const QString mixed = Q(clip);
        cached(file("v3\n" + stamp(mixed) + "\n"), Qt::red, "old");
        const RecentPreviews::Preview p = RecentPreviews::Make(mixed);
        CHECK(p.meta == QString::fromUtf8("64×48 24 fps"));
        greyIn(p, 147, 149);  // not 230: SDR from HDR of its codec parameters
        CHECK(QFileInfo::exists(file("v3\n" + stamp(mixed) + "\n\nstop.layers differ")));
        VideoDecoder::Options tagsOnly = VideoDecoder::Probe();
        tagsOnly.colorProbe = false;
        CHECK(VideoDecoder(clip, tagsOnly).Info().color.cls == SourceClass::Pq);
    }
    {
        INFO("the shown file's token: the result's when there is one, not the source's");
        const QString sdr = Q(WriteFlatClip(d / "sdr.mkv", sdrSpec, hlgGrey));
        const QString pq = Q(WriteFlatClip(d / "pq_source.mkv", PqFfv1Spec(), pqGrey));
        const QString pqResult = Q(WriteFlatClip(d / "pq_result.mkv", PqFfv1Spec(), pqGrey));
        const QString sdrResult = Q(WriteFlatClip(d / "sdr_result.mkv", sdrSpec, hlgGrey));
        const RecentPreviews::Preview sdrToPq = RecentPreviews::Make(sdr, pqResult);
        CHECK(sdrToPq.meta == QString::fromUtf8("64×48 24 fps → 64×48 24 fps"));
        greyIn(sdrToPq, 230, 231);
        CHECK(QFileInfo::exists(file("v3\n" + stamp(sdr) + "\n" + stamp(pqResult) + "\ng.pq.sdr1")));
        const RecentPreviews::Preview pqToSdr = RecentPreviews::Make(pq, sdrResult);
        greyIn(pqToSdr, 190, 192);  // 721 by BT.709: 191.25
        CHECK(QFileInfo::exists(file("v3\n" + stamp(pq) + "\n" + stamp(sdrResult))));
        INFO("an SDR video alone: the v3 key of before");
        greyIn(RecentPreviews::Make(sdr), 190, 192);
        CHECK(QFileInfo::exists(file("v3\n" + stamp(sdr) + "\n")));
    }
    {
        INFO("a file that cannot be opened reads no PNG of the v3 key: no line, no image, no retry");
        const auto broken = d / "broken.mkv";
        {
            std::ofstream out(broken, std::ios::binary);
            out << "not a video";
        }
        const QString png = file("v3\n" + stamp(Q(broken)) + "\n");
        cached(png, Qt::red, "old");
        const RecentPreviews::Preview p = RecentPreviews::Make(Q(broken));
        CHECK(p.image.isNull());
        CHECK(p.meta.isEmpty());
        CHECK_FALSE(p.retry);
    }
}

TEST_CASE("Stage cards name the recompute of a source now shown turned and of the long-side 4K cap", "[app][orientation][regression]") {
    App();
    auto processed = [](const std::filesystem::path& d, const ClipSpec& spec, const std::function<void(Project&)>& edit) {
        const auto clip = WriteClip(d / "clip.mkv", spec);
        Project p = Project::Create(clip, d / "passes");
        for (auto& st : p.stages) {
            if (st.name == "depth" || st.name == "flow" || st.name == "nr") st.params["backend"] = "stub";
            if (st.name == "upscale") st.params["backend"] = "nis";
            if (st.name == "fg") st.enabled = false;
        }
        edit(p);
        p.resultVideo = d / "result.mkv";
        p.codec = "ffv1";
        p.Save(d / "proj.dlssvid.json");
        std::string out;
        REQUIRE(Subprocess::Run({DLSSVID_CLI_PATH, "process", "--project", (d / "proj.dlssvid.json").string(), "--warp", "--disable-unavailable"}, &out) == 0);
    };
    // a turned clip whose depth pass the build before made from the stored frame
    const auto d = Dir("turned_cards");
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    spec.orientation = {180, false};
    processed(d, spec, [](Project&) {});
    Manifest legacy = Manifest::Load(d / "passes" / "depth_dlss");
    REQUIRE(legacy.sourceFormat == "yuv420p+r180");
    legacy.sourceFormat = "yuv420p";
    legacy.fingerprint = ComputeFingerprint("depth", legacy.sourceHash, legacy.paramsCanonical, legacy.inputs, ToolInfo::FromJson(legacy.tool), "yuv420p").value;
    legacy.Save(d / "passes" / "depth_dlss");
    {
        AppModel model(true);
        model.openProject(Q(d / "proj.dlssvid.json"));
        model.refreshPlan();
        CHECK(model.cardState("depth").state == QString::fromUtf8("пересчёт: источник теперь показывается повёрнутым"));
    }
    // a mirror only: «отражённым», as the source line says (review of TASK-0072)
    const auto m = Dir("mirrored_cards");
    spec.orientation = {0, true};
    processed(m, spec, [](Project&) {});
    Manifest mirrored = Manifest::Load(m / "passes" / "depth_dlss");
    REQUIRE(mirrored.sourceFormat == "yuv420p+h");
    mirrored.sourceFormat = "yuv420p";
    mirrored.fingerprint =
        ComputeFingerprint("depth", mirrored.sourceHash, mirrored.paramsCanonical, mirrored.inputs, ToolInfo::FromJson(mirrored.tool), "yuv420p").value;
    mirrored.Save(m / "passes" / "depth_dlss");
    {
        AppModel model(true);
        model.openProject(Q(m / "proj.dlssvid.json"));
        model.refreshPlan();
        CHECK(model.cardState("depth").state == QString::fromUtf8("пересчёт: источник теперь показывается отражённым"));
    }
    // a portrait clip with a target 2400 high: capped at 2160 by the axes before (1216x2160), 1350x2400 now
    const auto c = Dir("cap_cards");
    ClipSpec portrait;
    portrait.frames = 1;
    portrait.width = 720;  // NIS scales by at most ~2x
    portrait.height = 1280;
    processed(c, portrait, [](Project& p) {
        for (auto& st : p.stages) {
            st.enabled = st.name == "upscale";
            if (st.name == "upscale") st.params["target_height"] = 2400;
        }
    });
    Manifest sr = Manifest::Load(c / "passes" / "color_sr");
    REQUIRE(sr.width == 1350);
    REQUIRE(sr.height == 2400);
    std::string app = sr.tool.value("app", std::string());
    REQUIRE(app.find("+sr.cap") != std::string::npos);
    app.erase(app.find("+sr.cap"), 7);  // as the build before stamped it
    sr.tool["app"] = app;
    sr.fingerprint = ComputeFingerprint("upscale", sr.sourceHash, sr.paramsCanonical, sr.inputs, ToolInfo::FromJson(sr.tool), sr.sourceFormat).value;
    sr.Save(c / "passes" / "color_sr");
    AppModel model(true);
    model.openProject(Q(c / "proj.dlssvid.json"));
    model.refreshPlan();
    CHECK(model.cardState("upscale").state == QString::fromUtf8("пересчёт: предел 4K для вертикального кадра — по длинной стороне"));
}

// ---- TASK-0073: a source of non-square pixels (DVD 720x480 at 32:27 is shown 16:9) -----------------------------------------------------

namespace {

// A dark frame with a bright w x h box of stored samples in the middle
CpuFrame BoxFrame(int64_t index, uint32_t W, uint32_t H, uint32_t w, uint32_t h) {
    CpuFrame f;
    f.Allocate(FrameDesc{W, H, PixelFormat::Yuv420p});
    f.index = index;
    f.pts = index;
    for (uint32_t y = 0; y < H; ++y)
        for (uint32_t x = 0; x < W; ++x)
            f.Plane(0)[y * W + x] = x >= (W - w) / 2 && x < (W - w) / 2 + w && y >= (H - h) / 2 && y < (H - h) / 2 + h ? 235 : 16;
    std::fill(f.Plane(1), f.Plane(1) + f.desc.PlaneSize(1), static_cast<uint8_t>(128));
    std::fill(f.Plane(2), f.Plane(2) + f.desc.PlaneSize(2), static_cast<uint8_t>(128));
    return f;
}

}  // namespace

TEST_CASE("AppModel opens an anamorphic clip as shown: the viewport, the source line, what comes out", "[app][aspect]") {
    App();
    const auto d = Dir("aspect_open");
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 54;
    spec.height = 36;
    spec.sar = PixelAspect{32, 27};
    AppModel model(true);
    model.openVideo(Q(WriteClip(d / "clip.mkv", spec)));
    for (const char* s : {"depth", "flow", "nr", "fg"}) model.setStageEnabled(s, false);
    model.setStageEnabled("upscale", true);
    model.setStageParams("upscale", {{"backend", "nis"}, {"scale", 2.0}});
    model.refreshPlan();
    CHECK(model.store().ImageWidth() == 64);  // the viewport's frame: as shown (before TASK-0073: 54)
    CHECK(model.store().ImageHeight() == 36);
    const SourceInfo& src = model.sourceInfo();
    CHECK(src.width == 54);
    CHECK(src.sar == PixelAspect{32, 27});
    CHECK(src.codedSar == PixelAspect{32, 27});
    CHECK(src.sarFrom == "container");
    CHECK(model.outcome().width == 128);  // the result: the grid 108x72 stretched to square pixels
    CHECK(model.outcome().gridWidth == 108);
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    auto* label = panel.findChild<QLabel*>("sourceFrame");
    REQUIRE(label);
    CHECK(label->text().startsWith(QString::fromUtf8("54×36")));
    CHECK(label->text().contains(QString::fromUtf8(" · пиксель 32:27, показ 64×36")));
    CHECK(label->toolTip().contains(QString::fromUtf8("Пиксели не квадратные (32:27, по контейнеру): кадр 54×36 показывается 64×36")));
    auto* out = panel.findChild<QLabel*>("outVideo");
    REQUIRE(out);
    CHECK(out->text().startsWith(QString::fromUtf8("128×72")));
    CHECK(out->toolTip() == QString::fromUtf8("Стадии работают в кадре 108×72 (пиксели источника 32:27); при записи он растягивается до 128×72 с квадратными пикселями"));
    CHECK(label->toolTip().contains(QString::fromUtf8("результат пишется в квадратных пикселях — в пропорциях показа")));
    // no colour stage: the source passes through with its grid and pixels - the tooltip says so (review of TASK-0073)
    model.setStageEnabled("upscale", false);
    model.refreshPlan();
    panel.refresh();
    CHECK(label->toolTip().contains(QString::fromUtf8("без цветовых стадий результат пишется как есть — в этой сетке, с теми же пропорциями пикселя")));
    CHECK(!label->toolTip().contains(QString::fromUtf8("в квадратных пикселях")));
    CHECK(out->text().startsWith(QString::fromUtf8("54×36")));
    // the upscale on over its pass of the build before already in square pixels (128x72, the shown proportions, no record): adopted and
    // written as it is - square, no stretch, yet no passthrough either: the tooltip asks the plan, not the sizes (review of TASK-0073)
    {
        Manifest m = Manifest::ForPass(PassKind::ColorSr, 128, 72, FileFormat::Exr);
        m.sourceHash = model.plan().sourceHash;
        m.stageParams = {{"backend", "nis"}};
        PassWriter wr(model.project().passesRoot / "color_sr", m);
        for (int64_t f = 0; f < 3; ++f) wr.WriteFrame(f, MakePassImage(PassKind::ColorSr, 128, 72));
        wr.Finish();
    }
    model.setStageEnabled("upscale", true);
    model.refreshPlan();
    panel.refresh();
    CHECK(out->text().startsWith(QString::fromUtf8("128×72")));
    CHECK(model.outcome().gridWidth == 128);  // the grid as written: the sizes alone would say passthrough
    CHECK(label->toolTip().contains(QString::fromUtf8("результат пишется в квадратных пикселях")));
    std::filesystem::remove_all(model.project().passesRoot / "color_sr");
    model.setStageEnabled("upscale", true);
    model.refreshPlan();
    panel.refresh();
    // the viewport's labels: the size as shown, the technical tooltip both
    const ViewportSource* vs = model.store().FindSource("source");
    REQUIRE(vs);
    CHECK(SourceSizeText(*vs) == QString::fromUtf8("64×36"));
    CHECK(SourceTooltip(*vs).contains(QString::fromUtf8("54x36 (пиксель 32:27, показ 64x36)")));
    // NR's check and preview run at the grid it works on
    CHECK(model.nrColorSize() == std::pair<uint32_t, uint32_t>{108, 72});
    model.setStageEnabled("nr", true);
    model.setStageParams("nr", {{"backend", "ngx"}, {"model_scale", 1.0}});
    model.refreshPlan();
    const QStringList nr = model.checkArgs("nr", "P.json", "J.json");
    REQUIRE(nr.contains("--check-size"));
    const auto [w, h] = NrWorkSize(108, 72, 1.0);
    CHECK(nr[nr.indexOf("--check-size") + 1] == QString("%1x%2").arg(w).arg(h));
    // a square clip: no word of pixels, no tooltip on the result
    spec.sar = {};
    AppModel square(true);
    square.openVideo(Q(WriteClip(d / "square.mkv", spec)));
    square.refreshPlan();
    ProjectPanel plain(square, queue);
    plain.refresh();
    CHECK(!plain.findChild<QLabel*>("sourceFrame")->text().contains(QString::fromUtf8("пиксель")));
    CHECK(SourceSizeText(*square.store().FindSource("source")) == QString::fromUtf8("54×36"));
    // turned by 90: the pixel named in the axes of the frame shown next to it, as the viewport's tooltip names it (review of TASK-0073)
    spec.sar = PixelAspect{32, 27};
    spec.orientation = {90, false};
    AppModel turned(true);
    turned.openVideo(Q(WriteClip(d / "turned.mkv", spec)));
    turned.refreshPlan();
    ProjectPanel tp(turned, queue);
    tp.refresh();
    CHECK(tp.findChild<QLabel*>("sourceFrame")->text().contains(QString::fromUtf8("36×54")));
    CHECK(tp.findChild<QLabel*>("sourceFrame")->text().contains(QString::fromUtf8(" · пиксель 27:32, показ 36×64")));
    CHECK(SourceTooltip(*turned.store().FindSource("source")).contains(QString::fromUtf8("(пиксель 27:32, показ 36x64)")));
    // a pass's label: the frame as shown it records (an exact target 96 of the grid 82 at 32:27, stretched 97.2), review of TASK-0073
    {
        Manifest m = Manifest::ForPass(PassKind::ColorSr, 82, 54, FileFormat::Exr);
        m.stageParams = {{"pixel_aspect", "32:27"}, {"shown_size", {96, 54}}};
        PassWriter wr(d / "labels" / "color_sr", m);
        wr.WriteFrame(0, MakePassImage(PassKind::ColorSr, 82, 54));
        wr.Finish();
        auto labelled = FrameStore::PassFolderSource(d / "labels" / "color_sr", "color_sr", "color_sr");
        REQUIRE(labelled);
        labelled->sar = PixelAspect{32, 27};
        CHECK(SourceSizeText(*labelled) == QString::fromUtf8("96×54"));
        CHECK(SourceTooltip(*labelled).contains(QString::fromUtf8("показ 96x54")));
    }
    CHECK(!SourceTooltip(*square.store().FindSource("source")).contains(QString::fromUtf8("пиксель")));
    CHECK(!plain.findChild<QLabel*>("sourceFrame")->toolTip().contains(QString::fromUtf8("Пиксели")));
    CHECK(plain.findChild<QLabel*>("outVideo")->toolTip().isEmpty());
}

TEST_CASE("RecentPreviews: an anamorphic clip's thumbnail and line as shown; one the build before cached is not reused", "[app][aspect][previews][regression]") {
    App();
    const auto d = Dir("previews_aspect");
    RecentPreviews::SetCacheDir(Q(d / "cache"));
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 108;
    spec.height = 72;
    spec.sar = PixelAspect{32, 27};
    // a box 18 x 24 of stored samples: 21.3 x 24 as shown - 0.89 wide per high, 0.75 if the frame were not stretched
    const QString clip = Q(WriteClipWith(d / "clip.mkv", spec, [](int64_t i) { return BoxFrame(i, 108, 72, 18, 24); }));
    const QFileInfo fi(clip);
    const QString stamp = clip + "|" + QString::number(fi.size()) + "|" + QString::number(fi.lastModified().toMSecsSinceEpoch());
    const QString v2 = Q(d / "cache") + "/" + QString::fromLatin1(QCryptographicHash::hash(("v2\n" + stamp + "\n").toUtf8(), QCryptographicHash::Sha1).toHex()) + ".png";
    CHECK(RecentPreviews::CacheFile(clip, {}) != v2);  // the build before cached the stored grid under "v2"
    const RecentPreviews::Preview p = RecentPreviews::Make(clip);
    CHECK(p.meta == QString::fromUtf8("128×72 24 fps"));
    const QImage img = p.image.convertToFormat(QImage::Format_RGB32);
    REQUIRE(!img.isNull());
    int bw = 0, bh = 0;
    for (int x = 0; x < img.width(); ++x) bw += qGray(img.pixel(x, img.height() / 2)) > 128 ? 1 : 0;
    for (int y = 0; y < img.height(); ++y) bh += qGray(img.pixel(img.width() / 2, y)) > 128 ? 1 : 0;
    REQUIRE(bh > 0);
    const double ratio = static_cast<double>(bw) / bh;
    CHECK(ratio > 0.83);
    CHECK(ratio < 0.95);
}

TEST_CASE("Stage cards name the recompute of an anamorphic source's target in the pixels as shown", "[app][aspect][regression]") {
    App();
    const auto d = Dir("aspect_cards");
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 54;
    spec.height = 36;
    spec.sar = PixelAspect{32, 27};
    const auto clip = WriteClip(d / "clip.mkv", spec);
    Project p = Project::Create(clip, d / "passes");
    for (auto& st : p.stages) {
        st.enabled = st.name == "upscale";
        if (st.name == "upscale") {
            st.params["backend"] = "nis";
            st.params["target_width"] = 128;
            st.params["target_height"] = 72;
        }
    }
    p.resultVideo = d / "result.mkv";
    p.codec = "ffv1";
    p.Save(d / "proj.dlssvid.json");
    std::string out;
    REQUIRE(Subprocess::Run({DLSSVID_CLI_PATH, "process", "--project", (d / "proj.dlssvid.json").string(), "--warp"}, &out) == 0);
    Manifest sr = Manifest::Load(d / "passes" / "color_sr");
    REQUIRE(sr.width == 108);
    std::string app = sr.tool.value("app", std::string());
    REQUIRE(app.find("+sr.sar") != std::string::npos);
    app.erase(app.find("+sr.sar"), 7);  // as the build before stamped it
    sr.tool["app"] = app;
    sr.fingerprint = ComputeFingerprint("upscale", sr.sourceHash, sr.paramsCanonical, sr.inputs, ToolInfo::FromJson(sr.tool), sr.sourceFormat).value;
    sr.Save(d / "passes" / "color_sr");
    {
        AppModel model(true);
        model.openProject(Q(d / "proj.dlssvid.json"));
        model.refreshPlan();
        CHECK(model.cardState("upscale").state == QString::fromUtf8("пересчёт: цель и предел 4K — в пикселях показа (у источника неквадратные пиксели)"));
    }
    // DLSS-G's camera: a color_fg stamped without +fg.sar by the build before
    {
        AppModel model(true);
        model.openProject(Q(d / "proj.dlssvid.json"));
        model.setStageEnabled("upscale", false);
        model.setStageEnabled("fg", true);
        model.setStageParams("fg", {{"backend", "dlssg"}, {"multiplier", 2}});
        model.refreshPlan();
        const StageDecision* fg = nullptr;
        for (const auto& s : model.plan().stages)
            if (s.name == "fg") fg = &s;
        REQUIRE(fg);
        std::string fgApp = fg->tool.value("app", std::string());
        REQUIRE(fgApp.find("+fg.sar") != std::string::npos);
        fgApp.erase(fgApp.find("+fg.sar"), 7);
        Manifest m = Manifest::ForPass(PassKind::ColorFg, 54, 36, FileFormat::Exr);
        m.sourceHash = model.plan().sourceHash;
        m.sourceFormat = fg->sourceFormat;
        m.paramsCanonical = fg->params;
        for (const auto& [k, v] : fg->inputs) m.inputs[k] = v;
        m.tool = fg->tool;
        m.tool["app"] = fgApp;
        m.fingerprint = ComputeFingerprint("fg", m.sourceHash, m.paramsCanonical, m.inputs, ToolInfo::FromJson(m.tool), m.sourceFormat).value;
        PassWriter wr(d / "passes" / "color_fg", m);
        for (int64_t f = 0; f < 3; ++f) wr.WriteFrame(f, MakePassImage(PassKind::ColorFg, 54, 36));
        wr.Finish();
        model.refreshPlan();
        CHECK(model.cardState("fg").state == QString::fromUtf8("пересчёт: камера DLSS-G — в пропорциях показа (у источника неквадратные пиксели)"));
    }
}

TEST_CASE("RecentPreviews makes a 96x40 frame and the size line of a clip and caches them", "[app][previews]") {
    App();
    const auto d = Dir("previews");
    RecentPreviews::SetCacheDir(Q(d / "cache"));
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    ClipSpec big;
    big.frames = 2;
    big.width = 96;
    big.height = 64;
    big.fpsNum = 48;
    const auto result = WriteClip(d / "result.mkv", big);
    const RecentPreviews::Preview p = RecentPreviews::Make(Q(clip));
    CHECK(p.meta == QString::fromUtf8("48×32 24 fps"));
    REQUIRE(!p.image.isNull());
    CHECK(p.image.width() == RecentPreviews::kWidth * RecentPreviews::kScale);
    CHECK(p.image.height() == RecentPreviews::kHeight * RecentPreviews::kScale);
    CHECK(std::filesystem::exists(std::filesystem::path(RecentPreviews::CacheFile(Q(clip), {}).toStdWString())));
    // the cached copy carries the same line
    const RecentPreviews::Preview again = RecentPreviews::Make(Q(clip));
    CHECK(again.meta == p.meta);
    CHECK(again.image.size() == p.image.size());
    // with a result: «→ …» and the result's frame
    const RecentPreviews::Preview both = RecentPreviews::Make(Q(clip), Q(result));
    CHECK(both.meta == QString::fromUtf8("48×32 24 fps → 96×64 48 fps"));
    CHECK(!both.image.isNull());
    // an unreadable file: no line, no image, nothing cached
    const RecentPreviews::Preview none = RecentPreviews::Make(Q(d / "nope.mp4"));
    CHECK(none.meta.isEmpty());
    CHECK(none.image.isNull());
    CHECK(!std::filesystem::exists(std::filesystem::path(RecentPreviews::CacheFile(Q(d / "nope.mp4"), {}).toStdWString())));
    // asynchronously: nothing at first, then previewReady on the caller's thread
    RecentPreviews previews;
    QSignalSpy ready(&previews, &RecentPreviews::previewReady);
    CHECK(!previews.get(Q(clip)).has_value());
    Pump([&] { return ready.count() > 0; }, 10000);
    REQUIRE(ready.count() == 1);
    REQUIRE(previews.get(Q(clip)).has_value());
    CHECK(previews.get(Q(clip))->meta == p.meta);
    CHECK(ready.count() == 1);  // a second get() is served from memory
}

// The start screen after the mockup «1 · Стартовый экран»: the recents on the right as cards — a 96×40 preview, «face —
// результат готов» and «1920×800 24 fps → 3840×1600 48 fps · вчера»; the size line and the frame arrive from a worker.
TEST_CASE("StartPage lays the recents out as cards with a preview, a state and a size line", "[app][start]") {
    App();
    QSettings().clear();
    const auto d = Dir("startpage");
    RecentPreviews::SetCacheDir(Q(d / "cache"));
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    WriteDepth(d / "passes" / "depth_raw", 2);
    Project p = Project::Create(clip, d / "passes");
    p.Save(d / "clip.dlssvid.json");  // next to the video: the video's card says «есть проект»
    AppModel model(true);
    dlssvid::StartPage page(model);  // qualified: <windows.h> has a GDI StartPage()
    CHECK(page.cardTitles().isEmpty());
    CHECK(page.readinessText().contains("WARP"));
    model.addRecent(Q(clip));
    model.addRecent(Q(d / "clip.dlssvid.json"));  // newest first
    REQUIRE(page.cardTitles().size() == 2);
    CHECK(page.cardTitles()[0] == QString::fromUtf8("clip — глубина посчитана"));
    CHECK(page.cardTitles()[1] == "clip");
    CHECK(page.cardMetas()[0].contains(QString::fromUtf8("1 из 6 стадий")));
    CHECK(page.cardMetas()[1].contains(QString::fromUtf8("есть проект")));
    // the third line is the file's path (native separators); the tooltip carries the title, the path and the state
    CHECK(page.cardPaths()[0] == QDir::toNativeSeparators(Q(d / "clip.dlssvid.json")));
    CHECK(page.cardPaths()[1] == QDir::toNativeSeparators(Q(clip)));
    // the previews arrive from the worker: the size line in front of the meta and the frame
    Pump([&] { return page.cardHasPreview(0) && page.cardHasPreview(1); }, 15000);
    CHECK(page.cardHasPreview(0));
    CHECK(page.cardHasPreview(1));
    CHECK(page.cardMetas()[0].startsWith(QString::fromUtf8("48×32 24 fps · 1 из 6 стадий · ")));
    CHECK(page.cardMetas()[1].startsWith(QString::fromUtf8("48×32 24 fps · есть проект · ")));
    // a click on a card asks the window to open that file; «очистить» empties the list
    QSignalSpy opened(&page, &dlssvid::StartPage::openPathRequested);
    std::vector<QFrame*> cards;
    for (QFrame* f : page.findChildren<QFrame*>())
        if (f->property("role").toString() == "recent") cards.push_back(f);
    REQUIRE(cards.size() == 2);
    QTest::mouseClick(cards[1], Qt::LeftButton);
    REQUIRE(opened.count() == 1);
    CHECK(opened[0][0].toString() == Q(clip));
    model.clearRecents();
    CHECK(page.cardTitles().isEmpty());
}

// TASK-0022: parameters scoped to a backend (`ParamSpec::backends`) are rows of the stage card only while that backend
// is chosen — the model of the TensorRT upscaler hides under DLSS and appears with «Нейросеть (TensorRT)».
TEST_CASE("StageCard shows backend-scoped parameters only for their backend", "[app][card]") {
    App();
    const auto d = Dir("card");
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    dlssvid::StageCard card(model, "upscale");
    auto* form = card.findChild<QFormLayout*>();
    REQUIRE(form);
    int modelRow = -1, backendRow = -1;
    for (int r = 0; r < form->rowCount(); ++r) {
        QLayoutItem* item = form->itemAt(r, QFormLayout::LabelRole);
        auto* label = item ? qobject_cast<QLabel*>(item->widget()) : nullptr;
        if (!label) continue;
        if (label->text() == QString::fromUtf8("Модель")) modelRow = r;
        if (label->text() == QString::fromUtf8("Метод")) backendRow = r;
    }
    REQUIRE(modelRow >= 0);
    REQUIRE(backendRow >= 0);
    card.refresh();
    CHECK(form->isRowVisible(backendRow));
    CHECK(!form->isRowVisible(modelRow));  // the project's backend is dlss
    model.setStageParam("upscale", "backend", "trt");
    card.refresh();
    CHECK(form->isRowVisible(modelRow));
    model.setStageParam("upscale", "backend", "nis");
    card.refresh();
    CHECK(!form->isRowVisible(modelRow));
}

// TASK-0045: the slider stored v x step - 3 x 0.1 = 0.30000000000000004, 14 x 0.1 = 1.4000000000000001: one visible value
// from the slider and from the JSON gave two fingerprints, and the plan read «Интенсивность 1.4 → 1.4».
TEST_CASE("StageCard stores a slider value rounded to its step", "[app][card][regression]") {
    App();
    const auto d = Dir("card_quantize");
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    dlssvid::StageCard card(model, "nr");
    card.refresh();
    QSlider* slider = nullptr;
    for (QSlider* s : card.findChildren<QSlider*>())
        if (s->accessibleName() == QString::fromUtf8("Интенсивность")) slider = s;
    REQUIRE(slider);
    REQUIRE(slider->maximum() == 40);  // step 0.05 (TASK-0046)
    for (const int ticks : {6, 14, 28}) {  // 6 x 0.05 = 0.30000000000000004
        slider->setValue(ticks);
        const dlssvid::StageEntry* e = model.stageEntry("nr");
        REQUIRE(e);
        const double v = e->params["intensity"].get<double>();
        const double want = ticks / 20.0;  // the nearest double to the decimal the form shows
        INFO(ticks << " ticks: " << nlohmann::json(v).dump());
        CHECK(v == want);
        CHECK(nlohmann::json(v).dump().size() <= 3);  // "0.3", "0.7", "1.4"
    }
}

// TASK-0046: the NR card shows every setting - the basic rows in groups, the rest in «Ещё настройки» (collapsed, saying
// what it hides), a row that cannot act disabled with a note, reset per row and for the card, changed values in accent.
TEST_CASE("StageCard NR: groups, the collapsed more block, conditions, reset and changed values", "[app][card][nr]") {
    App();
    const auto d = Dir("card_nr");
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    QSettings().remove("card/nr/more");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    dlssvid::StageCard card(model, "nr");
    card.refresh();
    auto labelOf = [&](const char* text) -> QLabel* {
        for (QLabel* l : card.findChildren<QLabel*>())
            if (l->text() == QString::fromUtf8(text)) return l;
        return nullptr;
    };
    // groups and rows
    for (const char* group : {"Модель", "Локальные", "Временная стабильность", "Маска", "Вход", "Разрешение модели"}) {
        INFO(group);
        REQUIRE(labelOf(group));
        CHECK(labelOf(group)->property("role").toString() == "group");
    }
    for (const char* row : {"Стиль", "Интенсивность", "Проходы", "Локальный тон", "Локальная структура", "Подавление мерцания", "Автомаска кожи", "Структура кожи"}) {
        INFO(row);
        REQUIRE(labelOf(row));
        CHECK(labelOf(row)->isVisibleTo(&card));
    }
    CHECK_FALSE(labelOf("Сила на коже (маски)")->isVisibleTo(&card));  // no face / skin mask among the inputs
    // «Ещё настройки»: collapsed, opens on a click, says what it hides
    QToolButton* more = nullptr;
    for (QToolButton* b : card.findChildren<QToolButton*>())
        if (b->property("role").toString() == "more") more = b;
    REQUIRE(more);
    CHECK_FALSE(labelOf("Экспозиция")->isVisibleTo(&card));
    model.setStageParam("nr", "exposure", 1.0);
    card.refresh();
    QLabel* summary = card.findChild<QLabel*>("moreSummary");
    REQUIRE(summary);
    // the summary sits beside the toggle, wrapped: a long one no longer widens the card (final review of TASK-0046)
    CHECK(summary->text().contains(QString::fromUtf8("изменено: экспозиция ") + QLocale().toString(1.0, 'f', 2) + " EV"));
    CHECK(more->toolTip().contains(QString::fromUtf8("экспозиция")));
    more->click();
    CHECK(labelOf("Экспозиция")->isVisibleTo(&card));
    CHECK(labelOf("Экспозиция")->property("role").toString() == "changed");
    CHECK_FALSE(labelOf("Предел отношения")->isVisibleTo(&card));  // only at another model scale
    // skin structure: disabled with a note until the automatic mask is on
    QLabel* note = labelOf("действует только с автомаской");
    REQUIRE(note);
    CHECK(note->isVisibleTo(&card));
    model.setStageParam("nr", "auto_mask", true);
    card.refresh();
    CHECK_FALSE(note->isVisibleTo(&card));
    // reset of one row: the key leaves the project
    model.setStageParam("nr", "local_tone", 1.5);
    card.refresh();
    CHECK(labelOf("Локальный тон")->property("role").toString() == "changed");
    QToolButton* reset = nullptr;
    for (QToolButton* b : card.findChildren<QToolButton*>())
        if (b->accessibleName() == QString::fromUtf8("Сбросить «Локальный тон»")) reset = b;
    REQUIRE(reset);
    CHECK(reset->isVisibleTo(&card));
    CHECK(reset->focusPolicy() & Qt::TabFocus);
    reset->click();
    CHECK_FALSE(model.stageEntry("nr")->params.contains("local_tone"));
    // the card: the form's keys go, the backend and the engineer keys stay
    model.setStageParam("nr", "format", "png");
    model.setStageParam("nr", "intensity", 1.4);
    card.refresh();
    QPushButton* resetCard = nullptr;
    for (QPushButton* b : card.findChildren<QPushButton*>())
        if (b->text() == QString::fromUtf8("Сбросить")) resetCard = b;
    REQUIRE(resetCard);
    resetCard->click();
    const nlohmann::json after = model.stageEntry("nr")->params;
    CHECK(after["backend"] == "ngx");
    CHECK(after["format"] == "png");
    CHECK_FALSE(after.contains("intensity"));
    CHECK_FALSE(after.contains("exposure"));
    CHECK_FALSE(after.contains("auto_mask"));
    // PR-9 (spec :761): the settings before the reset are in «Перед сбросом» - the card's keys, not the backend or the pass format
    const auto slot = PresetStore::Library().Slot(PresetSlot::BeforeReset, "nr");
    REQUIRE(slot);
    CHECK(slot->load.ok());
    CHECK(slot->load.preset.stages.at("nr").params["intensity"] == 1.4);
    CHECK_FALSE(slot->load.preset.stages.at("nr").params.contains("backend"));
    CHECK_FALSE(slot->load.preset.stages.at("nr").params.contains("format"));
    CHECK(slot->load.preset.name == "Перед сбросом · missing");
    QSettings().remove("card/nr/more");
}

// TASK-0046, review: a changed value whose row its condition hides is still in the fingerprint - named on «Ещё
// настройки», dropped by «Сбросить»; the aliases of the JSON (skin-structure, no_guides) are shown and reset as the
// keys; skin structure «как структура» shows the value it follows; the label's menu resets the row; the controls are
// named for screen readers.
TEST_CASE("StageCard NR: hidden changed values, folded aliases, the followed value, the label's menu", "[app][card][nr][regression]") {
    App();
    const auto d = Dir("card_nr_review");
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    QSettings().remove("card/nr/more");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    dlssvid::StageCard card(model, "nr");
    card.refresh();
    auto named = [&](auto* type, const char* name) {
        using T = std::remove_pointer_t<decltype(type)>;
        for (T* w : card.findChildren<T*>())
            if (w->accessibleName() == QString::fromUtf8(name)) return w;
        return static_cast<T*>(nullptr);
    };
    auto labelOf = [&](const char* text) -> QLabel* {
        for (QLabel* l : card.findChildren<QLabel*>())
            if (l->text() == QString::fromUtf8(text)) return l;
        return nullptr;
    };
    QToolButton* more = nullptr;
    for (QToolButton* b : card.findChildren<QToolButton*>())
        if (b->property("role").toString() == "more") more = b;
    QPushButton* resetCard = nullptr;
    for (QPushButton* b : card.findChildren<QPushButton*>())
        if (b->text() == QString::fromUtf8("Сбросить")) resetCard = b;
    REQUIRE(more);
    REQUIRE(resetCard);
    REQUIRE(named(static_cast<QComboBox*>(nullptr), "Стиль"));

    // the threshold changed, then the filter off: the row hides, the value stays in the run
    model.setStageParams("nr", {{"backend", "ngx"}, {"temporal", 0.3}, {"temporal_threshold", 0.2}});
    model.setStageParams("nr", {{"backend", "ngx"}, {"temporal_threshold", 0.2}});
    card.refresh();
    QLabel* summary = card.findChild<QLabel*>("moreSummary");
    REQUIRE(summary);
    CHECK(summary->text().contains(QString::fromUtf8("не действует: порог подавления мерцания ") + QLocale().toString(0.2, 'f', 2)));
    CHECK(resetCard->isVisibleTo(&card));  // before: hidden, the card had no way back
    resetCard->click();
    CHECK(model.stageEntry("nr")->params == nlohmann::json{{"backend", "ngx"}});

    // aliases from the engineer JSON
    model.setStageParams("nr", {{"backend", "ngx"}, {"auto-mask", true}, {"skin-structure", 0.5}, {"no_guides", true}});
    card.refresh();
    REQUIRE(named(static_cast<QCheckBox*>(nullptr), "Автомаска кожи"));
    CHECK(named(static_cast<QCheckBox*>(nullptr), "Автомаска кожи")->isChecked());
    CHECK_FALSE(named(static_cast<QCheckBox*>(nullptr), "Глубина и векторы")->isChecked());
    CHECK(labelOf("Автомаска кожи")->property("role").toString() == "changed");
    REQUIRE(named(static_cast<QCheckBox*>(nullptr), "Структура кожи: отдельно"));
    CHECK(named(static_cast<QCheckBox*>(nullptr), "Структура кожи: отдельно")->isChecked());
    CHECK(named(static_cast<QDoubleSpinBox*>(nullptr), "Структура кожи")->value() == Approx(0.5));
    resetCard->click();
    CHECK(model.stageEntry("nr")->params == nlohmann::json{{"backend", "ngx"}});  // before: the aliases stayed

    // «как структура»: the disabled number is the local structure it follows, not 0
    model.setStageParams("nr", {{"backend", "ngx"}, {"auto_mask", true}, {"local_structure", 0.7}});
    card.refresh();
    QDoubleSpinBox* skin = named(static_cast<QDoubleSpinBox*>(nullptr), "Структура кожи");
    REQUIRE(skin);
    CHECK_FALSE(skin->isEnabled());
    CHECK(skin->value() == Approx(0.7));
    named(static_cast<QCheckBox*>(nullptr), "Структура кожи: отдельно")->click();
    CHECK(model.stageEntry("nr")->params["skin_structure"] == 0.7);  // starts from what it followed

    // exposure keeps the 0.01 EV of the v1 migration
    model.setStageParam("nr", "exposure", 0.58);
    card.refresh();
    CHECK(named(static_cast<QDoubleSpinBox*>(nullptr), "Экспозиция")->value() == Approx(0.58));

    // a long summary wraps instead of widening the card
    const int narrow = card.minimumSizeHint().width();
    model.setStageParams("nr", {{"backend", "ngx"}, {"model_scale", 0.5}, {"tonemap", "aces"}, {"input_transfer", "pq"}, {"exposure", 0.5},
                                {"temporal_threshold", 0.2}, {"transfer", 0.8}, {"max_ratio", 6}});
    card.refresh();
    CHECK(card.minimumSizeHint().width() <= narrow);
    model.setStageParams("nr", {{"backend", "ngx"}});
    card.refresh();

    // a double click on a slider resets its row
    model.setStageParam("nr", "intensity", 1.4);
    card.refresh();
    QSlider* intensity = nullptr;
    for (QSlider* s : card.findChildren<QSlider*>())
        if (s->accessibleName() == QString::fromUtf8("Интенсивность")) intensity = s;
    REQUIRE(intensity);
    QMouseEvent dbl(QEvent::MouseButtonDblClick, QPointF(5, 5), QPointF(5, 5), Qt::LeftButton, Qt::LeftButton, Qt::NoModifier);
    QCoreApplication::sendEvent(intensity, &dbl);
    CHECK_FALSE(model.stageEntry("nr")->params.contains("intensity"));

    // the label's context menu resets the row
    model.setStageParam("nr", "local_tone", 1.5);
    card.refresh();
    QLabel* tone = labelOf("Локальный тон");
    REQUIRE(tone);
    REQUIRE(tone->actions().size() == 1);
    CHECK(tone->contextMenuPolicy() == Qt::ActionsContextMenu);
    CHECK(tone->actions()[0]->isEnabled());
    tone->actions()[0]->trigger();
    CHECK_FALSE(model.stageEntry("nr")->params.contains("local_tone"));
    card.refresh();
    CHECK_FALSE(tone->actions()[0]->isEnabled());
    QSettings().remove("card/nr/more");
}

// TASK-0046, review: ↺ of the backend erased the key only - the VDA model stayed under DA3 and the plan failed.
TEST_CASE("StageCard: the reset of the backend drops the old backend's model, as a switch in the list", "[app][card][regression]") {
    App();
    const auto d = Dir("card_backend_reset");
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setStageParams("depth", {{"backend", "vda"}, {"model", "metric-vda-large"}});
    dlssvid::StageCard card(model, "depth");
    card.refresh();
    QToolButton* reset = nullptr;
    for (QToolButton* b : card.findChildren<QToolButton*>())
        if (b->accessibleName() == QString::fromUtf8("Сбросить «Метод»")) reset = b;
    REQUIRE(reset);
    reset->click();
    const nlohmann::json p = model.stageEntry("depth")->params;
    CHECK_FALSE(p.contains("backend"));
    CHECK_FALSE(p.contains("model"));  // before: metric-vda-large under DA3

    // «Сбросить» shows for what it removes: not for the backend alone (it keeps it), and a DA3 model from the JSON stays
    QPushButton* resetCard = nullptr;
    for (QPushButton* b : card.findChildren<QPushButton*>())
        if (b->text() == QString::fromUtf8("Сбросить")) resetCard = b;
    REQUIRE(resetCard);
    model.setStageParams("depth", {{"backend", "vda"}});
    card.refresh();
    CHECK_FALSE(resetCard->isVisibleTo(&card));  // before: shown, and a click did nothing
    model.setStageParams("depth", {{"backend", "da3"}, {"model", "da3mono-large"}, {"stabilize", "none"}});
    card.refresh();
    CHECK(resetCard->isVisibleTo(&card));
    resetCard->click();
    CHECK(model.stageEntry("depth")->params == nlohmann::json{{"backend", "da3"}, {"model", "da3mono-large"}});
}

// TASK-0046 (D7): the versions panel named only the intensity, so two NR versions with another style looked the same.
TEST_CASE("Versions panel names the values other than the default, the basic ones first", "[app][versions][regression]") {
    const nlohmann::json p = {{"backend", "ngx"},      {"style", "cinematic"},       {"intensity", 1.0}, {"local_tone", 1.5},
                              {"auto_mask", true},     {"skin_structure", 0.5},      {"model_scale", 0.5}, {"temporal_threshold", 0.2},
                              {"guides", false},       {"format", "png"}};
    QString tip;
    const QString s = dlssvid::HumanStageParams("nr", p, &tip);
    INFO(s.toStdString());
    CHECK(s.startsWith(QString::fromUtf8("Стиль Кинематографичный (2) · Интенсивность 1 · Локальный тон 1.5")));
    CHECK(s.indexOf(QString::fromUtf8("Структура кожи")) < s.indexOf(QString::fromUtf8("Порог подавления мерцания")));  // basic before «Ещё»
    CHECK_FALSE(s.contains(QString::fromUtf8("Разрешение модели")));  // the 8th of nine values: cut off
    CHECK(s.endsWith(QString::fromUtf8("…")));  // nine values, six shown
    CHECK_FALSE(s.contains(QString::fromUtf8("Формат пасса")));
    CHECK(tip.contains("style = "));
    CHECK(tip.contains("format = "));
    CHECK(dlssvid::HumanStageParams("nr", {{"backend", "ngx"}, {"format", "png"}}).contains(QString::fromUtf8("Формат пасса")));  // engineer keys too
    CHECK(dlssvid::HumanStageParams("nr", {{"backend", "ngx"}}).isEmpty());
    // a DA3 model set in the JSON sets two depth versions apart too (final review)
    QString depthTip;
    CHECK(dlssvid::HumanStageParams("depth", {{"backend", "da3"}, {"model", "da3mono-large"}}, &depthTip).contains("da3mono-large"));
    CHECK(depthTip.contains("model = da3mono-large"));
}

// TASK-0039: the VDA models in the depth card - Small / Base / Large for vda and worker:vda, hidden for DA3; a switch to
// DA3 drops the VDA model from the project; an id the list does not name is shown as it is.
TEST_CASE("StageCard lists the VDA models for VDA only and a switch to DA3 drops the VDA model", "[app][card][models]") {
    App();
    const auto d = Dir("card_vda");
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    dlssvid::StageCard card(model, "depth");
    auto* form = card.findChild<QFormLayout*>();
    REQUIRE(form);
    int modelRow = -1, windowRow = -1;
    for (int r = 0; r < form->rowCount(); ++r) {
        QLayoutItem* item = form->itemAt(r, QFormLayout::LabelRole);
        auto* label = item ? qobject_cast<QLabel*>(item->widget()) : nullptr;
        if (!label) continue;
        if (label->text() == QString::fromUtf8("Модель")) modelRow = r;
        if (label->text() == QString::fromUtf8("Окно кадров VDA")) windowRow = r;
    }
    REQUIRE(modelRow >= 0);
    REQUIRE(windowRow >= 0);
    card.refresh();
    CHECK(!form->isRowVisible(modelRow));  // DA3 by default: no list
    CHECK(!form->isRowVisible(windowRow));
    model.setStageParam("depth", "backend", "vda");
    card.refresh();
    CHECK(form->isRowVisible(modelRow));
    CHECK(form->isRowVisible(windowRow));
    // the field of a row is a cell: the control, the note of a disabled row and ↺ (TASK-0046)
    auto* combo = form->itemAt(modelRow, QFormLayout::FieldRole)->widget()->findChild<QComboBox*>();
    REQUIRE(combo);
    REQUIRE(combo->count() == 3);
    CHECK(combo->itemData(0).toString().isEmpty());
    CHECK(combo->itemData(1).toString() == "metric-vda-base");
    CHECK(combo->itemData(2).toString() == "metric-vda-large");
    CHECK(combo->itemText(2).contains("CC-BY-NC-4.0"));
    CHECK(combo->currentIndex() == 0);  // Small, the default
    combo->setCurrentIndex(2);
    CHECK(model.stageEntry("depth")->params["model"] == "metric-vda-large");
    model.setStageParam("depth", "backend", "worker:vda");  // the same list: the model stays
    CHECK(model.stageEntry("depth")->params["model"] == "metric-vda-large");
    model.setStageParam("depth", "backend", "da3");
    card.refresh();
    CHECK(!model.stageEntry("depth")->params.contains("model"));  // before: DA3 with a VDA model, refused by the plan
    CHECK(!form->isRowVisible(modelRow));
    model.setStageParam("depth", "backend", "vda");
    model.setStageParam("depth", "model", "vda-small");  // a registry id from the JSON
    card.refresh();
    REQUIRE(combo->count() == 4);
    CHECK(combo->currentText().contains("vda-small"));
}

// TASK-0039: the plan's advice on the depth card - a non-commercial model is a warning, Small is none.
TEST_CASE("AppModel: the depth card warns about the licence of VDA Large", "[app][model][models]") {
    App();
    const auto d = Dir("card_vda_licence");
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    Project p = Project::Create(clip, d / "passes");
    const std::string models = (std::filesystem::path(DLSSVID_SOURCE_DIR) / "models").string();
    for (auto& st : p.stages) {
        st.enabled = st.name == "depth";
        if (st.name == "depth") st.params = {{"backend", "vda"}, {"model", "metric-vda-large"}, {"models_dir", models}};
    }
    p.Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.planError().isEmpty());
    CHECK(model.cardState("depth").warning.contains("CC-BY-NC-4.0"));
    CHECK(model.planBlocker().isEmpty());  // WARP: the memory is unknown, no VRAM error
    model.setStageParam("depth", "model", "");
    model.refreshPlan();
    CHECK(!model.cardState("depth").warning.contains("CC-BY-NC-4.0"));
}

// Audit fg-2 (TASK-0038): `process: fg failed - ...` from the runner (FG in its own process failed, the result was encoded
// without it) keeps the stage failed while the run finishes with a result - also when a progress update glued onto it.
TEST_CASE("ProcessingPanel: a stage the runner reports failed stays failed while the run finishes with a result", "[app][tasks][isolation]") {
    App();
    const auto d = Dir("stage_failed");
    TaskQueue queue;
    ProcessingPanel panel(queue);
    const std::vector<TaskQueue::StagePlan> plan{{"fg", "Генерация кадров ×2", 4.0, false}, {"encode", "Кодирование", 2.0, false}};
    // the runner's output as cmd scripts: whole lines, and a progress update without its newline glued to the log line
    auto script = [&](const char* name, const char* firstLine) {
        const auto path = d / name;
        std::ofstream(path) << "@echo off\r\n"
                            << firstLine << "\r\n"
                            << "echo [2026-10-12 10:00:00.000] [warning] process: fg failed - the fg process crashed\r\n"
                            << "echo encode: 4/4 frames\r\n";
        return QString::fromStdWString(path.wstring());
    };
    for (const QString& file : {script("lines.cmd", "echo fg: 1/4 frames"), script("glued.cmd", "<nul set /p \"=fg: 2/4 frames\"")}) {
        INFO(file.toStdString());
        const int id = queue.enqueue("Обработка", "cmd", {"/c", file}, plan);
        panel.watch(id, "clip.mp4 → clip_result.mkv");
        Pump([&] { return queue.finished(id); }, 20000);
        REQUIRE(queue.succeeded(id));
        const TaskQueue::Progress p = queue.progress(id);
        CHECK(p.failedStageTitles() == QStringList{"Генерация кадров ×2"});
        CHECK(p.stagesDone == 1);
        CHECK(p.fraction == 1.0);
        CHECK(panel.headline().startsWith("Готово за"));
        CHECK(panel.headline().contains("без стадии «Генерация кадров ×2»"));
        const QStringList lines = panel.stageLines();
        REQUIRE(lines.size() == 2);
        CHECK(lines[0].startsWith("Генерация кадров ×2 · ошибка"));  // before: done as soon as encode started
        CHECK(lines[1].startsWith("Кодирование · готово"));
        auto* showResult = panel.findChild<QPushButton*>("showResult");
        REQUIRE(showResult);
        CHECK(!showResult->isHidden());
    }
}

TEST_CASE("TaskQueue takes a failed stage only from the runner's line, not from any 'process: X failed' text", "[app][tasks][isolation][regression]") {
    App();
    const auto d = Dir("failed_line");
    TaskQueue queue;
    const std::vector<TaskQueue::StagePlan> plan{{"fg", "FG", 1.0, false}, {"encode", "Кодирование", 1.0, false}};
    // the warning Subprocess writes when the job object cannot be used contains "process: AssignProcessToJobObject failed"
    const auto path = d / "warn.cmd";
    std::ofstream(path) << "@echo off\r\n"
                        << "echo [2026-10-12 10:00:00.000] [warning] Subprocess: AssignProcessToJobObject failed (error 5); the child is not tied\r\n"
                        << "echo fg: 4/4 frames\r\n"
                        << "echo encode: 4/4 frames\r\n";
    const int id = queue.enqueue("Обработка", "cmd", {"/c", QString::fromStdWString(path.wstring())}, plan);
    Pump([&] { return queue.finished(id); }, 20000);
    REQUIRE(queue.succeeded(id));
    CHECK(queue.progress(id).failedStageTitles().isEmpty());  // before: a stage «AssignProcessToJobObject» failed
}

TEST_CASE("TaskQueue runs dlssvid process whose fg process crashes: fg failed, encode done, the task succeeded", "[app][tasks][process][isolation]") {
    App();
    const auto d = Dir("process_fg_crash");
    ClipSpec spec;
    spec.frames = 4;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    const auto out = d / "out.mkv";
    TaskQueue queue;
    QStringList output;
    QObject::connect(&queue, &TaskQueue::taskOutput, [&](int, const QString& line) { output << line; });
    const std::vector<TaskQueue::StagePlan> plan{{"depth", "Глубина", 1.0, false}, {"flow", "Векторы", 1.0, false}, {"upscale", "Апскейл", 1.0, false},
                                                  {"nr", "NR", 1.0, false},          {"fg", "FG", 1.0, false},      {"encode", "Кодирование", 1.0, false}};
    const QStringList args{"process", "-i", QString::fromStdWString(clip.wstring()), "-o", QString::fromStdWString(out.wstring()), "--passes",
                           QString::fromStdWString((d / "p").wstring()), "--warp", "--codec", "ffv1", "--disable-unavailable",
                           "--param", "depth.backend=stub", "--param", "flow.backend=stub", "--param", "upscale.backend=nis",
                           "--param", "nr.backend=stub", "--param", "fg.backend=blend", "--fg-crash-after", "1"};
    const int id = queue.enqueue("Обработка", DLSSVID_CLI_PATH, args, plan);
    Pump([&] { return queue.finished(id); }, 120000);
    REQUIRE(queue.finished(id));
    CHECK(queue.succeeded(id));  // before: the whole run died with 0xC0000005, no result
    const TaskQueue::Progress p = queue.progress(id);
    CHECK(p.failedStageTitles() == QStringList{"FG"});
    for (const auto& s : p.stages)
        if (s.name == "encode") CHECK(s.state == "done");
    CHECK(std::filesystem::exists(out));
    CHECK(DecodeAll(out).size() == 4);  // color_nr: 4 frames
    CHECK(std::any_of(output.begin(), output.end(), [](const QString& l) { return l.contains("process: fg failed"); }));
}

// ---- TASK-0071: NR / FG skipped as unavailable are said, not «готово» -------------------------------------------------------------

TEST_CASE("TaskQueue and the processing page: a stage the runner skipped as unavailable is shown skipped with its reason, the run done without it", "[app][tasks][regression]") {
    // TASK-0071: the GUI always passes --disable-unavailable - NR without a DLL went on as «готово», the page said nothing
    App();
    TaskQueue queue;
    ProcessingPanel panel(queue);
    const std::vector<TaskQueue::StagePlan> plan{{"upscale", "Апскейл ×2", 1.0, false}, {"nr", "Улучшение", 1.0, false}, {"fg", "Генерация кадров ×2", 1.0, false},
                                                  {"encode", "Кодирование", 1.0, false}};
    const QStringList lines{"/c", "echo", "upscale:", "3/3", "frames", "&", "echo", "[10:00:00.000]", "[warning]", "process:", "upscale", "fell", "back", "to", "nis",
                            "-", "dlss", "unavailable:", "no", "nvngx_dlss.dll", "&", "echo", "nr:", "3/3", "frames", "&", "echo", "[10:00:01.000]", "[warning]",
                            "process:", "nr", "disabled", "-", "nvngx_dlssnr.dll", "not", "found;", "the", "result", "is", "made", "without", "Neural", "Rendering",
                            "&", "echo", "fg:", "3/3", "frames", "&", "echo", "encode:", "3/3", "frames"};
    const int id = queue.enqueue("Обработка", "cmd", lines, plan);
    panel.watch(id, "a → b");
    Pump([&] { return queue.finished(id); }, 30000);
    REQUIRE(queue.succeeded(id));
    const TaskQueue::Progress p = queue.progress(id);
    CHECK(p.failedStageTitles().isEmpty());
    CHECK(p.missingStageTitles() == QStringList{"Улучшение"});
    for (const auto& s : p.stages) {
        INFO(s.name.toStdString());
        if (s.name == "nr") {
            CHECK(s.state == "disabled");
            CHECK(s.note == "nvngx_dlssnr.dll not found");
        } else if (s.name == "upscale") {
            CHECK(s.state == "done");
            CHECK(s.fellBack);
            CHECK(s.note == "dlss unavailable: no nvngx_dlss.dll");
        } else {
            CHECK(s.state == "done");  // a stage after the skipped one runs on: the line keeps it from being taken for «running»
        }
    }
    CHECK(p.stagesDone == 4);
    CHECK(panel.headline().startsWith(QString::fromUtf8("Готово за")));
    CHECK(panel.headline().contains(QString::fromUtf8("без стадии «Улучшение»")));
    const QStringList rows = panel.stageLines();
    REQUIRE(rows.size() == 4);
    CHECK(rows[0].startsWith(QString::fromUtf8("Апскейл ×2 · готово запасным способом")));
    CHECK(rows[1] == QString::fromUtf8("Улучшение · пропущена · —"));
    CHECK(rows[2].startsWith(QString::fromUtf8("Генерация кадров ×2 · готово")));
    CHECK(panel.note().contains(QString::fromUtf8("Стадия «Улучшение» пропущена: на этом компьютере она не запускается (nvngx_dlssnr.dll not found)")));
    CHECK(panel.note().contains(QString::fromUtf8("подробности в подсказке строки и в логе")));  // not the card: rife's has no line, the button is not always there
    CHECK(panel.note().contains(QString::fromUtf8("Стадия «Апскейл ×2» сделана запасным способом (NIS): dlss unavailable: no nvngx_dlss.dll")));
    CHECK(ProcessingPanel::EndSummary(p) == QString::fromUtf8("без стадии «Улучшение»"));
}

TEST_CASE("TaskQueue keeps the dashes of an option at the start of the runner's reason", "[app][tasks][regression]") {
    // review of TASK-0071: the separator trim ate "--" of "--multiplier 3 needs ..."
    App();
    TaskQueue queue;
    const int id = queue.enqueue("t", "cmd", {"/c", "echo", "[10:00:00.000]", "[warning]", "process:", "fg", "disabled", "-", "--multiplier", "3", "needs", "MFG;",
                                              "the", "result", "is", "made", "without", "frame", "generation"},
                                 {{"fg", "FG", 1.0, false}});
    Pump([&] { return queue.finished(id); }, 30000);
    REQUIRE(queue.succeeded(id));
    const TaskQueue::Progress p = queue.progress(id);
    REQUIRE(p.stages.size() == 1);
    CHECK(p.stages[0].state == "disabled");
    CHECK(p.stages[0].note == "--multiplier 3 needs MFG");
}

TEST_CASE("ProcessingPanel::EndSummary: what a run that ended ok is short of - the window keeps the page for it", "[app][tasks][regression]") {
    // review of TASK-0071: a run whose only trouble was an upscale that fell back left the page at once, «результат готов»
    TaskQueue::Progress p;
    TaskQueue::StageStatus up;
    up.name = "upscale";
    up.title = QString::fromUtf8("Апскейл ×2");
    up.state = "done";
    p.stages.push_back(up);
    CHECK(ProcessingPanel::EndSummary(p).isEmpty());
    p.stages[0].fellBack = true;
    CHECK(ProcessingPanel::EndSummary(p) == QString::fromUtf8("стадия «Апскейл ×2» — запасным способом"));
    TaskQueue::StageStatus nr;
    nr.name = "nr";
    nr.title = QString::fromUtf8("Улучшение");
    nr.state = "disabled";
    p.stages.push_back(nr);
    CHECK(ProcessingPanel::EndSummary(p) == QString::fromUtf8("без стадии «Улучшение»"));
    p.stages[1].state = "failed";
    CHECK(ProcessingPanel::EndSummary(p) == QString::fromUtf8("без стадии «Улучшение»"));
}

TEST_CASE("TaskQueue: a skipped NR whose earlier color_nr stays in the result is not shown done - the window keeps the page", "[app][tasks][regression]") {
    // review of TASK-0071: "process: nr could not run - ...; the earlier color_nr is used" matched nothing, the row read «готово»; then the
    // page's note said NR was made by NIS
    App();
    TaskQueue queue;
    ProcessingPanel panel(queue);
    const int id = queue.enqueue("t", "cmd",
                                 {"/c", "echo", "nr:", "3/3", "frames", "&", "echo", "[10:00:00.000]", "[warning]", "process:", "nr", "could", "not", "run", "-", "no",
                                  "feature;", "the", "earlier", "color_nr", "is", "used", "&", "echo", "encode:", "3/3", "frames"},
                                 {{"nr", QString::fromUtf8("Улучшение"), 1.0, false}, {"encode", QString::fromUtf8("Кодирование"), 1.0, false}});
    panel.watch(id, "a → b");
    Pump([&] { return queue.finished(id); }, 30000);
    REQUIRE(queue.succeeded(id));
    const TaskQueue::Progress p = queue.progress(id);
    REQUIRE(p.stages.size() == 2);
    CHECK(p.stages[0].fellBack);
    CHECK(p.stages[0].state == "done");
    CHECK(p.stages[0].note == "no feature");
    CHECK(ProcessingPanel::EndSummary(p) == QString::fromUtf8("стадия «Улучшение» — запасным способом"));
    CHECK(panel.note().contains(QString::fromUtf8("Стадия «Улучшение» на этом компьютере не запустилась (no feature) — в результате её прежний проход.")));
    CHECK_FALSE(panel.note().contains("NIS"));
}

TEST_CASE("TaskQueue: the kept NR's line ends the stage - a failure after it is not put on NR", "[app][tasks][regression]") {
    // review of TASK-0071: a kept NR prints no done line - it stayed «running», and the encode's failure before its first progress line
    // made it «ошибка»
    App();
    TaskQueue queue;
    const int id = queue.enqueue("t", "cmd",
                                 {"/c", "echo", "nr:", "3/3", "frames", "&", "echo", "[10:00:00.000]", "[warning]", "process:", "nr", "could", "not", "run", "-", "no",
                                  "feature;", "the", "earlier", "color_nr", "is", "used", "&", "echo", "[10:00:00.100]", "[error]", "encoder", "failed", "&", "exit", "1"},
                                 {{"nr", QString::fromUtf8("Улучшение"), 1.0, false}, {"encode", QString::fromUtf8("Кодирование"), 1.0, false}});
    Pump([&] { return queue.finished(id); }, 30000);
    REQUIRE(queue.finished(id));
    CHECK_FALSE(queue.succeeded(id));
    const TaskQueue::Progress p = queue.progress(id);
    REQUIRE(p.stages.size() == 2);
    CHECK(p.stages[0].state == "done");
    CHECK(p.stages[0].fellBack);
    CHECK(p.stages[1].state != "done");
}

TEST_CASE("TaskQueue reads the CLI's UTF-8 across reads: an em dash split between two of them stays whole", "[app][tasks][regression]") {
    // TASK-0071: each read was decoded on its own - a character cut by the pipe became three replacement characters
    App();
    TaskQueue queue;
    const QString script = R"($o=[Console]::OpenStandardOutput(); $e=[Text.Encoding]::UTF8;
$a=$e.GetBytes("nr: 3/3 frames`n[10:00:00.000] [warning] process: nr disabled "); $o.Write($a,0,$a.Length); $o.Write([byte[]](0xE2),0,1); $o.Flush();
Start-Sleep -Milliseconds 600;
$b=[byte[]](0x80,0x94)+$e.GetBytes(" no DLL; the result is made without Neural Rendering`n"); $o.Write($b,0,$b.Length); $o.Flush())";
    const int id = queue.enqueue("t", "powershell", {"-NoProfile", "-NonInteractive", "-Command", script}, {{"nr", "Улучшение", 1.0, false}});
    Pump([&] { return queue.finished(id); }, 30000);
    REQUIRE(queue.succeeded(id));
    const TaskQueue::Progress p = queue.progress(id);
    REQUIRE(p.stages.size() == 1);
    CHECK(p.stages[0].state == "disabled");
    CHECK(p.stages[0].note == "no DLL");
}

TEST_CASE("TaskQueue runs dlssvid process with NR, FG and DLSS on the software adapter: NR and FG skipped, the upscale fell back, the task succeeded", "[app][tasks][process][regression]") {
    // TASK-0071: the runner's own lines, end to end (the em dash of "disabled — " included)
    App();
    const auto d = Dir("process_unavailable");
    ClipSpec spec;
    spec.frames = 4;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    const auto out = d / "out.mkv";
    TaskQueue queue;
    QStringList output;
    QObject::connect(&queue, &TaskQueue::taskOutput, [&](int, const QString& line) { output << line; });
    const std::vector<TaskQueue::StagePlan> plan{{"depth", "Глубина", 1.0, false}, {"flow", "Векторы", 1.0, false}, {"upscale", "Апскейл", 1.0, false},
                                                  {"nr", "NR", 1.0, false},          {"fg", "FG", 1.0, false},      {"encode", "Кодирование", 1.0, false}};
    const QStringList args{"process", "-i", QString::fromStdWString(clip.wstring()), "-o", QString::fromStdWString(out.wstring()), "--passes",
                           QString::fromStdWString((d / "p").wstring()), "--warp", "--codec", "ffv1", "--disable-unavailable",
                           "--param", "depth.backend=stub", "--param", "flow.backend=stub", "--param", "upscale.backend=dlss",
                           "--param", "nr.backend=ngx", "--param", "fg.backend=dlssg"};
    const int id = queue.enqueue("Обработка", DLSSVID_CLI_PATH, args, plan);
    Pump([&] { return queue.finished(id); }, 120000);
    REQUIRE(queue.finished(id));
    INFO(output.join("\n").toStdString());
    CHECK(queue.succeeded(id));
    const TaskQueue::Progress p = queue.progress(id);
    CHECK(p.missingStageTitles() == QStringList({"NR", "FG"}));
    for (const auto& s : p.stages) {
        INFO(s.name.toStdString() + " " + s.state.toStdString() + " " + s.note.toStdString());
        if (s.name == "nr" || s.name == "fg") {
            CHECK(s.state == "disabled");
            CHECK_FALSE(s.note.isEmpty());
            CHECK_FALSE(s.note.startsWith(s.name + ":"));  // the runner drops the stage's own prefix
            // exactly the reason of the runner's line: its separator, its tail, the pipe's decoding (review of TASK-0071)
            CHECK(output.join("\n").contains(QString::fromUtf8("process: %1 disabled — ").arg(s.name) + s.note + "; the result is made"));
        }
        if (s.name == "upscale") CHECK(s.fellBack);
        if (s.name == "encode") CHECK(s.state == "done");
    }
    CHECK(DecodeAll(out).size() == 4);  // color_sr, as the GUI's run of the same project gives
}

TEST_CASE("StageAvailabilityFor: what the card says of NR and FG before the run - known without NGX, or the last check", "[app][availability]") {
    App();
    nlohmann::json nr = EffectiveStageParams("nr", {{"backend", "ngx"}});
    nlohmann::json fg = EffectiveStageParams("fg", {{"backend", "dlssg"}});
    AvailabilityFacts f;
    f.nvidia = true;
    f.driver = NvidiaDriverVersion{616, 92, true};
    f.nr = NrAvailability{true, ""};
    f.nrDll = f.nrForwarder = f.dlssgDll = true;
    // nothing known against: the check is offered
    StageAvailability a = StageAvailabilityFor("nr", true, nr, f, nullptr, false);
    CHECK(a.text == QString::fromUtf8("Работа на этой видеокарте не проверена"));
    CHECK(a.checkable);
    CHECK(a.tone == "none");
    // what makes the run skip the stage
    AvailabilityFacts w = f;
    w.software = true;
    CHECK(StageAvailabilityFor("nr", true, nr, w, nullptr, false).text == QString::fromUtf8("Нужна видеокарта NVIDIA RTX, сейчас программный адаптер — стадия будет пропущена"));
    CHECK_FALSE(StageAvailabilityFor("fg", true, fg, w, nullptr, false).checkable);
    AvailabilityFacts amd = f;
    amd.nvidia = false;
    CHECK(StageAvailabilityFor("fg", true, fg, amd, nullptr, false).text == QString::fromUtf8("Нужна видеокарта NVIDIA RTX — стадия будет пропущена"));
    AvailabilityFacts noDll = f;
    noDll.nr = NrAvailability{false, "copy nvngx_dlssnr.dll to bin/nvidia"};
    noDll.nrDll = false;
    a = StageAvailabilityFor("nr", true, nr, noDll, nullptr, false);
    CHECK(a.text == QString::fromUtf8("Нет nvngx_dlssnr.dll — стадия будет пропущена"));
    CHECK(a.tone == "danger");
    CHECK(a.tip == "copy nvngx_dlssnr.dll to bin/nvidia");
    CHECK_FALSE(a.checkable);
    noDll.nrDll = true;
    noDll.nrForwarder = false;
    CHECK(StageAvailabilityFor("nr", true, nr, noDll, nullptr, false).text == QString::fromUtf8("Нет переходника nvngx.dll_dlssvid.dll — стадия будет пропущена"));
    AvailabilityFacts old = f;
    old.driver = NvidiaDriverVersion{610, 12, true};
    CHECK(StageAvailabilityFor("nr", true, nr, old, nullptr, false).text == QString::fromUtf8("Драйвер 610.12, нужен 616.56 или новее — стадия будет пропущена"));
    CHECK(StageAvailabilityFor("fg", true, fg, old, nullptr, false).checkable);  // FG has no fixed minimum: NGX says
    old.driver = NvidiaDriverVersion{};  // unreadable: the run warns and goes on
    CHECK(StageAvailabilityFor("nr", true, nr, old, nullptr, false).checkable);
    AvailabilityFacts noSdk = f;  // review of TASK-0071: a build without the DLSS SDK skips FG whatever the files
    noSdk.fg = FgAvailability{false, "built without the DLSS SDK"};
    a = StageAvailabilityFor("fg", true, fg, noSdk, nullptr, false);
    CHECK(a.text == QString::fromUtf8("Frame Generation не собран в этой версии — стадия будет пропущена"));
    CHECK_FALSE(a.checkable);
    // review of TASK-0071: without the SDK the DLLs are not copied either - the build is the reason, not a missing DLL
    noSdk.ngxBuilt = false;
    noSdk.dlssgDll = false;
    noSdk.nrDll = false;
    noSdk.nr = NrAvailability{false, "built without the DLSS SDK (NGX headers)"};
    a = StageAvailabilityFor("fg", true, fg, noSdk, nullptr, false);
    CHECK(a.text == QString::fromUtf8("Frame Generation не собран в этой версии — стадия будет пропущена"));
    CHECK(a.tip == "built without the DLSS SDK");
    a = StageAvailabilityFor("nr", true, nr, noSdk, nullptr, false);
    CHECK(a.text == QString::fromUtf8("Neural Rendering не собран в этой версии — стадия будет пропущена"));
    CHECK(a.tip == "built without the DLSS SDK (NGX headers)");
    CHECK_FALSE(a.checkable);
    // a backend that is not a string is no NGX stage: no line, no throw (review of TASK-0071: the card's refresh threw)
    CHECK_FALSE(StageNeedsNgx("nr", {{"backend", nullptr}}));
    CHECK_FALSE(StageNeedsNgx("fg", {{"backend", 1}}));
    CHECK(StageAvailabilityFor("nr", true, {{"backend", nullptr}}, noSdk, nullptr, false).text.isEmpty());
    AvailabilityFacts noFg = f;
    noFg.dlssgDll = false;
    noFg.dlssgInstruction = "copy nvngx_dlssg.dll";
    a = StageAvailabilityFor("fg", true, fg, noFg, nullptr, false);
    CHECK(a.text == QString::fromUtf8("Нет nvngx_dlssg.dll — стадия будет пропущена"));
    CHECK(a.tip == "copy nvngx_dlssg.dll");
    // a check's answer, and one running
    StageCheck good{true, {}, "RTX 4070 Ti SUPER · драйвер 616.92", "14:02"};
    a = StageAvailabilityFor("nr", true, nr, f, &good, false);
    CHECK(a.text == QString::fromUtf8("Работает на этой видеокарте · проверено 14:02"));
    CHECK(a.tone == "ok");
    CHECK(a.tip == good.gpu);
    // a pass the plan reuses is in the result anyway: only a recompute would be skipped (review of TASK-0071)
    a = StageAvailabilityFor("nr", true, nr, noDll, nullptr, false, true);
    CHECK(a.text == QString::fromUtf8("Нет переходника nvngx.dll_dlssvid.dll — пересчитать здесь не получится"));
    CHECK(a.tone == "warn");
    StageCheck bad{false, "--multiplier 3 needs Multi Frame Generation (RTX 50)", {}, "14:03"};
    a = StageAvailabilityFor("fg", true, fg, f, &bad, false);
    CHECK(a.text == QString::fromUtf8("Проверка не прошла — стадия будет пропущена"));
    CHECK(a.tone == "danger");
    CHECK(a.tip == bad.hint);
    CHECK(a.checkable);  // again, after a fix
    a = StageAvailabilityFor("fg", true, fg, f, &bad, false, true);
    CHECK(a.text == QString::fromUtf8("Проверка не прошла — пересчитать здесь не получится"));
    CHECK(a.tone == "warn");
    a = StageAvailabilityFor("nr", true, nr, f, &good, true);
    CHECK(a.text == QString::fromUtf8("Проверка…"));
    CHECK(a.checking);
    // no line: the stage off, another backend, NR at intensity 0 (no model then)
    CHECK(StageAvailabilityFor("nr", false, nr, noDll, nullptr, false).text.isEmpty());
    CHECK(StageAvailabilityFor("nr", true, EffectiveStageParams("nr", {{"backend", "stub"}}), noDll, nullptr, false).text.isEmpty());
    CHECK(StageAvailabilityFor("nr", true, EffectiveStageParams("nr", {{"backend", "ngx"}, {"intensity", 0.0}}), noDll, nullptr, false).text.isEmpty());
    CHECK(StageAvailabilityFor("fg", true, EffectiveStageParams("fg", {{"backend", "blend"}}), noFg, nullptr, false).text.isEmpty());
    CHECK(StageAvailabilityFor("upscale", true, EffectiveStageParams("upscale", {}), noFg, nullptr, false).text.isEmpty());
}

TEST_CASE("StageCard: NR and FG on the software adapter say the run will skip them; no check button then", "[app][availability]") {
    App();
    const auto d = Dir("availability_card");
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    AppModel model(true);
    model.openVideo(Q(WriteClip(d / "clip.mkv", spec)));
    model.setStageEnabled("nr", true);
    model.setStageParam("nr", "backend", "ngx");
    model.setStageEnabled("fg", true);
    model.setStageParam("fg", "backend", "dlssg");
    const StageAvailability a = model.availability("nr");
    CHECK(a.text == QString::fromUtf8("Нужна видеокарта NVIDIA RTX, сейчас программный адаптер — стадия будет пропущена"));
    CHECK_FALSE(a.checkable);
    model.checkStage("nr");  // nothing to check: no process
    CHECK_FALSE(model.checkRunning());
    StageCard card(model, "nr");
    card.refresh();
    auto* label = card.findChild<QLabel*>("availability");
    auto* button = card.findChild<QPushButton*>("checkStage");
    REQUIRE(label);
    REQUIRE(button);
    CHECK(label->text() == a.text);
    CHECK(button->isHidden());
    model.setStageParam("nr", "backend", "stub");
    card.refresh();
    CHECK(label->isHidden());  // the stub runs anywhere
    CHECK(model.availability("upscale").text.isEmpty());
}

TEST_CASE("AppModel::checkArgs: the check runs the run's NR settings without the keys the schema lacks, at the model's frame of the run", "[app][availability][regression]") {
    // review of TASK-0071: `nr --params-file` refuses a key `process` passes over (nr.preset of an older project) - the check failed for a
    // stage that runs; the check size was not in the answer's key
    App();
    const auto d = Dir("availability_args");
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    AppModel model(true);
    model.openVideo(Q(WriteClip(d / "clip.mkv", spec)));
    model.setStageEnabled("nr", true);
    model.setStageParams("nr", {{"backend", "ngx"}, {"preset", "natural"}, {"model_scale", 0.5}});
    model.setStageEnabled("upscale", true);
    model.setStageParams("upscale", {{"backend", "nis"}, {"scale", 2.0}, {"target_width", 192}});  // the target, not the scale: 192x128
    model.setStageEnabled("fg", true);
    model.setStageParams("fg", {{"backend", "dlssg"}, {"multiplier", 3}});
    model.refreshPlan();
    REQUIRE(model.outcome().width > 0);
    const nlohmann::json params = model.checkParams("nr");
    CHECK_FALSE(params.contains("preset"));
    CHECK(params.value("backend", std::string()) == "ngx");
    QStringList nr = model.checkArgs("nr", "P.json", "J.json");
    CHECK(nr.mid(0, 4) == QStringList({"nr", "--check", "--backend", "ngx"}));
    CHECK(nr.contains("--params-file"));
    CHECK(nr[nr.indexOf("--params-file") + 1] == "P.json");
    CHECK(nr[nr.indexOf("--json") + 1] == "J.json");
    REQUIRE(nr.contains("--check-size"));
    CHECK(model.outcome().width == 192);  // the frame UpscaleStage makes (review of TASK-0071: source x scale was 96)
    const auto [w, h] = NrWorkSize(192, 128, 0.5);
    REQUIRE(w != 192);
    CHECK(nr[nr.indexOf("--check-size") + 1] == QString("%1x%2").arg(w).arg(h));
    CHECK(nr.contains("--warp"));  // the adapter the GUI runs on
    const QStringList fg = model.checkArgs("fg", "P.json", "J.json");
    CHECK(fg[fg.indexOf("--multiplier") + 1] == "3");
    CHECK_FALSE(fg.contains("--params-file"));
    // review of TASK-0071: a malformed value of a hand-edited project or the JSON field threw at every refresh of the card
    model.setStageParams("fg", {{"backend", "dlssg"}, {"multiplier", "three"}});
    const QStringList fg2 = model.checkArgs("fg", "P.json", "J.json");
    CHECK(fg2[fg2.indexOf("--multiplier") + 1] == "2");
    model.setStageParams("nr", {{"backend", "ngx"}, {"model_scale", "half"}});
    QStringList nr2;
    CHECK_NOTHROW(nr2 = model.checkArgs("nr", "P.json", "J.json"));
    if (model.outcome().width) {  // the model's frame: scale 1
        REQUIRE(nr2.contains("--check-size"));
        CHECK(nr2[nr2.indexOf("--check-size") + 1] == QString("%1x%2").arg(model.outcome().width).arg(model.outcome().height));
    }
    CHECK_NOTHROW(model.availability("nr"));
    model.setStageParams("nr", {{"backend", nullptr}});
    CHECK(model.availability("nr").text.isEmpty());
}

TEST_CASE("AppModel::checkStage runs nr --check with the project's settings and says what it found", "[app][availability][gpu]") {
    // TASK-0071: one feature on the GPU, as `dlssvid nr --check` - the default check, not a stress probe
    App();
    if (FindNrDll().empty()) SKIP("no nvngx_dlssnr.dll here");
    const auto d = Dir("availability_check");
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    AppModel model(false);
    model.openVideo(Q(WriteClip(d / "clip.mkv", spec)));
    model.setStageEnabled("upscale", true);
    model.setStageParam("upscale", "scale", 2.0);
    model.setStageEnabled("nr", true);
    model.setStageParam("nr", "backend", "ngx");
    model.refreshPlan();  // the outcome: NR's frame for --check-size
    const StageAvailability before = model.availability("nr");
    if (!before.checkable) SKIP("NR cannot run here: " + before.text.toStdString());
    // «Проверить» waits for the GPU's work: off while a task or a preview runs (only the button keeps a check from starting then) and
    // while a check runs (review of TASK-0071)
    StageCard card(model, "nr");
    bool gpuBusy = false;
    card.setBusyCheck([&] { return gpuBusy; });
    card.refresh();
    auto* checkButton = card.findChild<QPushButton*>("checkStage");
    REQUIRE(checkButton);
    CHECK(checkButton->isEnabled());
    gpuBusy = true;
    card.refreshBusy();
    CHECK_FALSE(checkButton->isEnabled());
    gpuBusy = false;
    card.refreshBusy();
    CHECK(checkButton->isEnabled());
    QSignalSpy changed(&model, &AppModel::availabilityChanged);
    model.checkStage("nr");
    REQUIRE(model.checkRunning());
    CHECK(model.availability("nr").text == QString::fromUtf8("Проверка…"));
    CHECK_FALSE(checkButton->isEnabled());
    model.checkStage("fg");  // one at a time
    Pump([&] { return !model.checkRunning(); }, 120000);
    REQUIRE_FALSE(model.checkRunning());
    CHECK(changed.count() >= 2);
    const StageAvailability after = model.availability("nr");
    INFO(after.text.toStdString() + " | " + after.tip.toStdString());
    CHECK((after.tone == "ok" || after.tone == "danger"));  // what this GPU and DLL give; a patched DLL on RTX 20/30/40, or none
    CHECK(after.text != before.text);
    // the CLI's own answer to the same command: the card says what it says (review of TASK-0071: a wrong command passed as «danger»)
    const auto params = d / "params.json";
    std::ofstream(params, std::ios::binary) << model.checkParams("nr").dump(2);
    const auto json = d / "check.json";
    std::vector<std::string> cmd{DLSSVID_CLI_PATH};
    for (const QString& a : model.checkArgs("nr", Q(params), Q(json))) cmd.push_back(a.toStdString());
    std::string out;
    Subprocess::Run(cmd, &out);
    REQUIRE(std::filesystem::exists(json));  // a completed check writes its report
    const nlohmann::json report = nlohmann::json::parse(std::ifstream(json));
    CHECK((after.tone == "ok") == report.value("ok", false));
    // another frame for NR (the upscale's scale): the answer was of the old size
    const std::string answered = model.availability("nr").text.toStdString();
    model.setStageParam("upscale", "scale", 3.0);
    model.refreshPlan();
    CHECK(model.availability("nr").text == before.text);
    model.setStageParam("upscale", "scale", 2.0);
    model.refreshPlan();
    CHECK(model.availability("nr").text.toStdString() == answered);  // the same again: the answer stands
    // another setting: the answer was of the old ones
    model.setStageParam("nr", "passes", 2);
    CHECK(model.availability("nr").text == before.text);
    // a CLI that does not start ends the check as failed - not «Проверка…» for good (review of TASK-0071)
    model.setCheckProgramForTests(Q(d / "no_such_dlssvid.exe"));
    model.checkStage("nr");
    Pump([&] { return !model.checkRunning(); }, 30000);
    REQUIRE_FALSE(model.checkRunning());
    const StageAvailability broken = model.availability("nr");
    CHECK(broken.text == QString::fromUtf8("Проверка не прошла — стадия будет пропущена"));
    CHECK(broken.tip.contains(QString::fromUtf8("dlssvid не запускается")));
    model.setCheckProgramForTests({});
    // a task queued on the GPU stops a running check: nothing is stored of it
    model.setStageParam("nr", "passes", 3);
    TaskQueue queue;
    ProjectTasks tasks(model, queue);
    model.checkStage("nr");
    REQUIRE(model.checkRunning());
    QPointer<QProcess> killed;
    for (QProcess* p : model.findChildren<QProcess*>())
        if (p->state() != QProcess::NotRunning && p->arguments().contains("--check")) killed = p;
    REQUIRE(killed);
    bool ended = false;
    QProcess::ExitStatus endedAs = QProcess::NormalExit;
    QObject::connect(killed, &QProcess::finished, [&](int, QProcess::ExitStatus s) {
        ended = true;
        endedAs = s;
    });
    const int task = queue.enqueue("t", "cmd", {"/c", "exit", "0"});
    CHECK_FALSE(model.checkRunning());
    Pump([&] { return queue.finished(task) && ended; }, 30000);
    CHECK(endedAs == QProcess::CrashExit);  // killed: the feature is off the GPU before the task (review of TASK-0071)
    QCoreApplication::processEvents();
    CHECK(model.availability("nr").text == before.text);  // its end came and stored nothing
    // a preview started on the GPU stops it too (ProjectTasks: previewStarted; review of TASK-0071 - only the task's half was tested)
    model.setStageParam("nr", "passes", 4);  // other settings: nothing stored for them
    model.checkStage("nr");
    REQUIRE(model.checkRunning());
    QPointer<QProcess> killedByPreview;
    for (QProcess* p : model.findChildren<QProcess*>())
        if (p->state() != QProcess::NotRunning && p->arguments().contains("--check")) killedByPreview = p;
    REQUIRE(killedByPreview);
    bool previewEnded = false;
    QProcess::ExitStatus previewEndedAs = QProcess::NormalExit;
    QObject::connect(killedByPreview, &QProcess::finished, [&](int, QProcess::ExitStatus s) {
        previewEnded = true;
        previewEndedAs = s;
    });
    QSignalSpy previews(&queue, &TaskQueue::previewStarted);
    const int preview = queue.enqueue("p", "cmd", {"/c", "exit", "0"}, {}, TaskQueue::Lane::Preview);
    Pump([&] { return previews.count() > 0; }, 30000);
    REQUIRE(previews.count() > 0);
    CHECK_FALSE(model.checkRunning());
    Pump([&] { return queue.finished(preview) && previewEnded; }, 30000);
    CHECK(previewEndedAs == QProcess::CrashExit);
    QCoreApplication::processEvents();
    CHECK(model.availability("nr").text == QString::fromUtf8("Работа на этой видеокарте не проверена"));
}

// Audit play-fg-rate (TASK-0038): playback is paced by a clock at the exact rational rate. Before, a QTimer of
// floor(1000 / fps) ms advanced a frame per tick: 48 fps played at 50 Hz, 24 fps at 24.39 Hz.
TEST_CASE("PlaybackClock paces frames at the exact rational rate: 48 fps is 48 Hz, not 50; 24 fps steps 1/24 s (regression: timer interval truncated to whole ms)",
          "[app][playback][regression]") {
    auto shownInOneSecond = [](Rational rate, const std::vector<int64_t>& stepsMs) {
        PlaybackClock clock;
        clock.Start(0, 0.0, rate);
        int shown = 0;
        size_t i = 0;
        // up to 1 s plus the longest step: the frame due at exactly 1 s is shown by the first tick at or after it
        for (int64_t now = 0; now <= 1'007'000'000;) {
            if (clock.Decide(now, true) == PlaybackClock::Action::Show) {
                ++shown;
                clock.Advance(now);
            }
            now += stepsMs[i++ % stepsMs.size()] * 1'000'000;
        }
        return shown;
    };
    for (const std::vector<int64_t>& steps : {std::vector<int64_t>{1}, std::vector<int64_t>{1, 3, 7}}) {
        CHECK(shownInOneSecond({48, 1}, steps) == 48);
        CHECK(shownInOneSecond({24, 1}, steps) == 24);
        CHECK(shownInOneSecond({50, 1}, steps) == 50);  // the test tells 48 from 50
    }
    PlaybackClock clock;
    clock.Start(0, 0.0, {48, 1});
    for (int k = 0; k < 5; ++k) {
        CHECK(clock.NextTime() == Catch::Approx((k + 1) / 48.0));
        clock.Advance(clock.DueNs());
    }
    clock.Start(0, 1.0 / 24.0 + 0.004, {48, 1});  // between two frames of the grid: snapped, the next is the following one
    CHECK(clock.NextTime() == Catch::Approx(3.0 / 48.0));
    PlaybackClock ntsc;
    ntsc.Start(0, 0.0, {24000, 1001});
    for (int k = 0; k < 1001; ++k) ntsc.Advance(ntsc.DueNs());
    CHECK(std::llabs(ntsc.DueNs() - std::llround(1002.0 * 1e9 * 1001 / 24000)) <= 1);  // no drift over 1001 frames
}

TEST_CASE("PlaybackClock waits for a slow decode, skips after the stall limit and restarts the count instead of racing", "[app][playback]") {
    PlaybackClock c;
    c.Start(0, 0.0, {48, 1});
    const int64_t period = c.PeriodNs();
    const int64_t due = c.DueNs();
    CHECK(due == period);
    CHECK(c.Decide(due - 1, true) == PlaybackClock::Action::Wait);
    CHECK(c.Decide(due, false) == PlaybackClock::Action::Wait);
    CHECK(c.Decide(due + PlaybackClock::kStallNs - 1, false) == PlaybackClock::Action::Wait);
    CHECK(c.Decide(due + PlaybackClock::kStallNs, false) == PlaybackClock::Action::Skip);
    CHECK(c.Decide(due, true) == PlaybackClock::Action::Show);
    c.Advance(due + 15'000'000);  // late by less than a period: the grid stays
    CHECK(c.DueNs() == std::llround(2e9 / 48));
    const int64_t now = c.DueNs() + 50'000'000;  // late by more than a period: count from now
    c.Advance(now);
    CHECK(c.DueNs() == now + period);
    c.Restart(now + 1, 1.5);  // a jump while playing
    CHECK(c.NextTime() == Catch::Approx(1.5 + 1.0 / 48.0));
    CHECK(c.WakeNs(0) == c.DueNs());
    CHECK(c.WakeNs(c.DueNs() + 5) == c.DueNs() + 5 + PlaybackClock::kPollNs);

    // a loop back to the start on time keeps the grid; one a period late counts from now
    PlaybackClock loop;
    loop.Start(0, 0.0, {48, 1});
    for (int k = 0; k < 4; ++k) loop.Advance(loop.DueNs());
    const int64_t loopDue = loop.DueNs();
    loop.Restart(loopDue + 5'000'000, 0.0);
    CHECK(loop.DueNs() == loopDue + loop.PeriodNs());  // the next frame on the old grid, not 5 ms late
    CHECK(loop.NextTime() == Catch::Approx(1.0 / 48.0));
    const int64_t late = loop.DueNs() + 2 * loop.PeriodNs();
    loop.Restart(late, 0.0);
    CHECK(loop.DueNs() == late + loop.PeriodNs());
}

TEST_CASE("AppModel plays at the real rate of the fastest shown source and shows every frame (regression: 20 ms timer made 48 fps play at 50 Hz)",
          "[app][model][gpu][regression]") {
    App();
    for (const int fps : {48, 24}) {
        INFO(fps << " fps");
        const auto d = Dir(fps == 48 ? "rate48" : "rate24");
        WritePassFps(d / "passes" / (fps == 48 ? "color_fg" : "color_sr"), fps == 48 ? PassKind::ColorFg : PassKind::ColorSr, 49, fps);
        Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
        AppModel model(true);
        model.openProject(Q(d / "proj.dlssvid.json"));
        model.setSingleSource(fps == 48 ? "color_fg" : "color_sr");
        model.setTime(0.0);
        model.store().WaitForCurrent();
        std::vector<int64_t> visited;
        QObject::connect(&model, &AppModel::timeChanged, [&] { visited.push_back(model.baseFrame()); });
        QElapsedTimer played;
        played.start();
        model.setPlaying(true);
        Pump([&] { return !model.playing(); }, 6000);
        const double seconds = static_cast<double>(played.nsecsElapsed()) / 1e9;
        std::vector<int64_t> all(48);
        for (int i = 0; i < 48; ++i) all[static_cast<size_t>(i)] = i + 1;
        CHECK(visited == all);                 // every frame shown, none skipped
        CHECK(seconds >= 49.0 / fps - 0.005);  // never faster than real time (the old timer: 49 x 20 ms = 0.98 s at 48 fps);
                                               // no upper bound: a loaded CI machine may only make it slower
    }
}

// Deterministic counterpart (audit play-fg-rate): the playback timer driven by hand against a fake clock - one second of
// the clock shows exactly as many frames as the source's rate, at the source's steps.
TEST_CASE("AppModel paces playback by its clock: 48 frames of a 48 fps source in one second, 50 at 50 fps (regression: whole-ms timer)",
          "[app][model][gpu][regression]") {
    App();
    for (const int fps : {48, 50}) {
        INFO(fps << " fps");
        const auto d = Dir(fps == 48 ? "clock48" : "clock50");
        WritePassFps(d / "passes" / "color_fg", PassKind::ColorFg, 80, fps);
        Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
        AppModel model(true);
        model.openProject(Q(d / "proj.dlssvid.json"));
        model.setSingleSource("color_fg");
        for (int k = 0; k <= 60; ++k) {  // every frame of the second resident: the clock alone decides
            model.setTime(static_cast<double>(k) / fps);
            model.store().WaitForCurrent();
        }
        model.setTime(0.0);
        model.store().WaitForCurrent();
        int64_t fake = 0;
        model.setPlaybackClock([&] { return fake; });
        std::vector<double> times;
        const auto conn = QObject::connect(&model, &AppModel::timeChanged, [&](double t) { times.push_back(t); });
        model.setPlaying(true);
        for (fake = 0; fake <= 1'000'000'000; fake += 1'000'000) model.playbackTick();
        model.setPlaying(false);
        QObject::disconnect(conn);
        REQUIRE(times.size() == static_cast<size_t>(fps));  // the old timer: 1000 / floor(1000 / 48) = 50 frames a second
        for (size_t k = 0; k < times.size(); ++k) CHECK(times[k] == Catch::Approx(static_cast<double>(k + 1) / fps));
    }
}

// Review of TASK-0038 (play-2): a time set without setTime while playing (a project opened during playback restores its
// saved time) restarts the clock from there instead of jumping back to where the clock was.
TEST_CASE("AppModel playback goes on from a time changed behind its back", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("clock_bypass");
    WritePassFps(d / "passes" / "color_fg", PassKind::ColorFg, 80, 48);
    Project::Create(d / "missing.mp4", d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setSingleSource("color_fg");
    for (int k = 0; k <= 70; ++k) {
        model.setTime(static_cast<double>(k) / 48);
        model.store().WaitForCurrent();
    }
    model.setTime(0.0);
    int64_t fake = 0;
    model.setPlaybackClock([&] { return fake; });
    model.setPlaying(true);
    for (fake = 0; fake <= 100'000'000; fake += 1'000'000) model.playbackTick();  // ~4 frames
    REQUIRE(model.time() < 0.2);
    model.state().time = 1.0;  // as reloadSources does with a project's saved time
    for (int i = 0; i < 40; ++i, fake += 1'000'000) model.playbackTick();
    model.setPlaying(false);
    CHECK(model.time() > 1.0);  // before: back to ~0.1 s, where the clock was
    CHECK(model.time() < 1.1);
}

// TASK-0040: the scrubbing proxy of a long-GOP source is built in the background by `dlssvid proxy` after the project
// opens and taken by the store when it is done; closing the project stops a build; a scrub jump is timed until its
// frames are on the GPU.
TEST_CASE("AppModel builds the scrubbing proxy in the background and the store takes it", "[app][model][proxy]") {
    App();
    const auto d = Dir("proxy_bg");
    ClipSpec spec;
    spec.frames = 40;
    spec.width = 96;
    spec.height = 64;
    spec.gop = 40;  // one keyframe: a proxy is needed
    const auto clip = WriteClip(d / "clip.mkv", spec);
    Project::Create(clip, d / "passes").Save(d / "proj.dlssvid.json");
    QSettings().setValue("view/autoProxy", true);
    AppModel model(true);
    QSignalSpy proxies(&model, &AppModel::proxiesChanged);
    model.openProject(Q(d / "proj.dlssvid.json"));
    CHECK((model.proxyBuilding() || model.proxyState("source") == "ready"));
    Pump([&] { return !model.proxyBuilding(); }, 60000);
    CHECK(model.proxyState("source") == "ready");
    CHECK(ValidProxy(clip, d / "passes", "source"));
    CHECK(proxies.count() >= 1);
    // the jumps are served by it and timed
    for (const double t : {1.2, 0.3, 1.5}) {
        model.setTime(t);
        Pump([&] { return model.framesReadyAt(model.time()) && model.store().Update() == false; }, 10000);
        model.notifyFramesUpdated();
    }
    CHECK(model.store().Stats("source").proxyLoads > 0);
    CHECK(!model.scrubLatencies().empty());
    // a reload with a valid proxy starts nothing; closing stops a build in progress
    RemoveProxy(d / "passes", "source");
    model.reloadSources();
    CHECK(model.proxyBuilding());
    model.closeProject();
    CHECK_FALSE(model.proxyBuilding());
    QSettings().setValue("view/autoProxy", false);
    AppModel off(true);
    off.openProject(Q(d / "proj.dlssvid.json"));
    CHECK_FALSE(off.proxyBuilding());  // turned off in «Вид»
    QSettings().remove("view/autoProxy");
}

// Screenshots of the NR card for an MR (docs/ux-guidelines.md: «до/после» at 100 % and 150 %). Hidden, run by hand:
//   set DLSSVID_SHOTS_DIR=<folder> & set QT_SCALE_FACTOR=1.5 & dlssvid_app_tests "[.shots]"
// The card is laid out off screen (WA_DontShowOnScreen) and grabbed; the desktop is not touched.
TEST_CASE("StageCard NR screenshots for a merge request", "[.shots]") {
    App();
    const QString out = qEnvironmentVariable("DLSSVID_SHOTS_DIR");
    if (out.isEmpty()) SKIP("DLSSVID_SHOTS_DIR is not set");
    dlssvid::ApplyTheme(App());
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 48;
    spec.height = 32;
    const auto d = Dir("card_shots");
    Project p = Project::Create(WriteClip(d / "clip.mkv", spec), d / "passes");
    p.Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    const QString scale = QString::number(qEnvironmentVariable("QT_SCALE_FACTOR", "1").toDouble() * 100);
    auto shot = [&](const char* name, bool more) {
        QSettings().setValue("card/nr/more", more);
        dlssvid::StageCard card(model, "nr");
        card.setAttribute(Qt::WA_DontShowOnScreen);
        card.setFixedWidth(880);  // the project panel is at least 900 px wide (ProjectPanel), minus its margins
        card.show();
        card.refresh();
        card.adjustSize();
        QApplication::processEvents();
        const QString file = out + "/" + name + "_" + scale + ".png";
        REQUIRE(card.grab().save(file));
        std::printf("saved %s\n", file.toStdString().c_str());
    };
    shot("nr_default", false);
    {  // PR-9: the open preset menu
        model.setStageParam("nr", "intensity", 0.8);
        model.saveStagePreset("nr", QString::fromUtf8("Мягкий портрет"), {}, true);
        model.setStageParam("nr", "intensity", 1.0);
        dlssvid::StageCard card(model, "nr");
        card.refresh();
        PresetMenu* menu = card.presetMenu();
        menu->setAttribute(Qt::WA_DontShowOnScreen);
        emit menu->aboutToShow();
        menu->adjustSize();
        const QString file = out + "/nr_preset_menu_" + scale + ".png";
        REQUIRE(menu->grab().save(file));
        std::printf("saved %s\n", file.toStdString().c_str());
    }
    model.setStageParam("nr", "intensity", 1.4);
    model.setStageParam("nr", "local_tone", 1.5);
    model.setStageParam("nr", "exposure", 1.0);
    model.refreshPlan();
    shot("nr_changed", false);
    shot("nr_more", true);
    {  // PR-8: the row «Маска управления» with a mask loaded: the automatic mask off with its note
        QSignalSpy done(&model, &AppModel::controlMaskFinished);
        model.setStageParam("nr", "auto_mask", true);
        model.importControlMask(MaskPng(d / "portrait_mask.png", 48, 32, true));
        REQUIRE(done.wait(20000));
        shot("nr_control_mask", false);
    }
    QSettings().remove("card/nr/more");
}


// PR-8: the row «Маска управления» of the NR card loads the mask through the dialog on the model's thread; with it the automatic mask
// and «Структура кожи» are off with their notes; «Показать» puts it on the viewport; «Убрать» asks, moves it into the history.
TEST_CASE("StageCard NR control mask row: load through the dialog, status, auto mask and skin structure disabled with notes, Show selects the source, Remove asks, retires and clears; a cancelled Remove keeps it", "[app][card][nr][mask]") {
    App();
    MaskCard m("card_mask");
    REQUIRE(m.row());
    CHECK(m.label("Маска управления"));
    CHECK(m.row()->status()->text() == QString::fromUtf8("Не загружена"));
    CHECK(m.row()->loadButton()->isEnabled());
    CHECK(m.row()->loadButton()->text() == QString::fromUtf8("Загрузить…"));
    CHECK_FALSE(m.row()->showButton()->isVisibleTo(m.card.get()));
    CHECK_FALSE(m.label("выключена: её заменяет маска управления"));
    m.dialogs.open.clear();  // a cancelled dialog: nothing happens
    m.row()->loadButton()->click();
    CHECK_FALSE(m.model->controlMaskBusy());

    REQUIRE(m.load(MaskPng(m.dir / "mask.png", 16, 8, true)));
    CHECK(m.model->controlMask().status == AppModel::ControlMaskState::Status::Ready);
    CHECK(m.row()->status()->text() == QString::fromUtf8("Активна · RGB · 16×8\nmask.png"));
    CHECK(m.row()->status()->toolTip().contains("sha256:"));
    CHECK(m.row()->loadButton()->text() == QString::fromUtf8("Заменить…"));
    CHECK(m.row()->showButton()->isVisibleTo(m.card.get()));
    CHECK(m.row()->removeButton()->isVisibleTo(m.card.get()));
    QLabel* autoNote = m.label("выключена: её заменяет маска управления");  // the automatic mask: off, said why
    REQUIRE(autoNote);
    CHECK(autoNote->isVisibleTo(m.card.get()));
    REQUIRE(m.label("не действует при маске управления"));
    CHECK(m.label("не действует при маске управления")->isVisibleTo(m.card.get()));
    CHECK(m.model->sourceNames().contains("mask_control"));

    m.row()->showButton()->click();
    const auto needed = m.model->neededSources();
    CHECK(std::find(needed.begin(), needed.end(), "mask_control") != needed.end());

    m.dialogs.answer = false;  // «Убрать», cancelled: the mask stays
    m.row()->removeButton()->click();
    CHECK(m.dialogs.confirms == 1);
    CHECK(m.dialogs.texts.last().contains(QString::fromUtf8("уйдёт в историю версий")));
    CHECK(ReadControlMaskInfo(m.dir / "passes" / "mask_control"));
    m.dialogs.answer = true;
    m.row()->removeButton()->click();
    CHECK(!std::filesystem::exists(m.dir / "passes" / "mask_control"));
    CHECK(ListPassVersions(m.dir / "passes", "mask_control").size() == 1);  // in the history: «Вернуть» brings it back
    CHECK(m.row()->status()->text() == QString::fromUtf8("Не загружена"));
    CHECK_FALSE(autoNote->isVisibleTo(m.card.get()));
}

// PR-8: nothing can swap the mask under a run or take its folder in the middle of an import - the row, «Обработать», the folder of
// passes and «Вернуть» / «Удалить» / gc of the versions panel wait; a reload meanwhile keeps the mask off the viewport.
TEST_CASE("StageCard NR control mask row: buttons off while a task runs or an import is in progress; Process waits for the import; Use, Remove and gc in the versions panel are off meanwhile and a reload keeps the mask out of the viewport and Importing; the note at intensity 0; an unreadable folder offers Remove, a folder without a loadable manifest is deleted", "[app][card][mask]") {
    App();
    MaskCard m("card_mask_busy");
    bool taskRuns = false;
    m.card->setBusyCheck([&] { return taskRuns; });
    REQUIRE(m.load(MaskPng(m.dir / "a.png", 16, 8, false)));
    QPushButton* runAlone = nullptr;
    for (QPushButton* b : m.card->findChildren<QPushButton*>())
        if (b->text() == QString::fromUtf8("Запустить отдельно")) runAlone = b;
    REQUIRE(runAlone);
    taskRuns = true;  // a task of the queue
    m.card->refresh();
    CHECK(runAlone->isEnabled());  // a standalone run queues behind the task, as before PR-8
    CHECK_FALSE(m.row()->loadButton()->isEnabled());
    CHECK_FALSE(m.row()->removeButton()->isEnabled());
    CHECK_FALSE(m.row()->showButton()->isEnabled());
    CHECK(m.row()->loadButton()->toolTip() == QString::fromUtf8("Недоступно во время обработки или превью улучшения"));
    taskRuns = false;
    m.card->refresh();
    REQUIRE(m.row()->loadButton()->isEnabled());

    // an import held at its last step (after the previous mask went to the history)
    TaskQueue queue;
    ProjectPanel panel(*m.model, queue);
    std::atomic<bool> release{false}, reached{false};
    ControlMaskHooksForTests().beforePlace = [&](const std::filesystem::path&) {
        reached = true;
        while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    };
    QSignalSpy done(m.model.get(), &AppModel::controlMaskFinished);
    m.dialogs.open = MaskPng(m.dir / "b.png", 16, 8, true);
    m.row()->loadButton()->click();
    Pump([&] { return reached.load(); }, 20000);
    REQUIRE(reached);
    CHECK(m.model->controlMaskBusy());
    m.card->refresh();
    CHECK(m.row()->status()->text() == QString::fromUtf8("Загружается…\nb.png"));
    CHECK_FALSE(m.row()->loadButton()->isEnabled());
    CHECK_FALSE(runAlone->isEnabled());  // the import is writing the folder NR would read
    panel.refresh();
    QPushButton* process = nullptr;
    QPushButton* gc = nullptr;
    for (QPushButton* b : panel.findChildren<QPushButton*>()) {
        if (b->text().startsWith(QString::fromUtf8("Обработать"))) process = b;
        if (b->toolTip() == QString::fromUtf8("Недоступно во время обработки, превью или загрузки маски") && b->text() != QString::fromUtf8("Вернуть") &&
            b->text() != QString::fromUtf8("Удалить"))
            gc = b;
    }
    REQUIRE(process);
    CHECK_FALSE(process->isEnabled());
    CHECK(gc);  // the gc button says why it waits (the history holds a.png)
    if (gc) CHECK_FALSE(gc->isEnabled());
    int versionButtons = 0;
    for (QPushButton* b : panel.findChildren<QPushButton*>())
        if (b->text() == QString::fromUtf8("Вернуть") || b->text() == QString::fromUtf8("Удалить")) {
            ++versionButtons;
            CHECK_FALSE(b->isEnabled());
        }
    CHECK(versionButtons >= 2);
    // review of PR-8: Ctrl+Return (processAll) waits for the import as the button does
    for (QShortcut* s : panel.findChildren<QShortcut*>())
        if (s->key() == QKeySequence("Ctrl+Return")) emit s->activated();
    CHECK_FALSE(queue.busy());
    m.model->reloadSources();  // another caller's reload meanwhile
    CHECK_FALSE(m.model->sourceNames().contains("mask_control"));
    for (const QString& s : m.model->sourceNames()) CHECK_FALSE(s.startsWith("mask_control@"));
    CHECK(m.model->controlMask().status == AppModel::ControlMaskState::Status::Importing);
    release = true;
    REQUIRE(done.wait(20000));
    ControlMaskHooksForTests().beforePlace = nullptr;
    CHECK(done.last().at(0).toBool());
    CHECK(m.model->controlMask().status == AppModel::ControlMaskState::Status::Ready);
    CHECK(m.model->sourceNames().contains("mask_control"));
    m.card->refresh();
    CHECK(runAlone->isEnabled());

    // intensity 0: loaded, not acting; the automatic mask is free again (no input)
    m.model->setStageParam("nr", "intensity", 0.0);
    m.card->refresh();
    CHECK(m.row()->status()->text() == QString::fromUtf8("Загружена · RGB · 16×8\nb.png"));
    CHECK(m.row()->note()->text() == QString::fromUtf8("не действует при интенсивности 0: модель не вызывается"));
    CHECK_FALSE(m.label("выключена: её заменяет маска управления"));  // the row is enabled again: no note
    m.model->setStageParam("nr", "intensity", 1.0);

    // unreadable (not static): «Убрать» offered, «Показать» not
    const auto cur = m.dir / "passes" / "mask_control";
    Manifest man = Manifest::Load(cur);
    man.stageParams["static"] = false;
    man.Save(cur);
    m.model->reloadSources();
    m.card->refresh();
    CHECK(m.row()->status()->text() == QString::fromUtf8("Не читается\nне статичная маска"));
    CHECK(m.row()->status()->property("role").toString() == "warn");
    CHECK(m.row()->removeButton()->isVisibleTo(m.card.get()));
    CHECK_FALSE(m.row()->showButton()->isVisibleTo(m.card.get()));
    m.dialogs.answer = false;  // the dialog names the mask from its manifest (review of PR-8: «Маска «» …»)
    m.row()->removeButton()->click();
    CHECK(m.dialogs.texts.last().contains(QString::fromUtf8("Маска «b.png» уйдёт в историю версий")));
    // a folder without a loadable manifest: deleted, not kept in the history as _broken
    { std::ofstream(cur / Manifest::kFileName) << "{ broken"; }
    m.model->reloadSources();
    m.card->refresh();
    CHECK(m.row()->status()->text() == QString::fromUtf8("Не читается\nпапка повреждена"));
    m.dialogs.answer = true;
    const int confirms = m.dialogs.confirms;
    const size_t history = ListPassVersions(m.dir / "passes", "mask_control").size();
    m.row()->removeButton()->click();
    CHECK(m.dialogs.confirms == confirms + 1);
    CHECK(m.dialogs.texts.last().contains(QString::fromUtf8("повреждена и будет удалена")));
    CHECK(!std::filesystem::exists(cur));
    CHECK(ListPassVersions(m.dir / "passes", "mask_control").size() == history);
}

// Review of PR-8: an import that ends after another project was opened re-reads the mask of the project open now - not «Загружается…» for
// good, and that project's mask back on the viewport.
TEST_CASE("ControlMaskRow: a task that started while the file dialog or the confirmation was open stops the import and the removal", "[app][card][mask][regression]") {
    App();
    MaskCard m("card_mask_dialog_busy");
    bool taskRuns = false;
    m.card->setBusyCheck([&] { return taskRuns; });
    REQUIRE(m.load(MaskPng(m.dir / "a.png", 16, 8, false)));
    const QString fingerprint = m.model->controlMask().fingerprint;
    const QString next = MaskPng(m.dir / "b.png", 16, 8, true);
    PresetDialogs d = m.dialogs.Make();
    d.openFile = [&](QWidget*, const QString&, const QString&, const QString&) {
        taskRuns = true;  // a preview started while the dialog was open
        return next;
    };
    d.confirm = [&](QWidget*, const QString&, const QString&, const QString&) {
        taskRuns = true;
        return true;
    };
    m.card->setDialogs(d);
    m.row()->loadButton()->click();
    CHECK_FALSE(m.model->controlMaskBusy());  // no import
    CHECK(m.model->controlMask().fingerprint == fingerprint);
    CHECK(m.dialogs.warnings == 1);
    CHECK_FALSE(m.row()->loadButton()->isEnabled());
    taskRuns = false;
    m.card->refresh();
    REQUIRE(m.row()->removeButton()->isEnabled());
    m.row()->removeButton()->click();
    CHECK(m.model->controlMask().status == AppModel::ControlMaskState::Status::Ready);  // not removed
    CHECK(m.dialogs.warnings == 2);
}

TEST_CASE("AppModel: a mask import that ends after another project was opened shows the mask of the open project", "[app][mask][regression]") {
    App();
    MaskCard a("card_mask_switch_a");
    MaskCard b("card_mask_switch_b");
    REQUIRE(b.load(MaskPng(b.dir / "b_mask.png", 16, 8, true)));  // project B has a mask of its own
    std::atomic<bool> release{false}, reached{false};
    ControlMaskHooksForTests().beforePlace = [&](const std::filesystem::path&) {
        reached = true;
        while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    };
    QSignalSpy done(a.model.get(), &AppModel::controlMaskFinished);
    a.dialogs.open = MaskPng(a.dir / "a_mask.png", 16, 8, false);
    a.row()->loadButton()->click();
    Pump([&] { return reached.load(); }, 20000);
    REQUIRE(reached);
    a.model->openProject(Q(b.dir / "proj.dlssvid.json"));  // another project while the import runs
    release = true;
    REQUIRE(done.wait(20000));
    ControlMaskHooksForTests().beforePlace = nullptr;
    CHECK(a.model->controlMask().status == AppModel::ControlMaskState::Status::Ready);
    CHECK(a.model->controlMask().file == QString::fromUtf8("b_mask.png"));
    CHECK(a.model->sourceNames().contains("mask_control"));
    CHECK(ReadControlMaskInfo(a.dir / "passes" / "mask_control"));  // the import itself finished into project A
}

// Review of PR-8: the end of an import was shown against whichever project was open at its end - «эта маска уже загружена» under another
// project's mask, a failure read as being about that project's mask.
TEST_CASE("ControlMaskRow: an import that ends after another project was opened shows no note there, and its failure names the earlier project", "[app][mask][regression]") {
    App();
    MaskCard a("card_mask_note_a");
    MaskCard b("card_mask_note_b");
    const QString file = MaskPng(a.dir / "a_mask.png", 16, 8, false);
    REQUIRE(a.load(file));
    REQUIRE(b.load(MaskPng(b.dir / "b_mask.png", 16, 8, true)));
    // the same file into A again (Unchanged); B is open before its end is delivered: the end is queued to this thread
    QSignalSpy done(a.model.get(), &AppModel::controlMaskFinished);
    a.dialogs.open = file;
    a.row()->loadButton()->click();
    a.model->openProject(Q(b.dir / "proj.dlssvid.json"));
    REQUIRE(done.wait(20000));
    CHECK(done.last().at(0).toBool());
    CHECK_FALSE(done.last().at(1).toBool());  // Unchanged
    CHECK(a.model->controlMask().file == QString::fromUtf8("b_mask.png"));
    CHECK_FALSE(a.row()->note()->text().contains(QString::fromUtf8("эта маска уже загружена")));
    // a failure into A ending while B is open: said, of the project opened before
    { std::ofstream(a.dir / "text.png") << "not an image"; }
    a.model->openProject(Q(a.dir / "proj.dlssvid.json"));
    const int warnings = a.dialogs.warnings;
    a.dialogs.open = Q(a.dir / "text.png");
    a.row()->loadButton()->click();
    a.model->openProject(Q(b.dir / "proj.dlssvid.json"));
    REQUIRE(done.wait(20000));
    CHECK_FALSE(done.last().at(0).toBool());
    CHECK(a.dialogs.warnings == warnings + 1);
    CHECK(a.dialogs.texts.last().startsWith(QString::fromUtf8("Маска для проекта, открытого раньше, не загружена: Формат не поддерживается")));
    CHECK(a.model->controlMask().file == QString::fromUtf8("b_mask.png"));
}

// PR-8: one function behind the card and the CLI - one fingerprint for one file
TEST_CASE("The control mask from the card has the fingerprint ImportControlMask gives for the same file", "[app][mask]") {
    App();
    MaskCard m("card_mask_fp");
    const QString file = MaskPng(m.dir / "mask.png", 20, 10, true);
    REQUIRE(m.load(file));
    const std::string fp = Manifest::Load(m.dir / "passes" / "mask_control").fingerprint;
    CHECK(ImportControlMask(std::filesystem::path(file.toStdWString()), m.dir / "other").mask.fingerprint == fp);
    CHECK(m.model->controlMask().fingerprint == QString::fromStdString(ShortFingerprint(fp)));
    // the same file again: nothing written, said in the note
    REQUIRE(m.load(file));
    CHECK(m.row()->note()->text().contains(QString::fromUtf8("эта маска уже загружена")));
    CHECK(Manifest::Load(m.dir / "passes" / "mask_control").fingerprint == fp);
    // review of PR-8: the note is about that mask - gone with the project (and with another version or project)
    m.model->closeProject();
    CHECK_FALSE(m.row()->note()->text().contains(QString::fromUtf8("эта маска уже загружена")));
    m.model->openProject(Q(m.dir / "proj.dlssvid.json"));
    CHECK(m.model->controlMask().status == AppModel::ControlMaskState::Status::Ready);
    CHECK_FALSE(m.row()->note()->text().contains(QString::fromUtf8("эта маска уже загружена")));
}

TEST_CASE("A failed control mask import shows the Russian text of its kind and keeps the previous mask", "[app][card][mask]") {
    App();
    MaskCard m("card_mask_fail");
    REQUIRE(m.load(MaskPng(m.dir / "mask.png", 16, 8, false)));
    const std::string fp = Manifest::Load(m.dir / "passes" / "mask_control").fingerprint;
    { std::ofstream(m.dir / "text.png") << "not an image"; }
    CHECK_FALSE(m.load(Q(m.dir / "text.png")));
    CHECK(m.dialogs.warnings == 1);
    CHECK(m.dialogs.texts.last() == QString::fromUtf8("Формат не поддерживается. Подходят PNG, TIFF и EXR."));
    CHECK(Manifest::Load(m.dir / "passes" / "mask_control").fingerprint == fp);  // the previous mask in place
    CHECK(m.model->controlMask().status == AppModel::ControlMaskState::Status::Ready);
    CHECK(m.model->sourceNames().contains("mask_control"));  // back on the viewport
    // the other kinds' texts
    using K = ControlMaskIssue::Kind;
    CHECK(ControlMaskIssueText({K::TooLarge, "", 20000, 100}) == QString::fromUtf8("Изображение 20000×100 слишком большое: сторона — не больше 16384 точек, всего — не больше 67 Мп."));
    CHECK(ControlMaskIssueText({K::Busy, "", 0, 0}).contains(QString::fromUtf8("другой импорт")));
    CHECK(ControlMaskIssueText({K::Locked, "", 0, 0}).contains(QString::fromUtf8("Прежняя маска осталась на месте")));
    CHECK(ControlMaskIssueText({K::Channels, "the EXR has no R, G, B, Y or a single channel (u, v)", 0, 0}).contains("(u, v)"));
    CHECK(ControlMaskIssueText({K::NoRoot, "", 0, 0}).startsWith(QString::fromUtf8("Сначала откройте видео")));
    CHECK(ControlMaskIssueText({K::Tiff, "", 0, 0}).contains(QString::fromUtf8("больше 4 каналов")));
    ControlMaskIssue noAccess{K::Unreadable, "cannot open mask.png"};  // review of PR-8: held, no access - not «повреждён»
    noAccess.noAccess = true;
    CHECK(ControlMaskIssueText(noAccess) == QString::fromUtf8("Файл не открывается: его держит другая программа или к нему нет доступа."));
    CHECK(ControlMaskIssueText({K::Unreadable, "libpng: IDAT: CRC error", 0, 0}) == QString::fromUtf8("Файл не читается: он повреждён или это не изображение."));
    // the versions panel's line of a hand-made manifest: values of another type left out, no exception
    CHECK(HumanControlMaskParams({{"source_name", nullptr}, {"grayscale", 1}, {"source_size", {16, 8}}}) == QString::fromUtf8("16×8 · RGB"));
    CHECK(HumanControlMaskParams({{"source_name", "m.png"}, {"grayscale", true}}) == QString::fromUtf8("m.png · серая"));
    CHECK(ControlMaskWhyText("frame not readable: cannot open for hashing") == QString::fromUtf8("файл не открывается (занят?)"));
    CHECK(ControlMaskWhyText("unreadable: x") == QString::fromUtf8("манифест не читается"));
}

TEST_CASE("Source names, the static label and the versions panel name the control mask by file, size and kind", "[app][versions][mask]") {
    App();
    MaskCard m("card_mask_names");
    REQUIRE(m.load(MaskPng(m.dir / "first.png", 16, 8, true)));
    REQUIRE(m.load(MaskPng(m.dir / "second.png", 16, 8, false)));  // the first goes to the history
    CHECK(HumanSourceName("mask_control") == QString::fromUtf8("Маска управления"));
    CHECK(HumanSourceName("mask_control@20261027-120000_ab12cd34").startsWith(QString::fromUtf8("Маска управления · ")));
    const ViewportSource* src = m.model->store().FindSource("mask_control");
    REQUIRE(src);
    CHECK(src->isStatic);
    CHECK(SourceTooltip(*src).contains(QString::fromUtf8("статичная маска: один кадр на всё время")));
    TaskQueue queue;
    ProjectPanel panel(*m.model, queue);
    panel.refresh();
    QStringList texts;
    for (QLabel* l : panel.findChildren<QLabel*>()) texts << l->text();
    CHECK(texts.contains(QString::fromUtf8("second.png · 16×8 · серая")));
    CHECK(texts.contains(QString::fromUtf8("first.png · 16×8 · RGB")));
    CHECK(texts.contains(QString::fromUtf8("Маска управления")));
}

// PR-8: the mask is a pass, not a key - the card's reset, its presets and the pipeline presets neither drop nor hold it
TEST_CASE("Card reset, card presets and pipeline presets keep the control mask; a saved preset holds no mask", "[app][presets][mask]") {
    App();
    ClearPresets();
    MaskCard m("card_mask_presets");
    REQUIRE(m.load(MaskPng(m.dir / "mask.png", 16, 8, true)));
    const std::string fp = Manifest::Load(m.dir / "passes" / "mask_control").fingerprint;
    m.model->setStageParam("nr", "intensity", 1.4);
    const auto saved = m.model->saveStagePreset("nr", QString::fromUtf8("С маской"));
    REQUIRE(saved.ok);
    const std::string text = [&] {  // closed at once: ClearPresets removes the folder
        std::ifstream in(std::filesystem::path(saved.file.toStdWString()));
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }();
    CHECK(text.find("mask_control") == std::string::npos);
    CHECK(text.find("mask.png") == std::string::npos);
    REQUIRE(m.model->resetStageCard("nr").ok);
    CHECK(ReadControlMaskInfo(m.dir / "passes" / "mask_control")->fingerprint == fp);
    REQUIRE(m.model->applyStagePreset("nr", saved.file).ok);
    CHECK(ReadControlMaskInfo(m.dir / "passes" / "mask_control")->fingerprint == fp);
    const auto pipeline = m.model->savePipelinePreset(QString::fromUtf8("Всё с маской"));
    REQUIRE(pipeline.ok);
    m.model->setStageParam("nr", "intensity", 0.6);
    REQUIRE(m.model->applyPipelinePreset(pipeline.file).ok);
    CHECK(ReadControlMaskInfo(m.dir / "passes" / "mask_control")->fingerprint == fp);
    CHECK(m.model->controlMask().status == AppModel::ControlMaskState::Status::Ready);
    ClearPresets();
}

// PR-13: the card «Склейки» says what the list is and what a threshold costs (no decoding over the stored scores, «станет N (было M)»),
// the stages that read it say what the cuts do to them; its chips show a cut on the source's time; off, the list on disk still acts.
TEST_CASE("AppModel: the card of the scene list, its chips and the lines of the stages that read the list", "[app][model][scenes][gpu]") {
    App();
    const auto d = Dir("scenes");
    const uint32_t w = 48, h = 32;
    ClipSpec spec;
    spec.frames = 6;
    spec.width = w;
    spec.height = h;
    const auto clip = WriteClipWith(d / "clip.mkv", spec, [&](int64_t i) {  // a hard cut at frame 3
        CpuFrame f = SyntheticFrame(i, w, h);
        uint8_t* y = f.Plane(0);
        for (uint32_t r = 0; r < h; ++r)
            for (uint32_t c = 0; c < w; ++c) y[r * w + c] = static_cast<uint8_t>(i < 3 ? 40 + c + 4 * i : 220 - c);
        return f;
    });
    Project p = Project::Create(clip, d / "passes");
    for (auto& st : p.stages) {
        if (st.name == "depth" || st.name == "flow" || st.name == "nr") st.params["backend"] = "stub";
        if (st.name == "upscale") st.params["backend"] = "nis";
        if (st.name == "fg") st.params["backend"] = "blend";
    }
    p.resultVideo = d / "result.mkv";
    p.codec = "ffv1";
    p.Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.planError().isEmpty());
    REQUIRE(model.plan().stages.front().name == "scenes");
    // before the first analysis
    CHECK(model.cardState("scenes").state == QString::fromUtf8("будет посчитано"));
    CHECK(model.cardState("scenes").sub.contains(QString::fromUtf8("один проход декодирования исходника")));
    CHECK(model.cardState("flow").scenes == QString::fromUtf8("склейки найдутся перед этой стадией"));
    CHECK(model.cardState("upscale").scenes.isEmpty());  // nis keeps no history
    QWidget host;
    dlssvid::SceneCutsView view(model, &host);
    CHECK(view.isHidden());  // the list is not known yet

    REQUIRE(model.saveProject());
    QStringList args = model.processArgs();
    std::vector<std::string> cmd{DLSSVID_CLI_PATH};
    for (const QString& a : args) cmd.push_back(a.toStdString());
    std::string out;
    REQUIRE(Subprocess::Run(cmd, &out) == 0);
    model.reloadSources();
    CHECK(model.cardState("scenes").state == QString::fromUtf8("переиспользуется"));
    CHECK(model.cardState("scenes").sub.contains(QString::fromUtf8("посчитано")));
    CHECK(model.cardState("scenes").sub.endsWith(QString::fromUtf8("1 склейка")));
    CHECK(model.cardState("flow").scenes == QString::fromUtf8("склейки: 1 — векторы на них нулевые"));
    CHECK(model.cardState("nr").scenes == QString::fromUtf8("склейки: 1 — история модели и подавления мерцания сбрасывается"));
    CHECK(model.cardState("fg").scenes == QString::fromUtf8("склейки: 1 — вместо промежуточных кадров повтор последнего кадра сцены"));
    CHECK(model.cardState("depth").scenes.isEmpty());
    // the chips: the cut on the source's time (the result runs at 48 fps, the source at 24)
    view.refresh();
    REQUIRE_FALSE(view.isHidden());
    const auto chips = view.findChildren<QToolButton*>();
    REQUIRE(chips.size() == 1);
    CHECK(chips[0]->text() == QString::fromStdString(FormatTimecode(3.0 / 24.0)));
    chips[0]->click();
    CHECK(model.time() == Approx(3.0 / 24.0));
    CHECK(model.store().FrameAt("source", model.time()) == 3);  // the cut frame itself, not the next one (review of PR-13)
    CHECK(model.store().FrameAt("result", model.time()) == 6);  // 48 fps: real frame 3 of the result
    model.seekToSourceFrame(2);
    CHECK(model.store().FrameAt("source", model.time()) == 2);
    const auto labels = view.findChildren<QLabel*>();
    CHECK(std::any_of(labels.begin(), labels.end(), [](QLabel* l) { return l->text() == QString::fromUtf8("Найдено 1 склейка"); }));

    // a re-analysis: the stages made with the list are reused if it comes out the same (review of PR-13)
    model.setForce("scenes", true);
    model.refreshPlan();
    CHECK(model.cardState("flow").state == QString::fromUtf8("пересчёт, если склейки изменятся"));
    CHECK(model.cardState("flow").sub.contains(QString::fromUtf8("список склеек посчитается первым")));
    model.clearForce();
    model.refreshPlan();
    // another threshold, the same list: over the stored scores, nothing below
    model.setStageParam("scenes", "threshold", 0.3);
    model.refreshPlan();
    CHECK(model.cardState("scenes").state.startsWith(QString::fromUtf8("пересчёт: Порог склейки")));
    CHECK(model.cardState("scenes").sub.startsWith(QString::fromUtf8("без декодирования · 1 склейка")));
    CHECK(model.cardState("flow").state == QString::fromUtf8("переиспользуется"));
    view.refresh();
    CHECK(std::any_of(labels.begin(), labels.end(), [](QLabel* l) { return l->text() == QString::fromUtf8("Список не изменится — стадии ниже не пересчитываются"); }));
    // no cut at 0.6: «станет 0 (было 1)», the readers say the list changed
    model.setStageParam("scenes", "threshold", 0.6);
    model.refreshPlan();
    CHECK(model.cardState("scenes").sub.contains(QString::fromUtf8("станет 0 склеек (было 1)")));
    CHECK(model.cardState("flow").state == QString::fromUtf8("пересчёт: изменились склейки"));
    CHECK(model.cardState("flow").sub.contains(QString::fromUtf8("1 → 0")));
    CHECK(model.cardState("flow").scenes.isEmpty());  // no cut: nothing to say
    view.refresh();
    const auto after = view.findChildren<QLabel*>();
    CHECK(std::any_of(after.begin(), after.end(), [](QLabel* l) { return l->text().startsWith(QString::fromUtf8("При этих настройках: 0 склеек (сейчас 1) — пересчитаются векторы")); }));
    // threshold 0
    model.setStageParam("scenes", "threshold", 0.0);
    model.refreshPlan();
    CHECK(model.cardState("scenes").state == QString::fromUtf8("выкл: без сброса"));
    // the stage off: the list on disk is read all the same, the card says so
    model.setStageParam("scenes", "threshold", 0.24);
    model.setStageEnabled("scenes", false);
    model.refreshPlan();
    CHECK(model.cardState("scenes").state == QString::fromUtf8("выключена"));
    CHECK(model.cardState("scenes").sub == QString::fromUtf8("действует список с диска: 1 склейка · без сброса — порог 0"));
    CHECK(model.cardState("flow").scenes == QString::fromUtf8("склейки: 1 — векторы на них нулевые"));
    view.refresh();
    CHECK(view.isHidden());
    // a v3 project without the entry: the switch creates it in its place (Project::EnsureStage) and counts as a change
    auto& stages = model.project().stages;
    stages.erase(std::remove_if(stages.begin(), stages.end(), [](const StageEntry& e) { return e.name == "scenes"; }), stages.end());
    const size_t before = stages.size();
    QSignalSpy changed(&model, &AppModel::projectChanged);
    model.setStageEnabled("scenes", true);
    REQUIRE(model.project().stages.size() == before + 1);
    CHECK(model.project().stages.front().name == "scenes");
    CHECK(model.project().stages.front().enabled);
    CHECK(changed.count() == 1);
    CHECK(model.dirty());
    // a parameter of a stage the file lacks: inserted as the card shows it - off
    stages.erase(stages.begin());
    model.setStageParam("scenes", "threshold", 0.3);
    CHECK(model.project().stages.front().name == "scenes");
    CHECK_FALSE(model.project().stages.front().enabled);
    CHECK(model.project().stages.front().params["threshold"] == 0.3);
}

// Review of PR-13, round 2: «Список не изменится» names the stages made with another list, which run again all the same; a stage that
// reads the list on disk (the stage off) says how many cuts it will meet
TEST_CASE("AppModel: the same list names the stages made with another one; the list on disk counts for a stage off", "[app][model][scenes][gpu][regression]") {
    App();
    const auto d = Dir("scenes_again");
    const uint32_t w = 48, h = 32;
    ClipSpec spec;
    spec.frames = 6;
    spec.width = w;
    spec.height = h;
    const auto clip = WriteClipWith(d / "clip.mkv", spec, [&](int64_t i) {  // a hard cut at frame 3
        CpuFrame f = SyntheticFrame(i, w, h);
        uint8_t* y = f.Plane(0);
        for (uint32_t r = 0; r < h; ++r)
            for (uint32_t c = 0; c < w; ++c) y[r * w + c] = static_cast<uint8_t>(i < 3 ? 40 + c + 4 * i : 220 - c);
        return f;
    });
    Project p = Project::Create(clip, d / "passes");
    for (auto& st : p.stages) {
        if (st.name == "depth" || st.name == "flow" || st.name == "nr") st.params["backend"] = "stub";
        if (st.name == "upscale") st.params["backend"] = "nis";
        if (st.name == "fg") st.params["backend"] = "blend";
    }
    p.resultVideo = d / "result.mkv";
    p.codec = "ffv1";
    p.Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    auto run = [&] {
        REQUIRE(model.saveProject());
        QStringList args = model.processArgs();
        std::vector<std::string> cmd{DLSSVID_CLI_PATH};
        for (const QString& a : args) cmd.push_back(a.toStdString());
        std::string out;
        // as the GUI does at the encode step (TASK-0070): the viewer and its proxy build let the result go - the run renames the new
        // one over it
        model.releaseResult(model.project().resultVideo);
        REQUIRE(Subprocess::Run(cmd, &out) == 0);
        model.restoreResult();
        model.reloadSources();
    };
    run();  // the list {3}: flow, nr, fg made with it
    model.setStageEnabled("nr", false);
    model.setStageParam("scenes", "threshold", 0.6);  // no cut: flow and fg run without a list, nr keeps {3}
    run();
    model.setStageEnabled("nr", true);
    model.setStageParam("scenes", "threshold", 0.7);  // still no cut: the same (empty) list - but nr was made with {3}
    model.refreshPlan();
    QWidget host;
    dlssvid::SceneCutsView view(model, &host);
    view.refresh();
    const auto labels = view.findChildren<QLabel*>();
    CHECK(std::any_of(labels.begin(), labels.end(),
                      [](QLabel* l) { return l->text() == QString::fromUtf8("Список не изменится — пересчитаются улучшение: сделаны с другим списком"); }));
    CHECK(model.cardState("nr").runs);  // its vectors and its list changed: «изменился вход»
    // the stage off: the stages read the list on disk, and the count of the cuts comes from it
    run();  // threshold 0.7: no list anywhere
    model.setStageEnabled("scenes", false);
    model.setStageEnabled("flow", false);  // its vectors stay: nr's only new input is the list
    std::string out;  // a list with a cut on disk, as `dlssvid scenes` (or «Вернуть» of a version) leaves it
    REQUIRE(Subprocess::Run({DLSSVID_CLI_PATH, "scenes", "-i", clip.string(), "-o", (d / "passes").string(), "--threshold", "0.24"}, &out) == 0);
    model.reloadSources();
    model.refreshPlan();
    CHECK(model.cardState("nr").state == QString::fromUtf8("пересчёт: изменились склейки"));
    CHECK(model.cardState("nr").sub.contains(QString::fromUtf8("0 → 1")));  // before: «0 → 0», the stage off had no count
    CHECK(model.cardState("nr").scenes == QString::fromUtf8("склейки: 1 — история модели и подавления мерцания сбрасывается"));
}

// ---- presets (PR-9) -----------------------------------------------------------------------------------------------------------------

TEST_CASE("Presets: save, list, apply keeps format; before-apply saved, applying it swaps back; an equal preset changes nothing", "[app][presets]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_apply");
    StubProjectFile(d / "proj.dlssvid.json", d / "clip.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    // the project's engineer and unknown keys - the preset must not lose them (the project's defaults have no format)
    model.setStageParams("nr", {{"backend", "stub"}, {"format", "png"}, {"extra_key", 1}, {"intensity", 0.7}, {"local_structure", 0.6}});
    const auto saved = model.saveStagePreset("nr", QString::fromUtf8("Мягкий"));
    REQUIRE(saved.ok);
    CHECK(saved.notes.join(" ").contains(QString::fromUtf8("Формат пасса")));  // named: it stays the project's
    const auto listing = PresetStore::List("nr");
    REQUIRE(listing.items.size() == 1);
    CHECK(listing.items[0].name == QString::fromUtf8("Мягкий"));
    CHECK(listing.items[0].file == saved.file);
    CHECK(model.saveStagePreset("nr", QString::fromUtf8("мягкий")).exists);  // the case is ignored: «Заменить?»

    model.setStageParams("nr", {{"backend", "stub"}, {"format", "png"}, {"extra_key", 1}, {"intensity", 1.4}});
    QSignalSpy plans(&model, &AppModel::planChanged);
    const auto applied = model.applyStagePreset("nr", saved.file);
    REQUIRE(applied.ok);
    CHECK(plans.count() == 1);  // the plan at once, one
    const nlohmann::json p = model.stageEntry("nr")->params;
    CHECK(p["format"] == "png");
    CHECK(p["backend"] == "stub");
    CHECK(p["extra_key"] == 1);
    CHECK(p["intensity"] == 0.7);
    CHECK(p["local_structure"] == 0.6);
    CHECK_FALSE(p.contains("passes"));  // sparse: the preset's defaults are not written
    const QString change = QString::fromUtf8("Интенсивность %1 → %2").arg(QLocale().toString(1.4, 'f', 2), QLocale().toString(0.7, 'f', 2));
    INFO(applied.message.toStdString());
    CHECK(applied.message.contains(change));
    CHECK(applied.message.contains(QString::fromUtf8("прежние — в «Перед применением»")));
    // the slot holds what was there; applying it swaps the states
    const auto slot = PresetSlotFile(PresetSlot::BeforeApply, "nr");
    REQUIRE(std::filesystem::exists(slot));
    REQUIRE(model.applyStagePreset("nr", Q(slot)).ok);
    CHECK(model.stageEntry("nr")->params["intensity"] == 1.4);
    CHECK(model.stageEntry("nr")->params["format"] == "png");
    REQUIRE(model.applyStagePreset("nr", Q(slot)).ok);
    CHECK(model.stageEntry("nr")->params["intensity"] == 0.7);
    // an equal preset: nothing - not dirty, no signal, the slot untouched
    REQUIRE(model.saveProjectAs(Q(d / "saved.dlssvid.json")));
    CHECK_FALSE(model.dirty());
    const auto size = std::filesystem::file_size(slot);
    const auto time = std::filesystem::last_write_time(slot);
    QSignalSpy dirty(&model, &AppModel::dirtyChanged), project(&model, &AppModel::projectChanged), plan(&model, &AppModel::planChanged);
    const auto same = model.applyStagePreset("nr", saved.file);
    CHECK(same.ok);
    CHECK(same.message.contains(QString::fromUtf8("уже совпадают с «Мягкий»")));
    CHECK_FALSE(model.dirty());
    CHECK(dirty.count() == 0);
    CHECK(project.count() == 0);
    CHECK(plan.count() == 0);
    CHECK(std::filesystem::file_size(slot) == size);
    CHECK(std::filesystem::last_write_time(slot) == time);
}

TEST_CASE("Presets: a refused preset changes nothing and says why in Russian; a failed backup changes nothing until asked", "[app][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_refused");
    StubProjectFile(d / "proj.dlssvid.json", d / "clip.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    const nlohmann::json before = model.stageEntry("nr")->params;
    const auto bad = model.applyStagePreset("nr", WritePreset(d / "bad.json", CardPresetJson("Плохой", {{"intensity", 5}, {"passes", 9}})));
    CHECK_FALSE(bad.ok);
    CHECK_FALSE(bad.backupFailed);
    INFO(bad.problems.join(" | ").toStdString());
    CHECK(bad.problems.contains(QString::fromUtf8("Интенсивность: 5 — допустимо %1–%2").arg(QLocale().toString(0.0, 'g', 9), QLocale().toString(2.0, 'g', 9))));
    CHECK(bad.problems.size() == 2);  // every value at once
    CHECK(model.stageEntry("nr")->params == before);
    CHECK(model.applyStagePreset("nr", WritePreset(d / "depth.json", CardPresetJson("Глубина", {{"backend", "vda"}}, "depth"))).problems.contains(
        QString::fromUtf8("В пресете нет настроек «Улучшения».")));
    nlohmann::json newer = CardPresetJson("Новый", {{"intensity", 1}});
    newer["schema"] = 2;
    CHECK(model.applyStagePreset("nr", WritePreset(d / "newer.json", newer)).problems.join(" ").contains(QString::fromUtf8("более новой версией")));
    // the slot cannot be written (the folder is inside a file): nothing changes until asked
    const QString dir = PresetStore::Dir();
    std::ofstream(d / "blocker", std::ios::binary) << "x";
    PresetStore::SetDir(Q(d / "blocker" / "presets"));
    const QString good = WritePreset(d / "good.json", CardPresetJson("Хороший", {{"intensity", 0.5}}));
    const auto failed = model.applyStagePreset("nr", good);
    CHECK_FALSE(failed.ok);
    CHECK(failed.backupFailed);
    CHECK(failed.problems.join(" ").contains(QString::fromUtf8("Не удалось сохранить «Перед применением»")));
    CHECK(model.stageEntry("nr")->params == before);
    const auto forced = model.applyStagePreset("nr", good, true);
    CHECK(forced.ok);
    CHECK(model.stageEntry("nr")->params["intensity"] == 0.5);
    CHECK_FALSE(forced.message.contains(QString::fromUtf8("Перед применением")));
    // the reset too
    const auto reset = model.resetStageCard("nr");
    CHECK(reset.backupFailed);
    CHECK(model.stageEntry("nr")->params["intensity"] == 0.5);
    CHECK(model.resetStageCard("nr", true).ok);
    CHECK_FALSE(model.stageEntry("nr")->params.contains("intensity"));
    PresetStore::SetDir(dir);
}

TEST_CASE("Presets: new projects take the marked preset; a project file next to the video wins; a missing mark is cleared and a broken one falls back, with a message",
          "[app][presets]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_new");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setStageParam("nr", "intensity", 0.6);
    const auto soft = model.saveStagePreset("nr", QString::fromUtf8("Мягкий"), {}, true);
    REQUIRE(soft.ok);
    CHECK(PresetStore::NewProjectPreset() == QFileInfo(soft.file).fileName());
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 32;
    spec.height = 16;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    QSignalSpy messages(&model, &AppModel::message);
    model.openVideo(Q(clip));
    CHECK(model.stageEntry("nr")->params["intensity"] == 0.6);
    CHECK(model.dirty());
    CHECK(LastMessage(messages).contains(QString::fromUtf8("«Улучшение» — из пресета «Мягкий» (для новых проектов)")));
    CHECK_FALSE(std::filesystem::exists(PresetSlotFile(PresetSlot::BeforeApply, "nr")));  // seeding writes no slot
    // a project file next to the video wins
    REQUIRE(model.saveProject());
    model.setStageParam("nr", "intensity", 1.3);
    REQUIRE(model.saveProject());
    model.openVideo(Q(clip));
    CHECK(model.stageEntry("nr")->params["intensity"] == 1.3);
    // a mark on a file that is gone: cleared, the built-in defaults
    PresetStore::SetNewProjectPreset("nothing.json");
    const auto other = WriteClip(d / "other.mkv", spec);
    model.openVideo(Q(other));
    CHECK(LastMessage(messages).contains(QString::fromUtf8("не найден — отметка снята")));
    CHECK(PresetStore::NewProjectPreset().isEmpty());
    CHECK(model.stageEntry("nr")->params == Project::DefaultStages()[4].params);
    // a broken one: the built-in defaults, the mark stays
    nlohmann::json newer = CardPresetJson("Новый", {{"intensity", 1}});
    newer["schema"] = 2;
    WritePreset(PresetStore::Path(PresetStore::Dir()) / "newer.json", newer);
    PresetStore::SetNewProjectPreset("newer.json");
    const auto third = WriteClip(d / "third.mkv", spec);
    model.openVideo(Q(third));
    CHECK(LastMessage(messages).contains(QString::fromUtf8("не применён")));
    CHECK(PresetStore::NewProjectPreset() == "newer.json");
    // a value out of range: the problem names its stage
    WritePreset(PresetStore::Path(PresetStore::Dir()) / "strong.json", CardPresetJson("Сильный", {{"intensity", 5}}));
    PresetStore::SetNewProjectPreset("strong.json");
    model.openVideo(Q(WriteClip(d / "fourth.mkv", spec)));
    CHECK(LastMessage(messages).contains(QString::fromUtf8("не применён: Улучшение: Интенсивность: 5 — допустимо")));
    CHECK(model.stageEntry("nr")->params == Project::DefaultStages()[4].params);
    QSettings().remove("presets/newProject");
}

TEST_CASE("Presets for new projects: one mark - a pipeline preset seeds every stage, enabled and the encoder, an NR preset only NR; marking in one menu moves the mark",
          "[app][presets]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_new_pipeline");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setStageEnabled("fg", false);
    model.setStageParam("scenes", "threshold", 0.3);
    model.setStageParam("nr", "intensity", 0.6);
    model.setEncode("hevc_nvenc", {{"b", "50M"}}, {10, "auto"});
    const auto anime = model.savePipelinePreset(QString::fromUtf8("Аниме"), {}, true);
    REQUIRE(anime.ok);
    CHECK(PresetStore::NewProjectPreset() == QFileInfo(anime.file).fileName());
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 32;
    spec.height = 16;
    QSignalSpy messages(&model, &AppModel::message);
    model.openVideo(Q(WriteClip(d / "clip.mkv", spec)));
    CHECK(LastMessage(messages).contains(QString::fromUtf8("настройки обработки — из «Аниме» (для новых проектов)")));
    {  // seeded before reloadSources: the first plan is made with those settings
        const auto& stages = model.plan().stages;
        CHECK(std::none_of(stages.begin(), stages.end(), [](const StageDecision& s) { return s.name == "fg"; }));  // off in the preset
        const auto nr = std::find_if(stages.begin(), stages.end(), [](const StageDecision& s) { return s.name == "nr"; });
        REQUIRE(nr != stages.end());
        CHECK(nr->params["intensity"] == 0.6);
    }
    CHECK_FALSE(model.stageEntry("fg")->enabled);
    CHECK(model.stageEntry("scenes")->params["threshold"] == 0.3);
    CHECK(model.stageEntry("nr")->params["intensity"] == 0.6);
    CHECK(model.stageEntry("depth")->params["backend"] == "stub");
    CHECK(model.project().codec == "hevc_nvenc");
    CHECK(model.project().outputFormat.bitDepth == 10);
    CHECK(model.project().codecOptions.at("b") == "50M");
    CHECK(model.project().resultVideo.empty());  // a new project's result: next to the video by the plan
    CHECK(model.dirty());
    // an NR preset marked in its menu: the one mark moves to it, and a new project takes NR only
    model.setStageParam("nr", "intensity", 0.4);
    const auto soft = model.saveStagePreset("nr", QString::fromUtf8("Мягкий"), {}, true);
    REQUIRE(soft.ok);
    CHECK(PresetStore::NewProjectPreset() == QFileInfo(soft.file).fileName());
    model.openVideo(Q(WriteClip(d / "other.mkv", spec)));
    CHECK(model.stageEntry("nr")->params["intensity"] == 0.4);
    CHECK(model.stageEntry("fg")->enabled);  // NR only
    CHECK(model.project().codec == "h264_nvenc");
    QSettings().remove("presets/newProject");
}

TEST_CASE("A long plain tooltip is shown as a paragraph that wraps (the theme's filter); the widget's toolTip stays plain; a short one is Qt's own",
          "[app][theme]") {
    QApplication& app = App();
    ApplyTheme(app);  // installs the filter once, however often it is applied
    ApplyTheme(app);
    // shown at once (no fade or scroll animation: the label is visible as showText returns); the effects as they were after the case
    struct Effects {
        bool fade = QApplication::isEffectEnabled(Qt::UI_FadeTooltip), animate = QApplication::isEffectEnabled(Qt::UI_AnimateTooltip);
        Effects() {
            QApplication::setEffectEnabled(Qt::UI_FadeTooltip, false);
            QApplication::setEffectEnabled(Qt::UI_AnimateTooltip, false);
        }
        ~Effects() {
            QApplication::setEffectEnabled(Qt::UI_FadeTooltip, fade);
            QApplication::setEffectEnabled(Qt::UI_AnimateTooltip, animate);
        }
    } effects;
    QWidget window;
    window.resize(200, 100);
    auto* label = new QLabel("x", &window);
    label->setGeometry(10, 10, 100, 30);
    window.show();
    REQUIRE(QTest::qWaitForWindowExposed(&window));
    auto ask = [&] {  // the tooltip asked for at the label, as the mouse resting on it does
        QToolTip::hideText();
        const QPoint at(5, 5);
        QHelpEvent help(QEvent::ToolTip, at, label->mapToGlobal(at));
        QApplication::sendEvent(label, &help);
        QCoreApplication::processEvents();
    };
    // 300 characters with a line break and a «<»: escaped, the break kept, a paragraph that wraps
    QString longTip = QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: кадр 5 < 6.\n");
    while (longTip.size() < 300) longTip += QString::fromUtf8(" причина");
    label->setToolTip(longTip);
    ask();
    REQUIRE(QToolTip::isVisible());
    INFO(QToolTip::text().toStdString());
    CHECK(QToolTip::text().startsWith("<p style='white-space:pre-wrap'>"));
    CHECK(QToolTip::text().endsWith("</p>"));
    CHECK(QToolTip::text().contains("5 &lt; 6."));
    CHECK(QToolTip::text().contains("<br>"));
    CHECK_FALSE(QToolTip::text().contains('\n'));
    CHECK(label->toolTip() == longTip);  // the widget's own text stays plain
    // the spaces kept (a pass chip sets its fields apart by two): pre-wrap, not collapsed to one
    QString spaced = QString::fromUtf8("поле a  b");
    while (spaced.size() < 200) spaced += QString::fromUtf8(" слово");
    label->setToolTip(spaced);
    ask();
    REQUIRE(QToolTip::isVisible());
    CHECK(QToolTip::text().contains("white-space:pre-wrap"));
    CHECK(QToolTip::text().contains("a  b"));
    // 50 characters: as it is (Qt's own tooltip)
    const QString shortTip = QString(50, QChar('a'));
    label->setToolTip(shortTip);
    ask();
    REQUIRE(QToolTip::isVisible());
    CHECK(QToolTip::text() == shortTip);
    QToolTip::hideText();
}

TEST_CASE("PresetStore: the folder is the test's; import refuses a preset without nr and renames on a clash; delete clears the new-projects mark", "[app][presets]") {
    App();
    ClearPresets();
    CHECK(PresetStore::Path(PresetStore::Dir()).u8string().find(u8"test-tmp") != std::u8string::npos);  // never the user's AppData
    CHECK(RecentPreviews::CacheDir().contains("test-tmp"));  // the recent videos' thumbnails neither (TASK-0076)
    const auto d = Dir("presets_store");
    const QString depth = WritePreset(d / "depth.json", CardPresetJson("Глубина", {{"backend", "vda"}}, "depth"));
    CHECK(PresetStore::Import("nr", depth).problems.contains(QString::fromUtf8("В пресете нет настроек «Улучшения».")));
    const QString soft = WritePreset(d / "soft.json", CardPresetJson("Мягкий", {{"intensity", 0.7}, {"format", "png"}}));
    const auto first = PresetStore::Import("nr", soft);
    REQUIRE(first.ok);
    CHECK(first.notes.join(" ").contains(QString::fromUtf8("Формат пасса")));  // the engineer key dropped, said
    CHECK(PresetStore::List("nr").items.size() == 1);
    const auto clash = PresetStore::Import("nr", soft);
    CHECK(clash.exists);
    CHECK(clash.file == first.file);
    const auto copy = PresetStore::Import("nr", soft, {}, true);
    REQUIRE(copy.ok);
    CHECK(copy.name == QString::fromUtf8("Мягкий (2)"));
    CHECK(PresetStore::Import("nr", soft, first.file).ok);  // replace
    CHECK(PresetStore::List("nr").items.size() == 2);
    // review of PR-9: the clash names the copy it will save, «(2)» being taken
    const auto clash3 = PresetStore::Import("nr", soft);
    REQUIRE(clash3.exists);
    CHECK(clash3.copyName == QString::fromUtf8("Мягкий (3)"));
    // a name of 120 code points (a long video's «Улучшение · …») gets its suffix: the name is cut before it, not with it
    const std::string longName = PresetNameFor("Улучшение", PresetStore::Path(Q(d / (std::string(200, 'x') + ".mp4"))));
    const QString longFile = WritePreset(d / "long.json", CardPresetJson(longName.c_str(), {{"intensity", 0.9}}));
    REQUIRE(PresetStore::Import("nr", longFile).ok);
    const auto copy2 = PresetStore::Import("nr", longFile, {}, true);
    const auto copy3 = PresetStore::Import("nr", longFile, {}, true);
    REQUIRE(copy2.ok);
    REQUIRE(copy3.ok);
    CHECK(copy2.name.endsWith(" (2)"));
    CHECK(copy3.name.endsWith(" (3)"));
    CHECK(copy2.name.size() <= 120);
    // a card preset's switch in its entry: the card's text, not the pipeline's
    nlohmann::json withSwitch = CardPresetJson("Со включением", {{"intensity", 0.6}});
    withSwitch["stages"]["nr"]["enabled"] = false;
    const auto switched = PresetStore::Import("nr", WritePreset(d / "switch.json", withSwitch));
    REQUIRE(switched.ok);
    CHECK(switched.notes.contains(QString::fromUtf8("включение и кодирование в пресете карточки не хранятся — пропущено")));
    // a card preset with two stages: the real reason, not «Это пресет карточки «»»
    nlohmann::json two = CardPresetJson("Две", {{"intensity", 0.6}});
    two["stages"]["depth"] = {{"params", {{"backend", "vda"}}}};
    const auto twoStages = PresetStore::Import(kPipelineTarget, WritePreset(d / "two.json", two));
    CHECK(twoStages.problems.contains(QString::fromUtf8("В пресете карточки должна быть ровно одна стадия.")));
    CHECK(PresetStore::List("nr").items.size() == 6);
    // a card preset is no pipeline preset; a pipeline preset gives its nr to the card
    CHECK(PresetStore::Import(kPipelineTarget, soft).problems.join(" ").contains(QString::fromUtf8("Это пресет карточки «Улучшение»")));
    nlohmann::json pipe = {{"format", "dlssvid-preset"}, {"schema", 1}, {"scope", "pipeline"}, {"name", "Аниме"}, {"stages", nlohmann::json::object()}};
    pipe["stages"]["nr"] = {{"enabled", true}, {"params", {{"intensity", 0.6}, {"backend", "stub"}, {"foo", 1}, {"scene_cut", 0.3}}}};
    pipe["stages"]["depth"] = {{"enabled", true}, {"params", {{"backend", "vda"}}}};
    const QString pipeFile = WritePreset(d / "pipe.json", pipe);
    const auto fromPipe = PresetStore::Import("nr", pipeFile);
    REQUIRE(fromPipe.ok);
    CHECK(fromPipe.message == QString::fromUtf8("Из пресета обработки «Аниме» взяты настройки «Улучшения»."));
    INFO(fromPipe.notes.join(" | ").toStdString());
    CHECK(fromPipe.notes.contains(QString::fromUtf8("нет в этой версии: «foo»")));  // the entry's own keys keep their notes
    CHECK(fromPipe.notes.contains(QString::fromUtf8("Сброс на склейках теперь в карточке «Склейки»")));
    const PresetLoad card = LoadPreset(PresetStore::Path(fromPipe.file));
    REQUIRE(card.ok());
    CHECK(card.preset.scope == PresetScope::Stage);
    CHECK(card.preset.stages.at("nr").params == nlohmann::json{{"intensity", 0.6}});  // the backend is the card's engineer key
    const auto whole = PresetStore::Import(kPipelineTarget, pipeFile);
    REQUIRE(whole.ok);
    CHECK_FALSE(whole.notes.join(" ").contains(QString::fromUtf8("оставлен")));  // the stages it lacks are no skip of the import
    CHECK(PresetStore::List(kPipelineTarget).items.size() == 1);
    CHECK(PresetStore::List("nr").items.size() == 7);  // the pipeline preset is not in the card's menu
    // a slot's name changes in front
    const auto slotNamed = PresetStore::Import("nr", WritePreset(d / "slot.json", CardPresetJson("Перед применением · clip", {{"intensity", 0.9}})));
    REQUIRE(slotNamed.ok);
    CHECK(slotNamed.name == QString::fromUtf8("Импорт — Перед применением · clip"));
    // export: checked and written in the canonical form
    const auto exported = PresetStore::Export(first.file, Q(d / "out" / "soft.json"));
    REQUIRE(exported.ok);
    CHECK(LoadPreset(d / "out" / "soft.json").ok());
    // delete: permanent; the mark on it goes
    PresetStore::SetNewProjectPreset(first.file);
    const auto removed = PresetStore::Remove(first.file);
    REQUIRE(removed.ok);
    CHECK(removed.message.contains(QString::fromUtf8("встроенными умолчаниями")));
    CHECK(PresetStore::NewProjectPreset().isEmpty());
    CHECK_FALSE(std::filesystem::exists(PresetStore::Path(first.file)));
    // an unreadable file is listed with its reason in Russian, in both menus
    WritePreset(PresetStore::Path(PresetStore::Dir()) / "broken.json", nlohmann::json::array());
    const auto listing = PresetStore::List("nr");
    REQUIRE(listing.refused.size() == 1);
    CHECK(listing.refused[0].error == QString::fromUtf8("Файл повреждён: это не JSON-объект."));
    CHECK(PresetStore::List(kPipelineTarget).refused.size() == 1);
}

TEST_CASE("Pipeline presets: save, apply every card and the encoder at once with one plan; before-apply saved and applying it swaps back; an equal preset changes nothing",
          "[app][presets]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_pipeline");
    StubProjectFile(d / "proj.dlssvid.json", d / "clip.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setStageEnabled("fg", false);
    model.setStageParam("scenes", "threshold", 0.3);
    model.setStageParam("nr", "intensity", 0.6);
    model.setEncode("prores_ks", {}, {10, "422"});
    const auto anime = model.savePipelinePreset(QString::fromUtf8("Аниме"));
    REQUIRE(anime.ok);
    REQUIRE(PresetStore::List(kPipelineTarget).items.size() == 1);
    CHECK(PresetStore::List("nr").items.empty());
    // back to other settings
    model.setStageEnabled("fg", true);
    model.setStageParam("scenes", "threshold", 0.24);
    model.setStageParam("nr", "intensity", 1.4);
    model.setEncode("h264_nvenc", {}, {});
    CHECK(model.project().resultVideo.filename() == "clip_result.mp4");
    QSignalSpy project(&model, &AppModel::projectChanged), plans(&model, &AppModel::planChanged), messages(&model, &AppModel::message);
    const auto applied = model.applyPipelinePreset(anime.file);
    REQUIRE(applied.ok);
    CHECK(project.count() == 1);
    CHECK(plans.count() == 1);
    QTest::qWait(300);
    CHECK(plans.count() == 1);  // no timer left behind
    CHECK(messages.count() == 1);  // the summary only: no «Результат: …» of its own
    INFO(applied.message.toStdString());
    CHECK(applied.message.startsWith(QString::fromUtf8("Пресет обработки «Аниме» применён: ")));
    CHECK(applied.message.contains(QString::fromUtf8(" · результат: clip_result.mov")));
    CHECK(applied.message.contains(QString::fromUtf8("Генерация кадров выключена")));
    CHECK(applied.message.contains(QString::fromUtf8("прежние — в «Перед применением»")));
    CHECK_FALSE(model.stageEntry("fg")->enabled);
    CHECK(model.stageEntry("scenes")->params["threshold"] == 0.3);
    CHECK(model.stageEntry("nr")->params["intensity"] == 0.6);
    CHECK(model.project().codec == "prores_ks");
    CHECK(model.project().outputFormat == OutputFormatRequest{10, "422"});
    CHECK(model.project().resultVideo.filename() == "clip_result.mov");
    // the slot, then back and forth
    const auto slot = PresetSlotFile(PresetSlot::BeforeApply, kPipelineTarget);
    REQUIRE(std::filesystem::exists(slot));
    REQUIRE(model.applyPipelinePreset(Q(slot)).ok);
    CHECK(model.stageEntry("fg")->enabled);
    CHECK(model.project().codec == "h264_nvenc");
    CHECK(model.stageEntry("nr")->params["intensity"] == 1.4);
    REQUIRE(model.applyPipelinePreset(Q(slot)).ok);
    CHECK(model.project().codec == "prores_ks");
    // equal: nothing
    REQUIRE(model.saveProjectAs(Q(d / "saved.dlssvid.json")));
    const auto size = std::filesystem::file_size(slot);
    const auto time = std::filesystem::last_write_time(slot);
    QSignalSpy dirty(&model, &AppModel::dirtyChanged), project2(&model, &AppModel::projectChanged), plans2(&model, &AppModel::planChanged);
    const auto same = model.applyPipelinePreset(anime.file);
    CHECK(same.ok);
    CHECK(same.message.contains(QString::fromUtf8("Настройки обработки уже совпадают с «Аниме»")));
    CHECK_FALSE(model.dirty());
    CHECK(dirty.count() == 0);
    CHECK(project2.count() == 0);
    CHECK(plans2.count() == 0);
    CHECK(std::filesystem::file_size(slot) == size);
    CHECK(std::filesystem::last_write_time(slot) == time);
    // the preview of the menu: what a preset would change, nothing written
    const PresetLoad back = LoadPreset(slot, {}, PresetRead::Slot);
    const PipelineDiff preview = model.previewPipelinePreset(back.preset);
    CHECK_FALSE(preview.empty());
    CHECK(model.project().codec == "prores_ks");
}

TEST_CASE("Pipeline presets: a refused preset or a card preset changes nothing and says why in Russian; a failed backup changes nothing until asked; a project with an error is not saved",
          "[app][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_pipeline_refused");
    StubProjectFile(d / "proj.dlssvid.json", d / "clip.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    const Project before = model.project();
    const auto good = model.savePipelinePreset(QString::fromUtf8("Хороший"));
    REQUIRE(good.ok);
    nlohmann::json h264 = nlohmann::json::parse(std::ifstream(PresetStore::Path(good.file), std::ios::binary));
    h264["encode"]["bit_depth"] = 10;
    const auto refused = model.applyPipelinePreset(WritePreset(d / "h264.json", h264));
    CHECK_FALSE(refused.ok);
    INFO(refused.problems.join(" | ").toStdString());
    CHECK(refused.problems.contains(QString::fromUtf8("Разрядность: 10 бит — H.264 NVENC кодирует только 8 бит")));
    CHECK(model.project().ToJson({}) == before.ToJson({}));
    CHECK(model.applyPipelinePreset(WritePreset(d / "card.json", CardPresetJson("Карточка", {{"intensity", 0.5}}))).problems.join(" ").contains(
        QString::fromUtf8("Это пресет карточки «Улучшение»")));
    nlohmann::json two = CardPresetJson("Две", {{"intensity", 0.5}});
    two["stages"]["depth"] = {{"params", {{"backend", "vda"}}}};
    const auto twoStages = model.applyPipelinePreset(WritePreset(d / "two.json", two));
    CHECK(twoStages.problems.contains(QString::fromUtf8("В пресете карточки должна быть ровно одна стадия.")));
    // a failed backup: nothing until asked
    model.setStageParam("nr", "intensity", 1.4);
    const QString dir = PresetStore::Dir();
    std::ofstream(d / "blocker", std::ios::binary) << "x";
    PresetStore::SetDir(Q(d / "blocker" / "presets"));
    const auto failed = model.applyPipelinePreset(good.file);
    CHECK(failed.backupFailed);
    CHECK(model.stageEntry("nr")->params["intensity"] == 1.4);
    CHECK(model.applyPipelinePreset(good.file, true).ok);
    CHECK_FALSE(model.stageEntry("nr")->params.contains("intensity"));  // the preset's 1.0 is the default: sparse
    PresetStore::SetDir(dir);
    // the project's errors: a switched-off stage with a value out of range, an encoder the card cannot hold - not saved as a preset
    model.setStageEnabled("nr", false);
    model.setStageParams("nr", {{"backend", "stub"}, {"intensity", 5}});
    const auto badSave = model.savePipelinePreset(QString::fromUtf8("С ошибкой"));
    CHECK_FALSE(badSave.ok);
    CHECK(badSave.problems.join(" | ").contains(QString::fromUtf8("Улучшение: Интенсивность: 5 — допустимо")));
    model.setEncode("libx264", {});
    model.setEncode("h264_nvenc", {}, {10, "auto"});
    // ... but they do not keep the slot from being written: applying a preset goes without a question
    model.setEncode("libx264", {});
    const auto overErrors = model.applyPipelinePreset(good.file);
    CHECK(overErrors.ok);
    CHECK_FALSE(overErrors.backupFailed);
    CHECK(model.project().codec == "h264_nvenc");
    const auto back = model.applyPipelinePreset(Q(PresetSlotFile(PresetSlot::BeforeApply, kPipelineTarget)));
    REQUIRE(back.ok);
    CHECK(model.project().codec == "libx264");
    CHECK(model.stageEntry("nr")->params["intensity"] == 5);
    CHECK(back.message.contains(QString::fromUtf8("в слоте были и ошибки")));
    // a bitrate the card cannot hold
    model.setEncode("hevc_nvenc", {{"b", "12.5M"}}, {});
    model.setStageParams("nr", {{"backend", "stub"}});
    const auto bitrate = model.savePipelinePreset(QString::fromUtf8("Битрейт"));
    CHECK_FALSE(bitrate.ok);
    CHECK(bitrate.problems.join(" ").contains(QString::fromUtf8("Битрейт: %1 Мбит/с — карточка принимает целые 1–400 Мбит/с").arg(QLocale().toString(12.5, 'g', 6))));
    model.setEncode("hevc_nvenc", {{"b", "50M"}}, {});
    const auto ok = model.savePipelinePreset(QString::fromUtf8("Битрейт"));
    CHECK(ok.ok);
}

TEST_CASE("StageCard: the preset menu sits in the NR card header only, after the stage switch in the Tab order; items show the diff, the match and the new-projects mark; a click applies",
          "[app][card][presets]") {
    App();
    ClearPresets();
    const auto d = Dir("card_presets");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setStageParam("nr", "intensity", 0.7);
    REQUIRE(model.saveStagePreset("nr", "A & B", {}, true).ok);
    model.setStageParam("nr", "intensity", 1.0);
    dlssvid::StageCard nr(model, "nr");
    nr.refresh();
    dlssvid::StageCard depth(model, "depth");
    depth.refresh();
    CHECK_FALSE(depth.presetMenu());
    CHECK(depth.findChildren<PresetButton*>().isEmpty());
    REQUIRE(nr.presetMenu());
    PresetButton* button = nr.findChild<PresetButton*>();
    REQUIRE(button);
    CHECK(button->accessibleName() == QString::fromUtf8("Пресеты «Улучшения»"));
    CHECK(button->isEnabled());
    CHECK(button->focusPolicy() & Qt::TabFocus);
    QCheckBox* stageSwitch = nullptr;
    for (QCheckBox* c : nr.findChildren<QCheckBox*>())
        if (c->toolTip() == QString::fromUtf8("Стадия участвует в обработке")) stageSwitch = c;
    REQUIRE(stageSwitch);
    CHECK(NextTab(stageSwitch, &nr) == button);  // the switch, then «Пресет», then «Сбросить», then the form
    model.setStageParam("nr", "intensity", 1.2);
    nr.refresh();
    QPushButton* reset = nullptr;
    for (QPushButton* b : nr.findChildren<QPushButton*>())
        if (b->text() == QString::fromUtf8("Сбросить")) reset = b;
    REQUIRE(reset);
    CHECK(NextTab(button, &nr) == reset);
    CHECK(reset->accessibleName() == QString::fromUtf8("Сбросить «Улучшение»"));
    // the menu: built on aboutToShow, the name escaped, the mark in words, the difference in the tooltip
    PresetMenu* menu = nr.presetMenu();
    emit menu->aboutToShow();
    QAction* item = ActionStarting(menu, QString::fromUtf8("A && B · для новых проектов"));
    REQUIRE(item);
    CHECK(item->isCheckable());
    CHECK_FALSE(item->isChecked());
    const QString change = QString::fromUtf8("Интенсивность %1 → %2").arg(QLocale().toString(1.2, 'f', 2), QLocale().toString(0.7, 'f', 2));
    INFO(item->toolTip().toStdString());
    CHECK(item->toolTip().startsWith(QString::fromUtf8("Изменит: ") + change));
    CHECK(item->toolTip().endsWith(QString::fromUtf8("Файл: A & B.json")));  // two presets of one name tell apart
    CHECK(item->statusTip().startsWith(QString::fromUtf8("Изменит: ")));
    REQUIRE(ActionStarting(menu, QString::fromUtf8("&Сохранить текущие…")));  // the mnemonics of the menu are its own
    CHECK(ActionStarting(menu, QString::fromUtf8("&Импорт…")));
    item->trigger();
    CHECK(model.stageEntry("nr")->params["intensity"] == 0.7);
    emit menu->aboutToShow();
    item = ActionStarting(menu, QString::fromUtf8("A && B"));
    REQUIRE(item);
    CHECK(item->isChecked());  // matches now
    CHECK(item->toolTip().startsWith(QString::fromUtf8("Совпадает с текущими настройками")));
    // the slot of that application, after a separator
    CHECK(ActionStarting(menu, QString::fromUtf8("Перед применением · missing")));
    // «Для новых проектов ▸»: the built-in defaults and the presets, one checked
    QMenu* mark = nullptr;
    for (QAction* a : menu->actions())
        if (a->menu() && a->text() == QString::fromUtf8("Для &новых проектов")) mark = a->menu();
    REQUIRE(mark);
    REQUIRE(mark->actions().size() == 2);
    CHECK_FALSE(mark->actions()[0]->isChecked());
    CHECK(mark->actions()[1]->isChecked());
    mark->actions()[0]->trigger();
    CHECK(PresetStore::NewProjectPreset().isEmpty());
    // review of PR-9: every opening rebuilds the menu - the old submenus go (clear() kept them)
    emit menu->aboutToShow();
    emit menu->aboutToShow();
    CHECK(menu->findChildren<QMenu*>(QString(), Qt::FindDirectChildrenOnly).size() == 3);
    // a mark on a file that is gone: cleared, «Встроенные умолчания» checked
    // a mark on a file that is gone: said in the submenu, kept for the next new project to clear with its message
    PresetStore::SetNewProjectPreset("gone.json");
    emit menu->aboutToShow();
    for (QAction* a : menu->actions())
        if (a->menu() && a->text() == QString::fromUtf8("Для &новых проектов")) mark = a->menu();
    CHECK_FALSE(mark->actions()[0]->isChecked());
    CHECK(mark->actions().last()->text().startsWith(QString::fromUtf8("gone.json — не найден")));
    CHECK(mark->actions().last()->isChecked());
    CHECK(PresetStore::NewProjectPreset() == "gone.json");
    // a refused preset of the other kind is no mark of it: the pipeline menu says the file cannot be read (review of PR-9)
    nlohmann::json bad = CardPresetJson("Плохой", {{"intensity", 5}});
    WritePreset(PresetStore::Path(PresetStore::Dir()) / "bad.json", bad);
    PresetStore::SetNewProjectPreset("bad.json");
    PresetMenu pipelineMenu(model, kPipelineTarget);
    emit pipelineMenu.aboutToShow();
    QMenu* pipelineMark = nullptr;
    for (QAction* a : pipelineMenu.actions())
        if (a->menu() && a->text() == QString::fromUtf8("Для &новых проектов")) pipelineMark = a->menu();
    REQUIRE(pipelineMark);
    CHECK(pipelineMark->actions().last()->text().startsWith(QString::fromUtf8("bad.json — не читается")));
    StubDialogs saveStub;
    pipelineMenu.setDialogs(saveStub.Make());
    pipelineMenu.saveCurrent();  // no answer: nothing saved
    REQUIRE(saveStub.lastSetup);
    CHECK(saveStub.lastSetup->markNote.isEmpty());
    // a mark on a file no menu reads: a line says so, nothing else checked
    nlohmann::json newer = CardPresetJson("Новый", {{"intensity", 1}});
    newer["schema"] = 2;
    WritePreset(PresetStore::Path(PresetStore::Dir()) / "newer.json", newer);
    PresetStore::SetNewProjectPreset("newer.json");
    emit menu->aboutToShow();
    for (QAction* a : menu->actions())
        if (a->menu() && a->text() == QString::fromUtf8("Для &новых проектов")) mark = a->menu();
    CHECK_FALSE(mark->actions()[0]->isChecked());
    CHECK(mark->actions().last()->text().startsWith(QString::fromUtf8("newer.json — не читается")));
    CHECK(mark->actions().last()->isChecked());
    QSettings().remove("presets/newProject");
    // a stage switched off still takes a preset
    model.setStageEnabled("nr", false);
    nr.refresh();
    CHECK(button->isEnabled());
}

TEST_CASE("StageCard: card reset saves the before-reset preset first and asks when it cannot; cards without presets reset as before", "[app][card][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("card_reset_presets");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    dlssvid::StageCard nr(model, "nr");
    StubDialogs dialogs;
    nr.setDialogs(dialogs.Make());
    auto resetButton = [](QWidget& card) {
        QPushButton* reset = nullptr;
        for (QPushButton* b : card.findChildren<QPushButton*>())
            if (b->text() == QString::fromUtf8("Сбросить")) reset = b;
        return reset;
    };
    // the slot cannot be written: asked once per click; «Отмена» keeps the settings, «Сбросить» resets
    const QString dir = PresetStore::Dir();
    std::ofstream(d / "blocker", std::ios::binary) << "x";
    PresetStore::SetDir(Q(d / "blocker" / "presets"));
    model.setStageParam("nr", "intensity", 1.4);
    nr.refresh();
    REQUIRE(resetButton(nr));
    dialogs.answer = false;
    resetButton(nr)->click();
    CHECK(dialogs.confirms == 1);
    CHECK(dialogs.texts.last().contains(QString::fromUtf8("Сбросить без автосохранения?")));
    CHECK(model.stageEntry("nr")->params["intensity"] == 1.4);
    dialogs.answer = true;
    resetButton(nr)->click();
    CHECK(dialogs.confirms == 2);
    CHECK_FALSE(model.stageEntry("nr")->params.contains("intensity"));
    PresetStore::SetDir(dir);
    // an error in the current settings (from the JSON) does not keep the slot from being written: it is a snapshot
    model.setStageParams("nr", {{"backend", "ngx"}, {"intensity", 5}});
    nr.refresh();
    resetButton(nr)->click();
    CHECK(dialogs.confirms == 2);
    const auto slot = PresetStore::Library().Slot(PresetSlot::BeforeReset, "nr");
    REQUIRE(slot);
    CHECK(slot->load.ok());
    CHECK(slot->load.preset.stages.at("nr").params["intensity"] == 5);
    CHECK_FALSE(model.stageEntry("nr")->params.contains("intensity"));
    // a card without presets: no slot, no question
    dlssvid::StageCard depth(model, "depth");
    depth.setDialogs(dialogs.Make());
    model.setStageParams("depth", {{"backend", "da3"}, {"stabilize", "none"}});
    depth.refresh();
    REQUIRE(resetButton(depth));
    resetButton(depth)->click();
    CHECK(model.stageEntry("depth")->params == nlohmann::json{{"backend", "da3"}});
    CHECK_FALSE(std::filesystem::exists(PresetSlotFile(PresetSlot::BeforeReset, "depth")));
    CHECK(dialogs.confirms == 2);
}

// Space is the window's playback (MainWindow: a QShortcut on the window) and QAbstractButton does not claim ShortcutOverride: without
// PresetButton the key would start playback instead of opening the menu. The control check proves the shortcut is live in this window.
TEST_CASE("StageCard: Space on the NR preset button opens the menu, not playback", "[app][card][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("card_presets_space");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    QWidget window;
    auto* v = new QVBoxLayout(&window);
    auto* card = new dlssvid::StageCard(model, "nr", &window);
    auto* plain = new QPushButton("plain", &window);
    v->addWidget(card);
    v->addWidget(plain);
    auto* space = new QShortcut(QKeySequence(Qt::Key_Space), &window);
    QObject::connect(space, &QShortcut::activated, &model, [&] { model.setPlaying(!model.playing()); });
    int processRequests = 0;
    auto* process = new QShortcut(QKeySequence("Ctrl+Return"), &window);
    QObject::connect(process, &QShortcut::activated, &window, [&] { ++processRequests; });
    card->refresh();
    window.show();
    window.activateWindow();
    REQUIRE(QTest::qWaitForWindowActive(&window));
    // the control: on a plain button Space reaches the window's shortcut
    plain->setFocus();
    QTest::keyClick(plain, Qt::Key_Space);
    REQUIRE(model.playing());
    model.setPlaying(false);
    PresetButton* button = card->findChild<PresetButton*>();
    REQUIRE(button);
    QMenu* menu = button->menu();
    REQUIRE(menu);
    int shown = 0;
    QObject::connect(menu, &QMenu::aboutToShow, menu, [&] {
        ++shown;
        QTimer::singleShot(0, menu, &QMenu::close);
    });
    button->setFocus();
    QTest::keyClick(button, Qt::Key_Return, Qt::ControlModifier);  // «Обработать» stays the window's (before a menu takes the activation)
    CHECK(processRequests == 1);
    CHECK(shown == 0);
    QTest::keyClick(button, Qt::Key_Space);
    CHECK(shown == 1);
    CHECK_FALSE(model.playing());
    QTest::keyClick(button, Qt::Key_Return);
    CHECK(shown == 2);
    QTest::keyClick(button, Qt::Key_Down, Qt::AltModifier);
    CHECK(shown == 3);
    QTest::keyClick(button, Qt::Key_Down);
    CHECK(shown == 3);
    model.setPlaying(false);
}

TEST_CASE("PresetSaveDialog: a bad name disables Save, an existing name turns it into Replace; it names the mark it replaces and what the preset leaves out",
          "[app][presets]") {
    App();
    ClearPresets();
    PresetSaveDialog::Setup setup;
    setup.title = QString::fromUtf8("Сохранить настройки «Улучшения»");
    setup.markNote = QString::fromUtf8("Сейчас для новых проектов: все настройки обработки из «Y» — будет заменено");
    setup.leftOut = QString::fromUtf8("Не войдут в пресет: Формат пасса PNG 16 бит (инженерная настройка) — их переносит только файл проекта");
    setup.problem = [](const QString& n) { return n.isEmpty() ? QString::fromUtf8("пусто") : QString(); };
    setup.exists = [](const QString& n) { return n == QString::fromUtf8("Мягкий"); };
    PresetSaveDialog dialog(setup);
    CHECK_FALSE(dialog.saveButton()->isEnabled());
    CHECK(dialog.nameNote()->text() == QString::fromUtf8("пусто"));
    dialog.nameEdit()->setText(QString::fromUtf8("Новый"));
    CHECK(dialog.saveButton()->isEnabled());
    CHECK(dialog.saveButton()->text() == QString::fromUtf8("Сохранить"));
    dialog.nameEdit()->setText(QString::fromUtf8("Мягкий"));
    CHECK(dialog.saveButton()->text() == QString::fromUtf8("Заменить"));
    CHECK(dialog.nameNote()->text() == QString::fromUtf8("Пресет «Мягкий» уже есть — будет заменён"));
    CHECK(dialog.nameEdit()->maxLength() == 120);
    CHECK_FALSE(dialog.markNote()->isVisibleTo(&dialog));  // only with «Применять к новым проектам»
    dialog.newProjects()->setChecked(true);
    CHECK(dialog.markNote()->isVisibleTo(&dialog));
    CHECK(dialog.leftOut()->isVisibleTo(&dialog));
    CHECK(dialog.answer().forNewProjects);
    CHECK(dialog.answer().name == QString::fromUtf8("Мягкий"));
    setup.leftOut.clear();
    PresetSaveDialog bare(setup);
    CHECK_FALSE(bare.leftOut()->isVisibleTo(&bare));
    // the NR menu fills it: the pipeline preset's mark it would move, the pass format the preset leaves out
    const auto d = Dir("save_dialog");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.savePipelinePreset("Y", {}, true).ok);
    model.setStageParam("nr", "format", "png");
    PresetMenu menu(model, "nr");
    StubDialogs dialogs;
    menu.setDialogs(dialogs.Make());
    dialogs.saveAnswer = PresetSaveDialog::Answer{QString::fromUtf8("Мягкий"), true};
    menu.saveCurrent();
    REQUIRE(dialogs.lastSetup);
    CHECK(dialogs.lastSetup->title == QString::fromUtf8("Сохранить настройки «Улучшения»"));
    CHECK(dialogs.lastSetup->markNote == QString::fromUtf8("Сейчас для новых проектов: все настройки обработки из «Y» — будет заменено"));
    CHECK(dialogs.lastSetup->leftOut.contains(QString::fromUtf8("Формат пасса")));
    CHECK(dialogs.lastSetup->problem(QString::fromUtf8("Перед сбросом · clip")).contains(QString::fromUtf8("автосохранения")));
    CHECK(dialogs.lastSetup->exists(QString::fromUtf8("мягкий")));  // saved by this very call
    CHECK(PresetStore::List("nr").items.size() == 1);
    CHECK(PresetStore::NewProjectPreset() == QFileInfo(PresetStore::List("nr").items[0].file).fileName());  // the one mark moved
    model.setStageParam("nr", "format", "exr");
    dialogs.lastSetup.reset();
    menu.saveCurrent();
    CHECK_FALSE(dialogs.lastSetup->leftOut.contains(QString::fromUtf8("Формат пасса")));  // at its default: nothing to name
    CHECK(dialogs.lastSetup->leftOut.contains(QString::fromUtf8("Бэкенд stub")));       // the stub method of this project is
    CHECK(dialogs.lastSetup->markNote.isEmpty());  // the mark is on this menu's kind now
    CHECK(PresetStore::List("nr").items.size() == 1);  // the same name: replaced
}

namespace {
PresetButton* PipelineButton(QWidget* panel) {
    for (PresetButton* b : panel->findChildren<PresetButton*>())
        if (b->accessibleName() == QString::fromUtf8("Пресеты обработки")) return b;
    return nullptr;
}
}  // namespace

TEST_CASE("ProjectPanel: the pipeline preset button sits in the Stages header after Process in the Tab order; Space opens its menu instead of playback; items preview the diff per stage",
          "[app][panel][presets][regression]") {
    App();
    ClearPresets();
    {  // no project: the button waits
        AppModel empty(true);
        TaskQueue queue;
        ProjectPanel panel(empty, queue);
        panel.refresh();
        REQUIRE(PipelineButton(&panel));
        CHECK_FALSE(PipelineButton(&panel)->isEnabled());
    }
    const auto d = Dir("panel_presets");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setStageParam("scenes", "threshold", 0.3);
    model.setStageEnabled("fg", false);
    model.setEncode("hevc_nvenc", {{"b", "50M"}}, {10, "auto"});
    REQUIRE(model.savePipelinePreset(QString::fromUtf8("Аниме")).ok);
    model.setStageParam("scenes", "threshold", 0.24);
    model.setStageEnabled("fg", true);
    model.setEncode("h264_nvenc", {}, {});
    TaskQueue queue;
    QWidget window;
    auto* v = new QVBoxLayout(&window);
    auto* panel = new ProjectPanel(model, queue, &window);
    auto* plain = new QPushButton("plain", &window);
    v->addWidget(panel);
    v->addWidget(plain);
    auto* space = new QShortcut(QKeySequence(Qt::Key_Space), &window);
    QObject::connect(space, &QShortcut::activated, &model, [&] { model.setPlaying(!model.playing()); });
    panel->refresh();
    PresetButton* button = PipelineButton(panel);
    REQUIRE(button);
    CHECK(button->isEnabled());
    CHECK(button->text() == QString::fromUtf8("Пресет &обработки"));  // Alt+О
    QPushButton* process = nullptr;
    for (QPushButton* b : panel->findChildren<QPushButton*>())
        if (b->text().startsWith(QString::fromUtf8("Обработать"))) process = b;
    REQUIRE(process);
    process->setEnabled(true);  // the plan has no video here: the order is what counts
    CHECK(NextTab(process, panel) == button);
    QWidget* after = NextTab(button, panel);
    REQUIRE(after);
    CHECK(after->toolTip() == QString::fromUtf8("Стадия участвует в обработке"));  // the switch of the first card
    window.show();
    window.activateWindow();
    REQUIRE(QTest::qWaitForWindowActive(&window));
    plain->setFocus();
    QTest::keyClick(plain, Qt::Key_Space);
    REQUIRE(model.playing());  // the control: the window's Space is live
    model.setPlaying(false);
    QMenu* menu = button->menu();
    REQUIRE(menu);
    int shown = 0;
    QObject::connect(menu, &QMenu::aboutToShow, menu, [&] {
        ++shown;
        QTimer::singleShot(0, menu, &QMenu::close);
    });
    button->setFocus();
    QTest::keyClick(button, Qt::Key_Space);
    CHECK(shown == 1);
    CHECK_FALSE(model.playing());
    // the preview per stage
    emit menu->aboutToShow();
    QAction* item = ActionStarting(menu, QString::fromUtf8("Аниме"));
    REQUIRE(item);
    CHECK_FALSE(item->isChecked());
    const QString tip = item->toolTip();
    INFO(tip.toStdString());
    CHECK(tip.startsWith(QString::fromUtf8("Изменит:\n")));
    CHECK(tip.contains(QString::fromUtf8("  Склейки: Порог склейки %1 → %2").arg(QLocale().toString(0.24, 'f', 2), QLocale().toString(0.3, 'f', 2))));
    CHECK(tip.contains(QString::fromUtf8("  Генерация кадров: выключится")));
    CHECK(tip.contains(QString::fromUtf8("  Кодирование: Кодек H.264 NVENC → HEVC NVENC; Разрядность Авто → 10 бит; Битрейт Авто → 50 Мбит/с")));
    CHECK(tip.contains(QString::fromUtf8("Без изменений: Глубина, Векторы движения, Апскейл, Улучшение")));
    CHECK(item->statusTip() == QString::fromUtf8("Изменит: Склейки, Генерация кадров, Кодирование"));
    StubDialogs quiet;
    panel->pipelinePresetMenu()->setDialogs(quiet.Make());
    item->trigger();
    CHECK(quiet.warnings == 0);  // the summary goes to the status bar and the log: no dialog
    CHECK(quiet.infos == 0);
    CHECK(quiet.confirms == 0);
    CHECK_FALSE(model.stageEntry("fg")->enabled);
    CHECK(model.project().codec == "hevc_nvenc");
    emit menu->aboutToShow();
    item = ActionStarting(menu, QString::fromUtf8("Аниме"));
    REQUIRE(item);
    CHECK(item->isChecked());
    CHECK(ActionStarting(menu, QString::fromUtf8("Перед применением · missing")));
    // the save dialog of this menu names the NR mark it would move
    model.setStageParam("nr", "intensity", 0.8);
    REQUIRE(model.saveStagePreset("nr", QString::fromUtf8("Мягкий"), {}, true).ok);
    StubDialogs dialogs;
    panel->pipelinePresetMenu()->setDialogs(dialogs.Make());
    panel->pipelinePresetMenu()->saveCurrent();
    REQUIRE(dialogs.lastSetup);
    CHECK(dialogs.lastSetup->title == QString::fromUtf8("Сохранить настройки обработки"));
    CHECK(dialogs.lastSetup->markNote == QString::fromUtf8("Сейчас для новых проектов: «Улучшение» из «Мягкий» — будет заменено"));
    emit panel->pipelinePresetMenu()->aboutToShow();
    QMenu* mark = nullptr;
    for (QAction* a : panel->pipelinePresetMenu()->actions())
        if (a->menu() && a->text() == QString::fromUtf8("Для &новых проектов")) mark = a->menu();
    REQUIRE(mark);
    QAction* other = mark->actions().last();
    CHECK(other->text() == QString::fromUtf8("«Улучшение» из «Мягкий»"));
    CHECK(other->isChecked());
    CHECK_FALSE(other->isEnabled());
    CHECK_FALSE(mark->actions()[0]->isChecked());  // «Встроенные умолчания»: the mark is elsewhere
    QSettings().remove("presets/newProject");
    model.setPlaying(false);
}

TEST_CASE("ProjectPanel: a codec outside the list is its own item of the encode card; choosing one of the list changes the project's codec", "[app][panel][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("panel_codec");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setEncode("libx264", {});
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    QComboBox* codec = nullptr;
    for (QComboBox* c : panel.findChildren<QComboBox*>())
        if (c->count() > 0 && c->itemData(0).toString() == "h264_nvenc") codec = c;
    REQUIRE(codec);
    CHECK(codec->count() == 6);
    CHECK(codec->currentText() == QString::fromUtf8("libx264 (из файла проекта)"));
    const auto refused = model.savePipelinePreset(QString::fromUtf8("Не выйдет"));
    CHECK_FALSE(refused.ok);
    CHECK(refused.problems.join(" ").contains(QString::fromUtf8("Кодек: «libx264» — нет в списке")));
    codec->setCurrentIndex(0);  // H.264 NVENC: before, the index stayed 0 and nothing changed
    CHECK(model.project().codec == "h264_nvenc");
    panel.refresh();
    CHECK(codec->count() == 5);
    CHECK(codec->currentIndex() == 0);
    CHECK(model.savePipelinePreset(QString::fromUtf8("Теперь")).ok);
}

// The stages' header with «Пресет обработки» and its open menu (as the NR card's shots: set DLSSVID_SHOTS_DIR, [.shots])
TEST_CASE("ProjectPanel pipeline preset screenshots for a merge request", "[.shots]") {
    App();
    const QString out = qEnvironmentVariable("DLSSVID_SHOTS_DIR");
    if (out.isEmpty()) SKIP("DLSSVID_SHOTS_DIR is not set");
    dlssvid::ApplyTheme(App());
    ClearPresets();
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 48;
    spec.height = 32;
    const auto d = Dir("panel_shots");
    Project p = Project::Create(WriteClip(d / "clip.mkv", spec), d / "passes");
    p.Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    model.setStageParam("nr", "intensity", 0.8);
    model.setStageEnabled("fg", false);
    model.savePipelinePreset(QString::fromUtf8("Аниме 4K"), {}, true);
    model.setStageParam("nr", "intensity", 1.0);
    model.setStageEnabled("fg", true);
    TaskQueue queue;
    const QString scale = QString::number(qEnvironmentVariable("QT_SCALE_FACTOR", "1").toDouble() * 100);
    ProjectPanel panel(model, queue);
    panel.setAttribute(Qt::WA_DontShowOnScreen);
    panel.resize(1100, 900);
    panel.show();
    panel.refresh();
    QApplication::processEvents();
    PresetButton* button = PipelineButton(&panel);
    REQUIRE(button);
    const QPoint at = button->mapTo(&panel, QPoint(0, 0));
    const QString head = out + "/stages_header_" + scale + ".png";
    REQUIRE(panel.grab(QRect(0, at.y() - 12, panel.width(), button->height() + 24)).save(head));
    std::printf("saved %s\n", head.toStdString().c_str());
    PresetMenu* menu = panel.pipelinePresetMenu();
    menu->setAttribute(Qt::WA_DontShowOnScreen);
    emit menu->aboutToShow();
    menu->adjustSize();
    const QString file = out + "/pipeline_preset_menu_" + scale + ".png";
    REQUIRE(menu->grab().save(file));
    std::printf("saved %s\n", file.toStdString().c_str());
    QSettings().remove("presets/newProject");
}

// Review of PR-9: an empty text value (flow.target "" = the default) read as nothing before the arrow
TEST_CASE("ParamText: a change of a text key from or to its empty default reads as the default", "[app][presets][regression]") {
    App();
    const QString t = ChangeText("flow", ParamChange{"target", "", "1920x1080", "ofa", "ofa"});
    INFO(t.toStdString());
    CHECK(t == QString::fromUtf8("Целевое разрешение mv_dlss (WxH) по умолчанию → 1920x1080"));
    CHECK(ChangeText("flow", ParamChange{"target", "1920x1080", "", "ofa", "ofa"}).endsWith(QString::fromUtf8("→ по умолчанию")));
}

// Review of PR-9: the menus' import, export and delete through their dialogs - the copy the clash names, replace, cancel, a pipeline
// preset into the NR card, the current settings exported with what they leave out, a permanent delete
TEST_CASE("PresetMenu: import, export and delete through the dialogs", "[app][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("menu_actions");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    QSignalSpy messages(&model, &AppModel::message);
    PresetMenu nr(model, "nr");
    StubDialogs dialogs;
    nr.setDialogs(dialogs.Make());
    const QString soft = WritePreset(d / "soft.json", CardPresetJson("Мягкий", {{"intensity", 0.7}}));
    dialogs.open = soft;
    nr.importFile();
    REQUIRE(PresetStore::List("nr").items.size() == 1);
    dialogs.clash = PresetDialogs::Clash::Copy;
    nr.importFile();
    CHECK(dialogs.clashName == QString::fromUtf8("Мягкий"));
    CHECK(dialogs.clashCopy == QString::fromUtf8("Мягкий (2)"));
    nr.importFile();
    CHECK(dialogs.clashCopy == QString::fromUtf8("Мягкий (3)"));  // the button names what is saved
    auto names = [] {
        QStringList n;
        for (const auto& i : PresetStore::List("nr").items) n << i.name;
        return n;
    };
    CHECK(names() == QStringList{QString::fromUtf8("Мягкий"), QString::fromUtf8("Мягкий (2)"), QString::fromUtf8("Мягкий (3)")});
    auto stored = [] {
        for (const auto& i : PresetStore::List("nr").items)
            if (i.name == QString::fromUtf8("Мягкий")) return LoadPreset(PresetStore::Path(i.file)).preset.stages.at("nr").params.at("intensity").get<double>();
        return -1.0;
    };
    WritePreset(d / "soft.json", CardPresetJson("Мягкий", {{"intensity", 0.4}}));
    dialogs.clash = PresetDialogs::Clash::Replace;
    nr.importFile();
    CHECK(names().size() == 3);
    CHECK(stored() == Approx(0.4));  // replaced
    CHECK(LastMessage(messages) == QString::fromUtf8("Пресет «Мягкий» импортирован"));
    WritePreset(d / "soft.json", CardPresetJson("Мягкий", {{"intensity", 0.3}}));
    dialogs.clash = PresetDialogs::Clash::Cancel;
    nr.importFile();
    CHECK(names().size() == 3);
    CHECK(stored() == Approx(0.4));  // cancelled: untouched
    CHECK(dialogs.warnings == 0);
    // a pipeline preset into the card: its nr settings, said in a dialog
    nlohmann::json pipe = {{"format", "dlssvid-preset"}, {"schema", 1}, {"scope", "pipeline"}, {"name", "Аниме"}, {"stages", nlohmann::json::object()}};
    pipe["stages"]["nr"] = {{"enabled", true}, {"params", {{"intensity", 0.6}}}};
    dialogs.open = WritePreset(d / "pipe.json", pipe);
    nr.importFile();
    CHECK(dialogs.infos == 1);
    CHECK(dialogs.texts.last().startsWith(QString::fromUtf8("Из пресета обработки «Аниме» взяты настройки «Улучшения».")));
    // the current settings exported: a valid preset of their kind; what it lacks is said
    model.setStageParam("nr", "format", "png");
    dialogs.save = Q(d / "out" / "nr.json");
    nr.exportFile({});
    const PresetLoad card = LoadPreset(d / "out" / "nr.json");
    REQUIRE(card.ok());
    CHECK(card.preset.scope == PresetScope::Stage);
    CHECK(LastMessage(messages).contains(QString::fromUtf8("Не войдут в пресет")));
    PresetMenu all(model, kPipelineTarget);
    all.setDialogs(dialogs.Make());
    model.setEncode("hevc_nvenc", {{"b", "50M"}}, {});
    dialogs.save = Q(d / "out" / "all.json");
    all.exportFile({});
    const PresetLoad whole = LoadPreset(d / "out" / "all.json");
    REQUIRE(whole.ok());
    CHECK(whole.preset.scope == PresetScope::Pipeline);
    CHECK(whole.preset.stages.size() == 6);
    REQUIRE(whole.preset.encode);
    CHECK(whole.preset.encode->codec == "hevc_nvenc");
    CHECK(dialogs.warnings == 0);
    // delete: asked, permanent, the mark on it goes
    const auto listed = PresetStore::List("nr").items;
    const QString victim = listed[0].file;
    PresetStore::SetNewProjectPreset(victim);
    dialogs.answer = false;
    nr.removeFile(victim, listed[0].name);
    CHECK(std::filesystem::exists(PresetStore::Path(victim)));
    dialogs.answer = true;
    nr.removeFile(victim, listed[0].name);
    CHECK(dialogs.texts.last().contains(QFileInfo(victim).fileName()));  // the file named in the question
    CHECK_FALSE(std::filesystem::exists(PresetStore::Path(victim)));
    CHECK(PresetStore::NewProjectPreset().isEmpty());
}

// Review of PR-9: the Russian texts of a few file problems say what the file holds and what it should
TEST_CASE("PresetStore texts: a whole number, a chroma given as a number or in the card's spelling, a list key without a list", "[app][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_texts");
    const auto fractional = PresetStore::Import("nr", WritePreset(d / "passes.json", CardPresetJson("Проходы", {{"passes", 2.5}})));
    INFO(fractional.problems.join(" | ").toStdString());
    CHECK(fractional.problems.join(" ").contains(QString::fromUtf8("Проходы: нужно целое число")));
    nlohmann::json pipe = {{"format", "dlssvid-preset"}, {"schema", 1}, {"scope", "pipeline"}, {"name", "Цвет"}, {"stages", nlohmann::json::object()}};
    pipe["stages"]["nr"] = {{"enabled", true}, {"params", {{"intensity", 0.6}}}};
    for (const nlohmann::json& chroma : {nlohmann::json(420), nlohmann::json("4:2:0")}) {
        INFO(chroma.dump());
        pipe["encode"] = {{"codec", "h264_nvenc"}, {"chroma", chroma}};
        const auto r = PresetStore::Import(kPipelineTarget, WritePreset(d / "chroma.json", pipe));
        INFO(r.problems.join(" | ").toStdString());
        CHECK(r.problems.join(" ").contains(QString::fromUtf8("в файле допустимо строкой \"auto\", \"420\", \"422\" или \"444\"")));
        CHECK_FALSE(r.problems.join(" ").contains(QString::fromUtf8("кодирует")));
    }
    PresetIssue listless;
    listless.kind = PresetIssueKind::ForeignKey;
    listless.stage = "depth";
    listless.key = "model";
    listless.to = "da3";
    listless.kept = true;
    CHECK(PresetStore::IssueText(listless).contains(QString::fromUtf8("нет списка — пресет её не задаёт, оставлено значение проекта")));
    listless.kept = false;  // the preset's switch of the method dropped the project's value
    CHECK(PresetStore::IssueText(listless).contains(QString::fromUtf8("работает значение метода по умолчанию")));
    listless.key = "window";
    CHECK(PresetStore::IssueText(listless).contains(QString::fromUtf8("не относится к методу")));
}

// Review of PR-9: in the GUI too a card preset's name is taken per stage - an NR «Мягкий» next to a depth one is saved and imported
// as a new file, the depth preset untouched (before: «Заменить» overwrote it)
TEST_CASE("Presets: the NR menu never replaces a card preset of another stage with the same name", "[app][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_other_stage");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    const auto depthFile = PresetStore::Path(PresetStore::Dir()) / "depth-soft.json";
    WritePreset(depthFile, CardPresetJson("Мягкий", {{"backend", "vda"}}, "depth"));
    auto bytes = [](const std::filesystem::path& f) {
        std::ifstream in(f, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    const std::string depthBytes = bytes(depthFile);
    CHECK_FALSE(PresetStore::FindByName(QString::fromUtf8("Мягкий"), PresetScope::Stage, "nr"));
    CHECK(PresetStore::FindByName(QString::fromUtf8("Мягкий"), PresetScope::Stage, "depth"));
    PresetMenu menu(model, "nr");
    StubDialogs dialogs;
    menu.setDialogs(dialogs.Make());
    menu.saveCurrent();  // cancelled: the dialog's setup only
    REQUIRE(dialogs.lastSetup);
    CHECK_FALSE(dialogs.lastSetup->exists(QString::fromUtf8("Мягкий")));  // no «Заменить» over the depth preset
    dialogs.saveAnswer = PresetSaveDialog::Answer{QString::fromUtf8("Мягкий"), false};
    menu.saveCurrent();
    const auto listed = PresetStore::List("nr").items;
    REQUIRE(listed.size() == 1);
    CHECK(PresetStore::Path(listed[0].file) != depthFile);
    CHECK(bytes(depthFile) == depthBytes);
    const auto again = model.saveStagePreset("nr", QString::fromUtf8("Мягкий"));
    CHECK(again.exists);
    CHECK(again.file == listed[0].file);  // the clash is with the NR preset
    // an import of an NR «Мягкий» clashes with the NR one only
    const auto imported = PresetStore::Import("nr", WritePreset(d / "soft.json", CardPresetJson("Мягкий", {{"intensity", 0.5}})));
    CHECK(imported.exists);
    CHECK(imported.file == listed[0].file);
    CHECK(bytes(depthFile) == depthBytes);
    // a card preset of a card without a menu, where a pipeline preset is expected: the command line, not a menu that does not exist
    const auto refused = model.applyPipelinePreset(Q(depthFile));
    CHECK(refused.problems.join(" ").contains(QString::fromUtf8("--param-file depth=")));
    CHECK_FALSE(refused.problems.join(" ").contains(QString::fromUtf8("Пресет ▾")));
    // a name with a no-break space at its end: the clash is found before the core would refuse the save
    const auto nbsp = PresetStore::Import("nr", WritePreset(d / "nbsp.json", CardPresetJson("Ночь\xC2\xA0", {{"intensity", 0.4}})));
    REQUIRE(nbsp.ok);
    const auto nbspAgain = PresetStore::Import("nr", WritePreset(d / "nbsp.json", CardPresetJson("Ночь\xC2\xA0", {{"intensity", 0.4}})));
    CHECK(nbspAgain.exists);
    CHECK(nbspAgain.problems.isEmpty());
}

// Review of PR-9: the tooltip of the other kind's mark is explicit rich text - «A & B» reads as written, not «A &amp; B»
TEST_CASE("PresetMenu: the other kind's mark names a preset with & as written", "[app][presets][regression]") {
    App();
    ClearPresets();
    const auto d = Dir("presets_mark_tip");
    StubProjectFile(d / "proj.dlssvid.json", d / "missing.mp4");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.savePipelinePreset("A & B", {}, true).ok);
    PresetMenu menu(model, "nr");
    emit menu.aboutToShow();
    QMenu* mark = nullptr;
    for (QAction* a : menu.actions())
        if (a->menu() && a->text() == QString::fromUtf8("Для &новых проектов")) mark = a->menu();
    REQUIRE(mark);
    QAction* other = mark->actions().last();
    CHECK(other->text() == QString::fromUtf8("Пресет обработки «A && B»"));
    QTextDocument doc;
    doc.setHtml(other->toolTip());
    CHECK(doc.toPlainText().contains(QString::fromUtf8("из «A & B»")));
    QSettings().remove("presets/newProject");
}

// ---- PR-10: the NR preview ----

namespace {
// a processed project of the stub methods (12 frames, upscale x2, no FG): the CLI's passes under passes/
struct PreviewProject {
    std::filesystem::path dir;
    std::unique_ptr<AppModel> model;
    explicit PreviewProject(const char* name, int frames = 12, bool upscale = true) : dir(Dir(name)) {
        ClipSpec spec;
        spec.frames = frames;
        spec.width = 48;
        spec.height = 32;
        Make(WriteClip(dir / "clip.mkv", spec), upscale);
    }
    // TASK-0076: of a video written elsewhere (an AV1 one; Dir(name) empties its folder)
    PreviewProject(const char* name, const std::filesystem::path& clip, bool upscale = true) : dir(Dir(name)) { Make(clip, upscale); }
    void Make(const std::filesystem::path& clip, bool upscale) {
        Project p = Project::Create(clip, dir / "passes");
        for (auto& st : p.stages) {
            if (st.name == "depth" || st.name == "flow" || st.name == "nr") st.params["backend"] = "stub";
            if (st.name == "upscale") {
                st.params["backend"] = "nis";
                st.enabled = upscale;  // off: no color_sr, NR reads the colour from the video
            }
            if (st.name == "fg") st.enabled = false;
        }
        p.resultVideo = dir / "clip_result.mkv";
        p.codec = "ffv1";
        p.Save(dir / "proj.dlssvid.json");
        std::string out;
        if (Subprocess::Run({DLSSVID_CLI_PATH, "process", "--project", (dir / "proj.dlssvid.json").string(), "--warp", "--disable-unavailable"}, &out) != 0)
            throw std::runtime_error("process failed: " + out);
        model = std::make_unique<AppModel>(true);
        model->openProject(Q(dir / "proj.dlssvid.json"));
    }
    std::filesystem::path root() const { return dir / "passes"; }
    // a preview's entry as PreviewRunner publishes it: its color_nr over first..last
    std::filesystem::path FakeEntry(const std::string& key, int64_t first, int64_t last) const {
        const auto entry = root() / ".preview" / "nr" / key;
        const Manifest sr = Manifest::Load(root() / "color_sr");
        PassWriter w(entry / "color_nr", Manifest::ForPass(PassKind::ColorNr, sr.width, sr.height, FileFormat::Exr));
        for (int64_t f = first; f <= last; ++f) w.WriteFrame(f, MakePassImage(PassKind::ColorNr, sr.width, sr.height));
        w.Finish();
        return entry;
    }
    AppModel::NrPreviewShown Shown(const std::filesystem::path& entry, int64_t first, int64_t last) const {
        AppModel::NrPreviewShown s;
        s.dir = entry;
        s.root = root();
        s.key = entry.filename().string();
        s.mode = NrPreviewMode::History;
        s.first = first;
        s.last = last;
        return s;
    }
};
}  // namespace

TEST_CASE("AppModel shows an NR preview as color_nr@preview against the current color_nr, never saves it in the project and drops it with the project", "[app][preview][gpu]") {
    App();
    QSettings().remove("card/nr/previewBefore");
    PreviewProject m("model_preview");
    AppModel& model = *m.model;
    REQUIRE(model.sourceNames().contains("color_nr"));
    const auto entry = m.FakeEntry("abcdef012345", 5, 6);
    QSignalSpy changed(&model, &AppModel::nrPreviewChanged);
    QSignalSpy sources(&model, &AppModel::sourcesChanged);
    const bool dirtyBefore = model.dirty();
    const auto exportBefore = model.exportablePasses();
    model.showNrPreview(m.Shown(entry, 5, 6), true);
    CHECK(changed.count() == 1);
    CHECK(sources.isEmpty());  // not a reload of the passes: the versions panel is not rebuilt
    const ViewportSource* s = model.store().FindSource(kNrPreviewSource);
    REQUIRE(s);
    CHECK(s->firstFrame == 5);
    CHECK(s->lastFrame == 6);
    CHECK(model.compareView() == AppModel::CompareView::BeforeAfter);
    CHECK(model.state().CompareSide(true)->source == kNrPreviewSource);
    CHECK(model.state().CompareSide(false)->source == "color_nr");  // the pass covers 5..6: old settings | new ones
    CHECK(model.store().FrameAt("source", model.time()) == 5);    // the cursor on its first frame
    CHECK(model.dirty() == dirtyBefore);
    bool listed = false;  // an item of the «Улучшение» chip's menu
    for (const auto& c : model.chips())
        if (c.source == "color_nr")
            for (const auto& v : c.versions) listed = listed || v.name == kNrPreviewSource;
    CHECK(listed);
    CHECK(model.exportablePasses() == exportBefore);  // the preview is no pass to export: no second color_nr
    model.setNrPreviewBefore("sr");
    CHECK(model.state().CompareSide(false)->source == "color_sr");
    model.setNrPreviewBefore("nr");
    CHECK(model.state().CompareSide(false)->source == "color_nr");

    // saved: the file names the pass, the session keeps the preview
    REQUIRE(model.saveProject());
    {
        std::ifstream in(m.dir / "proj.dlssvid.json", std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        CHECK(text.find("@preview") == std::string::npos);
        const ViewportState saved = Project::Load(m.dir / "proj.dlssvid.json").viewport;
        REQUIRE(saved.CompareConfigured());
        CHECK(saved.CompareSide(true)->source == "color_nr");
        CHECK(saved.CompareSide(false)->source == "source");
    }
    CHECK(model.state().CompareSide(true)->source == kNrPreviewSource);

    // cleared: its side back to the pass, its files let go (the folder can be deleted at once)
    model.clearNrPreview();
    CHECK_FALSE(model.nrPreview());
    CHECK_FALSE(model.store().FindSource(kNrPreviewSource));
    REQUIRE(model.state().CompareConfigured());  // two sides, not color_nr against itself
    CHECK(model.state().CompareSide(true)->source == "color_nr");
    CHECK(model.state().CompareSide(false)->source == "source");
    std::error_code ec;
    std::filesystem::remove_all(entry, ec);
    CHECK_FALSE(ec);

    // another project (or root) drops a preview and says so: a preview in flight is cancelled, its result dropped by the generation
    const auto again = m.FakeEntry("abcdef012346", 7, 7);
    model.showNrPreview(m.Shown(again, 7, 7), false);
    REQUIRE(model.nrPreview());
    const uint64_t generation = model.generation();
    QSignalSpy context(&model, &AppModel::passesContextChanged);
    {  // a file that names the preview (edited by hand) opens with the pass
        Project p = Project::Load(m.dir / "proj.dlssvid.json");
        p.viewport.SetCompare("color_sr", kNrPreviewSource);
        p.Save(m.dir / "edited.dlssvid.json");
    }
    model.openProject(Q(m.dir / "edited.dlssvid.json"));
    CHECK_FALSE(model.nrPreview());
    CHECK(model.generation() > generation);
    CHECK(context.count() == 1);
    REQUIRE(model.state().CompareConfigured());
    CHECK(model.state().CompareSide(true)->source == "color_nr");
    CHECK_FALSE(model.store().FindSource(kNrPreviewSource));
    {  // the same file over a root without color_nr: the «after» source instead, as on save (review of PR-10)
        Project p = Project::Load(m.dir / "edited.dlssvid.json");
        p.passesRoot = m.dir / "empty_passes";
        p.Save(m.dir / "edited_empty.dlssvid.json");
    }
    model.openProject(Q(m.dir / "edited_empty.dlssvid.json"));
    REQUIRE(model.state().CompareConfigured());
    CHECK(model.state().CompareSide(true)->source != "color_nr");
    CHECK(model.state().CompareSide(true)->source == model.afterSource());
    {  // a grid cell that names the preview: replaced on load too
        Project p = Project::Load(m.dir / "proj.dlssvid.json");
        p.viewport.gridSources[1] = kNrPreviewSource;
        p.Save(m.dir / "edited_grid.dlssvid.json");
    }
    model.openProject(Q(m.dir / "edited_grid.dlssvid.json"));
    CHECK(model.state().gridSources[1] == "color_nr");
}

TEST_CASE("AppModel: the preview's plan has no force marks of the stages above NR; the stages before it are one process --no-encode", "[app][preview][gpu]") {
    App();
    PreviewProject m("preview_plan");
    AppModel& model = *m.model;
    auto action = [](const ProcessPlan& plan, const char* stage) {
        for (const auto& d : plan.stages)
            if (d.name == stage) return d.action;
        return std::string("none");
    };
    CHECK(&model.previewPlan() == &model.plan());
    model.setForce("upscale", true);
    model.refreshPlanIfPending();  // the mark schedules the plan: the preview takes it now
    CHECK(action(model.plan(), "upscale") == "run");
    CHECK(action(model.previewPlan(), "upscale") == "reuse");
    CHECK(action(model.previewPlan(), "nr") == "reuse");
    model.setForce("upscale", false);
    model.setForce("nr", true);  // a mark on NR itself does not touch its inputs
    model.refreshPlanIfPending();
    CHECK(&model.previewPlan() == &model.plan());
    model.setForce("nr", false);
    CHECK(model.upstreamArgs({"depth", "flow", "upscale"}) ==
          QStringList{"process", "--project", Q(model.project().file), "--disable-unavailable", "--stages", "depth,flow,upscale", "--no-encode", "--warp"});
}

namespace {
nlohmann::json VersionsJson(const std::filesystem::path& root) {
    nlohmann::json j = nlohmann::json::array();
    for (const auto& v : ListPassVersions(root)) j.push_back({v.pass, v.id, v.current, v.fingerprint, v.frames});
    return j;
}
std::string FileSha(const std::filesystem::path& f) { return std::filesystem::exists(f) ? Sha256File(f) : std::string(); }
// a command for PreviewRunner that runs a minute (a preview being computed) and is killed by the test
std::pair<QString, QStringList> LongCommand(const NrPreviewJob&) { return {"ping", {"-n", "60", "127.0.0.1"}}; }
}  // namespace

// PR-10, test 10 of the plan: the preview of a frame is written under .preview - no pass, no version, nothing of the plan changes; it is
// shown as color_nr@preview with its range; a repeat comes from the cache; inputs only a restore would give are refused; processing
// preempts a preview being computed and a preview cannot start during processing.
TEST_CASE("NR preview: written under .preview; plan and versions unchanged; color_nr@preview has the range; restore-only inputs refused; the process button stays on, cancels a running preview and queues one run; a preview cannot start during processing",
          "[app][preview][gpu]") {
    App();
    QSettings().remove("card/nr/previewBefore");
    PreviewProject m("preview_test10");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.setForce("upscale", true);  // a mark above NR: the preview reads the passes as they are, the mark stays for «Обработать»
    model.refreshPlan();
    model.seekToSourceFrame(5);
    const nlohmann::json planBefore = model.plan().ToJson(), previewPlanBefore = model.previewPlan().ToJson();
    const nlohmann::json versionsBefore = VersionsJson(m.root());
    const std::string resultBefore = FileSha(model.project().resultVideo);
    const bool dirtyBefore = model.dirty();
    QSignalSpy started(&queue, &TaskQueue::previewStarted);
    QSignalSpy mainStarted(&queue, &TaskQueue::taskStarted);

    const PreviewRunner::Availability before = runner.availability({PreviewRunner::Kind::Frame, 0});
    REQUIRE(before.ok);
    CHECK(before.frame == 5);
    CHECK_FALSE(before.cached);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    CHECK(runner.running());
    Pump([&] { return model.nrPreview().has_value(); }, 60000);
    INFO(runner.statusText().toStdString() << " | " << runner.statusTip().toStdString());
    REQUIRE(model.nrPreview());
    const AppModel::NrPreviewShown shown = *model.nrPreview();
    CHECK(shown.first == 5);
    CHECK(shown.last == 5);
    CHECK(shown.mode == NrPreviewMode::Frame);
    CHECK(shown.dir.parent_path() == m.root() / ".preview" / "nr");
    CHECK(shown.dir.filename().string().size() == 12);
    CHECK(Manifest::Load(shown.dir / "color_nr").firstFrame == 5);
    CHECK(std::filesystem::exists(shown.dir / "preview.json"));
    const ViewportSource* s = model.store().FindSource(kNrPreviewSource);
    REQUIRE(s);
    CHECK(s->firstFrame == 5);
    CHECK(s->lastFrame == 5);
    CHECK(model.state().CompareSide(true)->source == kNrPreviewSource);
    CHECK(model.store().FrameAt("source", model.time()) == 5);
    CHECK(runner.statusText().startsWith(QString::fromUtf8("Показано превью кадра 5 · без истории")));
    // nothing of the project changed
    CHECK(model.plan().ToJson() == planBefore);
    CHECK(model.previewPlan().ToJson() == previewPlanBefore);
    CHECK(VersionsJson(m.root()) == versionsBefore);
    CHECK(model.forced("upscale"));
    CHECK(model.dirty() == dirtyBefore);
    CHECK(FileSha(model.project().resultVideo) == resultBefore);
    CHECK(mainStarted.isEmpty());
    CHECK(runner.usage().entries == 1);
    Pump([&] { return !runner.housekeeping(); }, 10000);  // the clean-up after a preview (a request meanwhile waits for it)
    // again: from the cache, no task
    runner.hide();
    CHECK_FALSE(model.nrPreview());
    const int runs = started.count();
    CHECK(runner.availability({PreviewRunner::Kind::Frame, 0}).cached);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(model.nrPreview());
    CHECK(model.nrPreview()->cached);
    CHECK(started.count() == runs);
    CHECK(runner.statusText().contains(QString::fromUtf8("из кэша")));
    REQUIRE(model.saveProject());
    {
        std::ifstream in(m.dir / "proj.dlssvid.json", std::ios::binary);
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        CHECK(text.find("@preview") == std::string::npos);
    }

    SECTION("restore-only inputs: a frame goes without the vectors, history refuses; the stages before NR bring the version back") {
        model.setForce("upscale", false);
        auto processWith = [&](const char* perf) {  // a run of flow at `perf` (stub), as «Обработать» would make it
            model.setStageParam("flow", "perf", perf);
            REQUIRE(model.saveProject());
            std::string out;
            REQUIRE(Subprocess::Run({DLSSVID_CLI_PATH, "process", "--project", (m.dir / "proj.dlssvid.json").string(), "--warp", "--disable-unavailable"}, &out) == 0);
            model.reloadSources();
        };
        processWith("fast");
        model.setStageParam("flow", "perf", "slow");  // the slow vectors are in the history now
        model.refreshPlan();
        const StageDecision* flow = nullptr;
        for (const auto& d : model.previewPlan().stages)
            if (d.name == "flow") flow = &d;
        REQUIRE(flow);
        REQUIRE(flow->action == "restore");
        const PreviewRunner::Availability frame = runner.availability({PreviewRunner::Kind::Frame, 0});
        CHECK(frame.ok);
        QStringList args;
        runner.setCommandForTests([&](const NrPreviewJob& job) {
            for (const auto& a : job.Args()) args << QString::fromStdString(a);
            return std::pair<QString, QStringList>{"cmd", {"/c", "echo", "1/1 frames"}};
        });
        runner.hide();
        model.seekToSourceFrame(7);
        REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
        Pump([&] { return !args.isEmpty() && !runner.running(); }, 20000);  // after the gap between starts (1.5 s)
        CHECK_FALSE(args.contains("--mv-dir"));  // left out: their stage is not reused
        CHECK(args.contains("--color-dir"));
        runner.setCommandForTests({});
        const PreviewRunner::Availability history = runner.availability({PreviewRunner::Kind::FrameHistory, 0});
        CHECK_FALSE(history.ok);
        CHECK(history.canPrepare);
        CHECK(history.text.contains(QString::fromUtf8("лежит в истории")));
        NrPreviewBar bar(model, runner);
        auto button = [&](const char* text) -> QPushButton* {
            for (QPushButton* b : bar.findChildren<QPushButton*>())
                if (b->text().startsWith(QString::fromUtf8(text))) return b;
            return nullptr;
        };
        QPushButton* prepare = button("Посчитать этапы до улучшения");
        QPushButton* cancel = button("Отменить");
        REQUIRE(prepare);
        REQUIRE(cancel);
        CHECK_FALSE(prepare->isHidden());  // the frame goes without the vectors, the history needs them: the bar offers the stages
        CHECK(prepare->isEnabled());
        CHECK(cancel->isHidden());
        QAbstractButton* segmentButton = nullptr;
        for (QAbstractButton* b : bar.findChildren<QAbstractButton*>())
            if (b->text().startsWith(QString::fromUtf8("Превью отрезка"))) segmentButton = b;
        REQUIRE(segmentButton);
        CHECK_FALSE(segmentButton->isEnabled());
        CHECK(segmentButton->toolTip() == runner.availability({PreviewRunner::Kind::Segment, 1}).text);  // why, not the frame's estimate
        const std::string result = FileSha(model.project().resultVideo);
        const int id = runner.prepareInputs();
        REQUIRE(id > 0);
        CHECK(runner.upstreamRunning());
        CHECK_FALSE(cancel->isHidden());  // the stages before NR can be cancelled from the bar
        Pump([&] { return queue.finished(id); }, 120000);
        REQUIRE(queue.succeeded(id));
        REQUIRE(runner.handleTaskFinished(id, true));  // as MainWindow::onTaskFinished
        CHECK(FileSha(model.project().resultVideo) == result);  // --no-encode: the result untouched
        CHECK(runner.availability({PreviewRunner::Kind::FrameHistory, 0}).ok);
        Pump([&] { return !runner.running() && model.nrPreview() && model.nrPreview()->first == 7; }, 60000);  // the preview asked runs then
        CHECK(model.nrPreview());
    }

    SECTION("NGX on the software adapter is refused before anything runs") {
        model.setStageParam("nr", "backend", "ngx");
        model.refreshPlan();
        const PreviewRunner::Availability a = runner.availability({PreviewRunner::Kind::Frame, 0});
        CHECK_FALSE(a.ok);
        CHECK(a.text.contains(QString::fromUtf8("программный адаптер")));  // the app's block comes before the gate (no DLL or not)
        CHECK_FALSE(runner.start({PreviewRunner::Kind::Frame, 0}));
        CHECK_FALSE(runner.running());
    }

    SECTION("«Обработать» stays on during a preview and preempts it; a second press queues nothing; a preview cannot start during processing") {
        runner.hide();
        runner.setCommandForTests(LongCommand);
        ProjectPanel panel(model, queue);
        QPushButton* process = nullptr;
        for (QPushButton* b : panel.findChildren<QPushButton*>())
            if (b->text().startsWith(QString::fromUtf8("Обработать"))) process = b;
        REQUIRE(process);
        model.seekToSourceFrame(8);
        REQUIRE(runner.start({PreviewRunner::Kind::FrameHistory, 0}));
        Pump([&] { return runner.running(); }, 5000);  // after the gap between starts (1.5 s)
        REQUIRE(runner.running());
        std::filesystem::path work;
        for (const auto& e : std::filesystem::directory_iterator(m.root() / ".preview" / "nr"))
            if (e.path().filename().string().find(".part-") != std::string::npos) work = e.path();
        REQUIRE_FALSE(work.empty());
        panel.refresh();
        CHECK(process->isEnabled());  // a preview does not hold processing back
        QSignalSpy queued(&panel, &ProjectPanel::processQueued);
        process->click();
        REQUIRE(queued.count() == 1);
        const int mainId = queued.first().at(0).toInt();
        CHECK_FALSE(process->isEnabled());  // at once: the run waits for the preview's process to exit
        for (QShortcut* sc : panel.findChildren<QShortcut*>())
            if (sc->key() == QKeySequence("Ctrl+Return")) emit sc->activated();
        CHECK(queued.count() == 1);  // a second press queues no second run
        CHECK_FALSE(runner.start({PreviewRunner::Kind::Frame, 0}));  // processing waits: no preview
        CHECK(runner.statusText().contains(QString::fromUtf8("Идёт обработка")));
        Pump([&] { return queue.finished(mainId); }, 120000);
        REQUIRE(queue.finished(mainId));
        CHECK(mainStarted.count() == 1);
        CHECK_FALSE(runner.running());
        CHECK(runner.statusText() == QString::fromUtf8("Превью отменено: началась обработка"));
        CHECK_FALSE(std::filesystem::exists(work));
    }
}

TEST_CASE("NR preview: a changed setting marks the shown preview stale and the old value clears it", "[app][preview][gpu]") {
    App();
    PreviewProject m("preview_stale");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value(); }, 60000);
    REQUIRE(model.nrPreview());
    CHECK(runner.staleReason().isEmpty());
    model.setStageParam("nr", "intensity", 1.3);
    model.refreshPlan();
    CHECK(runner.staleReason() == QString::fromUtf8("настройки изменились"));
    CHECK(runner.statusText() == QString::fromUtf8("Показано превью для прежних настроек — настройки изменились"));
    CHECK(NrPreviewCellSuffix(*model.nrPreview(), FrameState::Ready, true).contains(QString::fromUtf8("устарело")));
    model.setStageParam("nr", "intensity", 1.0);
    model.refreshPlan();
    CHECK(runner.staleReason().isEmpty());
    CHECK(runner.statusText().startsWith(QString::fromUtf8("Показано превью кадра 3")));
    CHECK_FALSE(runner.statusText().contains(QString::fromUtf8("из кэша")));  // computed, not taken from the cache

    // changed while a preview computes: its result comes as one of the earlier settings (review of PR-10)
    runner.hide();
    Pump([&] { return !runner.housekeeping(); }, 10000);
    Pump([] { return false; }, 1600);  // the gap between starts: the run starts now, with 1.0
    model.seekToSourceFrame(4);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(runner.running());
    model.setStageParam("nr", "intensity", 1.2);
    model.refreshPlan();
    Pump([&] { return model.nrPreview().has_value() && !runner.running(); }, 60000);
    REQUIRE(model.nrPreview());
    CHECK(model.nrPreview()->first == 4);
    CHECK(runner.staleReason() == QString::fromUtf8("настройки изменились"));
    CHECK(runner.statusText() == QString::fromUtf8("Показано превью для прежних настроек — настройки изменились"));
    // the colour would be computed again: nothing was recomputed yet, the stages before NR would be (review of PR-10)
    model.setStageParam("upscale", "scale", 1.5);
    model.refreshPlan();
    CHECK(runner.staleReason() == QString::fromUtf8("этапы до улучшения нужно пересчитать"));
}

TEST_CASE("NR preview: the last request wins over a run in flight - a cached frame shown meanwhile stays, the run fills the cache; a segment cancelled for it says nothing",
          "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_last_wins");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(2);  // frame 2 computed: it is in the cache
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    runner.hide();
    Pump([] { return false; }, 1600);  // the gap between starts
    model.seekToSourceFrame(6);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // frame 6 runs
    REQUIRE(runner.running());
    model.seekToSourceFrame(2);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // frame 2 from the cache, while 6 runs
    REQUIRE(model.nrPreview());
    CHECK(model.nrPreview()->first == 2);
    Pump([&] { return !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    CHECK(model.nrPreview()->first == 2);  // not replaced by the older request
    CHECK(runner.statusText().contains(QString::fromUtf8("из кэша")));
    model.seekToSourceFrame(6);
    CHECK(runner.availability({PreviewRunner::Kind::Frame, 0}).cached);  // the run of 6 was kept

    // a segment is cancelled for a cached frame: the status stays the frame's, the bar forgets the run once it is gone
    NrPreviewBar bar(model, runner);
    QPushButton* cancel = nullptr;
    for (QPushButton* b : bar.findChildren<QPushButton*>())
        if (b->text() == QString::fromUtf8("Отменить")) cancel = b;
    REQUIRE(cancel);
    runner.setCommandForTests(LongCommand);
    Pump([] { return false; }, 1600);
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Segment, 1}));
    REQUIRE(runner.running());
    model.seekToSourceFrame(2);
    Pump([] { return false; }, 300);  // the bar's refresh after the seek: before the hit, the segment still running
    REQUIRE(runner.running());
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // the hit: the bar refreshed with the segment still exiting
    CHECK_FALSE(cancel->isHidden());
    Pump([&] { return !runner.running(); }, 20000);
    Pump([] { return false; }, 200);
    CHECK(model.nrPreview()->first == 2);
    CHECK(runner.statusText().contains(QString::fromUtf8("из кэша")));
    CHECK(cancel->isHidden());  // nothing runs
}

TEST_CASE("NR preview: a request while a cancelled run is still exiting runs after it, in this project or the one opened since", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_dying");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    QSignalSpy started(&queue, &TaskQueue::previewStarted);
    auto echo = [](const NrPreviewJob&) { return std::pair<QString, QStringList>{"cmd", {"/c", "echo", "1/1 frames"}}; };
    runner.setCommandForTests(LongCommand);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(runner.running());
    runner.cancel();
    runner.setCommandForTests(echo);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // the same preview: the cancelled run serves nothing
    Pump([&] { return started.count() >= 2 && !runner.running(); }, 20000);
    CHECK(started.count() == 2);
    // another project while a run exits: a click there waits for the exit, then runs
    Pump([] { return false; }, 1600);
    runner.setCommandForTests(LongCommand);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(runner.running());
    model.openProject(Q(m.dir / "proj.dlssvid.json"));
    runner.setCommandForTests(echo);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return started.count() >= 4 && !runner.running(); }, 20000);
    CHECK(started.count() == 4);
}

TEST_CASE("NR preview: low on disk, a preview in the cache is shown and not marked stale; one not computed is refused", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_disk");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(4);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    INFO(runner.statusText().toStdString() << " | " << runner.statusTip().toStdString());
    REQUIRE(model.nrPreview());
    runner.hide();
    runner.setFreeSpaceForTests([] { return uint64_t{1} << 30; });  // under the 2 GiB the previews leave free
    const PreviewRunner::Availability a = runner.availability({PreviewRunner::Kind::Frame, 0});
    CHECK(a.ok);
    CHECK(a.cached);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(model.nrPreview());
    CHECK(runner.statusText().contains(QString::fromUtf8("из кэша")));
    model.refreshPlan();
    CHECK(runner.staleReason().isEmpty());  // the disk changes nothing of the preview shown
    model.seekToSourceFrame(6);
    const PreviewRunner::Availability b = runner.availability({PreviewRunner::Kind::Frame, 0});
    CHECK_FALSE(b.ok);
    CHECK(b.text.startsWith(QString::fromUtf8("Не хватает места")));
}

TEST_CASE("NR preview bar follows processing: it says so while a Main task runs and the prepare button refuses with that text", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_bar_main");
    AppModel& model = *m.model;
    model.setStageParam("upscale", "scale", 1.5);  // the colour to compute: the bar offers the stages before NR
    model.refreshPlan();
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    NrPreviewBar bar(model, runner);
    QPushButton* prepare = nullptr;
    for (QPushButton* b : bar.findChildren<QPushButton*>())
        if (b->text().startsWith(QString::fromUtf8("Посчитать этапы до улучшения"))) prepare = b;
    REQUIRE(prepare);
    REQUIRE_FALSE(prepare->isHidden());
    auto status = [&] {
        for (QLabel* l : bar.findChildren<QLabel*>())
            if (l->text().contains(QString::fromUtf8("Идёт обработка"))) return true;
        return false;
    };
    const int id = queue.enqueue("main", "cmd", {"/c", "ping", "-n", "3", "127.0.0.1"});
    Pump([&] { return prepare->isHidden(); }, 5000);
    CHECK(prepare->isHidden());
    CHECK(status());
    CHECK(runner.prepareInputs() == -1);
    CHECK(runner.statusText().contains(QString::fromUtf8("Идёт обработка")));
    Pump([&] { return queue.finished(id); }, 20000);
    Pump([] { return false; }, 100);
    CHECK_FALSE(prepare->isHidden());  // processing over: the button again
    CHECK_FALSE(status());
}

TEST_CASE("NR preview: Use, Delete, gc and the mask row wait for a running preview and come back after it", "[app][preview][gpu]") {
    App();
    PreviewProject m("preview_gates");
    AppModel& model = *m.model;
    model.setStageParam("flow", "perf", "fast");  // a run at another perf: the vectors made before are a version in the history
    REQUIRE(model.saveProject());
    std::string out;
    REQUIRE(Subprocess::Run({DLSSVID_CLI_PATH, "process", "--project", (m.dir / "proj.dlssvid.json").string(), "--warp", "--disable-unavailable"}, &out) == 0);
    model.reloadSources();
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    ProjectPanel panel(model, queue);
    panel.setPreviewRunner(&runner);
    auto named = [&](const char* text) {
        QList<QPushButton*> l;
        for (QPushButton* b : panel.findChildren<QPushButton*>())
            if (b->text() == QString::fromUtf8(text)) l << b;
        return l;
    };
    const QList<QPushButton*> use = named("Вернуть"), remove = named("Удалить"), gc = named("Очистить старые");
    REQUIRE_FALSE(use.isEmpty());
    REQUIRE_FALSE(remove.isEmpty());
    REQUIRE(gc.size() == 1);
    ControlMaskRow* row = panel.findChild<ControlMaskRow*>();
    REQUIRE(row);
    auto all = [&](bool enabled) {
        bool same = gc.first()->isEnabled() == enabled && row->loadButton()->isEnabled() == enabled;
        for (QPushButton* b : use + remove) same = same && b->isEnabled() == enabled;
        return same;
    };
    REQUIRE(all(true));
    runner.setCommandForTests(LongCommand);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return all(false); }, 5000);
    CHECK(all(false));  // a preview reads the passes and the mask: they wait (user decision 2)
    CHECK(use.first()->toolTip() == QString::fromUtf8("Недоступно во время обработки, превью или загрузки маски"));
    CHECK(row->loadButton()->toolTip() == QString::fromUtf8("Недоступно во время обработки или превью улучшения"));
    runner.cancel();
    Pump([&] { return !queue.previewBusy(); }, 20000);
    Pump([] { return false; }, 100);
    CHECK(all(true));

    // «Удалить»: a preview that starts while its question is open stops the removal (the check is repeated after the dialog)
    Pump([] { return false; }, 1600);  // the gap between starts: the preview starts at once inside the dialog
    const nlohmann::json versions = VersionsJson(m.root());
    int questions = 0, notes = 0;
    QTimer answer;
    answer.setInterval(50);
    QObject::connect(&answer, &QTimer::timeout, [&] {
        for (QWidget* w : QApplication::topLevelWidgets()) {
            auto* box = qobject_cast<QMessageBox*>(w);
            if (!box || !box->isVisible()) continue;
            if (QAbstractButton* yes = box->button(QMessageBox::Yes)) {
                ++questions;
                runner.start({PreviewRunner::Kind::Frame, 0});
                yes->click();
            } else {
                ++notes;
                box->accept();
            }
        }
    });
    answer.start();
    remove.first()->click();
    answer.stop();
    CHECK(questions == 1);
    CHECK(notes == 1);  // «Идёт обработка или превью улучшения — удалите версию, когда они закончатся»
    CHECK(VersionsJson(m.root()) == versions);  // nothing removed
    runner.cancel();
    Pump([&] { return !queue.previewBusy(); }, 20000);
}

TEST_CASE("NR preview: the prepare button names every stage the click computes; a frame that now goes without depth is stale for the stages to compute",
          "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_upstream_set");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(4);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    REQUIRE(runner.staleReason().isEmpty());
    model.setStageParam("depth", "stabilize", "none");  // depth would run; the NIS upscale reads no guides: a frame goes without depth
    model.refreshPlan();
    const StageDecision* depth = nullptr;
    for (const auto& d : model.previewPlan().stages)
        if (d.name == "depth") depth = &d;
    REQUIRE(depth);
    REQUIRE(depth->action == "run");
    CHECK(runner.availability({PreviewRunner::Kind::Frame, 0}).ok);
    CHECK(runner.staleReason() == QString::fromUtf8("этапы до улучшения нужно пересчитать"));  // nothing was recomputed yet
    model.setStageParam("upscale", "scale", 1.5);  // the colour too: the frame stops at the upscale, the click computes depth as well
    model.refreshPlan();
    const PreviewRunner::Availability f = runner.availability({PreviewRunner::Kind::Frame, 0});
    CHECK_FALSE(f.ok);
    CHECK(f.canPrepare);
    CHECK(f.upstream.contains(model.stageTitle("depth")));
    CHECK(f.upstream.contains(model.stageTitle("upscale")));
    CHECK(f.text.contains(model.stageTitle("depth")));
}

TEST_CASE("NR preview: a request made after the watchdog stopped a hung run is served once the killed process exits; one made before is dropped",
          "[app][preview][regression]") {
    App();
    PreviewProject m("preview_watchdog");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    QSignalSpy started(&queue, &TaskQueue::previewStarted);
    runner.setWatchdogMsForTests(300);
    runner.setCommandForTests(LongCommand);
    model.seekToSourceFrame(2);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(runner.running());
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // waits; dropped with the hang
    runner.setCommandForTests([](const NrPreviewJob&) { return std::pair<QString, QStringList>{"cmd", {"/c", "echo", "1/1 frames"}}; });
    bool asked = false;
    runner.setOnWatchdogForTests([&] {
        runner.setWatchdogMsForTests(60000);  // only the first run hangs: on a busy machine `cmd /c echo` can outlast 300 ms (TASK-0069)
        model.seekToSourceFrame(5);
        asked = runner.start({PreviewRunner::Kind::Frame, 0});  // the killed process has not exited yet
    });
    Pump([&] { return started.count() >= 2 && !runner.running(); }, 20000);
    Pump([] { return false; }, 1800);
    CHECK(asked);
    CHECK(started.count() == 2);

    // no request after the hang: the one made before it does not run after the kill
    runner.setOnWatchdogForTests({});
    runner.setWatchdogMsForTests(300);
    runner.setCommandForTests(LongCommand);
    model.seekToSourceFrame(6);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(runner.running());
    model.seekToSourceFrame(7);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // waits
    Pump([&] { return started.count() >= 3 && !runner.running(); }, 20000);
    Pump([] { return false; }, 1800);
    CHECK(started.count() == 3);
    CHECK(runner.statusText().startsWith(QString::fromUtf8("Превью не ответило")));
}

TEST_CASE("NR preview: a run the watchdog stopped says how far the CLI got - its last line and what followed it are the status tip", "[app][preview][regression]") {
    // TASK-0069: a `dlssvid nr` hung on the CI, 9500 runs outside it did not: the next one has to explain itself
    App();
    PreviewProject m("preview_watchdog_line");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    runner.setWatchdogMsForTests(3000);
    runner.setCommandForTests([](const NrPreviewJob&) { return std::pair<QString, QStringList>{"cmd", {"/c", "echo", "stage-marker", "&", "<nul", "set", "/p", "=partial-tail", "&", "ping", "-n", "8", "127.0.0.1", ">nul"}}; });
    model.seekToSourceFrame(2);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return !runner.running(); }, 20000);
    REQUIRE(runner.statusText().startsWith(QString::fromUtf8("Превью не ответило")));
    CHECK(runner.statusTip().contains("stage-marker"));
    CHECK(runner.statusTip().contains("partial-tail"));  // no line end after it, as the CLI's "\r3/7 frames"
}

TEST_CASE("NR preview: processing preempts a run superseded by a cached frame and the bar keeps the cached frame's status", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_preempt_superseded");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(2);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    Pump([] { return false; }, 1600);
    runner.setCommandForTests(LongCommand);
    model.seekToSourceFrame(6);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // frame 6 runs
    model.seekToSourceFrame(2);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // frame 2 from the cache, 6 goes on
    const QString shown = runner.statusText();
    REQUIRE(shown.contains(QString::fromUtf8("из кэша")));
    const int mainId = queue.enqueue("main", "cmd", {"/c", "echo", "1/1 frames"});
    Pump([&] { return queue.finished(mainId) && !runner.running(); }, 20000);
    CHECK(runner.statusText() == shown);  // not «Превью отменено: началась обработка»: frame 2 is on screen
}

TEST_CASE("NR preview: auto update is silent during processing and keeps the stale status; an edit that leaves the key shows nothing anew", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_auto_quiet");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    runner.setPointerHeldForTests([] { return false; });
    runner.setDebounceMsForTests(100);
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    runner.setAutoUpdate(true);
    QSignalSpy started(&queue, &TaskQueue::previewStarted);
    QSignalSpy shownAgain(&model, &AppModel::nrPreviewChanged);
    const QString status = runner.statusText();
    model.setStageEnabled("fg", true);  // a stage after NR: the preview's key stays
    model.setStageEnabled("fg", false);
    Pump([] { return false; }, 2000);
    CHECK(started.isEmpty());
    CHECK(shownAgain.isEmpty());  // not shown again: no reload of the viewport
    CHECK(runner.statusText() == status);
    // processing: a change marks the preview stale, auto update keeps quiet, the stale status outlives the processing
    const int mainId = queue.enqueue("main", "cmd", {"/c", "ping", "-n", "2", "127.0.0.1"});
    model.setStageParam("nr", "intensity", 1.3);
    model.refreshPlan();
    REQUIRE(runner.staleReason() == QString::fromUtf8("настройки изменились"));
    const QString stale = QString::fromUtf8("Показано превью для прежних настроек — настройки изменились");
    Pump([] { return false; }, 400);  // past the debounce: auto update keeps quiet while processing runs
    REQUIRE_FALSE(queue.finished(mainId));
    CHECK(runner.statusText() == stale);
    CHECK_FALSE(runner.start({PreviewRunner::Kind::Frame, 0}));  // a click is refused...
    CHECK(runner.statusText().contains(QString::fromUtf8("Идёт обработка")));
    Pump([&] { return queue.finished(mainId); }, 20000);
    Pump([] { return false; }, 300);
    CHECK(runner.statusText() == stale);  // ...and when the refusal goes, the stale status is back
    runner.setAutoUpdate(false);
}

TEST_CASE("CompareBar: with no current color_nr the preview has a chip of its own, after the numbered ones", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_chip");
    AppModel& model = *m.model;
    std::filesystem::remove_all(m.root() / "color_nr");  // NR not computed yet: no «Улучшение» chip to hang on
    model.reloadSources();
    REQUIRE_FALSE(model.store().FindSource("color_nr"));
    std::map<std::string, int> keys;
    for (const auto& c : model.chips()) keys[c.source] = c.hotkey;
    model.showNrPreview(m.Shown(m.FakeEntry("abcdef012345", 4, 4), 4, 4), false);
    const auto chips = model.chips();
    REQUIRE_FALSE(chips.empty());
    CHECK(chips.back().source == kNrPreviewSource);
    CHECK(chips.back().hotkey == 0);
    for (const auto& c : chips)
        if (c.source != kNrPreviewSource) CHECK(c.hotkey == keys[c.source]);  // the keys 1..9 do not move
    CompareBar bar(model);
    QToolButton* chip = nullptr;
    for (QToolButton* b : bar.findChildren<QToolButton*>())
        if (b->text() == HumanSourceName(kNrPreviewSource)) chip = b;
    REQUIRE(chip);
    CHECK(chip->isChecked());  // the «after» side shows it
    model.clearNrPreview();
    for (const auto& c : model.chips()) CHECK(c.source != kNrPreviewSource);
}

TEST_CASE("NrPreviewStaleReason names what changed; the disk budget changes nothing; a failed plan is not NR off", "[app][preview][regression]") {
    NrPreviewJob shown;
    shown.keyJson = R"({"inputs":{"color_sr":"a"},"masks":{},"params":{"intensity":1},"tool":{"dll":"d1"}})";
    NrPreviewJob now = shown;
    CHECK(NrPreviewStaleReason(shown, now, false).isEmpty());
    now.gate.why = NrPreviewBlock::Disk;
    CHECK(NrPreviewStaleReason(shown, now, false).isEmpty());
    now.gate.why = NrPreviewBlock::NrOff;
    CHECK(NrPreviewStaleReason(shown, now, false) == QString::fromUtf8("улучшение выключено"));
    CHECK(NrPreviewStaleReason(shown, now, true) == QString::fromUtf8("в плане ошибка"));  // an empty plan has no nr decision
    now.gate.why = NrPreviewBlock::Upstream;
    CHECK(NrPreviewStaleReason(shown, now, false) == QString::fromUtf8("этапы до улучшения нужно пересчитать"));
    now = shown;
    now.keyJson = R"({"inputs":{"color_sr":"a"},"masks":{},"params":{"intensity":1.3},"tool":{"dll":"d1"}})";
    CHECK(NrPreviewStaleReason(shown, now, false) == QString::fromUtf8("настройки изменились"));
    now = shown;
    now.gate.dropped = {"depth_dlss"};
    now.keyJson = R"({"inputs":{},"masks":{},"params":{"intensity":1},"tool":{"dll":"d1"}})";
    CHECK(NrPreviewStaleReason(shown, now, false) == QString::fromUtf8("этапы до улучшения нужно пересчитать"));
    now.gate.dropped.clear();
    CHECK(NrPreviewStaleReason(shown, now, false) == QString::fromUtf8("входы пересчитаны"));
    now = shown;
    now.keyJson = R"({"inputs":{"color_sr":"a"},"masks":{"mask_ui":"m"},"params":{"intensity":1},"tool":{"dll":"d1"}})";
    CHECK(NrPreviewStaleReason(shown, now, false) == QString::fromUtf8("маски изменились"));
    now.keyJson = R"({"inputs":{"color_sr":"a"},"masks":{},"params":{"intensity":1},"tool":{"dll":"d2"}})";
    CHECK(NrPreviewStaleReason(shown, now, false) == QString::fromUtf8("сменилась nvngx_dlssnr.dll"));
}

TEST_CASE("NR preview bar: the frame button's menu stays reachable while the frame is refused - the cache can be cleared from it", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_bar_menu");
    AppModel& model = *m.model;
    const auto e = m.FakeEntry("abcdef012345", 0, 0);
    std::ofstream(e / "preview.json") << nlohmann::json{{"format", "dlssvid-nr-preview"}, {"key", "abcdef012345"}, {"bytes", 100}}.dump();
    model.setStageParam("upscale", "scale", 1.5);  // the frame stops at the upscale, and so does the history
    model.refreshPlan();
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    REQUIRE(runner.usage().entries == 1);
    NrPreviewBar bar(model, runner);
    QToolButton* frame = nullptr;
    for (QToolButton* b : bar.findChildren<QToolButton*>())
        if (b->text() == QString::fromUtf8("Превью кадра")) frame = b;
    REQUIRE(frame);
    REQUIRE(frame->menu());
    REQUIRE_FALSE(runner.availability({PreviewRunner::Kind::Frame, 0}).ok);
    CHECK(frame->isEnabled());  // its menu opens
    const QList<QAction*> items = frame->menu()->actions();
    REQUIRE(items.size() >= 3);
    CHECK_FALSE(items.value(0)->isEnabled());  // «Кадр с историей» refused too
    CHECK(items.value(2)->isEnabled());        // «Очистить превью (…)…»
    frame->click();                            // the default action says why
    CHECK_FALSE(runner.running());
    CHECK(runner.statusText().startsWith(QString::fromUtf8("Сначала посчитайте этапы до улучшения")));
}

TEST_CASE("NR preview: the time calibration is kept per size NR runs at, not per source size", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_calibration_size");
    AppModel& model = *m.model;
    QSettings().remove("preview/nr");
    const Manifest sr = Manifest::Load(m.root() / "color_sr");
    REQUIRE(static_cast<int>(sr.width) != static_cast<int>(model.sourceInfo().width));  // the upscale: NR runs at another size
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(4);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    QSettings s;
    CHECK(s.contains(QString("preview/nr/other/%1x%2/frame_ms").arg(sr.width).arg(sr.height)));
    CHECK_FALSE(s.contains(QString("preview/nr/other/%1x%2/frame_ms").arg(model.sourceInfo().width).arg(model.sourceInfo().height)));
    QSettings().remove("preview/nr");
}

TEST_CASE("NR preview: auto update after an edit that changes no key leaves a running segment alone", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_auto_segment");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    runner.setPointerHeldForTests([] { return false; });
    runner.setDebounceMsForTests(100);
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    runner.setAutoUpdate(true);
    Pump([] { return false; }, 1600);
    runner.setCommandForTests(LongCommand);
    REQUIRE(runner.start({PreviewRunner::Kind::Segment, 1}));  // from the same cursor
    REQUIRE(runner.running());
    const int segment = runner.runningTaskId();
    model.setStageEnabled("fg", true);  // a stage after NR: neither key changes
    model.setStageEnabled("fg", false);
    Pump([] { return false; }, 1000);
    CHECK(runner.running());
    CHECK_FALSE(queue.cancelled(segment));
    runner.setAutoUpdate(false);
    runner.cancel();
    Pump([&] { return !queue.previewBusy(); }, 20000);
}

TEST_CASE("NR preview: a preview the cache could not take says why - in the tooltip, and in the line in the engineer mode", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_uncached");
    AppModel& model = *m.model;
    model.setEngineerMode(true);
    struct EngineerOff {
        AppModel& model;
        ~EngineerOff() { model.setEngineerMode(false); }  // remembered in QSettings: not for the other tests
    } engineerOff{model};
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    const Manifest sr = Manifest::Load(m.root() / "color_sr");
    std::unique_ptr<std::ifstream> held;
    runner.setCommandForTests([&](const NrPreviewJob& job) {  // the run's output written here; a file of it held open
        PassWriter w(job.workDir / "color_nr", Manifest::ForPass(PassKind::ColorNr, sr.width, sr.height, FileFormat::Exr));
        for (int64_t f = job.first; f < job.first + job.frames; ++f) w.WriteFrame(f, MakePassImage(PassKind::ColorNr, sr.width, sr.height));
        w.Finish();
        const nlohmann::json stats = {{"frames", job.warmup + job.frames}, {"frames_written", job.frames}, {"warmup_frames", job.warmup},
                                      {"ms_per_frame_wall", 10.0}, {"control_mask", nullptr}};
        std::ofstream(job.workDir / "nr.json") << nlohmann::json{{"stats", stats}, {"diagnostics", nlohmann::json::object()}}.dump();
        held = std::make_unique<std::ifstream>(job.workDir / "nr.json");  // the folder cannot be renamed into the cache meanwhile
        return std::pair<QString, QStringList>{"cmd", {"/c", "echo", "1/1 frames"}};
    });
    model.seekToSourceFrame(4);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    held.reset();
    REQUIRE(model.nrPreview());
    INFO(runner.statusText().toStdString() << " | " << runner.statusTip().toStdString());
    CHECK(runner.statusTip().contains(QString::fromUtf8("папку превью не удалось переименовать")));  // not «другая nvngx_dlssnr.dll»
    CHECK(runner.statusText().contains(QString::fromUtf8("не сохранено в кэш")));
    // auto update after an edit outside its key: the uncached preview on screen is neither computed nor shown again
    runner.setPointerHeldForTests([] { return false; });
    runner.setDebounceMsForTests(100);
    runner.setAutoUpdate(true);
    Pump([] { return false; }, 1600);
    QSignalSpy started(&queue, &TaskQueue::previewStarted);
    QSignalSpy shownAgain(&model, &AppModel::nrPreviewChanged);
    model.setStageEnabled("fg", true);
    model.setStageEnabled("fg", false);
    Pump([] { return false; }, 1000);
    CHECK(started.isEmpty());
    CHECK(shownAgain.isEmpty());
    // a segment running meanwhile: the same edit leaves it alone too
    runner.setCommandForTests(LongCommand);
    REQUIRE(runner.start({PreviewRunner::Kind::Segment, 1}));
    REQUIRE(runner.running());
    const int segment = runner.runningTaskId();
    model.setStageEnabled("fg", true);
    model.setStageEnabled("fg", false);
    Pump([] { return false; }, 1000);
    CHECK(runner.running());
    CHECK_FALSE(queue.cancelled(segment));
    runner.setAutoUpdate(false);
    runner.cancel();
    Pump([&] { return !queue.previewBusy(); }, 20000);
}

TEST_CASE("NR preview: a request made after the preempting processing was dropped, while the killed preview exits, runs", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_preempt_dropped");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    QSignalSpy started(&queue, &TaskQueue::previewStarted);
    runner.setCommandForTests(LongCommand);
    model.seekToSourceFrame(2);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(runner.running());
    const int mainId = queue.enqueue("main", "cmd", {"/c", "echo", "x"});  // preempts: the preview is killed, its exit comes later
    queue.cancel(mainId);                                                    // the processing dropped before it started
    REQUIRE_FALSE(queue.mainBusy());
    runner.setCommandForTests([](const NrPreviewJob&) { return std::pair<QString, QStringList>{"cmd", {"/c", "echo", "1/1 frames"}}; });
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // the killed run has not exited yet: it waits
    Pump([&] { return started.count() >= 2 && !runner.running(); }, 20000);
    CHECK(started.count() == 2);
}

TEST_CASE("NR preview: an auto request parked by a save stays one - a running segment and the preview on screen stay", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_auto_parked");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    runner.setPointerHeldForTests([] { return false; });
    runner.setDebounceMsForTests(100);
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    runner.setAutoUpdate(true);
    Pump([] { return false; }, 1600);
    runner.setCommandForTests(LongCommand);
    REQUIRE(runner.start({PreviewRunner::Kind::Segment, 1}));
    REQUIRE(runner.running());
    const int segment = runner.runningTaskId();
    std::atomic<bool> release{false};
    runner.setPoolGateForTests([&] {
        while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    });
    runner.saveFrame(Q(m.dir / "saved.png"));  // the save waits on the gate: the clean-up goes on
    REQUIRE(runner.housekeeping());
    model.setStageEnabled("fg", true);  // an edit outside the keys while the save goes: the auto request is parked
    model.setStageEnabled("fg", false);
    Pump([] { return false; }, 400);
    release = true;
    Pump([&] { return !runner.housekeeping(); }, 20000);
    Pump([] { return false; }, 300);
    runner.setPoolGateForTests({});
    CHECK(runner.running());
    CHECK_FALSE(queue.cancelled(segment));
    runner.setAutoUpdate(false);
    runner.cancel();
    Pump([&] { return !queue.previewBusy(); }, 20000);
}

TEST_CASE("NR preview: a segment at the clip's start says its warm-up is short", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_segment_start");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(2);
    REQUIRE(runner.start({PreviewRunner::Kind::Segment, 1}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running(); }, 60000);
    REQUIRE(model.nrPreview());
    CHECK(model.nrPreview()->warmup == 2);
    CHECK(runner.statusText().contains(QString::fromUtf8("разгон 2 кадров (начало клипа)")));
    // 1 s asked, the 12-frame clip ends first: the frames computed, not the seconds asked
    CHECK(model.nrPreview()->last == 11);
    CHECK(runner.statusText().contains(QString::fromUtf8("с, до конца клипа)")));
    NrPreviewBar bar(model, runner);
    QAction* oneSecond = nullptr;
    for (QMenu* menu : bar.findChildren<QMenu*>())  // the segment menu: its items carry the seconds
        for (QAction* a : menu->actions())
            if (a->data().toInt() == 1 && a->text() == QString::fromUtf8("1 с")) oneSecond = a;
    REQUIRE(oneSecond);
    CHECK(oneSecond->toolTip().startsWith(QString::fromUtf8("10 кадров от курсора")));
}

TEST_CASE("NR preview: a control mask changed outside the program is refused with the mask row's Russian reason", "[app][preview][mask][regression]") {
    App();
    PreviewProject m("preview_mask_why");
    AppModel& model = *m.model;
    QSignalSpy done(&model, &AppModel::controlMaskFinished);
    model.importControlMask(MaskPng(m.dir / "mask.png", 16, 8, false));
    REQUIRE((!done.isEmpty() || done.wait(20000)));
    REQUIRE(done.last().at(0).toBool());
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    REQUIRE(runner.availability({PreviewRunner::Kind::Frame, 0}).ok);
    const auto dir = m.root() / kControlMaskPass;
    MaskPng(dir / Manifest::Load(dir).FrameFileName(0), 16, 8, false, 12345);  // the image edited by hand: another content
    const PreviewRunner::Availability a = runner.availability({PreviewRunner::Kind::Frame, 0});
    CHECK_FALSE(a.ok);
    CHECK(a.text == QString::fromUtf8("Маска управления не читается: ") + ControlMaskWhyText("changed outside dlssvid"));
}

TEST_CASE("NR preview: an auto request that changes nothing keeps the user's waiting click - the segment runs after the frame", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_auto_keeps_click");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    runner.setPointerHeldForTests([] { return false; });
    runner.setDebounceMsForTests(100);
    QSignalSpy started(&queue, &TaskQueue::previewStarted);
    runner.setCommandForTests([](const NrPreviewJob&) { return std::pair<QString, QStringList>{"cmd", {"/c", "ping", "-n", "3", "127.0.0.1"}}; });
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // a frame for about 2 s
    REQUIRE(runner.running());
    runner.setAutoUpdate(true);
    runner.setCommandForTests([](const NrPreviewJob&) { return std::pair<QString, QStringList>{"cmd", {"/c", "echo", "1/1 frames"}}; });
    REQUIRE(runner.start({PreviewRunner::Kind::Segment, 1}));  // waits behind the frame
    model.setStageEnabled("fg", true);  // an edit outside the key: the auto request is the running frame again
    model.setStageEnabled("fg", false);
    Pump([&] { return started.count() >= 2; }, 20000);
    CHECK(started.count() == 2);  // the segment clicked ran
    runner.setAutoUpdate(false);
    Pump([&] { return !runner.running(); }, 20000);
}

TEST_CASE("NR preview: a clean-up's report is of the project it was for", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_clear_switch");
    AppModel& model = *m.model;
    const auto e = m.FakeEntry("abcdef012345", 0, 0);
    std::ofstream(e / "preview.json") << nlohmann::json{{"format", "dlssvid-nr-preview"}, {"key", "abcdef012345"}, {"bytes", 100}}.dump();
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    REQUIRE(runner.usage().entries == 1);
    std::atomic<bool> release{false};
    runner.setPoolGateForTests([&] {
        while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    });
    QSignalSpy messages(&model, &AppModel::message);
    runner.clearCache();
    REQUIRE(runner.housekeeping());
    model.openProject(Q(m.dir / "proj.dlssvid.json"));  // another project (the same file again) while the clean-up goes
    release = true;
    Pump([&] { return !runner.housekeeping(); }, 20000);
    runner.setPoolGateForTests({});
    CHECK_FALSE(runner.statusText().contains(QString::fromUtf8("Превью очищено")));  // not this project's card
    bool reported = false;  // the window's status bar reports the action the user took
    for (const auto& args : messages) reported = reported || args.at(0).toString().startsWith(QString::fromUtf8("Превью очищено"));
    CHECK(reported);
}

TEST_CASE("NR preview: a click stops the auto update of an edit made before it - a segment clicked right after a change runs on", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_click_stops_auto");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    runner.setPointerHeldForTests([] { return false; });
    runner.setDebounceMsForTests(300);
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    runner.setAutoUpdate(true);
    Pump([] { return false; }, 1600);
    runner.setCommandForTests(LongCommand);
    model.setStageParam("nr", "intensity", 1.2);  // an edit: its auto request is debounced...
    REQUIRE(runner.start({PreviewRunner::Kind::Segment, 1}));  // ...and a segment clicked at once, of the edited settings
    REQUIRE(runner.running());
    const int segment = runner.runningTaskId();
    Pump([] { return false; }, 800);  // past the debounce
    CHECK(runner.running());
    CHECK_FALSE(queue.cancelled(segment));  // not replaced by a frame of the same edit
    runner.setAutoUpdate(false);
    runner.cancel();
    Pump([&] { return !queue.previewBusy(); }, 20000);
}

TEST_CASE("NR preview: a save's report is of the project it was for", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_save_switch");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(4);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    std::atomic<bool> release{false};
    runner.setPoolGateForTests([&] {
        while (!release) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    });
    QSignalSpy messages(&model, &AppModel::message);
    runner.saveFrame(Q(m.dir / "saved.png"));
    REQUIRE(runner.housekeeping());
    model.openProject(Q(m.dir / "proj.dlssvid.json"));  // another project (the same file again) while the save goes
    release = true;
    Pump([&] { return !runner.housekeeping(); }, 20000);
    runner.setPoolGateForTests({});
    CHECK_FALSE(runner.statusText().contains(QString::fromUtf8("сохранён")));  // not this project's card
    bool reported = false;  // the window's status bar says what the user's save did
    for (const auto& args : messages) reported = reported || args.at(0).toString().startsWith(QString::fromUtf8("Кадр 4 превью сохранён"));
    CHECK(reported);
    CHECK(std::filesystem::exists(m.dir / "saved.png"));
}

TEST_CASE("NR preview: Save frame saves the preview of the click - another one shown while the dialog is open is refused", "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_save_dialog");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(4);  // frame 4 in the cache
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    Pump([] { return false; }, 1600);
    model.seekToSourceFrame(2);  // frame 2 shown
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && model.nrPreview()->first == 2 && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    REQUIRE(model.nrPreview()->first == 2);
    NrPreviewBar bar(model, runner);
    bar.setSaveDialogForTests([&] {
        model.seekToSourceFrame(4);
        runner.start({PreviewRunner::Kind::Frame, 0});  // frame 4 from the cache while the dialog is open
        return Q(m.dir / "saved.png");
    });
    bar.saveButton()->click();
    Pump([&] { return !runner.housekeeping(); }, 20000);
    CHECK(model.nrPreview()->first == 4);
    CHECK_FALSE(std::filesystem::exists(m.dir / "saved.png"));  // not frame 4 under the click's name
    CHECK(runner.statusText() == QString::fromUtf8("Превью сменилось, пока был открыт диалог — кадр не сохранён"));
}

TEST_CASE("NR preview: a CLI refusal with code past_end reads as the cursor past the clip's end", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_past_end");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    runner.setCommandForTests([](const NrPreviewJob& job) {  // the CLI's refusal of a frame past the clip's real end
        std::ofstream(job.workDir / "nr.json") << R"({"ok": false, "error": "nr: --start 11 is past the end of clip.mkv", "code": "past_end"})";
        return std::pair<QString, QStringList>{"cmd", {"/c", "exit", "1"}};
    });
    model.seekToSourceFrame(11);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return !runner.running(); }, 20000);
    CHECK(runner.statusText() == QString::fromUtf8("Курсор за концом клипа"));
    model.seekToSourceFrame(5);  // back inside the clip: the refusal goes
    CHECK_FALSE(runner.statusText().contains(QString::fromUtf8("за концом клипа")));
}

TEST_CASE("NR preview: the CLI's VFR refusal goes when the cursor moves to where a seek counts frames", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_vfr_lift", 60, false);  // no upscale, no color_sr: the colour from the video, a seek past 48 frames checked
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    runner.setCommandForTests([](const NrPreviewJob& job) {  // the CLI's refusal of a seek into a variable-frame-rate source
        std::ofstream(job.workDir / "nr.json") << R"({"ok": false, "error": "nr: clip.mkv has a variable frame rate", "code": "vfr"})";
        return std::pair<QString, QStringList>{"cmd", {"/c", "exit", "1"}};
    });
    model.seekToSourceFrame(55);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return !runner.running(); }, 20000);
    INFO(runner.statusText().toStdString());
    REQUIRE(runner.statusText().contains(QString::fromUtf8("переменная частота")));
    model.seekToSourceFrame(10);  // a seek this close counts the frames: the refusal goes
    CHECK_FALSE(runner.statusText().contains(QString::fromUtf8("переменная частота")));
}

TEST_CASE("AppModel: the before choice acts on the preview's comparison only - never one source on both sides; the chip counts no preview as a version",
          "[app][preview][regression]") {
    App();
    PreviewProject m("preview_before_choice");
    AppModel& model = *m.model;
    QSettings().remove("card/nr/previewBefore");
    model.showNrPreview(m.Shown(m.FakeEntry("abcdef012345", 4, 4), 4, 4), false);
    REQUIRE(model.state().CompareSide(true)->source == kNrPreviewSource);
    {  // color_nr has no history: its chip's menu holds the preview only
        CompareBar bar(model);
        QToolButton* chip = nullptr;
        for (QToolButton* b : bar.findChildren<QToolButton*>())
            if (b->text() == HumanSourceName("color_nr")) chip = b;
        REQUIRE(chip);
        CHECK_FALSE(chip->toolTip().contains(QString::fromUtf8("предыдущ")));
        CHECK(chip->toolTip().contains(QString::fromUtf8("превью: меню справа")));
    }
    model.showSource("color_sr");  // the «after» side on the upscale's chip: no longer the preview
    REQUIRE(model.state().CompareSide(true)->source == "color_sr");
    model.setNrPreviewBefore("sr");
    CHECK(model.state().CompareConfigured());  // not color_sr | color_sr
    CHECK(model.state().CompareSide(false)->source != "color_sr");
    QSettings().remove("card/nr/previewBefore");
}

TEST_CASE("NR preview: a request made during a save while a segment runs is taken up when the save ends - a cached frame shows and the segment goes",
          "[app][preview][gpu][regression]") {
    App();
    PreviewProject m("preview_save_park");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(2);  // frame 2 computed: shown and in the cache
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    Pump([] { return false; }, 1600);
    runner.setCommandForTests(LongCommand);
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Segment, 1}));
    REQUIRE(runner.running());
    const int segment = runner.runningTaskId();
    model.seekToSourceFrame(2);
    runner.saveFrame(Q(m.dir / "saved.png"));
    REQUIRE(runner.housekeeping());
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // parked by the save
    Pump([&] { return !runner.housekeeping() && !runner.running(); }, 20000);
    CHECK(queue.cancelled(segment));  // the segment went for the newer request
    REQUIRE(model.nrPreview());
    CHECK(model.nrPreview()->mode == NrPreviewMode::Frame);
    CHECK(model.nrPreview()->first == 2);
    CHECK(std::filesystem::exists(m.dir / "saved.png"));
}

TEST_CASE("NR preview: a refusal goes when its reason does", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_refusal");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    const int mainId = queue.enqueue("main", "cmd", {"/c", "ping", "-n", "2", "127.0.0.1"});
    CHECK_FALSE(runner.start({PreviewRunner::Kind::Frame, 0}));
    CHECK(runner.statusText().contains(QString::fromUtf8("Идёт обработка")));
    Pump([&] { return queue.finished(mainId); }, 20000);
    CHECK(runner.statusText().isEmpty());  // the bar says what a click does now
    CHECK(runner.availability({PreviewRunner::Kind::Frame, 0}).ok);
}

TEST_CASE("NR preview: a switch of project or passes root drops a running preview and its result", "[app][preview]") {
    App();
    PreviewProject m("preview_switch");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.showNrPreview(m.Shown(m.FakeEntry("abcdef012345", 0, 0), 0, 0), false);  // a preview shown...
    REQUIRE(model.state().CompareSide(true)->source == kNrPreviewSource);
    runner.setCommandForTests(LongCommand);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));  // ...and one running
    REQUIRE(runner.running());
    const auto nrDir = m.root() / ".preview" / "nr";
    model.setPassesRoot(Q(m.dir / "other_passes"));
    for (const auto& l : model.state().layers) CHECK(l.source != kNrPreviewSource);  // the side is the pass again, not an empty source
    Pump([&] { return !queue.previewBusy(); }, 20000);
    CHECK_FALSE(runner.running());
    CHECK_FALSE(model.nrPreview());
    bool leftover = false;
    for (const auto& e : std::filesystem::directory_iterator(nrDir)) leftover = leftover || e.path().filename().string().find(".part-") != std::string::npos;
    CHECK_FALSE(leftover);
    CHECK(runner.statusText().isEmpty());
}

TEST_CASE("NR preview: auto update fires once after the last change and not while the pointer is held", "[app][preview]") {
    App();
    PreviewProject m("preview_auto");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    bool held = false;
    runner.setPointerHeldForTests([&] { return held; });
    runner.setDebounceMsForTests(100);
    QList<double> intensities;  // of each run
    runner.setCommandForTests([&](const NrPreviewJob& job) {
        intensities << job.params.value("intensity", 0.0);
        return std::pair<QString, QStringList>{"cmd", {"/c", "echo", "1/1 frames"}};
    });
    QSignalSpy started(&queue, &TaskQueue::previewStarted);
    runner.setAutoUpdate(false);
    model.setStageParam("nr", "intensity", 1.1);  // no preview asked yet, auto off: nothing
    Pump([] { return false; }, 300);
    CHECK(started.isEmpty());
    REQUIRE(runner.start({PreviewRunner::Kind::FrameHistory, 0}));  // the first one by a click
    Pump([&] { return !runner.running(); }, 20000);
    REQUIRE(started.count() == 1);
    runner.setAutoUpdate(true);
    Pump([] { return false; }, 1700);  // past the gap between starts: a start now would show at once
    held = true;  // a slider dragged: changes, no preview while the button is held
    model.setStageParam("nr", "intensity", 1.2);
    model.setStageParam("nr", "intensity", 1.25);
    Pump([] { return false; }, 400);
    CHECK(started.count() == 1);
    held = false;  // released: one preview of the last value
    Pump([&] { return started.count() >= 2 && !runner.running(); }, 10000);
    Pump([] { return false; }, 1800);
    CHECK(started.count() == 2);
    CHECK(intensities.last() == Catch::Approx(1.25));
    CHECK(runner.lastFrameKind().kind == PreviewRunner::Kind::FrameHistory);
    // two changes at once: one preview, of the last one (the debounce restarts on every change)
    model.setStageParam("nr", "intensity", 1.3);
    model.setStageParam("nr", "intensity", 1.35);
    Pump([&] { return started.count() >= 3 && !runner.running(); }, 10000);
    Pump([] { return false; }, 1800);  // a second start would come after the gap
    CHECK(started.count() == 3);
    CHECK(intensities.last() == Catch::Approx(1.35));
    // another project (the same one opened again): nothing by itself - the first preview there is by a click (design §3.3)
    model.openProject(Q(m.dir / "proj.dlssvid.json"));
    Pump([] { return false; }, 2000);
    CHECK(started.count() == 3);
    runner.setAutoUpdate(false);
}

TEST_CASE("NR preview: computing the stages before NR runs process --stages with the enabled upstream stages and --no-encode, and keeps the force marks", "[app][preview][gpu]") {
    App();
    PreviewProject m("preview_upstream");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.setStageParam("upscale", "scale", 1.5);  // the colour to compute: no preview of any kind
    model.setForce("depth", true);
    model.setStageParam("flow", "perf", "fast");  // flow off with other settings: the click computes it only if it passes it
    model.setStageEnabled("flow", false);
    const std::string vectors = FileSha(m.root() / "mv_dlss" / "manifest.json");
    model.refreshPlan();
    const PreviewRunner::Availability a = runner.availability({PreviewRunner::Kind::Frame, 0});
    CHECK_FALSE(a.ok);
    CHECK(a.canPrepare);
    CHECK(a.text.startsWith(QString::fromUtf8("Сначала посчитайте этапы до улучшения:")));
    // MainWindow::onTaskFinished: the runner takes its task first, any other task clears the marks
    QObject::connect(&queue, &TaskQueue::taskFinished, [&](int taskId, bool ok) {
        if (runner.handleTaskFinished(taskId, ok)) return;
        model.clearForce();
        model.reloadSources();
    });
    const std::string result = FileSha(model.project().resultVideo);
    const int id = runner.prepareInputs();
    REQUIRE(id > 0);
    bool depthReused = false;  // marked «пересчитать», yet current: the task without --force reuses it - no time of its run counted
    for (const auto& s : queue.progress(id).stages)
        if (s.name == "depth") depthReused = s.state == "reused";
    CHECK(depthReused);
    Pump([&] { return queue.finished(id); }, 120000);
    REQUIRE(queue.succeeded(id));
    CHECK(runner.statusText().startsWith(QString::fromUtf8("Этапы до улучшения посчитаны за")));  // while the preview after them starts
    CHECK_FALSE(runner.handleTaskFinished(id, true));  // handled once, by the queue's signal
    CHECK(model.forced("depth"));  // the mark stays for «Обработать»
    CHECK(FileSha(m.root() / "mv_dlss" / "manifest.json") == vectors);  // only the enabled stages went to --stages
    CHECK(FileSha(model.project().resultVideo) == result);
    CHECK(Manifest::Load(m.root() / "color_sr").width == 72);  // 48 x 1.5
    Pump([&] { return model.nrPreview().has_value() && !runner.running(); }, 60000);
    CHECK(model.nrPreview());
    CHECK(model.upstreamArgs({"scenes", "depth", "flow", "upscale"}).contains("--no-encode"));
    CHECK_FALSE(model.upstreamArgs({"depth"}).contains("--force"));
}

TEST_CASE("AppModel::availability: a stage whose pass the plan reuses says only that a recompute would be skipped here", "[app][availability][regression]") {
    // review of TASK-0071: the card said «будет пропущена» while the reused color_nr went into the result
    App();
    PreviewProject m("availability_reused");
    AppModel& model = *m.model;
    model.setStageParam("nr", "backend", "ngx");  // the WARP model: NR cannot run here
    model.refreshPlan();
    std::string want;
    for (const auto& d : model.plan().stages)
        if (d.name == "nr") want = d.fingerprint;
    REQUIRE(!want.empty());
    CHECK(model.availability("nr").text == QString::fromUtf8("Нужна видеокарта NVIDIA RTX, сейчас программный адаптер — стадия будет пропущена"));
    Manifest man = Manifest::Load(m.root() / "color_nr");  // the stub's pass, stamped as the ngx run would
    man.fingerprint = want;
    man.Save(m.root() / "color_nr");
    model.refreshPlan();
    std::string action;
    for (const auto& d : model.plan().stages)
        if (d.name == "nr") action = d.action;
    REQUIRE(action == "reuse");
    const StageAvailability a = model.availability("nr");
    CHECK(a.text == QString::fromUtf8("Нужна видеокарта NVIDIA RTX, сейчас программный адаптер — пересчитать здесь не получится"));
    CHECK(a.tone == "warn");
}

TEST_CASE("AppModel::availability: FG's reused pass is not promised when NR, planned to run, will be skipped - FG is decided again", "[app][availability][regression]") {
    // review of TASK-0071: the run moves the skipped NR's color_nr aside, FG's input changes and it runs (or is skipped) - the card said
    // «пересчитать здесь не получится» as if its color_fg went into the result
    App();
    PreviewProject m("availability_fg_after_nr");
    AppModel& model = *m.model;
    model.setStageEnabled("fg", true);
    model.setStageParam("fg", "backend", "blend");
    std::string out;  // color_fg made by blend
    REQUIRE(model.saveProject());
    QStringList args = model.processArgs();
    std::vector<std::string> cmd{DLSSVID_CLI_PATH};
    for (const QString& s : args) cmd.push_back(s.toStdString());
    REQUIRE(Subprocess::Run(cmd, &out) == 0);
    model.setStageParam("nr", "backend", "ngx");
    model.setStageParam("fg", "backend", "dlssg");
    model.refreshPlan();
    auto fingerprintOf = [&](const char* stage) {
        for (const auto& d : model.plan().stages)
            if (d.name == stage) return d.fingerprint;
        return std::string();
    };
    // the passes on disk stamped as the ngx / dlssg runs would (the same DLLs, the WARP adapter: neither can run here)
    for (const auto& [stage, pass] : {std::pair<const char*, const char*>{"nr", "color_nr"}, {"fg", "color_fg"}}) {
        Manifest man = Manifest::Load(m.root() / pass);
        man.fingerprint = fingerprintOf(stage);
        man.Save(m.root() / pass);
        model.refreshPlan();
    }
    auto actionOf = [&](const char* stage) {
        for (const auto& d : model.plan().stages)
            if (d.name == stage) return d.action;
        return std::string();
    };
    REQUIRE(actionOf("nr") == "reuse");
    REQUIRE(actionOf("fg") == "reuse");
    CHECK(model.availability("fg").tone == "warn");  // reused: in the result anyway
    model.setForce("nr", true);  // NR planned to run - and skipped on WARP
    model.refreshPlan();
    REQUIRE(actionOf("nr") == "run");
    REQUIRE(actionOf("fg") == "reuse");  // the plan takes NR's planned color_nr
    const StageAvailability a = model.availability("fg");
    CHECK(a.text == QString::fromUtf8("Нужна видеокарта NVIDIA RTX, сейчас программный адаптер — стадия будет пропущена"));
    CHECK(a.tone == "danger");
}

TEST_CASE("AppModel::availability: FG planned on NR's pass, NR to be skipped - the run reuses FG's pass made from color_sr, the card says so", "[app][availability][regression]") {
    // review of TASK-0071: the card took FG's action from the plan with NR's planned color_nr - «будет пропущена»; the run moves the skipped
    // NR's color_nr aside, decides FG on color_sr and reuses its color_fg
    App();
    PreviewProject m("availability_fg_reused_after_nr");
    AppModel& model = *m.model;
    std::filesystem::remove_all(m.root() / "color_nr");  // NR never ran here
    model.setStageEnabled("nr", false);
    model.setStageEnabled("fg", true);
    model.setStageParam("fg", "backend", "blend");
    auto run = [&] {
        REQUIRE(model.saveProject());
        std::vector<std::string> cmd{DLSSVID_CLI_PATH};
        for (const QString& s : model.processArgs()) cmd.push_back(s.toStdString());
        std::string out;
        REQUIRE(Subprocess::Run(cmd, &out) == 0);
        return out;
    };
    run();  // color_fg made by blend from color_sr
    REQUIRE_FALSE(std::filesystem::exists(m.root() / "color_nr"));
    auto decision = [&](const char* stage) {
        for (const auto& d : model.plan().stages)
            if (d.name == stage) return d;
        return StageDecision{};
    };
    model.setStageParam("fg", "backend", "dlssg");
    model.refreshPlan();
    Manifest man = Manifest::Load(m.root() / "color_fg");  // stamped as the dlssg run on color_sr would (WARP: it cannot run here)
    man.fingerprint = decision("fg").fingerprint;
    man.Save(m.root() / "color_fg");
    model.refreshPlan();
    REQUIRE(decision("fg").action == "reuse");
    model.setStageEnabled("nr", true);
    model.setStageParam("nr", "backend", "ngx");  // planned to run - and skipped on WARP
    model.refreshPlan();
    REQUIRE(decision("nr").action == "run");
    REQUIRE(decision("fg").action == "run");  // on NR's planned color_nr
    REQUIRE(model.availability("nr").tone == "danger");
    const StageAvailability a = model.availability("fg");
    CHECK(a.text == QString::fromUtf8("Нужна видеокарта NVIDIA RTX, сейчас программный адаптер — пересчитать здесь не получится"));
    CHECK(a.tone == "warn");
    // the scene list analysed again: FG's pass waits for it in the run's plan - reused if the list comes out the same, not «пропущена»
    model.setForce("scenes", true);
    model.refreshPlan();
    REQUIRE(decision("nr").action == "run");
    REQUIRE_FALSE(decision("nr").pending);  // no pass to reuse: it runs - and is skipped
    CHECK(model.availability("fg").tone == "warn");
    model.setForce("scenes", false);
    model.refreshPlan();
    // the run agrees: NR skipped, FG's pass reused
    const std::string out = run();
    INFO(out);
    CHECK(out.find("process: nr disabled") != std::string::npos);
    CHECK(QString::fromStdString(out).contains(QRegularExpression(R"(process: fg \S+ .*is complete, reused)")));
}

TEST_CASE("AppModel::availability: an NR pass pending on the scene list is not said skipped - the run may reuse it", "[app][availability][regression]") {
    // review of TASK-0071: a pending decision (action "run", reused if the list comes out as its pass was made with) was taken for a
    // recompute: the card said the stage would be skipped while the run reuses its color_nr when no cut is found
    App();
    PreviewProject m("availability_pending_nr");
    AppModel& model = *m.model;
    model.setStageParam("nr", "backend", "ngx");
    model.refreshPlan();
    auto decision = [&](const char* stage) {
        for (const auto& d : model.plan().stages)
            if (d.name == stage) return d;
        return StageDecision{};
    };
    Manifest man = Manifest::Load(m.root() / "color_nr");  // stamped as the ngx run would (WARP: it cannot run here)
    man.fingerprint = decision("nr").fingerprint;
    man.Save(m.root() / "color_nr");
    model.refreshPlan();
    REQUIRE(decision("nr").action == "reuse");
    model.setForce("scenes", true);  // analysed again: NR's pass is reused if the same list comes out
    model.refreshPlan();
    std::string plan;
    for (const auto& d : model.plan().stages) plan += d.name + ":" + d.action + (d.pending ? "(pending " + d.pendingRule + ")" : "") + " " + d.kind + " " + d.detail + "; ";
    INFO(plan + model.planError().toStdString());
    REQUIRE(decision("scenes").action == "run");
    REQUIRE(decision("nr").action == "run");
    REQUIRE(decision("nr").pending);
    const StageAvailability a = model.availability("nr");
    CHECK(a.text == QString::fromUtf8("Нужна видеокарта NVIDIA RTX, сейчас программный адаптер — пересчитать здесь не получится"));
    CHECK(a.tone == "warn");
}

TEST_CASE("NR preview: the stages before NR whose upscale fell back from DLSS to NIS say so", "[app][preview][gpu][regression]") {
    // review of TASK-0071: the same `process --disable-unavailable`, its fallback only in the log
    App();
    PreviewProject m("preview_upstream_fallback");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.setStageParams("upscale", {{"backend", "dlss"}, {"scale", 1.5}});  // WARP: DLSS cannot run, NIS does
    model.refreshPlan();
    QObject::connect(&queue, &TaskQueue::taskFinished, [&](int taskId, bool ok) { runner.handleTaskFinished(taskId, ok); });
    QSignalSpy messages(&model, &AppModel::message);
    std::vector<std::pair<QString, QString>> statuses;  // every line the bar showed, with its tone
    QObject::connect(&runner, &PreviewRunner::changed, [&] { statuses.emplace_back(runner.statusText(), runner.statusRole()); });
    // the tone too, not only the words: each line that says the fallback is a warning (review of TASK-0071)
    auto saidInWarnTone = [&] {
        int said = 0;
        for (const auto& [text, role] : statuses)
            if (text.contains(QString::fromUtf8("запасным способом (NIS)"))) {
                ++said;
                INFO(text.toStdString());
                CHECK(role == "warn");
            }
        return said;
    };
    const int id = runner.prepareInputs();
    REQUIRE(id > 0);
    Pump([&] { return queue.finished(id); }, 120000);
    REQUIRE(queue.succeeded(id));
    bool said = false;
    for (const auto& args : messages)  // «стадия «Апскейл ×2» сделана»: the title is masculine (review of TASK-0071)
        said = said || args.at(0).toString().contains(QRegularExpression(QString::fromUtf8("Этапы до улучшения: стадия «[^»]+» сделана запасным способом \\(NIS\\)")));
    CHECK(said);
    CHECK(runner.statusText().contains(QString::fromUtf8("запасным способом (NIS)")));
    Pump([&] { return !runner.running(); }, 60000);
    CHECK(std::any_of(statuses.begin(), statuses.end(), [](const auto& s) {  // the line the preview starts with
        return s.first.contains(QString::fromUtf8("запасным способом (NIS)")) && s.first.contains(QString::fromUtf8("считаю превью кадра")) &&
               !s.first.contains(QString::fromUtf8("осталось"));
    }));
    CHECK(saidInWarnTone() > 0);
    // again: the stages before NR reused - their pass made so, said again - and the frame's preview from the cache, shown in that tone
    statuses.clear();
    const int again = runner.prepareInputs();
    REQUIRE(again > 0);
    Pump([&] { return queue.finished(again); }, 120000);
    REQUIRE(queue.succeeded(again));
    Pump([&] { return !runner.running(); }, 60000);
    CHECK(runner.statusText().contains(QString::fromUtf8("запасным способом (NIS)")));
    CHECK(runner.statusRole() == "warn");
    CHECK(saidInWarnTone() > 0);
}

TEST_CASE("NR preview: clearing lets the viewport go first; GC keeps the shown entry", "[app][preview][gpu]") {
    App();
    PreviewProject m("preview_gc");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    // 17 older entries of other keys: the clean-up after the next preview keeps 16, the shown one among them
    for (int i = 0; i < 17; ++i) {
        char key[16];
        std::snprintf(key, sizeof key, "%012x", 0xb00 + i);
        const auto e = m.FakeEntry(key, 0, 0);
        std::ofstream(e / "preview.json") << nlohmann::json{{"format", "dlssvid-nr-preview"}, {"key", key}, {"bytes", 100}}.dump();
        // shown later than the preview to come: by LRU it is the one to go, only the runner's pin keeps it
        std::filesystem::last_write_time(e / "preview.json", std::filesystem::last_write_time(e / "preview.json") + std::chrono::hours(1 + i));
    }
    model.seekToSourceFrame(2);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.housekeeping(); }, 60000);
    REQUIRE(model.nrPreview());
    const auto shown = model.nrPreview()->dir;
    CHECK(std::filesystem::exists(shown));
    CHECK(runner.usage().entries == 16);
    // two saves queued: the first one's end does not let a run in while the second is still in the pool (review of PR-10)
    const QString first = Q(m.dir / "save1.png"), second = Q(m.dir / "save2.png");
    std::optional<bool> busyAfterFirst;
    const auto c = QObject::connect(&runner, &PreviewRunner::changed, [&] {
        if (!busyAfterFirst && runner.statusText().contains(first)) busyAfterFirst = runner.housekeeping();
    });
    runner.saveFrame(first);
    runner.saveFrame(second);
    Pump([&] { return !runner.housekeeping(); }, 20000);
    QObject::disconnect(c);
    REQUIRE(busyAfterFirst);
    CHECK(*busyAfterFirst);
    CHECK(std::filesystem::exists(m.dir / "save2.png"));
    // «Очистить превью»: off the viewport first, then every entry from the disk; the window's status bar says it too
    QSignalSpy messages(&model, &AppModel::message);
    runner.clearCache();
    CHECK_FALSE(model.nrPreview());
    CHECK_FALSE(model.store().FindSource(kNrPreviewSource));
    Pump([&] { return !runner.housekeeping(); }, 20000);
    CHECK_FALSE(std::filesystem::exists(shown));
    CHECK(runner.usage().entries == 0);
    CHECK(runner.statusText().startsWith(QString::fromUtf8("Превью очищено")));
    REQUIRE_FALSE(messages.isEmpty());
    CHECK(messages.last().at(0).toString().startsWith(QString::fromUtf8("Превью очищено")));
}

TEST_CASE("NrPreviewCellSuffix and HumanSourceName name the preview, its history and its missing frames", "[app][preview]") {
    AppModel::NrPreviewShown s;
    s.first = 10;
    s.last = 12;
    s.mode = NrPreviewMode::Frame;
    CHECK(NrPreviewCellSuffix(s, FrameState::Ready, false) == QString::fromUtf8(" · без истории"));
    s.mode = NrPreviewMode::History;
    CHECK(NrPreviewCellSuffix(s, FrameState::Ready, false) == QString::fromUtf8(" · с историей"));
    s.mode = NrPreviewMode::Segment;
    CHECK(NrPreviewCellSuffix(s, FrameState::Missing, false) == QString::fromUtf8(" · отрезок 10–12 · нет кадра превью (кадры 10–12)"));
    s.mode = NrPreviewMode::Frame;
    s.dropped = {"mv_dlss"};
    CHECK(NrPreviewCellSuffix(s, FrameState::Ready, true) == QString::fromUtf8(" · без истории · без векторов движения · устарело"));
    s.dropped = {"depth_dlss"};
    CHECK(NrPreviewCellSuffix(s, FrameState::Ready, false) == QString::fromUtf8(" · без истории · без глубины"));
    s.dropped = {"depth_dlss", "mv_dlss", "scenes"};
    CHECK(NrPreviewCellSuffix(s, FrameState::Ready, false) == QString::fromUtf8(" · без истории · без векторов движения и глубины"));
    // C7/C9 of review 2: the disk text tells the preview budget from free space
    CHECK(NrPreviewDiskText(kNrPreviewMaxBytes + 1, 800ull << 30).endsWith(QString::fromUtf8("отведённых под превью")));
    CHECK(NrPreviewDiskText(kNrPreviewMaxBytes, 1ull << 30).startsWith(QString::fromUtf8("Не хватает места: превью ≈ ")));
    CHECK(NrPreviewDiskText(12ull << 20, 3ull << 29).contains(HumanBytes(kNrPreviewDiskReserve)));  // 12 MB with 1.5 GiB free: the reserve says why
    CHECK(HumanSourceName(kNrPreviewSource) == QString::fromUtf8("Улучшение · превью"));
}

TEST_CASE("SplitButton: Space and Enter run the default action, Alt+Down opens the menu", "[app][preview]") {
    App();
    AppModel model(true);
    QWidget window;
    auto* v = new QVBoxLayout(&window);
    auto* button = new SplitButton(&window);
    button->setText("x");
    auto* menu = new QMenu(button);
    menu->addAction("a");
    button->setMenu(menu);
    auto* box = new QCheckBox("auto", &window);
    ClaimButtonKeys(box);
    v->addWidget(button);
    v->addWidget(box);
    auto* space = new QShortcut(QKeySequence(Qt::Key_Space), &window);
    QObject::connect(space, &QShortcut::activated, &model, [&] { model.setPlaying(!model.playing()); });
    int clicks = 0, shown = 0;
    QObject::connect(button, &QToolButton::clicked, [&] { ++clicks; });
    QObject::connect(menu, &QMenu::aboutToShow, menu, [&] {
        ++shown;
        QTimer::singleShot(0, menu, &QMenu::close);
    });
    window.show();
    window.activateWindow();
    REQUIRE(QTest::qWaitForWindowActive(&window));
    button->setFocus();
    QTest::keyClick(button, Qt::Key_Space);
    QTest::keyClick(button, Qt::Key_Return);
    QTest::keyClick(button, Qt::Key_Enter, Qt::KeypadModifier);
    CHECK(clicks == 3);
    CHECK(shown == 0);
    CHECK_FALSE(model.playing());  // Space stayed with the button
    QTest::keyClick(button, Qt::Key_Down, Qt::AltModifier);
    CHECK(shown == 1);
    CHECK(clicks == 3);
    box->setFocus();
    QTest::keyClick(box, Qt::Key_Space);
    CHECK(box->isChecked());
    CHECK_FALSE(model.playing());
}

// The preview row of the card «Улучшение» (docs/ux-guidelines.md: shots at 100 % and 150 %). Hidden, run by hand:
//   set DLSSVID_SHOTS_DIR=<folder> & set QT_SCALE_FACTOR=1.5 & dlssvid_app_tests "[.shots]"
TEST_CASE("NR preview bar: shots at 100 and 150 percent", "[.shots]") {
    App();
    const QString out = qEnvironmentVariable("DLSSVID_SHOTS_DIR");
    if (out.isEmpty()) SKIP("DLSSVID_SHOTS_DIR is not set");
    dlssvid::ApplyTheme(App());
    PreviewProject m("preview_shots");
    AppModel& model = *m.model;
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    const QString scale = QString::number(qEnvironmentVariable("QT_SCALE_FACTOR", "1").toDouble() * 100);
    auto shot = [&](const char* name) {
        dlssvid::StageCard card(model, "nr");
        card.setExtra(new NrPreviewBar(model, runner, &card));
        card.setAttribute(Qt::WA_DontShowOnScreen);
        card.setFixedWidth(880);
        card.show();
        card.refresh();
        card.adjustSize();
        QApplication::processEvents();
        const QString file = out + "/" + name + "_" + scale + ".png";
        REQUIRE(card.grab().save(file));
        std::printf("saved %s\n", file.toStdString().c_str());
    };
    model.seekToSourceFrame(4);
    shot("nr_preview_ready");
    REQUIRE(runner.start({PreviewRunner::Kind::FrameHistory, 0}));
    Pump([&] { return model.nrPreview().has_value(); }, 60000);
    shot("nr_preview_shown");
    model.setStageParam("upscale", "scale", 1.5);
    model.refreshPlan();
    runner.hide();
    shot("nr_preview_upstream");
}

// PR-10 (found by the timings, docs/benchmarks.md): nr.json's wall per model frame counts the model's start in - taken as it is, a frame
// preview of 2.6 s gave a start of 0.5 s and a «frame» of 2 s.
TEST_CASE("PreviewCalibration takes the model's start out of the wall per frame", "[app][preview][regression]") {
    // the measured frame preview at 1440p: 2.59 s in all, the stage 2083 ms for one frame of which init 1486 + create 188 ms
    const nlohmann::json frame = {{"stats", {{"ms_per_frame_wall", 2083.0}}}, {"diagnostics", {{"init_ms", 1486.0}, {"create_ms", 188.0}}}};
    const auto [start, ms] = PreviewCalibration(2.59, 1, frame);
    CHECK(start == Catch::Approx(2.59 - 2.083 + 1.674).margin(1e-6));
    CHECK(ms == Catch::Approx(409.0).margin(1e-6));
    CHECK(start + ms / 1000.0 == Catch::Approx(2.59).margin(1e-6));  // the estimate of the same preview is what it took
    // the 48-frame segment: 9.04 s, 158 ms per frame over 54 model frames
    const nlohmann::json seg = {{"stats", {{"ms_per_frame_wall", 158.0}}}, {"diagnostics", {{"init_ms", 1481.0}, {"create_ms", 220.0}}}};
    const auto [s2, ms2] = PreviewCalibration(9.04, 54, seg);
    CHECK(ms2 == Catch::Approx((8.532 - 1.701) * 1000.0 / 54).margin(1e-6));
    CHECK(s2 == Catch::Approx(9.04 - 8.532 + 1.701).margin(1e-6));
    CHECK(PreviewCalibration(1.0, 1, nlohmann::json::object()).first < 0);  // no numbers: no change
    const auto [scanStart, scanMs] = PreviewCalibration(2.59, 1, frame, true);  // a seek checked before the stage: its time is not the start
    CHECK(scanStart < 0);
    CHECK(scanMs == Catch::Approx(ms));
    CHECK(PreviewCalibration(1.0, 0, frame).first < 0);
}

TEST_CASE("AppModel: a project in a Cyrillic folder opens, shows the video, saves, and processes through the task queue",
          "[app][model][gpu][regression]") {
    // TASK-0066: the GUI and the CLI share the project file and pass paths as std::string; under the ANSI code page a
    // Cyrillic path was not UTF-8 there - the project could not be saved, FFmpeg could not open the video, the CLI aborted
    App();
    const auto d = Dir("cyrillic") / u8"Проект с кириллицей";
    std::filesystem::create_directories(d);
    ClipSpec spec;
    spec.frames = 4;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / u8"клип.mkv", spec);
    Project p = Project::Create(clip, d / u8"пассы");
    for (auto& st : p.stages) {
        if (st.name == "depth" || st.name == "flow" || st.name == "nr") st.params["backend"] = "stub";
        if (st.name == "upscale") st.params["backend"] = "nis";
        if (st.name == "fg") st.enabled = false;
    }
    p.resultVideo = d / u8"результат.mkv";
    p.codec = "ffv1";
    p.Save(d / u8"проект.dlssvid.json");

    AppModel model(true);
    model.openProject(Q(d / u8"проект.dlssvid.json"));
    REQUIRE(model.hasProject());
    CHECK(model.planError().isEmpty());
    CHECK(model.sourceInfo().frames == 4);  // probed in this process: FFmpeg takes the name as UTF-8
    model.setFrame(2);
    model.store().WaitForCurrent();
    CHECK(model.store().GetStatus(2, "source") == FrameStore::Status::Ready);
    REQUIRE(model.saveProjectAs(Q(d / u8"копия.dlssvid.json")));
    CHECK(std::filesystem::equivalent(Project::Load(d / u8"копия.dlssvid.json").sourceVideo, clip));

    TaskQueue queue;  // as «Обработать» runs it: QProcess, the arguments as UTF-16
    QString output;
    QObject::connect(&queue, &TaskQueue::taskOutput, [&](int, const QString& line) { output += line + "\n"; });
    const int id = queue.enqueue("process", DLSSVID_CLI_PATH, model.processArgs());
    Pump([&] { return queue.finished(id); }, 120000);
    INFO(output.toStdString());
    REQUIRE(queue.succeeded(id));
    CHECK(std::filesystem::exists(d / u8"результат.mkv"));
    model.reloadSources();
    CHECK(model.cardState("depth").state == QString::fromUtf8("переиспользуется"));
}

#ifdef DLSSVID_GUI_PATH
namespace {
// The application manifest a Windows executable carries (RT_MANIFEST, CREATEPROCESS_MANIFEST_RESOURCE_ID).
std::string EmbeddedManifest(const std::filesystem::path& exe) {
    HMODULE m = LoadLibraryExW(exe.c_str(), nullptr, LOAD_LIBRARY_AS_DATAFILE | LOAD_LIBRARY_AS_IMAGE_RESOURCE);
    if (!m) return {};
    std::string text;
    if (HRSRC r = FindResourceW(m, MAKEINTRESOURCEW(1), MAKEINTRESOURCEW(24)))
        if (HGLOBAL g = LoadResource(m, r)) text.assign(static_cast<const char*>(LockResource(g)), SizeofResource(m, r));
    FreeLibrary(m);
    return text;
}
}  // namespace

TEST_CASE("dlssvid-gui and dlssvid carry the UTF-8 process code page in their manifests", "[app][regression]") {
    // TASK-0066: cmake/utf8.manifest merged into each executable; the GUI's own run is not covered by any other test
    for (const char* exe : {DLSSVID_GUI_PATH, DLSSVID_CLI_PATH}) {
        INFO(exe);
        const std::string manifest = EmbeddedManifest(exe);
        CHECK(manifest.find("<activeCodePage xmlns=\"http://schemas.microsoft.com/SMI/2019/WindowsSettings\">UTF-8</activeCodePage>") != std::string::npos);
    }
}
#endif

namespace {
// A project over a short clip with a result of its own and nothing else: two sources, so its comparison can be switched.
std::filesystem::path TaskProject(const std::filesystem::path& dir, const std::string& name) {
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    Project p = Project::Create(WriteClip(dir / (name + ".mkv"), spec), dir / (name + "_passes"));
    p.resultVideo = WriteClip(dir / (name + "_result.mkv"), spec);
    p.codec = "ffv1";
    p.Save(dir / (name + ".dlssvid.json"));
    return dir / (name + ".dlssvid.json");
}

// What MainWindow::onTaskFinished hands to ProjectTasks. A short real process: the task is still running when the test goes on.
struct TaskRig {
    AppModel model{true};
    TaskQueue queue;
    ProjectTasks tasks{model, queue};
    int processId = -1;
    std::map<int, ProjectTasks::Finished> ended;
    TaskRig() {
        QObject::connect(&queue, &TaskQueue::taskFinished, &queue, [this](int id, bool ok) { ended[id] = tasks.finish(id, id == processId && ok); });
    }
    int enqueue() { return queue.enqueue("t", "ping", {"-n", "2", "127.0.0.1"}); }
    void wait(int id) {
        Pump([&] { return ended.count(id) > 0; }, 30000);
        REQUIRE(ended.count(id) > 0);
    }
};
}  // namespace

TEST_CASE("ProjectTasks: a task of project A ending after B was opened leaves B's marks, view, run time and sources alone", "[app][model][gpu][regression]") {
    // TASK-0067: onTaskFinished cleared the «пересчитать» marks and read the sources of whatever project was open by then
    App();
    const auto d = Dir("project_tasks_foreign");
    const auto a = TaskProject(d, "a"), b = TaskProject(d, "b");
    TaskRig rig;
    rig.model.openProject(Q(a));
    rig.processId = rig.enqueue();
    rig.model.openProject(Q(b));
    rig.model.setForce("flow", true);
    rig.model.setCompareView(AppModel::CompareView::Grid);
    rig.model.refreshPlan();
    QSignalSpy sources(&rig.model, &AppModel::sourcesChanged);
    QSignalSpy plans(&rig.model, &AppModel::planChanged);
    rig.wait(rig.processId);
    const ProjectTasks::Finished f = rig.ended[rig.processId];
    CHECK_FALSE(f.ownProject);
    CHECK(f.video == "a.mkv");  // the messages name the video it ran for
    CHECK(rig.model.forced("flow"));
    CHECK(rig.model.compareView() == AppModel::CompareView::Grid);
    CHECK(rig.model.resultInfo().runSeconds == 0.0);
    CHECK(sources.count() == 0);
    CHECK(plans.count() >= 1);  // a patched DLL concerns every project
}

TEST_CASE("AppModel: the force marks belong to the open project - opening another one drops them, a run of the first does not bring them back", "[app][model][gpu][regression]") {
    // review of TASK-0067: force_ is one set for the model, only the end of any task used to empty it after a switch
    App();
    const auto d = Dir("project_tasks_marks_of_a");
    const auto a = TaskProject(d, "a"), b = TaskProject(d, "b");
    TaskRig rig;
    rig.model.openProject(Q(a));
    rig.model.setForce("depth", true);
    rig.processId = rig.enqueue();
    rig.model.openProject(Q(b));
    CHECK_FALSE(rig.model.forced("depth"));  // not B's
    CHECK_FALSE(rig.model.processArgs().contains("--force"));
    rig.wait(rig.processId);
    CHECK_FALSE(rig.model.forced("depth"));
    rig.model.setForce("flow", true);
    const auto video = d / "c.mkv";
    ClipSpec spec;
    spec.frames = 3;
    spec.width = 48;
    spec.height = 32;
    WriteClip(video, spec);
    rig.model.openVideo(Q(video));  // the same through a video
    CHECK_FALSE(rig.model.forced("flow"));
}

TEST_CASE("AppModel: the run time belongs to the open project - opening another one with a result does not show it there", "[app][model][gpu][regression]") {
    // review of TASK-0067: lastRun_ went only with closeProject, so B's result line said «готов за …» of A's run
    App();
    const auto d = Dir("project_tasks_run_time");
    const auto a = TaskProject(d, "a"), b = TaskProject(d, "b");
    TaskRig rig;
    rig.model.openProject(Q(a));
    rig.processId = rig.enqueue();
    rig.wait(rig.processId);
    REQUIRE(rig.model.resultInfo().runSeconds > 0.0);
    rig.model.openProject(Q(b));
    REQUIRE(rig.model.resultInfo().exists);
    CHECK(rig.model.resultInfo().runSeconds == 0.0);
    rig.model.setLastRun(5.0);
    rig.model.openVideo(Q(d / "a.mkv"));  // through the video: its project is next to it
    REQUIRE(rig.model.resultInfo().exists);
    CHECK(rig.model.resultInfo().runSeconds == 0.0);
}

TEST_CASE("ProjectTasks: the task's own project gets its marks cleared, its sources read, the run time and the comparison", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("project_tasks_own");
    TaskRig rig;
    rig.model.openProject(Q(TaskProject(d, "a")));
    rig.model.setForce("depth", true);
    rig.model.setCompareView(AppModel::CompareView::Grid);
    QSignalSpy sources(&rig.model, &AppModel::sourcesChanged);
    rig.processId = rig.enqueue();
    rig.wait(rig.processId);
    CHECK(rig.ended[rig.processId].ownProject);
    CHECK_FALSE(rig.model.forced("depth"));
    CHECK(sources.count() >= 1);
    CHECK(rig.model.resultInfo().runSeconds > 0.0);
    CHECK(rig.model.compareView() == AppModel::CompareView::BeforeAfter);
    // another Main task of the project (not the process run): the marks and the sources as before, no run time, no comparison
    rig.model.setForce("depth", true);
    rig.model.setCompareView(AppModel::CompareView::Grid);
    const double run = rig.model.resultInfo().runSeconds;
    const int readBefore = sources.count();
    const int other = rig.enqueue();
    rig.wait(other);
    CHECK(rig.ended[other].ownProject);
    CHECK(sources.count() > readBefore);
    CHECK_FALSE(rig.model.forced("depth"));
    CHECK(rig.model.resultInfo().runSeconds == run);
    CHECK(rig.model.compareView() == AppModel::CompareView::Grid);
}

TEST_CASE("ProjectTasks: a task belongs to the project it was queued for, even if it starts after another one was opened", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("project_tasks_queued");
    const auto a = TaskProject(d, "a"), b = TaskProject(d, "b");
    TaskRig rig;
    rig.model.openProject(Q(a));
    const int running = rig.enqueue();
    const int waiting = rig.enqueue();  // starts when the first has ended: B is open by then
    rig.model.openProject(Q(b));
    rig.model.setForce("flow", true);
    rig.wait(waiting);
    CHECK_FALSE(rig.ended[running].ownProject);
    CHECK_FALSE(rig.ended[waiting].ownProject);
    CHECK(rig.model.forced("flow"));
    const int own = rig.enqueue();  // queued in B
    rig.wait(own);
    CHECK(rig.ended[own].ownProject);
    CHECK(rig.ended[own].video == "b.mkv");
    CHECK_FALSE(rig.model.forced("flow"));
}

TEST_CASE("ProjectTasks: a project opened again while its task ran reads its passes but keeps the marks set since", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("project_tasks_reopened");
    const auto a = TaskProject(d, "a"), b = TaskProject(d, "b");
    TaskRig rig;
    rig.model.openProject(Q(a));
    rig.processId = rig.enqueue();
    rig.model.openProject(Q(b));
    rig.model.openProject(Q(a));
    rig.model.setForce("depth", true);
    rig.model.setCompareView(AppModel::CompareView::Grid);
    QSignalSpy sources(&rig.model, &AppModel::sourcesChanged);
    rig.wait(rig.processId);
    CHECK_FALSE(rig.ended[rig.processId].ownProject);
    CHECK(sources.count() >= 1);  // the task wrote into these passes
    CHECK(rig.model.forced("depth"));
    CHECK(rig.model.compareView() == AppModel::CompareView::Grid);
}

namespace {
// A run at its encode step as the CLI reports it, then busy until a test ends it by a cancel (what `process` writes meanwhile is the
// test's to make). A run that ends by itself could end before the test looks - opening a project takes seconds on a loaded machine,
// and the line and the end of the process could be handled in one pass of the event loop. It waits in cmd's own `set /p` for a line
// on its standard input, which the queue keeps open: a child process (ping) killed with nothing would hold the test's handles.
const QStringList kWaitForCancel{"&", "set", "/p", "wait="};
const QStringList kEncodingRun = QStringList{"/c", "echo", "encode:", "1/3", "frames"} + kWaitForCancel;

bool Renames(const std::filesystem::path& from, const std::filesystem::path& to) {
    std::error_code ec;
    std::filesystem::rename(from, to, ec);
    return !ec;
}
}  // namespace

TEST_CASE("ProjectTasks: a run lets the shown result go at its encode step, so that the new one can be renamed over it; the result is back when it ends", "[app][model][gpu][regression]") {
    // TASK-0070: process writes the new result beside the old one and renames it over it at the end - Windows renames nothing over a
    // file the viewer has open
    App();
    const auto d = Dir("project_tasks_release_result");
    TaskRig rig;
    rig.model.openProject(Q(TaskProject(d, "a")));
    rig.model.setCompareView(AppModel::CompareView::BeforeAfter);
    Pump([&] { return rig.model.framesReadyAt(rig.model.time()); }, 10000);
    REQUIRE(rig.model.sourceNames().contains("result"));
    const auto result = d / "a_result.mkv";
    ClipSpec spec;
    spec.frames = 4;
    spec.width = 48;
    spec.height = 32;
    const auto fresh = WriteClip(d / "fresh.mkv", spec);
    REQUIRE_FALSE(Renames(fresh, result));  // what the run met: the viewer holds the file
    rig.processId = rig.queue.enqueue("t", "cmd", kEncodingRun);
    Pump([&] { return rig.model.resultReleased(); }, 15000);
    REQUIRE(rig.model.resultReleased());
    CHECK_FALSE(rig.model.sourceNames().contains("result"));
    CHECK_FALSE(rig.model.resultInfo().exists);
    CHECK(rig.model.resultSummary() == QString::fromUtf8("заменяется новым — идёт кодирование"));  // the result line stays, says why
    {  // «Сохранить результат как…» confirmed after the run let it go (the dialog was open meanwhile): no copy that would hold the file
        QSignalSpy messages(&rig.model, &AppModel::message);
        CHECK_FALSE(rig.model.exportResult(Q(d / "copy.mkv")));
        CHECK_FALSE(std::filesystem::exists(d / "copy.mkv"));
        REQUIRE(messages.count() == 1);
        CHECK(messages.at(0).at(0).toString().contains(QString::fromUtf8("заменяется новым")));
    }
    // the end of another task (one waiting behind the run, dropped) does not bring it back under the run (review of TASK-0070)
    const int waiting = rig.enqueue();
    rig.queue.cancel(waiting);
    REQUIRE(rig.ended.count(waiting) > 0);
    CHECK(rig.model.resultReleased());
    CHECK_FALSE(rig.model.sourceNames().contains("result"));
    CHECK(Renames(fresh, result));
    rig.queue.cancel(rig.processId);
    rig.wait(rig.processId);
    CHECK_FALSE(rig.model.resultReleased());
    CHECK(rig.model.sourceNames().contains("result"));
    CHECK(rig.model.resultInfo().frames == 4);  // the new one
}

TEST_CASE("ProjectTasks: a run cancelled while it encodes leaves no half-written result beside the old one; a failed run keeps what it left", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("project_tasks_cancel_encoding");
    TaskRig rig;
    rig.model.openProject(Q(TaskProject(d, "a")));
    const auto result = d / "a_result.mkv";
    const auto partial = PartialResultPath(result);
    std::ofstream(partial, std::ios::binary) << "half written";
    rig.processId = rig.queue.enqueue("t", "cmd", kEncodingRun);
    Pump([&] { return rig.model.resultReleased(); }, 15000);
    rig.queue.cancel(rig.processId);
    rig.wait(rig.processId);
    CHECK_FALSE(std::filesystem::exists(partial));
    CHECK(std::filesystem::exists(result));
    CHECK(rig.model.sourceNames().contains("result"));

    // a failed run removed its own, or kept a finished one it could not put in place and said where: not the GUI's to delete
    std::ofstream(partial, std::ios::binary) << "kept by the CLI";
    const int failed = rig.queue.enqueue("t", "cmd", {"/c", "echo", "encode:", "1/3", "frames", "&", "echo", "[10:00:00.000]", "[error]", "process:", "kept", "&", "ping",
                                                      "-n", "2", "127.0.0.1", ">nul", "&", "exit", "1"});
    rig.wait(failed);
    REQUIRE_FALSE(rig.queue.succeeded(failed));
    CHECK(std::filesystem::exists(partial));
    // a run cancelled at a stage before its encode step wrote nothing beside it, and its result stayed shown (review of TASK-0070)
    const int early = rig.queue.enqueue("t", "cmd", QStringList{"/c", "echo", "depth:", "1/3", "frames"} + kWaitForCancel);
    Pump([&] { return rig.queue.progress(early).stage == "depth"; }, 15000);
    REQUIRE(rig.queue.progress(early).stage == "depth");
    CHECK_FALSE(rig.model.resultReleased());
    CHECK(rig.model.sourceNames().contains("result"));
    rig.queue.cancel(early);
    rig.wait(early);
    CHECK(std::filesystem::exists(partial));
    // a run that crashed while it encoded (an exit code other than dlssvid's 1) cleaned up nothing (review of TASK-0070)
    const int crashed = rig.queue.enqueue("t", "cmd", {"/c", "echo", "encode:", "1/3", "frames", "&", "ping", "-n", "2", "127.0.0.1", ">nul", "&", "exit", "3"});
    rig.wait(crashed);
    REQUIRE(rig.queue.endedAbnormally(crashed));
    CHECK_FALSE(rig.queue.cancelled(crashed));
    CHECK_FALSE(std::filesystem::exists(partial));
    CHECK_FALSE(rig.queue.endedAbnormally(failed));
    // ended from outside - Task Manager, `taskkill /F`: code 1 as well, but no error of dlssvid's said first (review of TASK-0070)
    std::ofstream(partial, std::ios::binary) << "half written";
    const int killed = rig.queue.enqueue("t", "cmd", {"/c", "echo", "encode:", "1/3", "frames", "&", "ping", "-n", "2", "127.0.0.1", ">nul", "&", "exit", "1"});
    rig.wait(killed);
    CHECK(rig.queue.endedAbnormally(killed));
    CHECK_FALSE(std::filesystem::exists(partial));
    // ... also after the error line of the fg process the run went on after: only the error dlssvid ends on, its last line, counts
    std::ofstream(partial, std::ios::binary) << "half written";
    const int afterFg = rig.queue.enqueue("t", "cmd", {"/c", "echo", "[10:00:00.000]", "[error]", "fg:", "DLSS-G", "failed", "&", "echo", "[10:00:01.000]", "[warning]",
                                                       "process:", "fg", "failed", "&", "echo", "encode:", "1/3", "frames", "&", "ping", "-n", "2", "127.0.0.1", ">nul", "&",
                                                       "exit", "1"});
    rig.wait(afterFg);
    CHECK(rig.queue.endedAbnormally(afterFg));
    CHECK_FALSE(std::filesystem::exists(partial));
}

TEST_CASE("AppModel::releaseResult stops a proxy build that reads the result; while it is let go no build takes the result up", "[app][model][gpu][regression]") {
    // review of TASK-0070: a proxy build holds the result as long as a player - the rename at the end of the run would fail
    App();
    QSettings().setValue("view/autoProxy", true);
    const auto d = Dir("release_result_proxy");
    AppModel model{true};
    model.openProject(Q(TaskProject(d, "a")));  // no proxies yet: a build of both starts
    REQUIRE(model.proxyBuildSources().contains("result"));
    model.releaseResult(d / "a_result.mkv");  // no event loop in between: the build is still running
    CHECK(model.resultReleased());
    CHECK_FALSE(model.proxyBuildSources().contains("result"));
    model.startProxies();  // a reload of the sources while the run encodes
    CHECK_FALSE(model.proxyBuildSources().contains("result"));
    model.restoreResult();
    model.startProxies();
    CHECK(model.proxyBuildSources().contains("result"));
    // the file a run writes is this project's source (made from an earlier result): `proxy` opens the source for any proxy
    model.releaseResult(d / "a.mkv");
    CHECK_FALSE(model.sourceNames().contains("source"));
    CHECK_FALSE(model.proxyBuilding());
    model.startProxies();
    CHECK_FALSE(model.proxyBuilding());
    model.restoreResult();
    model.cancelProxies();
    // a build left from the project open before (opening another one does not stop it) reads the run's result: stopped too, though
    // no video shown is that file (review of TASK-0070)
    model.openProject(Q(TaskProject(d, "c")));
    REQUIRE(model.proxyBuildSources().contains("result"));
    QSettings().setValue("view/autoProxy", false);  // the next project builds nothing: c's build goes on
    model.openProject(Q(TaskProject(d, "e")));
    REQUIRE(model.proxyBuilding());
    model.releaseResult(d / "c_result.mkv");
    CHECK_FALSE(model.resultReleased());  // not shown here
    CHECK_FALSE(model.proxyBuilding());
    QSettings().remove("view/autoProxy");
}

TEST_CASE("ProjectTasks: a run whose source keeps neither a frame count nor a duration lets the result go too - its encode line has no total", "[app][model][gpu][regression]") {
    // review of TASK-0070: "encode: N frames" (no "/M") was not progress for the queue, so the encode step went unseen
    App();
    const auto d = Dir("project_tasks_release_no_total");
    TaskRig rig;
    rig.model.openProject(Q(TaskProject(d, "a")));
    REQUIRE(rig.model.sourceNames().contains("result"));
    rig.processId = rig.queue.enqueue("t", "cmd", QStringList{"/c", "echo", "encode:", "0", "frames"} + kWaitForCancel);
    Pump([&] { return rig.model.resultReleased(); }, 15000);
    CHECK(rig.model.resultReleased());
    CHECK(rig.queue.progress(rig.processId).stage == "encode");
    rig.queue.cancel(rig.processId);
    rig.wait(rig.processId);
    CHECK_FALSE(rig.model.resultReleased());
    // a log line that ends in "frames" is no progress: only a whole "stage: N frames" line
    const int log = rig.queue.enqueue("t", "cmd", {"/c", "echo", "process:", "depth", "done", "-", "7", "frames", "in", "0.3", "s", "&", "echo", "encode:", "7", "frames,", "7", "windows"});
    rig.wait(log);
    CHECK(rig.queue.progress(log).stage.isEmpty());
}

TEST_CASE("TaskQueue::stopAll: the waiting tasks dropped, the running one killed and its end handled before it returns", "[app][model][gpu][regression]") {
    // review of TASK-0070: the window closing killed the run and went away before its end was handled - the file beside the result stayed
    App();
    const auto d = Dir("project_tasks_stop_all");
    TaskRig rig;
    rig.model.openProject(Q(TaskProject(d, "a")));
    const auto partial = PartialResultPath(d / "a_result.mkv");
    rig.processId = rig.queue.enqueue("t", "cmd", kEncodingRun);
    const int waiting = rig.enqueue();
    Pump([&] { return rig.model.resultReleased(); }, 15000);
    REQUIRE(rig.model.resultReleased());
    std::ofstream(partial, std::ios::binary) << "half written";
    rig.queue.stopAll(5000);
    CHECK(rig.ended.count(rig.processId) > 0);  // no event loop in between
    CHECK(rig.ended.count(waiting) > 0);
    CHECK(rig.queue.cancelled(rig.processId));
    CHECK_FALSE(rig.queue.busy());
    CHECK_FALSE(std::filesystem::exists(partial));
    CHECK_FALSE(rig.model.resultReleased());
}

TEST_CASE("ProjectTasks: a run of project A cancelled at its encode step while B is open removes A's unfinished file, B's result stays shown", "[app][model][gpu][regression]") {
    // review of TASK-0070: what a cancel removes goes by the run's encode step, not by the open project's result being let go
    App();
    const auto d = Dir("project_tasks_cancel_foreign");
    const auto a = TaskProject(d, "a"), b = TaskProject(d, "b");
    TaskRig rig;
    rig.model.openProject(Q(a));
    const auto partial = PartialResultPath(d / "a_result.mkv");
    std::ofstream(partial, std::ios::binary) << "half written";
    rig.processId = rig.queue.enqueue("t", "cmd", kEncodingRun);
    rig.model.openProject(Q(b));
    Pump([&] { return rig.queue.progress(rig.processId).stage == "encode"; }, 15000);
    REQUIRE(rig.queue.progress(rig.processId).stage == "encode");
    rig.queue.cancel(rig.processId);
    rig.wait(rig.processId);
    CHECK_FALSE(std::filesystem::exists(partial));
    CHECK(std::filesystem::exists(d / "b_result.mkv"));
    CHECK_FALSE(rig.model.resultReleased());
    CHECK(rig.model.sourceNames().contains("result"));
}

TEST_CASE("ProjectTasks: a project opened again before its run encodes has its result let go - by the file, not the project's generation", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("project_tasks_release_reopened");
    const auto a = TaskProject(d, "a"), b = TaskProject(d, "b");
    TaskRig rig;
    rig.model.openProject(Q(a));
    rig.processId = rig.queue.enqueue("t", "cmd", kEncodingRun);
    rig.model.openProject(Q(b));
    rig.model.openProject(Q(a));
    Pump([&] { return rig.model.resultReleased(); }, 15000);
    REQUIRE(rig.model.resultReleased());
    CHECK_FALSE(rig.model.sourceNames().contains("result"));
    rig.queue.cancel(rig.processId);
    rig.wait(rig.processId);
    CHECK_FALSE(rig.model.resultReleased());
    CHECK(rig.model.sourceNames().contains("result"));
}

TEST_CASE("ProjectTasks: a run's result file opened as the video of another project is let go at its encode step too", "[app][model][gpu][regression]") {
    // review of TASK-0070: the viewer let go only the source named «result» - the same file as B's source stayed open, the rename failed
    App();
    const auto d = Dir("project_tasks_release_as_source");
    const auto a = TaskProject(d, "a");
    const auto aResult = d / "a_result.mkv";
    TaskRig rig;
    rig.model.openProject(Q(a));
    const int blocker = rig.queue.enqueue("t", "cmd", QStringList{"/c", "echo", "depth:", "1/3", "frames"} + kWaitForCancel);
    rig.processId = rig.queue.enqueue("t", "cmd", kEncodingRun);  // A's run: starts when the blocker is cancelled
    rig.model.openVideo(Q(aResult));                               // project B: A's previous result is its source
    rig.model.setCompareView(AppModel::CompareView::BeforeAfter);
    Pump([&] { return rig.model.framesReadyAt(rig.model.time()); }, 10000);
    REQUIRE(rig.model.sourceNames().contains("source"));
    ClipSpec spec;
    spec.frames = 4;
    spec.width = 48;
    spec.height = 32;
    const auto fresh = WriteClip(d / "fresh.mkv", spec);
    REQUIRE_FALSE(Renames(fresh, aResult));  // B's viewer holds it
    rig.queue.cancel(blocker);
    Pump([&] { return rig.model.resultReleased(); }, 15000);
    REQUIRE(rig.model.resultReleased());
    CHECK_FALSE(rig.model.sourceNames().contains("source"));
    CHECK_FALSE(rig.model.resultBeingReplaced());  // B's own result is another file: its line and «Сохранить как…» as they were
    CHECK(rig.model.proxyBuildSources().isEmpty());
    CHECK(Renames(fresh, aResult));
    rig.queue.cancel(rig.processId);
    rig.wait(rig.processId);
    CHECK_FALSE(rig.model.resultReleased());
    CHECK(rig.model.sourceNames().contains("source"));
}

TEST_CASE("ProjectTasks: a run of project A at its encode step leaves B's result shown", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("project_tasks_release_foreign");
    const auto a = TaskProject(d, "a"), b = TaskProject(d, "b");
    TaskRig rig;
    rig.model.openProject(Q(a));
    rig.processId = rig.queue.enqueue("t", "cmd", kEncodingRun);
    rig.model.openProject(Q(b));
    Pump([&] { return rig.queue.progress(rig.processId).stage == "encode"; }, 15000);
    REQUIRE(rig.queue.progress(rig.processId).stage == "encode");
    CHECK_FALSE(rig.model.resultReleased());
    CHECK(rig.model.sourceNames().contains("result"));
    rig.queue.cancel(rig.processId);
    rig.wait(rig.processId);
    CHECK(rig.model.sourceNames().contains("result"));
}

TEST_CASE("AppModel: a file that cannot be read is no change of project - the generation, the project and the running task's ownership stay", "[app][model][gpu][regression]") {
    App();
    const auto d = Dir("project_tasks_failed_open");
    const auto a = TaskProject(d, "a");
    std::ofstream(d / "broken.dlssvid.json") << "{ not json";
    std::ofstream(d / "clip.mkv") << "x";
    std::ofstream(d / "clip.dlssvid.json") << "{ not json";
    TaskRig rig;
    rig.model.openProject(Q(a));
    rig.model.setForce("depth", true);
    rig.model.setLastRun(7.0);
    const uint64_t generation = rig.model.generation();
    rig.processId = rig.enqueue();
    rig.model.openProject(Q(d / "broken.dlssvid.json"));
    CHECK(rig.model.generation() == generation);
    CHECK(std::filesystem::equivalent(rig.model.project().file, a));
    rig.model.openVideo(Q(d / "clip.mkv"));  // its project file next to it cannot be read
    CHECK(rig.model.generation() == generation);
    CHECK(std::filesystem::equivalent(rig.model.project().file, a));
    CHECK(rig.model.forced("depth"));  // a failed open is no change of project: the marks and the run time stay
    CHECK(rig.model.resultInfo().runSeconds == 7.0);
    rig.wait(rig.processId);
    CHECK(rig.ended[rig.processId].ownProject);
    CHECK_FALSE(rig.model.forced("depth"));
}

// TASK-0074 (found in the review of TASK-0071): an unticked «Улучшение» or «Генерация кадров» stayed in the result - the run took any colour
// pass under the root while «Что получится» counted the stages on. The plan the cards show, «Что получится», the run and its settings note
// agree now: the stage off is out, its pass stays on disk and counts again when the card is ticked.
TEST_CASE("AppModel: an unticked colour stage is out of the plan's result and of the run's; its pass stays and counts when ticked again", "[app][model][regression]") {
    App();
    const auto d = Dir("switch_off_result");
    ClipSpec spec;
    spec.frames = 4;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    Project p = Project::Create(clip, d / "passes");
    for (auto& st : p.stages) {
        if (st.name == "depth" || st.name == "flow" || st.name == "nr") st.params["backend"] = "stub";
        if (st.name == "upscale") st.params["backend"] = "nis";
        if (st.name == "fg") st.params["backend"] = "blend";
    }
    p.resultVideo = d / "result.mkv";
    p.codec = "ffv1";
    p.Save(d / "proj.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    auto run = [&] {
        REQUIRE(model.saveProject());
        std::vector<std::string> cmd{DLSSVID_CLI_PATH};
        for (const QString& a : model.processArgs()) cmd.push_back(a.toStdString());
        std::string out;
        model.releaseResult(model.project().resultVideo);  // as the GUI does at the encode step (TASK-0070)
        REQUIRE(Subprocess::Run(cmd, &out) == 0);
        model.restoreResult();
        model.reloadSources();
        model.refreshPlan();
    };
    auto note = [&] {
        const auto tags = ReadContainerTags(d / "result.mkv");
        return tags.count("comment") ? tags.at("comment") : std::string();
    };
    auto decision = [&](const std::string& name) {
        for (const auto& s : model.plan().stages)
            if (s.name == name) return s;
        FAIL("no decision for " << name);
        return StageDecision{};
    };
    run();
    REQUIRE(model.plan().finalPass == "color_fg");
    REQUIRE(note().find("| nr: stub") != std::string::npos);
    const double fps = model.outcome().fps;  // FG x2

    // «Улучшение» unticked: FG reads color_sr - its card says it runs again, and the result has no NR
    model.setStageEnabled("nr", false);
    model.refreshPlan();
    CHECK(model.cardState("fg").runs);  // before: «переиспользуется» over the color_nr of the stage off
    CHECK(decision("fg").inputs.count("color_sr"));
    CHECK_FALSE(decision("fg").inputs.count("color_nr"));
    run();
    CHECK(note().find("| fg: blend x2") != std::string::npos);
    CHECK(note().find("nr:") == std::string::npos);  // before: «| nr: stub …»
    CHECK(std::filesystem::exists(d / "passes" / "color_nr" / Manifest::kFileName));

    // «Генерация кадров» unticked too: «Что получится» and the run agree on the source's rate and color_sr
    model.setStageEnabled("fg", false);
    model.refreshPlan();
    CHECK(model.plan().finalPass == "color_sr");  // before: color_fg
    CHECK(model.outcome().fps == Approx(fps / 2));
    run();
    CHECK(DecodeAll(d / "result.mkv").size() == 4);  // before: 7 frames of the color_fg left on disk
    CHECK(note().find("| upscale: nis x2") != std::string::npos);
    CHECK(note().find("fg:") == std::string::npos);
    CHECK(std::filesystem::exists(d / "passes" / "color_fg" / Manifest::kFileName));

    // ticked again: NR's pass is reused, FG's made from it comes back from the history
    model.setStageEnabled("nr", true);
    model.setStageEnabled("fg", true);
    model.refreshPlan();
    CHECK(decision("nr").action == "reuse");
    CHECK(decision("fg").action == "restore");
    CHECK(model.plan().finalPass == "color_fg");
    CHECK(model.outcome().fps == Approx(fps));
}

// TASK-0074: «До» of the NR preview set to the upscale is NR's input - the source when the upscale is switched off, not the color_sr left on
// disk (NR reads the source then, and so does the preview: its job takes NR's inputs from the plan)
TEST_CASE("AppModel: the NR preview's before side set to the upscale is the source with the upscale switched off", "[app][preview][regression]") {
    App();
    PreviewProject m("preview_before_upscale_off");
    AppModel& model = *m.model;
    QSettings().remove("card/nr/previewBefore");
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    NrPreviewBar bar(model, runner);
    QComboBox* before = nullptr;  // «До:» - the combo holding the «sr» choice
    for (QComboBox* c : bar.findChildren<QComboBox*>())
        if (c->findData("sr") >= 0) before = c;
    REQUIRE(before);
    model.setNrPreviewBefore("sr");
    model.showNrPreview(m.Shown(m.FakeEntry("abcdef012345", 4, 4), 4, 4), false);
    REQUIRE(model.state().CompareSide(true)->source == kNrPreviewSource);
    CHECK(model.state().CompareSide(false)->source == "color_sr");
    CHECK(before->itemText(before->findData("sr")) == QString::fromUtf8("Апскейл"));
    model.setStageEnabled("upscale", false);
    model.refreshPlan();
    model.showNrPreview(m.Shown(m.FakeEntry("abcdef012346", 4, 4), 4, 4), false);
    REQUIRE(model.state().CompareSide(true)->source == kNrPreviewSource);
    CHECK(model.state().CompareSide(false)->source == "source");  // before: the color_sr of the upscale switched off
    CHECK(before->itemText(before->findData("sr")) == QString::fromUtf8("Исходник"));  // what that side shows now
    QSettings().remove("card/nr/previewBefore");
}

// TASK-0076: this build has no software AV1 decoder - AV1 decodes only on NVDEC. A machine whose GPU cannot says why in the GUI's words.
namespace {
// DLSSVID_FAKE_NVDEC_AV1 for one scope (nullptr: unset); the value before it comes back afterwards.
struct FakeNvdecEnv {
    std::optional<std::string> before;
    explicit FakeNvdecEnv(const char* value) {
        if (const char* e = std::getenv("DLSSVID_FAKE_NVDEC_AV1")) before = e;
        _putenv_s("DLSSVID_FAKE_NVDEC_AV1", value ? value : "");
    }
    ~FakeNvdecEnv() { _putenv_s("DLSSVID_FAKE_NVDEC_AV1", before ? before->c_str() : ""); }
};

VideoStreamInfo Av1StreamInfo(const std::string& pixelFormat, int bitDepth, const std::string& chroma = "420") {
    VideoStreamInfo i;
    i.codecName = "av1";
    i.hardwareOnly = true;
    i.nvdecCodec = true;
    i.pixelFormat = pixelFormat;
    i.bitDepth = bitDepth;
    i.chroma = chroma;
    i.width = i.codedWidth = 320;
    i.height = i.codedHeight = 192;
    return i;
}

QPushButton* ProcessButton(QWidget& panel) {
    for (QPushButton* b : panel.findChildren<QPushButton*>())
        if (b->text().startsWith(QString::fromUtf8("Обработать"))) return b;
    return nullptr;
}

// the engineer's «Запустить отдельно» of every stage card
std::vector<QPushButton*> RunAloneButtons(QWidget& panel) {
    std::vector<QPushButton*> out;
    for (QPushButton* b : panel.findChildren<QPushButton*>())
        if (b->text() == QString::fromUtf8("Запустить отдельно")) out.push_back(b);
    return out;
}

StageCard* CardOf(QWidget& panel, const std::string& stage) {
    for (StageCard* c : panel.findChildren<StageCard*>())
        if (c->stage() == stage) return c;
    return nullptr;
}

void PressCtrlReturn(QWidget& panel) {
    for (QShortcut* s : panel.findChildren<QShortcut*>())
        if (s->key() == QKeySequence("Ctrl+Return")) emit s->activated();
}

// An 8-bit AV1 clip from av1_nvenc (320x192: NVENC refuses tiny frames), `frames` long with a keyframe every `gop`. Empty: no NVIDIA GPU
// with av1_nvenc, or the encoder says it does not support the clip here (`why`); any other failure throws - the test fails.
std::filesystem::path Av1AppClip(const std::filesystem::path& file, std::string* why, int frames = 24, int gop = 8) {
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) {
            *why = "no NVIDIA GPU with av1_nvenc";
            return {};
        }
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = frames;
    spec.gop = gop;  // av1_nvenc: longer than its B-frame run + 1
    spec.codec = "av1_nvenc";
    const auto clip = WriteClipIfSupported(file, spec, why);
    return clip ? *clip : std::filesystem::path();
}

// The main window's label over the viewport (single mode: the first cell's)
QLabel* CellLabel(QWidget& window) {
    for (QLabel* l : window.findChildren<QLabel*>())
        if (l->property("role").toByteArray() == "cell-label" && !l->isHidden()) return l;
    return nullptr;
}

// Whether the primary CUDA context of device 0 is active - held by someone in this process (an NVDEC decoder's device, the CUDA runtime);
// nullopt: no CUDA here
std::optional<bool> PrimaryContextActive() {
#ifdef DLSSVID_WITH_CUDA
    CUdevice dev = 0;
    unsigned flags = 0;
    int active = 0;
    if (cuInit(0) != CUDA_SUCCESS || cuDeviceGet(&dev, 0) != CUDA_SUCCESS || cuDevicePrimaryCtxGetState(dev, &flags, &active) != CUDA_SUCCESS)
        return std::nullopt;
    return active != 0;
#else
    return std::nullopt;
#endif
}

// The primary context reaching `want` and staying so for a moment: a load publishes its frame before its decoder is let go (and the
// store prefetches a neighbour or two), so a check right after a frame shows could read the moment before the release
bool ContextBecomes(bool want, int timeoutMs = 5000) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeoutMs);
    for (;;) {
        if (PrimaryContextActive() == want) {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            if (PrimaryContextActive() == want) return true;
        }
        if (std::chrono::steady_clock::now() > deadline) return false;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
}

// The frames `from`..`to` of the source resident (the store's prefetch window loaded: no load runs afterwards)
void SettleFrames(AppModel& model, int64_t from, int64_t to) {
    QElapsedTimer t;
    t.start();
    auto settled = [&] {
        for (int64_t f = from; f <= to; ++f)
            if (model.store().GetStatus(f, "source") != FrameStore::Status::Ready) return false;
        return true;
    };
    while (!settled() && t.elapsed() < 30000) {
        model.store().Update();
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    REQUIRE(settled());
}

// The frames `from`..`to` of the source loaded or found missing - no load runs for them afterwards (a stand-in may change then)
void SettleAny(AppModel& model, int64_t from, int64_t to) {
    QElapsedTimer t;
    t.start();
    auto settled = [&] {
        for (int64_t f = from; f <= to; ++f) {
            const FrameStore::Status st = model.store().GetStatus(f, "source");
            if (st == FrameStore::Status::Loading || st == FrameStore::Status::Queued) return false;
        }
        return true;
    };
    while (!settled() && t.elapsed() < 30000) {
        model.store().Update();
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    REQUIRE(settled());
}

// TASK-0076: no load of the source's frames 0..frames-1 in flight - a stand-in of the driver (FakeNvdecEnv) comes and goes only then:
// the loaders read the environment as it changes
void LoadersAtRest(AppModel& model, int64_t frames) {
    model.store().WaitForCurrent();
    QElapsedTimer t;
    t.start();
    auto loading = [&] {
        for (int64_t f = 0; f < frames; ++f)
            if (model.store().GetStatus(f, "source") == FrameStore::Status::Loading) return true;
        return false;
    };
    while (loading() && t.elapsed() < 30000) {
        model.store().Update();
        QCoreApplication::processEvents(QEventLoop::AllEvents, 20);
    }
    REQUIRE_FALSE(loading());
}

// NVDEC not starting on the first frame (DLSSVID_FAKE_NVDEC_AV1=start-fails): the end of the reason
const char* const kStartFailedWhy = "this build has no software AV1 decoder (on the first frame)";

// view/autoProxy for one case: the value before comes back at its end - also after a failed REQUIRE or a SKIP (the cases share the
// process's QSettings)
struct AutoProxySetting {
    bool had = false;
    QVariant before;
    explicit AutoProxySetting(bool on) : had(QSettings().contains("view/autoProxy")), before(QSettings().value("view/autoProxy")) { set(on); }
    void set(bool on) { QSettings().setValue("view/autoProxy", on); }
    ~AutoProxySetting() {
        if (had) QSettings().setValue("view/autoProxy", before);
        else QSettings().remove("view/autoProxy");
    }
    AutoProxySetting(const AutoProxySetting&) = delete;
    AutoProxySetting& operator=(const AutoProxySetting&) = delete;
};

// The process's log for one scope ("<level> <message>", every level) into a string under the sink's own mutex - a case reads it (Text())
// while the loaders of a model log from their threads. Made before the model: the logger's sinks are not changed while it logs
class StringSink : public spdlog::sinks::base_sink<std::mutex> {
public:
    std::string Text() {
        std::lock_guard<std::mutex> lock(mutex_);
        return text_;
    }

protected:
    void sink_it_(const spdlog::details::log_msg& msg) override {
        spdlog::memory_buf_t formatted;
        formatter_->format(msg, formatted);
        text_.append(formatted.data(), formatted.size());
    }
    void flush_() override {}

private:
    std::string text_;
};

struct LogCapture {
    std::shared_ptr<StringSink> sink;
    spdlog::level::level_enum level;
    LogCapture() : sink(std::make_shared<StringSink>()), level(Log()->level()) {
        sink->set_pattern("%l %v");
        Log()->set_level(spdlog::level::debug);
        Log()->sinks().push_back(sink);
    }
    ~LogCapture() {
        auto& sinks = Log()->sinks();
        sinks.erase(std::remove(sinks.begin(), sinks.end(), sink), sinks.end());
        Log()->set_level(level);
    }
    std::string Text() const { return sink->Text(); }
    LogCapture(const LogCapture&) = delete;
    LogCapture& operator=(const LogCapture&) = delete;
};

// ProjectPanel's tooltip of the source's frame line: «Поток: 8 бит 4:2:0; » and how it decodes
QString StreamTip(const AppModel& model, const char* how) {
    return QString::fromUtf8("Поток: ") + DecodeLayoutText(model.sourceInfo().bitDepth, model.sourceInfo().chroma) + "; " + QString::fromUtf8(how);
}

// ProjectPanel's «Кодирование» card (role «card-dashed», its title): its state line, the card's one «warn» label
QString EncodeStateOf(const QWidget& panel) {
    for (const QWidget* card : panel.findChildren<QWidget*>()) {
        if (card->property("role").toByteArray() != "card-dashed") continue;
        bool encode = false;
        for (const QLabel* l : card->findChildren<QLabel*>()) encode = encode || l->text() == QString::fromUtf8("Кодирование");
        if (!encode) continue;
        for (const QLabel* l : card->findChildren<QLabel*>())
            if (l->property("role").toByteArray() == "warn") return l->text();
    }
    return "<no encode card>";
}
}  // namespace

TEST_CASE("SourceDecodeText says in Russian why a video cannot be decoded here and what to do; a video that decodes has no text", "[app][av1]") {
    App();
    // decodes: in software, on NVDEC, or not checked yet - nothing to say
    VideoStreamInfo h264 = Av1StreamInfo("yuv420p", 8);
    h264.codecName = "h264";
    h264.hardwareOnly = false;
    CHECK(SourceDecodeText(JudgeDecode(h264, nullptr)).isEmpty());
    CHECK(SourceDecodeText(JudgeDecode(Av1StreamInfo("yuv420p", 8), nullptr)).isEmpty());

    const QString transcode = QString::fromUtf8("перекодируйте ролик в H.264 или HEVC другой программой");
    auto layout = [&](const char* words) {
        return QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: его формат (") + QString::fromUtf8(words) +
               QString::fromUtf8(") эта версия программы не декодирует — AV1 декодирует только видеокарта, и только 8 и 10 бит 4:2:0. Что сделать: ") +
               transcode + ".";
    };
    CHECK(SourceDecodeText(JudgeDecode(Av1StreamInfo("yuv444p", 8, "444"), nullptr)) == layout("8 бит 4:4:4"));
    CHECK(SourceDecodeText(JudgeDecode(Av1StreamInfo("yuv422p10le", 10, "422"), nullptr)) == layout("10 бит 4:2:2"));
    CHECK(SourceDecodeText(JudgeDecode(Av1StreamInfo("gray", 8, "other"), nullptr)) == layout("8 бит, монохромный"));
    CHECK(SourceDecodeText(JudgeDecode(Av1StreamInfo("gbrp", 8, "other"), nullptr)) == layout("8 бит RGB"));
    CHECK(SourceDecodeText(JudgeDecode(Av1StreamInfo("yuv420p12le", 12, "420"), nullptr)) == layout("12 бит 4:2:0"));

    NvdecAv1Caps noCuda;
    noCuda.checked = true;
    noCuda.why = "nvcuda.dll could not be loaded (no NVIDIA driver)";
    const DecodeSupport nc = JudgeDecode(Av1StreamInfo("yuv420p", 8), &noCuda);
    REQUIRE(nc.block == DecodeBlock::NoCuda);
    CHECK(SourceDecodeText(nc) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в этой версии программы AV1 декодирует только видеокарта "
                                                    "NVIDIA, а она сейчас недоступна для программы. Что сделать: проверьте, что видеокарта NVIDIA включена и "
                                                    "драйвер NVIDIA установлен, и перезапустите программу или ") +
                                      transcode + QString::fromUtf8("; подробности — в логе."));
    NvdecAv1Caps noNvdec;
    noNvdec.checked = true;
    noNvdec.cuda = true;
    noNvdec.nvdecMissing = true;
    noNvdec.gpu = "NVIDIA GeForce RTX 3060";
    noNvdec.why = "nvcuvid.dll could not be loaded (missing, or a driver too old for FFmpeg's NVDEC)";
    const DecodeSupport nn = JudgeDecode(Av1StreamInfo("yuv420p", 8), &noNvdec);
    REQUIRE(nn.block == DecodeBlock::NoNvdec);
    CHECK(SourceDecodeText(nn) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в драйвере NVIDIA не нашёлся видеодекодер (NVDEC), а другого декодера AV1 в этой "
                                                    "версии программы нет. Что сделать: переустановите или обновите драйвер NVIDIA и перезапустите программу или ") +
                                      transcode + ".");
    NvdecAv1Caps noAv1;
    noAv1.checked = true;
    noAv1.cuda = true;
    noAv1.gpu = "NVIDIA GeForce GTX 1080";
    const DecodeSupport na = JudgeDecode(Av1StreamInfo("yuv420p10le", 10), &noAv1);
    REQUIRE(na.block == DecodeBlock::NoAv1);
    CHECK(SourceDecodeText(na) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: видеокарта NVIDIA GeForce GTX 1080 не декодирует AV1 10 бит, а другого декодера AV1 "
                                                    "в этой версии программы нет. Что сделать: ") +
                                      transcode +
                                      QString::fromUtf8(" или откройте его на компьютере с видеокартой, которая декодирует AV1 (например, RTX 30 и новее)."));
    // the size: a frame smaller than the GPU takes, and a larger one - each with its advice
    NvdecAv1Caps limits = noAv1;
    limits.supported = true;
    limits.gpu = "NVIDIA GeForce RTX 4090";
    limits.minWidth = 400;
    limits.minHeight = 128;
    limits.maxWidth = 8192;
    limits.maxHeight = 8192;
    limits.maxMacroblocks = 262144;
    const DecodeSupport smaller = JudgeDecode(Av1StreamInfo("yuv420p", 8), &limits);
    REQUIRE(smaller.block == DecodeBlock::Size);
    CHECK(SourceDecodeText(smaller) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: кадр в файле 320×192 меньше, чем декодирует видеокарта NVIDIA GeForce "
                                                         "RTX 4090 (от 400×128 до 8192×8192), а другого декодера AV1 в этой версии программы нет. Что сделать: ") +
                                           transcode + ".");
    limits.minWidth = 64;
    limits.minHeight = 64;
    limits.maxWidth = 256;
    limits.maxHeight = 4096;
    const DecodeSupport larger = JudgeDecode(Av1StreamInfo("yuv420p", 8), &limits);
    REQUIRE(larger.block == DecodeBlock::Size);
    CHECK(SourceDecodeText(larger) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: кадр в файле 320×192 больше, чем декодирует видеокарта NVIDIA GeForce "
                                                        "RTX 4090 (от 64×64 до 256×4096), а другого декодера AV1 в этой версии программы нет. Что сделать: перекодируйте ролик "
                                                        "другой программой в H.264 или HEVC либо в кадр поменьше."));
    // one side below the minimum, the other above the maximum: neither «меньше» nor «больше» - outside the limits
    limits.minHeight = 200;  // 192 below it; 320 above the width's 256
    const DecodeSupport mixed = JudgeDecode(Av1StreamInfo("yuv420p", 8), &limits);
    REQUIRE(mixed.block == DecodeBlock::Size);
    CHECK(SourceDecodeText(mixed) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: кадр в файле 320×192 вне пределов, которые декодирует видеокарта NVIDIA "
                                                       "GeForce RTX 4090 (от 64×200 до 256×4096), а другого декодера AV1 в этой версии программы нет. Что сделать: ") +
                                     transcode + ".");
    limits.minHeight = 64;
    // the sides fit, only the count of 16x16 blocks is over (FFmpeg counts the coded area / 256: 320x192 is 61440 / 256 = 240)
    limits.maxWidth = 8192;
    limits.maxHeight = 8192;
    limits.maxMacroblocks = 239;
    const DecodeSupport blocks = JudgeDecode(Av1StreamInfo("yuv420p", 8), &limits);
    REQUIRE(blocks.block == DecodeBlock::Size);
    CHECK(SourceDecodeText(blocks) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: кадр в файле 320×192 слишком велик для видеокарты NVIDIA GeForce RTX "
                                                        "4090 — она берёт не больше 239 блоков 16×16, а другого декодера AV1 в этой версии программы нет. Что сделать: "
                                                        "перекодируйте ролик другой программой в H.264 или HEVC либо в кадр поменьше."));
    limits.maxMacroblocks = 240;
    CHECK(JudgeDecode(Av1StreamInfo("yuv420p", 8), &limits).Ok());
    // TASK-0076: a size outside the GPU's limits and an odd height known: both said - a smaller frame advised with even sides
    {
        VideoStreamInfo oddSize = Av1StreamInfo("yuv420p", 8);
        oddSize.height = oddSize.codedHeight = 191;
        const QString oddToo = QString::fromUtf8("; к тому же высота его кадра в файле нечётная (320×191), а такой AV1 эта версия программы не декодирует "
                                                 "ни на какой видеокарте");
        NvdecAv1Caps odd = limits;
        odd.maxWidth = 256;  // larger
        const DecodeSupport largerOdd = JudgeDecode(oddSize, &odd);
        REQUIRE(largerOdd.block == DecodeBlock::Size);
        CHECK(SourceDecodeText(largerOdd) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: кадр в файле 320×191 больше, чем декодирует "
                                                               "видеокарта NVIDIA GeForce RTX 4090 (от 64×64 до 256×8192), а другого декодера AV1 в этой "
                                                               "версии программы нет") +
                                                 oddToo +
                                                 QString::fromUtf8(". Что сделать: перекодируйте ролик другой программой в H.264 или HEVC либо в кадр "
                                                                   "поменьше с чётными сторонами."));
        odd.maxWidth = 8192;
        odd.maxMacroblocks = 200;  // the sides fit, the 16x16 blocks do not
        const DecodeSupport blocksOdd = JudgeDecode(oddSize, &odd);
        REQUIRE(blocksOdd.block == DecodeBlock::Size);
        CHECK(SourceDecodeText(blocksOdd).contains(QString::fromUtf8("слишком велик")));
        CHECK(SourceDecodeText(blocksOdd).contains(QString::fromUtf8("нечётная (320×191)")));
        CHECK(SourceDecodeText(blocksOdd).contains(QString::fromUtf8("либо в кадр поменьше с чётными сторонами.")));
        odd.maxMacroblocks = 262144;
        odd.minWidth = 400;  // smaller: the advice to transcode alone, the odd height said
        const DecodeSupport smallerOdd = JudgeDecode(oddSize, &odd);
        REQUIRE(smallerOdd.block == DecodeBlock::Size);
        CHECK(SourceDecodeText(smallerOdd).contains(QString::fromUtf8("меньше, чем декодирует")));
        CHECK(SourceDecodeText(smallerOdd).contains(oddToo + QString::fromUtf8(". Что сделать: перекодируйте ролик в H.264 или HEVC другой программой.")));
        odd.minWidth = 64;
        odd.minHeight = 200;  // 191 below it, 320 above the width's 256: outside the limits
        odd.maxWidth = 256;
        const DecodeSupport mixedOdd = JudgeDecode(oddSize, &odd);
        REQUIRE(mixedOdd.block == DecodeBlock::Size);
        CHECK(SourceDecodeText(mixedOdd).contains(QString::fromUtf8("вне пределов")));
        CHECK(SourceDecodeText(mixedOdd).contains(oddToo + QString::fromUtf8(". Что сделать: ")));
        // a layout the probe did not learn (a verdict of its size from elsewhere): the container's height - not said
        DecodeSupport unknownOdd = largerOdd;
        unknownOdd.pixelFormat = "unknown";
        CHECK_FALSE(SourceDecodeText(unknownOdd).contains(QString::fromUtf8("нечётная")));
        CHECK_FALSE(SourceDecodeText(unknownOdd).contains(QString::fromUtf8("с чётными сторонами")));
    }
    // TASK-0076: no AV1 in NVDEC for a stream whose layout is not known in advance: no depth said (the 8 bits asked about are a default)
    const DecodeSupport unknownNoAv1 = JudgeDecode(Av1StreamInfo("unknown", 8), &noAv1);
    REQUIRE(unknownNoAv1.block == DecodeBlock::NoAv1);
    CHECK(SourceDecodeText(unknownNoAv1) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: видеокарта NVIDIA GeForce GTX 1080 не декодирует AV1, а "
                                                              "другого декодера AV1 в этой версии программы нет. Что сделать: ") +
                                                transcode +
                                                QString::fromUtf8(" или откройте его на компьютере с видеокартой, которая декодирует AV1 (например, RTX 30 и новее)."));
    // frames smaller than the sequence's (a frame size override): VideoDecoder's Resized
    const DecodeSupport resized = RefusedDecode(Av1StreamInfo("yuv420p", 8), DecodeBlock::Resized, "a frame of 160x96, at frame 3");
    CHECK(SourceDecodeText(resized) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть кадры меньше размера, заявленного в файле "
                                                         "(320×192), а такие AV1 эта версия программы не декодирует. Что сделать: ") +
                                           transcode + ".");
    // TASK-0076: no AV1 in NVDEC and an odd height known: said too - no GPU takes it in this build
    {
        VideoStreamInfo noAv1OddInfo = Av1StreamInfo("yuv420p", 8);
        noAv1OddInfo.height = noAv1OddInfo.codedHeight = 191;
        const DecodeSupport noAv1Odd = JudgeDecode(noAv1OddInfo, &noAv1);
        REQUIRE(noAv1Odd.block == DecodeBlock::NoAv1);
        CHECK(SourceDecodeText(noAv1Odd) ==
              QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: видеокарта NVIDIA GeForce GTX 1080 не декодирует AV1 8 бит, а другого "
                                "декодера AV1 в этой версии программы нет; к тому же высота его кадра в файле нечётная (320×191), а такой AV1 эта версия "
                                "программы не декодирует ни на какой видеокарте. Что сделать: ") +
                  transcode +
                  QString::fromUtf8(" или в кадр с чётными сторонами — такой откроет компьютер с видеокартой, которая декодирует AV1 (например, RTX 30 и новее)."));
        CHECK_FALSE(SourceDecodeText(JudgeDecode(Av1StreamInfo("yuv420p", 8), &noAv1)).contains(QString::fromUtf8("нечётная")));  // even: as before
    }
    // TASK-0076: no CUDA, or no NVDEC, and an odd height known: said too - the GPU or the driver mended would not open it, so that advice
    // is not given; the even ones (nc, nn above) as before
    {
        VideoStreamInfo oddKnown = Av1StreamInfo("yuv420p", 8);
        oddKnown.height = oddKnown.codedHeight = 191;
        const QString oddToo = QString::fromUtf8("; к тому же высота его кадра в файле нечётная (320×191), а такой AV1 эта версия программы не декодирует "
                                                 "ни на какой видеокарте");
        const DecodeSupport ncOdd = JudgeDecode(oddKnown, &noCuda);
        REQUIRE(ncOdd.block == DecodeBlock::NoCuda);
        CHECK(SourceDecodeText(ncOdd) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в этой версии программы AV1 декодирует только "
                                                           "видеокарта NVIDIA, а она сейчас недоступна для программы") +
                                             oddToo + QString::fromUtf8(". Что сделать: ") + transcode + QString::fromUtf8("; подробности — в логе."));
        CHECK(SourceDecodeText(ncOdd).contains(QString::fromUtf8("нечётная (320×191)")));
        CHECK_FALSE(SourceDecodeText(ncOdd).contains(QString::fromUtf8("драйвер")));  // no «проверьте … драйвер NVIDIA установлен»
        const DecodeSupport nnOdd = JudgeDecode(oddKnown, &noNvdec);
        REQUIRE(nnOdd.block == DecodeBlock::NoNvdec);
        CHECK(SourceDecodeText(nnOdd) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в драйвере NVIDIA не нашёлся "
                                                           "видеодекодер (NVDEC), а другого декодера AV1 в этой версии программы нет") +
                                             oddToo + QString::fromUtf8(". Что сделать: ") + transcode + ".");
        CHECK(SourceDecodeText(nnOdd).contains(QString::fromUtf8("нечётная (320×191)")));
        CHECK_FALSE(SourceDecodeText(nnOdd).contains(QString::fromUtf8("обновите драйвер")));  // the advice: only to transcode
        // a layout the probe did not learn: the size is the container's - the height not said, the texts as for an even one
        VideoStreamInfo unknownOdd = Av1StreamInfo("unknown", 8);
        unknownOdd.height = unknownOdd.codedHeight = 191;
        CHECK(SourceDecodeText(JudgeDecode(unknownOdd, &noAv1)) == SourceDecodeText(unknownNoAv1));
        for (const NvdecAv1Caps* caps : {&noCuda, &noNvdec}) {
            INFO((caps == &noCuda ? "no CUDA" : "no NVDEC"));
            const QString text = SourceDecodeText(JudgeDecode(unknownOdd, caps));
            CHECK(text == SourceDecodeText(JudgeDecode(Av1StreamInfo("unknown", 8), caps)));
            CHECK_FALSE(text.contains(QString::fromUtf8("нечётная")));
        }
    }
    // TASK-0076: an odd frame height (FFmpeg's NVDEC gives its chroma a row off): of the video, and of a part of it
    VideoStreamInfo oddInfo = Av1StreamInfo("yuv420p", 8);
    oddInfo.height = oddInfo.codedHeight = 191;
    const DecodeSupport odd = JudgeDecode(oddInfo, nullptr);
    REQUIRE(odd.block == DecodeBlock::OddHeight);
    CHECK(SourceDecodeText(odd) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: высота его кадра в файле нечётная (320×191), а такой AV1 "
                                                     "видеокарта в этой версии программы выдаёт со сдвинутым цветом, другого же декодера AV1 нет. Что "
                                                     "сделать: перекодируйте ролик в H.264 или HEVC другой программой или в кадр с чётными сторонами."));
    DecodeSupport oddPart = RefusedDecode(oddInfo, DecodeBlock::OddHeight, "at frame 16");
    oddPart.part = true;
    CHECK(SourceDecodeText(oddPart) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть, где высота кадра в файле нечётная "
                                                         "(320×191), а такой AV1 видеокарта в этой версии программы выдаёт со сдвинутым цветом, другого же "
                                                         "декодера AV1 нет. Что сделать: перекодируйте ролик в H.264 или HEVC другой программой или в кадр с "
                                                         "чётными сторонами."));
    for (const DecodeSupport& o : {odd, oddPart}) {
        for (const char* english : {"odd", "FFmpeg", "chroma", "frames", "refused"}) {
            INFO(english);
            CHECK_FALSE(SourceDecodeText(o).contains(QString::fromUtf8(english)));
        }
    }
    // a layout in words: the GUI's for every refusal and the source row
    CHECK(DecodeLayoutText(8, "420") == QString::fromUtf8("8 бит 4:2:0"));
    CHECK(DecodeLayoutText(10, "444") == QString::fromUtf8("10 бит 4:4:4"));
    CHECK(DecodeLayoutText(12, "422") == QString::fromUtf8("12 бит 4:2:2"));
    CHECK(DecodeLayoutText(10, "other") == QString::fromUtf8("10 бит, монохромный или особый формат"));  // no format said: either
    CHECK(DecodeLayoutText(8, "") == QString::fromUtf8("8 бит, монохромный или особый формат"));
    // TASK-0076: «other» told apart by the pixel format - RGB, one component, else either
    CHECK(DecodeLayoutText(8, "other", "gbrp") == QString::fromUtf8("8 бит RGB"));
    CHECK(DecodeLayoutText(10, "other", "gbrp10le") == QString::fromUtf8("10 бит RGB"));
    CHECK(DecodeLayoutText(10, "other", "gray10le") == QString::fromUtf8("10 бит, монохромный"));
    CHECK(DecodeLayoutText(8, "other", "unknown") == QString::fromUtf8("8 бит, монохромный или особый формат"));
    CHECK(DecodeLayoutText(8, "other", "") == QString::fromUtf8("8 бит, монохромный или особый формат"));
    CHECK(DecodeLayoutText(10, "420", "gray10le") == QString::fromUtf8("10 бит 4:2:0"));  // a chroma known: that
    CHECK(DecodeLayoutText(8, "420", "yuv420p") == QString::fromUtf8("8 бит 4:2:0"));
    CHECK(DecodeLayoutText(8, "other", "pal8") == QString::fromUtf8("8 бит, палитра"));
    CHECK(DecodeLayoutText(8, "other", "yuv411p") == QString::fromUtf8("8 бит 4:1:1"));
    CHECK(DecodeLayoutText(8, "other", "yuv440p") == QString::fromUtf8("8 бит 4:4:0"));
    // TASK-0076: a part of the video in other parameters (a new sequence header): the same reasons, said of that part
    DecodeSupport layoutPart = JudgeDecode(Av1StreamInfo("yuv420p12le", 12, "420"), nullptr);
    REQUIRE(layoutPart.block == DecodeBlock::Layout);
    layoutPart.part = true;
    CHECK(SourceDecodeText(layoutPart) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть, формат которой (12 бит 4:2:0) эта "
                                                            "версия программы не декодирует — AV1 декодирует только видеокарта, и только 8 и 10 бит 4:2:0. "
                                                            "Что сделать: ") +
                                          transcode + ".");
    DecodeSupport grayPart = JudgeDecode(Av1StreamInfo("gray12le", 12, "other"), nullptr);
    REQUIRE(grayPart.block == DecodeBlock::Layout);
    grayPart.part = true;
    CHECK(SourceDecodeText(grayPart) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть, формат которой (12 бит, монохромный) "
                                                          "эта версия программы не декодирует — AV1 декодирует только видеокарта, и только 8 и 10 бит 4:2:0. "
                                                          "Что сделать: ") +
                                        transcode + ".");
    DecodeSupport av1Part = na;
    av1Part.part = true;
    CHECK(SourceDecodeText(av1Part) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть AV1 10 бит, а такой AV1 видеокарта NVIDIA "
                                                         "GeForce GTX 1080 не декодирует, и другого декодера AV1 в этой версии программы нет. Что сделать: ") +
                                       transcode +
                                       QString::fromUtf8(" или откройте его на компьютере с видеокартой, которая декодирует AV1 10 бит (например, RTX 30 и новее)."));
    DecodeSupport smallerPart = smaller;
    smallerPart.part = true;
    CHECK(SourceDecodeText(smallerPart) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть, где кадр в файле 320×192 меньше, чем "
                                                             "декодирует видеокарта NVIDIA GeForce RTX 4090 (от 400×128 до 8192×8192), а другого декодера AV1 в "
                                                             "этой версии программы нет. Что сделать: ") +
                                           transcode + ".");
    DecodeSupport largerPart = larger;
    largerPart.part = true;
    CHECK(SourceDecodeText(largerPart) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть, где кадр в файле 320×192 больше, чем "
                                                            "декодирует видеокарта NVIDIA GeForce RTX 4090 (от 64×64 до 256×4096), а другого декодера AV1 в этой "
                                                            "версии программы нет. Что сделать: перекодируйте ролик другой программой в H.264 или HEVC либо в "
                                                            "кадр поменьше."));
    DecodeSupport mixedPart = mixed;
    mixedPart.part = true;
    CHECK(SourceDecodeText(mixedPart) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть, где кадр в файле 320×192 вне пределов, "
                                                           "которые декодирует видеокарта NVIDIA GeForce RTX 4090 (от 64×200 до 256×4096), а другого декодера "
                                                           "AV1 в этой версии программы нет. Что сделать: ") +
                                         transcode + ".");
    DecodeSupport blocksPart = blocks;
    blocksPart.part = true;
    CHECK(SourceDecodeText(blocksPart) == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть, где кадр в файле 320×192 слишком велик "
                                                            "для видеокарты NVIDIA GeForce RTX 4090 — она берёт не больше 239 блоков 16×16, а другого декодера AV1 "
                                                            "в этой версии программы нет. Что сделать: перекодируйте ролик другой программой в H.264 или HEVC "
                                                            "либо в кадр поменьше."));
    // TASK-0076: a part of an odd height (the decoder's - known): said in the part's words; the advice - a frame with even sides, not
    // another computer alone (the even parts above as before)
    {
        const VideoStreamInfo whole = Av1StreamInfo("yuv420p", 8);
        NvdecAv1Caps narrow = limits;
        narrow.maxWidth = 256;
        DecodeSupport sizePart = JudgeDecode(StreamPartInfo(whole, "yuv420p", 320, 191), &narrow);
        REQUIRE(sizePart.block == DecodeBlock::Size);
        sizePart.part = true;
        const QString sizeText = SourceDecodeText(sizePart);
        INFO(sizeText.toStdString());
        CHECK(sizeText.contains(QString::fromUtf8("в нём есть часть, где кадр в файле 320×191 больше")));
        CHECK(sizeText.contains(QString::fromUtf8("; к тому же высота кадра в этой части нечётная (320×191), а такой AV1 эта версия программы не "
                                                  "декодирует ни на какой видеокарте. ")));
        CHECK(sizeText.contains(QString::fromUtf8("либо в кадр поменьше с чётными сторонами.")));
        CHECK_FALSE(sizeText.contains(QString::fromUtf8("его кадра в файле")));  // the part's words, not the whole video's
        DecodeSupport noAv1Part = JudgeDecode(StreamPartInfo(whole, "yuv420p10le", 320, 191), &noAv1);
        REQUIRE(noAv1Part.block == DecodeBlock::NoAv1);
        noAv1Part.part = true;
        CHECK(SourceDecodeText(noAv1Part) ==
              QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: в нём есть часть AV1 10 бит, а такой AV1 видеокарта NVIDIA GeForce GTX 1080 "
                                "не декодирует, и другого декодера AV1 в этой версии программы нет; к тому же высота кадра в этой части нечётная "
                                "(320×191), а такой AV1 эта версия программы не декодирует ни на какой видеокарте. Что сделать: ") +
                  transcode +
                  QString::fromUtf8(" или в кадр с чётными сторонами — такой откроет компьютер с видеокартой, которая декодирует AV1 10 бит (например, RTX 30 "
                                    "и новее)."));
        CHECK_FALSE(SourceDecodeText(noAv1Part).contains(QString::fromUtf8("откройте его на компьютере")));
    }
    const QString failedText = QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: видеокарта отказалась его декодировать, а другого декодера AV1 в этой версии программы "
                                                 "нет. Что сделать: обновите драйвер NVIDIA и перезапустите программу или ") +
                               transcode + ".";
    CHECK(SourceDecodeText(RefusedDecode(Av1StreamInfo("yuv420p", 8), DecodeBlock::NvdecFailed, "")) == failedText);
    CHECK(SourceDecodeText(RefusedDecode(Av1StreamInfo("yuv420p", 8), DecodeBlock::NvdecFailed, "on the first frame")) == failedText);
    const DecodeSupport start = RefusedDecode(Av1StreamInfo("yuv420p", 8), DecodeBlock::NvdecStartFailed, "on the first frame");
    CHECK(SourceDecodeText(start) == QString::fromUtf8("Видеокарта сейчас не смогла начать декодировать этот AV1 — скорее всего, не хватило её памяти; кадры "
                                                       "загрузятся снова при следующей перемотке или после конца обработки. Что сделать: дождитесь конца "
                                                       "обработки или закройте программы, которые занимают видеокарту."));
    // the core's English details stay in the log; every text says what to do
    for (const DecodeSupport& s : {nc, nn, na, smaller, larger, start}) {
        CHECK(SourceDecodeText(s).contains(QString::fromUtf8("Что сделать: ")));
        for (const char* english : {"nvcuda", "nvcuvid", "could not", "NVDEC on", "AV1 decodes", "refused"}) {
            INFO(english);
            CHECK_FALSE(SourceDecodeText(s).contains(QString::fromUtf8(english)));
        }
    }
    CHECK(SourceDecodeShort() == QString::fromUtf8(" · не декодируется"));
}

TEST_CASE("AppModel opens an AV1 video as any other; without NVDEC AV1 the plan says why and every way to run is off: Process, Ctrl+Return, the stage cards, the preview; no proxy is built",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_source");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);

    AutoProxySetting autoProxy(false);  // no background build decoding on the GPU here
    {
        AppModel model(true);
        model.openVideo(Q(clip));
        REQUIRE(model.hasProject());
        CHECK(model.planError().isEmpty());
        CHECK(model.sourceDecode().Ok());
        CHECK(model.sourceDecode().hardwareOnly);
        CHECK(model.sourceInfo().codec == "av1");
        const ViewportSource* src = model.store().FindSource("source");
        REQUIRE(src);
        CHECK_FALSE(src->undecodable);
        model.store().WaitForCurrent();
        CHECK(model.frameStateOf("source") == FrameState::Ready);
        CHECK_FALSE(model.store().Undecodable("source"));
        TaskQueue queue;
        ProjectPanel panel(model, queue);
        panel.refresh();
        QPushButton* process = ProcessButton(panel);
        REQUIRE(process);
        CHECK(process->isEnabled());
        CHECK(process->text().startsWith(QString::fromUtf8("Обработать · ")));  // what it would run
        CHECK(EncodeStateOf(panel).contains(QString::fromUtf8("обновится")));  // the encode card: the result a run would rewrite
        for (QPushButton* b : RunAloneButtons(panel)) CHECK(b->isEnabled());
        const QLabel* frameLine = panel.findChild<QLabel*>("sourceFrame");
        REQUIRE(frameLine);
        CHECK(frameLine->toolTip().startsWith(StreamTip(model, "декодируется как ")));  // the source decodes: how
        // the GPU loses AV1 between two plans and Ctrl+Return comes before the scheduled plan: processAll makes that plan first.
        // The stand-in comes and goes only while the viewport's loaders are at rest: they read the environment as it changes
        {
            SettleFrames(model, 0, 6);
            std::optional<FakeNvdecEnv> lost;
            lost.emplace("no-av1");
            model.schedulePlan();
            PressCtrlReturn(panel);
            CHECK_FALSE(queue.mainBusy());
            CHECK(model.sourceDecode().block == DecodeBlock::NoAv1);
            queue.stopAll(10000);
            SettleAny(model, 0, 6);
            lost.reset();
        }
    }

    FakeNvdecEnv fake("no-av1");  // a GPU without AV1 in its NVDEC (GTX 10 / 16, RTX 20)
    autoProxy.set(true);  // a proxy would be built for this source - if it could be decoded
    {
        AppModel model(true);
        model.openVideo(Q(clip));
        REQUIRE(model.hasProject());
        const DecodeSupport expected = CheckDecodeSupport(VideoDecoder(clip, VideoDecoder::Probe()).Info());
        REQUIRE(expected.block == DecodeBlock::NoAv1);
        INFO("planError: " << model.planError().toStdString());
        CHECK(model.planError() == SourceDecodeText(expected));
        CHECK(model.planError() == QString::fromUtf8("Видео AV1 не декодируется на этом компьютере: видеокарта DLSSVID_FAKE_NVDEC_AV1 не декодирует AV1 8 бит, а другого декодера "
                                                     "AV1 в этой версии программы нет. Что сделать: перекодируйте ролик в H.264 или HEVC другой программой "
                                                     "или откройте его на компьютере с видеокартой, которая декодирует AV1 (например, RTX 30 и новее)."));
        CHECK(model.sourceDecode().block == DecodeBlock::NoAv1);
        // a stage card says it in one short line - the paragraph stands once, under «Что получится»
        int on = 0;
        for (const auto& st : model.project().stages) {
            if (!st.enabled) continue;
            INFO(st.name);
            ++on;
            CHECK(model.cardState(st.name).state == QString::fromUtf8("не запустить: исходник не декодируется на этом компьютере"));
        }
        CHECK(on >= 1);
        // the preview: refused with a short reason
        TaskQueue queue;
        PreviewRunner runner(model, queue);
        const PreviewRunner::Availability a = runner.availability({PreviewRunner::Kind::Frame, 0});
        CHECK_FALSE(a.ok);
        CHECK(a.text == QString::fromUtf8("Превью недоступно: исходник не декодируется на этом компьютере"));
        ProjectPanel panel(model, queue);
        panel.refresh();
        QPushButton* process = ProcessButton(panel);
        REQUIRE(process);
        CHECK_FALSE(process->isEnabled());
        CHECK(process->text() == QString::fromUtf8("Обработать"));  // no «· N стадий»: nothing can run on this source
        // the «Кодирование» card: no «пересчёт · … обновится» - no run starts; the short line the stage cards have
        CHECK(EncodeStateOf(panel) == SourceRefusedShortText());
        CHECK(SourceRefusedShortText() == QString::fromUtf8("не запустить: исходник не декодируется на этом компьютере"));
        const QLabel* frameLine = panel.findChild<QLabel*>("sourceFrame");
        REQUIRE(frameLine);
        CHECK(frameLine->toolTip() == StreamTip(model, "на этом компьютере не декодируется"));  // not «декодируется как yuv420p»
        PressCtrlReturn(panel);  // the button's shortcut: held as the button is
        CHECK_FALSE(queue.mainBusy());
        // «Запустить отдельно» is off on every card and says why; the run itself refuses too (a press that came before the refresh)
        const std::vector<QPushButton*> runs = RunAloneButtons(panel);
        CHECK(runs.size() >= 4);
        for (QPushButton* b : runs) {
            CHECK_FALSE(b->isEnabled());
            CHECK(b->toolTip() == SourceDecodeText(expected));
        }
        StageCard* upscale = CardOf(panel, "upscale");
        REQUIRE(upscale);
        emit upscale->runRequested("upscale");
        CHECK_FALSE(queue.mainBusy());
        const ViewportSource* src = model.store().FindSource("source");
        REQUIRE(src);  // listed with its size and duration
        CHECK(src->width == 320);
        REQUIRE(src->undecodable);
        CHECK(src->undecodable->block == DecodeBlock::NoAv1);
        REQUIRE(model.store().Undecodable("source"));
        model.store().WaitForCurrent();
        CHECK(model.frameStateOf("source") == FrameState::Missing);
        CHECK(model.store().Stats("source").decodedFrames == 0);
        CHECK_FALSE(model.proxyBuilding());
        model.startProxies();
        CHECK_FALSE(model.proxyBuilding());
        // the plan again (a parameter edited): the same reason
        model.refreshPlan();
        INFO("planError again: " << model.planError().toStdString());
        CHECK(model.planError() == SourceDecodeText(expected));
        queue.stopAll(10000);
    }
}

TEST_CASE("NR preview: the source refused since the preview showed - a current one stays current, a stale one stale; the status says a new one cannot come",
          "[app][preview][gpu][av1]") {
    App();
    const auto d = Dir("preview_refused_clip");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why, 12);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);  // no background build decoding on the GPU here
    PreviewProject m("preview_refused", clip, false);  // upscale off: NR reads the colour from the video
    AppModel& model = *m.model;
    REQUIRE(model.sourceDecode().Ok());
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    Pump([&] { return model.nrPreview().has_value() && !runner.running(); }, 60000);
    REQUIRE(model.nrPreview());
    REQUIRE(runner.staleReason().isEmpty());
    const QString shown = runner.statusText();
    REQUIRE(shown.startsWith(QString::fromUtf8("Показано превью кадра 3")));
    const QString refusedStatus = shown + QString::fromUtf8(" · новое превью недоступно: исходник не декодируется на этом компьютере");
    const QString changedSettings = QString::fromUtf8("настройки изменились");
    // the stand-in comes and goes only while the viewport's loaders are at rest: they read the environment as it changes
    auto rest = [&] { LoadersAtRest(model, 12); };
    const QString staleStatus = QString::fromUtf8("Показано превью для прежних настроек — ") + changedSettings;
    auto cellSaysStale = [&] {
        REQUIRE(model.nrPreview());
        return NrPreviewCellSuffix(*model.nrPreview(), FrameState::Ready, !runner.staleReason().isEmpty()).contains(QString::fromUtf8("устарело"));
    };
    auto paramsOf = [&](const char* stage) {
        for (const auto& st : model.project().stages)
            if (st.name == stage) return st.params;
        return nlohmann::json::object();
    };
    // a new preview asked for while the source is refused: refused; the cursor moved a frame - the status of the preview shown comes back
    // with what it was (stale or not) and that a new one cannot come
    auto startRefusedThenStep = [&](const QString& expected) {
        Pump([&] { return !runner.housekeeping(); }, 10000);  // a clean-up of the cache running would hold the request for after it
        REQUIRE_FALSE(runner.housekeeping());
        CHECK_FALSE(runner.start({PreviewRunner::Kind::Frame, 0}));
        CHECK(runner.statusText() != expected);  // the refusal's own words meanwhile
        model.setTime(model.time() + 1.0 / 24);
        CHECK(runner.statusText() == expected);
        CHECK(runner.statusRole() == "warn");
        model.seekToSourceFrame(3);
    };
    // the GPU loses AV1 while the preview shown is current: it stays current - a new one is what cannot come
    rest();
    {
        FakeNvdecEnv lost("no-av1");
        model.refreshPlan();
        REQUIRE(model.sourceRefusalSaid());
        CHECK(runner.staleReason().isEmpty());
        CHECK(runner.statusText() == refusedStatus);
        CHECK_FALSE(cellSaysStale());
        startRefusedThenStep(refusedStatus);
        // no plan to judge the preview by now: the settings it was made with do. A stage after NR (fg, off in this project) turned on, then
        // its parameter changed: still current
        model.setStageEnabled("fg", true);
        model.refreshPlan();
        CHECK(runner.staleReason().isEmpty());
        CHECK(runner.statusText() == refusedStatus);
        const nlohmann::json fg = paramsOf("fg");
        model.setStageParam("fg", "backend", fg.value("backend", std::string()) == "blend" ? "dlssg" : "blend");
        model.refreshPlan();
        CHECK(runner.staleReason().isEmpty());
        CHECK(runner.statusText() == refusedStatus);
        model.setStageParams("fg", fg);
        model.setStageEnabled("fg", false);
        model.refreshPlan();
        CHECK(runner.staleReason().isEmpty());
        // NR's own setting changed: stale - its reason and that a new one cannot come, the cell says «устарело»
        const nlohmann::json nr = paramsOf("nr");
        QSignalSpy cell(&model, &AppModel::nrPreviewChanged);
        model.setStageParam("nr", "intensity", 1.3);
        model.refreshPlan();
        CHECK(runner.staleReason() == changedSettings);
        CHECK(runner.statusText() == staleStatus + QString::fromUtf8(" · новое превью недоступно: исходник не декодируется на этом компьютере"));
        CHECK(cellSaysStale());
        CHECK(cell.count() >= 1);  // the cell label told
        startRefusedThenStep(staleStatus + QString::fromUtf8(" · новое превью недоступно: исходник не декодируется на этом компьютере"));
        // the value back: current again
        model.setStageParams("nr", nr);
        model.refreshPlan();
        CHECK(runner.staleReason().isEmpty());
        CHECK(runner.statusText() == refusedStatus);
        CHECK_FALSE(cellSaysStale());
        // a stage before NR (depth, on) changed: stale too; back - current
        const nlohmann::json depth = paramsOf("depth");
        REQUIRE(depth.value("backend", std::string()) == "stub");
        model.setStageParam("depth", "backend", "da3");
        model.refreshPlan();
        CHECK(runner.staleReason() == changedSettings);
        model.setStageParams("depth", depth);
        model.refreshPlan();
        CHECK(runner.staleReason().isEmpty());
        // a stage that is off (upscale): its parameters do not make it (a preset applied while it is off); turning it on does
        bool upscaleOn = true;
        for (const auto& st : model.project().stages)
            if (st.name == "upscale") upscaleOn = st.enabled;
        REQUIRE_FALSE(upscaleOn);
        const nlohmann::json upscale = paramsOf("upscale");
        model.setStageParam("upscale", "scale", 1.5);
        model.refreshPlan();
        CHECK(runner.staleReason().isEmpty());
        CHECK(runner.statusText() == refusedStatus);
        model.setStageParams("upscale", upscale);
        model.setStageEnabled("upscale", true);
        model.refreshPlan();
        CHECK(runner.staleReason() == changedSettings);
        model.setStageEnabled("upscale", false);
        model.refreshPlan();
        CHECK(runner.staleReason().isEmpty());
        CHECK(runner.statusText() == refusedStatus);
        rest();
    }
    // the GPU back: the status as the preview showed
    model.refreshPlan();
    REQUIRE_FALSE(model.sourceRefusalSaid());
    CHECK(runner.staleReason().isEmpty());
    CHECK(runner.statusText() == shown);
    // a setting changed (stale), then the GPU loses AV1: it stays stale - the status says its reason and that a new one cannot come,
    // the cell keeps «устарело»
    model.setStageParam("nr", "intensity", 1.3);
    model.refreshPlan();
    REQUIRE(runner.staleReason() == changedSettings);
    REQUIRE(runner.statusText() == staleStatus);
    rest();
    {
        FakeNvdecEnv lost("no-av1");
        model.refreshPlan();
        REQUIRE(model.sourceRefusalSaid());
        CHECK(runner.staleReason() == changedSettings);
        CHECK(runner.statusText() == staleStatus + QString::fromUtf8(" · новое превью недоступно: исходник не декодируется на этом компьютере"));
        CHECK(cellSaysStale());
        startRefusedThenStep(staleStatus + QString::fromUtf8(" · новое превью недоступно: исходник не декодируется на этом компьютере"));
        rest();
    }
    // the GPU back: stale, the plain status of it
    model.refreshPlan();
    REQUIRE_FALSE(model.sourceRefusalSaid());
    CHECK(runner.staleReason() == changedSettings);
    CHECK(runner.statusText() == staleStatus);
    CHECK(cellSaysStale());
    // the control mask imported while the source is refused: the preview was made without it - stale; removed - current again. Last: the
    // import reads the sources again under the stand-in (the video then stays refused for the viewport)
    model.setStageParam("nr", "intensity", 1.0);
    model.refreshPlan();
    REQUIRE(runner.staleReason().isEmpty());
    rest();
    {
        FakeNvdecEnv lost("no-av1");
        model.refreshPlan();
        REQUIRE(model.sourceRefusalSaid());
        REQUIRE(runner.staleReason().isEmpty());
        QSignalSpy done(&model, &AppModel::controlMaskFinished);
        QSignalSpy maskChanged(&model, &AppModel::controlMaskChanged);
        model.importControlMask(MaskPng(m.dir / "mask.png", 320, 192, false));
        REQUIRE((!done.isEmpty() || done.wait(20000)));
        REQUIRE(done.last().at(0).toBool());
        Pump([&] { return !maskChanged.isEmpty(); }, 10000);
        REQUIRE(model.sourceRefusalSaid());
        REQUIRE(model.nrPreview());
        CHECK(runner.staleReason() == changedSettings);
        CHECK(runner.statusText() == staleStatus + QString::fromUtf8(" · новое превью недоступно: исходник не декодируется на этом компьютере"));
        maskChanged.clear();
        REQUIRE(model.removeControlMask());
        Pump([&] { return !maskChanged.isEmpty(); }, 10000);
        REQUIRE(model.nrPreview());
        CHECK(runner.staleReason().isEmpty());
        CHECK(runner.statusText() == refusedStatus);
        rest();
    }
    queue.stopAll(10000);
}

TEST_CASE("NR preview: one computed while NR's setting changed and the source was refused meanwhile is judged by the settings it was asked with",
          "[app][preview][gpu][av1]") {
    App();
    const auto d = Dir("preview_made_clip");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why, 12);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);  // no background build decoding on the GPU here
    PreviewProject m("preview_made", clip);
    AppModel& model = *m.model;
    REQUIRE(model.sourceDecode().Ok());
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    const Manifest sr = Manifest::Load(m.root() / "color_sr");
    runner.setCommandForTests([&](const NrPreviewJob& job) {  // the run's output written at once (no NR here), the run itself held some 2 s
        PassWriter w(job.workDir / "color_nr", Manifest::ForPass(PassKind::ColorNr, sr.width, sr.height, FileFormat::Exr));
        for (int64_t f = job.first; f < job.first + job.frames; ++f) w.WriteFrame(f, MakePassImage(PassKind::ColorNr, sr.width, sr.height));
        w.Finish();
        const nlohmann::json stats = {{"frames", job.warmup + job.frames}, {"frames_written", job.frames}, {"warmup_frames", job.warmup},
                                      {"ms_per_frame_wall", 10.0}, {"control_mask", nullptr}};
        std::ofstream(job.workDir / "nr.json") << nlohmann::json{{"stats", stats}, {"diagnostics", nlohmann::json::object()}}.dump();
        return std::pair<QString, QStringList>{"cmd", {"/c", "ping", "-n", "3", "127.0.0.1"}};
    });
    nlohmann::json nr;
    for (const auto& st : model.project().stages)
        if (st.name == "nr") nr = st.params;
    model.seekToSourceFrame(3);
    REQUIRE(runner.start({PreviewRunner::Kind::Frame, 0}));
    REQUIRE(runner.running());
    // while it runs: NR's setting changed, then the GPU loses AV1 (the stand-in comes while the viewport's loaders are at rest)
    model.setStageParam("nr", "intensity", 1.3);
    LoadersAtRest(model, 12);
    {
        FakeNvdecEnv lost("no-av1");
        model.refreshPlan();
        REQUIRE(model.sourceRefusalSaid());
        Pump([&] { return model.nrPreview().has_value() && !runner.running(); }, 20000);
        REQUIRE(model.nrPreview());
        // made with 1.0, shown while the source is refused (no plan to judge it by): stale by the settings it was asked with
        CHECK(runner.staleReason() == QString::fromUtf8("настройки изменились"));
        CHECK(runner.statusText().startsWith(QString::fromUtf8("Показано превью для прежних настроек")));
        CHECK(runner.statusText().contains(QString::fromUtf8("новое превью недоступно")));
        // the value back: current
        model.setStageParams("nr", nr);
        model.refreshPlan();
        CHECK(runner.staleReason().isEmpty());
        CHECK(runner.statusText().startsWith(QString::fromUtf8("Показано превью кадра 3")));
        LoadersAtRest(model, 12);
    }
    queue.stopAll(10000);
}

TEST_CASE("A stage card's run button of a source the viewport refused, gone since, says the plan's error - not the refusal kept for it",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_card_gone");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    // the viewport's verdict on the file (NVDEC refused its first frame - in a loader or the proxy build): remembered for it
    const DecodeSupport refused = RefusedDecode(VideoDecoder(clip, VideoDecoder::Probe()).Info(), DecodeBlock::NvdecFailed, "on the first frame");
    REQUIRE(FrameStore::RememberRefusedFile(clip, refused));
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    REQUIRE(model.sourceDecode().block == DecodeBlock::NvdecFailed);
    REQUIRE(model.sourceRefusalSaid());
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    std::vector<QPushButton*> runs = RunAloneButtons(panel);
    REQUIRE(runs.size() >= 4);
    for (QPushButton* b : runs) {
        CHECK_FALSE(b->isEnabled());
        CHECK(b->toolTip() == SourceDecodeText(model.sourceDecode()));  // the refusal, as the plan says it
    }
    // the file gone: the plan says «видео не найдено», the viewport's verdict stays (keepViewportVerdict) - the button says the plan's
    std::filesystem::rename(clip, d / "gone.mp4");
    model.refreshPlan();
    REQUIRE(model.planError() == QString::fromUtf8("видео не найдено"));
    REQUIRE_FALSE(model.sourceDecode().Ok());
    REQUIRE_FALSE(model.sourceRefusalSaid());
    panel.refresh();
    runs = RunAloneButtons(panel);
    REQUIRE(runs.size() >= 4);
    for (QPushButton* b : runs) {
        CHECK_FALSE(b->isEnabled());
        CHECK(b->toolTip() == QString::fromUtf8("Не запустить: видео не найдено"));
    }
}

TEST_CASE("AppModel: NVDEC refusing the source's first frame in the viewport becomes the plan's verdict; Process and Ctrl+Return stay off",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_first_frame");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    const DecodeSupport refused = RefusedDecode(VideoDecoder(clip, VideoDecoder::Probe()).Info(), DecodeBlock::NvdecFailed, "on the first frame");
    {
        // as the window sees it: the driver says nothing in advance (the plan passes), the viewport's first frame is refused
        FakeNvdecEnv fake("first-frame");
        AppModel model(true);
        model.openVideo(Q(clip));
        REQUIRE(model.hasProject());
        model.store().WaitForCurrent();
        model.store().Update();
        model.notifyFramesUpdated();  // the viewport's poll
        INFO("planError: " << model.planError().toStdString());
        CHECK(model.sourceDecode().block == DecodeBlock::NvdecFailed);
        CHECK(model.planError() == SourceDecodeText(refused));
    }
    // the same, step by step: a plan made while the GPU still decoded, then the viewport's decoder refused. Another file: the process
    // remembers the one refused above (FrameStore). The stand-in outlives the model: its loaders never read the environment as it changes
    const auto clip2 = d / "clip2.mp4";
    std::filesystem::copy_file(clip, clip2);
    std::optional<FakeNvdecEnv> fake;
    AppModel model(true);
    model.openVideo(Q(clip2));
    model.setForce("upscale", true);  // a mark above NR: the preview plans without it (planNoForce_)
    model.refreshPlan();
    SettleFrames(model, 0, 6);  // the loaders at rest before the stand-in comes
    REQUIRE(model.sourceDecode().Ok());
    REQUIRE(model.planError().isEmpty());
    REQUIRE_FALSE(model.outcome().stages.empty());
    REQUIRE_FALSE(model.previewPlan().stages.empty());
    fake.emplace("first-frame");
    model.store().SetSources(model.store().Sources());  // the decoders open again (a reload of the sources)
    model.store().SetCurrentTime(model.time(), {"source"});
    model.store().WaitForCurrent();
    REQUIRE(model.store().Undecodable("source"));
    CHECK(model.sourceDecode().Ok());  // not yet: the plan has not heard of it
    QSignalSpy planChanged(&model, &AppModel::planChanged);
    model.store().Update();
    model.notifyFramesUpdated();
    INFO("planError: " << model.planError().toStdString());
    CHECK(model.sourceDecode().block == DecodeBlock::NvdecFailed);
    CHECK(model.sourceDecode().why == refused.why);
    CHECK(model.planError() == SourceDecodeText(refused));
    CHECK(model.plan().stages.empty());
    CHECK(model.outcome().stages.empty());        // the run's estimate goes with the plan
    CHECK(model.previewPlan().stages.empty());    // and the preview's plan
    CHECK(planChanged.count() >= 1);
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    QPushButton* process = ProcessButton(panel);
    REQUIRE(process);
    CHECK_FALSE(process->isEnabled());
    CHECK(process->text() == QString::fromUtf8("Обработать"));
    CHECK(panel.findChild<QLabel*>("sourceFrame")->toolTip() == StreamTip(model, "на этом компьютере не декодируется"));
    PressCtrlReturn(panel);
    CHECK_FALSE(queue.mainBusy());
    // a plan made again keeps the verdict: the driver still says nothing, the viewport's refusal stands
    model.refreshPlan();
    CHECK(model.sourceDecode().block == DecodeBlock::NvdecFailed);
    CHECK(model.planError() == SourceDecodeText(refused));
    queue.stopAll(10000);
}

TEST_CASE("AppModel: the viewport's refusal replaces another plan error (an impossible encode): the plan says it, once; the cards and the stage runs go off",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_refused_plan_error");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    const DecodeSupport refused = RefusedDecode(VideoDecoder(clip, VideoDecoder::Probe()).Info(), DecodeBlock::NvdecFailed, "on the first frame");
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    model.openVideo(Q(clip));
    SettleFrames(model, 0, 6);
    model.setEncode("h264_nvenc", {}, OutputFormatRequest{10, "auto"});  // H.264 NVENC is 8-bit only: a plan error
    model.refreshPlan();
    REQUIRE(model.planError().contains("8-bit only"));
    REQUIRE(model.sourceDecode().Ok());
    fake.emplace("first-frame");
    model.store().SetSources(model.store().Sources());
    model.store().SetCurrentTime(model.time(), {"source"});
    model.store().WaitForCurrent();
    REQUIRE(model.store().Undecodable("source"));
    QSignalSpy planChanged(&model, &AppModel::planChanged);
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    const std::vector<QPushButton*> runs = RunAloneButtons(panel);
    REQUIRE(runs.size() >= 4);
    for (QPushButton* b : runs) REQUIRE(b->isEnabled());  // another plan error alone does not hold a stage run
    for (int i = 0; i < 3; ++i) {  // the viewport's poll, again and again
        model.store().Update();
        model.notifyFramesUpdated();
    }
    CHECK(planChanged.count() == 1);  // said once: no plan rebuilt on every frame update
    INFO("planError: " << model.planError().toStdString());
    CHECK(model.sourceDecode().block == DecodeBlock::NvdecFailed);
    CHECK(model.sourceDecode().why == refused.why);
    CHECK(model.planError() == SourceDecodeText(refused));  // the more basic error: no run on this source, whatever the encode
    CHECK(model.plan().stages.empty());
    CHECK(model.outcome().stages.empty());
    int on = 0;
    for (const auto& st : model.project().stages) {
        if (!st.enabled) continue;
        INFO(st.name);
        ++on;
        CHECK(model.cardState(st.name).state == QString::fromUtf8("не запустить: исходник не декодируется на этом компьютере"));
    }
    CHECK(on >= 1);
    panel.refresh();
    for (QPushButton* b : RunAloneButtons(panel)) {  // the verdict holds the stage runs: they would refuse the source at once
        CHECK_FALSE(b->isEnabled());
        CHECK(b->toolTip() == SourceDecodeText(refused));
    }
    // a plan made again (an edit) keeps it
    model.refreshPlan();
    CHECK(model.planError() == SourceDecodeText(refused));
    queue.stopAll(10000);
}

TEST_CASE("AppModel: the viewport's refusal when the plan stops before the source (the video gone): the verdict is kept, said once; the stage runs go off",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_refused_video_gone");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    const auto source = d / "source.mp4";  // moved away below
    std::filesystem::copy_file(clip, source);
    const DecodeSupport refused = RefusedDecode(VideoDecoder(source, VideoDecoder::Probe()).Info(), DecodeBlock::NvdecFailed, "on the first frame");
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    model.openVideo(Q(source));
    SettleFrames(model, 0, 6);
    REQUIRE(model.sourceDecode().Ok());
    fake.emplace("first-frame");
    model.store().SetSources(model.store().Sources());
    model.store().SetCurrentTime(model.time(), {"source"});
    model.store().WaitForCurrent();
    REQUIRE(model.store().Undecodable("source"));
    SettleAny(model, 0, 6);  // no load runs: the refused decoders are closed, the file is free
    std::filesystem::rename(source, d / "moved.mp4");  // the plan stops at «видео не найдено», before it reads the source
    QSignalSpy planChanged(&model, &AppModel::planChanged);
    model.store().Update();
    model.notifyFramesUpdated();
    const int said = static_cast<int>(planChanged.count());
    CHECK(said >= 1);
    for (int i = 0; i < 2; ++i) {  // the viewport's poll again: nothing more
        model.store().Update();
        model.notifyFramesUpdated();
    }
    CHECK(planChanged.count() == said);
    INFO("planError: " << model.planError().toStdString());
    CHECK(model.planError() == QString::fromUtf8("видео не найдено"));
    CHECK(model.sourceDecode().block == DecodeBlock::NvdecFailed);  // kept although the plan never got to the source
    CHECK(model.sourceDecode().why == refused.why);
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    const std::vector<QPushButton*> runs = RunAloneButtons(panel);
    CHECK(runs.size() >= 4);
    for (QPushButton* b : runs) {
        CHECK_FALSE(b->isEnabled());  // off by the verdict kept
        CHECK(b->toolTip() == QString::fromUtf8("Не запустить: видео не найдено"));  // the plan's error said (TASK-0076, review round 33)
    }
    // the plan's error is not the refusal: the cards, the preview and the stage runs say that error, not «не декодируется»
    CHECK_FALSE(model.sourceRefusalSaid());
    int cards = 0;
    for (const auto& st : model.project().stages) {
        if (!st.enabled) continue;
        INFO(st.name);
        ++cards;
        CHECK(model.cardState(st.name).state == QString::fromUtf8("видео не найдено"));
    }
    CHECK(cards >= 1);
    {
        PreviewRunner runner(model, queue);
        CHECK(runner.availability({PreviewRunner::Kind::Frame, 0}).text == QString::fromUtf8("Превью недоступно: видео не найдено"));
    }
    // a plan made again (an edit), the video still gone: the verdict is the plan's own now - not lost to a refresh
    model.setStageEnabled("fg", true);
    model.refreshPlan();
    CHECK(model.planError() == QString::fromUtf8("видео не найдено"));
    CHECK(model.sourceDecode().block == DecodeBlock::NvdecFailed);
    CHECK(model.sourceDecode().why == refused.why);
    panel.refresh();
    for (QPushButton* b : RunAloneButtons(panel)) {
        CHECK_FALSE(b->isEnabled());
        CHECK(b->toolTip() == QString::fromUtf8("Не запустить: видео не найдено"));
    }
    // another file on that path (it does not probe): not the file the viewport refused - no AV1 verdict, the probe's error said
    std::ofstream(source, std::ios::binary) << "not a video";
    model.refreshPlan();
    INFO("planError: " << model.planError().toStdString());
    CHECK_FALSE(model.planError().isEmpty());
    CHECK(model.planError() != QString::fromUtf8("видео не найдено"));
    CHECK_FALSE(model.planError().contains(QString::fromUtf8("Видео AV1")));
    CHECK(model.sourceDecode().Ok());
    panel.refresh();
    for (QPushButton* b : RunAloneButtons(panel)) CHECK_FALSE(b->toolTip().contains(QString::fromUtf8("Видео AV1")));
    queue.stopAll(10000);
}

TEST_CASE("While a task or a preview runs the viewport does not hold NVDEC between frames, after them it does again; neither stops the proxy build",
          "[app][gpu][av1]") {
    App();
    const auto before = PrimaryContextActive();
    if (!before) SKIP("no CUDA driver here");
    // the primary context goes inactive when its last holder closes - checkable only where nothing else holds it (the CUDA runtime keeps
    // it to the process's end): ctest runs each case in a process of its own
    if (*before) SKIP("the primary CUDA context is held by an earlier case in this process: run this case alone");
    const auto d = Dir("av1_hold");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why, 240, 240);  // one keyframe: a proxy is needed - its build runs a while
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(true);  // the background proxy build of the AV1 source starts with the project
    AppModel model(true);
    TaskQueue queue;
    ProjectTasks tasks(model, queue);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    REQUIRE(model.proxyBuilding());
    // nothing runs: the viewport's frames, NVDEC held between them
    SettleFrames(model, 0, 6);
    CHECK(ContextBecomes(true));
    // a preview starts (at once, from an idle queue): NVDEC let go at once; the proxy build goes on - it is not the viewport's NVDEC.
    // The preview runs longer than any wait below (cancelled)
    bool previewOn = false;
    QObject::connect(&queue, &TaskQueue::previewStarted, &queue, [&](int) { previewOn = true; });
    const bool building = model.proxyBuilding();  // right before the preview: the build of a proxy needed runs still
    REQUIRE(building);
    const int preview = queue.enqueue("p", "ping", {"-n", "180", "127.0.0.1"}, {}, TaskQueue::Lane::Preview);
    REQUIRE(preview >= 0);
    REQUIRE(previewOn);
    CHECK(model.proxyBuilding() == building);  // not stopped by the preview
    CHECK(ContextBecomes(false));
    // stopped here, and a proxy it may have finished meanwhile removed: the frames below come from NVDEC, not from a proxy
    model.cancelProxies();
    autoProxy.set(false);
    RemoveProxy(model.project().passesRoot, "source");
    model.reloadSources();
    // while the preview runs, the viewport shows a frame outside those loaded (the shown one alone: no prefetch of an NVDEC-only video
    // without a proxy) and lets NVDEC go after it
    model.setTime(0.3);  // frame 7
    SettleFrames(model, 7, 7);
    CHECK(model.frameStateOf("source") == FrameState::Ready);
    REQUIRE_FALSE(queue.finished(preview));
    CHECK(ContextBecomes(false));
    // the preview ends (its end is asked of the queue on the next turn of the event loop): the viewport holds NVDEC between frames again
    queue.cancel(preview);
    Pump([&] { return queue.finished(preview); }, 20000);
    REQUIRE(queue.finished(preview));
    Pump([] { return false; }, 100);
    model.setTime(0.5);
    SettleFrames(model, 6, 18);
    CHECK(ContextBecomes(true));
    // a task queued (the run, a stage alone; longer than any wait below - cancelled): NVDEC let go at once, and after every frame while
    // it runs
    const int task = queue.enqueue("t", "ping", {"-n", "180", "127.0.0.1"});
    REQUIRE(task >= 0);
    REQUIRE_FALSE(queue.finished(task));
    CHECK(ContextBecomes(false));
    model.setTime(0.8);
    SettleFrames(model, 19, 19);  // the shown frame: while a task runs, an NVDEC-only video without a proxy gets no prefetch
    REQUIRE_FALSE(queue.finished(task));
    CHECK(ContextBecomes(false));
    queue.cancel(task);
    Pump([&] { return queue.finished(task); }, 20000);
    REQUIRE(queue.finished(task));
    Pump([] { return false; }, 100);
    model.reloadSources();  // the frames load again
    SettleFrames(model, 13, 23);
    CHECK(ContextBecomes(true));
    queue.stopAll(10000);
}

TEST_CASE("A stage check holds NVDEC away from the viewport while it runs; one that is cancelled or does not start gives it back; the proxy build goes on",
          "[app][gpu][av1]") {
    App();
    const auto before = PrimaryContextActive();
    if (!before) SKIP("no CUDA driver here");
    if (*before) SKIP("the primary CUDA context is held by an earlier case in this process: run this case alone");
    const auto d = Dir("av1_check_hold");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(true);
    AppModel model(false);  // the GPU's own adapter: a check (DLSS-G here) is offered only there
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    REQUIRE(model.proxyBuilding());
    model.setStageEnabled("fg", true);
    model.setStageParam("fg", "backend", "dlssg");
    model.refreshPlan();
    if (!model.availability("fg").checkable) {
        model.cancelProxies();
        SKIP("DLSS-G cannot be checked here: " << model.availability("fg").text.toStdString());
    }
    // the viewport's decoder holds NVDEC before the check (no event loop runs here: the proxy build's end is not heard meanwhile)
    CHECK(ContextBecomes(true));
    // a check starts (its program a short process of our own: what it says is not the point): the proxy build goes on
    model.setCheckProgramForTests("ping");
    model.checkStage("fg");
    REQUIRE(model.checkRunning());
    CHECK(model.proxyBuilding());
    model.cancelProxies();  // stopped here: the frames below come from NVDEC, not from a proxy it would make
    autoProxy.set(false);
    CHECK(ContextBecomes(false));  // the viewport's decoder let go for the check
    // cancelled (a task came): the viewport holds NVDEC between frames again
    model.cancelCheck();
    REQUIRE_FALSE(model.checkRunning());
    model.setTime(0.5);
    SettleFrames(model, 6, 18);
    CHECK(ContextBecomes(true));
    // a check that ends by itself (its program exits at once: ping refuses the arguments): let go while it ran, given back at its end
    model.setCheckProgramForTests("ping");
    model.checkStage("fg");
    REQUIRE(model.checkRunning());
    Pump([&] { return !model.checkRunning(); }, 30000);
    REQUIRE_FALSE(model.checkRunning());
    model.reloadSources();
    SettleFrames(model, 6, 18);
    CHECK(ContextBecomes(true));
    // a check whose program does not start: let go and given back
    model.setCheckProgramForTests(Q(d / "no_such_dlssvid.exe"));
    model.checkStage("fg");
    Pump([&] { return !model.checkRunning(); }, 30000);
    REQUIRE_FALSE(model.checkRunning());
    model.reloadSources();
    SettleFrames(model, 6, 18);
    CHECK(ContextBecomes(true));
    model.setCheckProgramForTests({});
}

TEST_CASE("The main window's cell says a video cannot be decoded here, and its tooltip says why: refused in advance, on the first frame, or shown by its proxy",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_cell");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    for (const char* fake : {"no-av1", "first-frame"}) {
        INFO(fake);
        FakeNvdecEnv env(fake);
        const DecodeSupport expected =
            std::string(fake) == "no-av1" ? CheckDecodeSupport(VideoDecoder(clip, VideoDecoder::Probe()).Info())
                                          : RefusedDecode(VideoDecoder(clip, VideoDecoder::Probe()).Info(), DecodeBlock::NvdecFailed, "on the first frame");
        MainWindow window(true);  // never shown: the viewport's poll timer still takes the loads and updates the labels
        window.openPath(Q(clip));
        QLabel* cell = nullptr;
        Pump(
            [&] {
                cell = CellLabel(window);
                return cell && cell->text().endsWith(SourceDecodeShort());
            },
            20000);
        REQUIRE(cell);
        INFO("label: " << cell->text().toStdString() << "; tooltip: " << cell->toolTip().toStdString());
        CHECK(cell->text().endsWith(SourceDecodeShort()));
        CHECK_FALSE(cell->text().contains(QString::fromUtf8("нет кадра")));
        CHECK(cell->toolTip().contains("\n" + HumanSourceName("source") + ": " + SourceDecodeText(expected)));
    }
    {
        // NVDEC does not start now (the CUDA device: memory, say): no verdict - the cell says so, the tooltip says what to do
        const auto copy = d / "device.mp4";  // the process remembers the file refused above
        std::filesystem::copy_file(clip, copy);
        FakeNvdecEnv env("device-fails");
        const DecodeSupport expected =
            RefusedDecode(VideoDecoder(copy, VideoDecoder::Probe()).Info(), DecodeBlock::NvdecStartFailed, "the CUDA device could not be created: x");
        MainWindow window(true);
        window.openPath(Q(copy));
        const QString shortText = QString::fromUtf8(" · видеокарта не начала декодировать");
        QLabel* cell = nullptr;
        Pump(
            [&] {
                cell = CellLabel(window);
                return cell && cell->text().endsWith(shortText);
            },
            20000);
        REQUIRE(cell);
        INFO("label: " << cell->text().toStdString() << "; tooltip: " << cell->toolTip().toStdString());
        CHECK(cell->text().endsWith(shortText));
        CHECK(cell->toolTip().contains("\n" + HumanSourceName("source") + ": " + SourceDecodeText(expected)));
        CHECK_FALSE(cell->toolTip().contains(QString::fromUtf8("Видео AV1 не декодируется на этом компьютере")));  // not a verdict
    }
    // a proxy made where NVDEC decodes AV1 (the project's passes next to the video): the frames show, the tooltip says what that means.
    // A copy of its own: the process remembers NVDEC refusing clip.mp4 above (first-frame) - its verdict would stand whatever the stand-in;
    // this one's comes from the stand-in (no AV1 in NVDEC: the probe's)
    const auto proxied = d / "proxied.mp4";
    std::filesystem::copy_file(clip, proxied);
    REQUIRE_FALSE(FrameStore::VideoSource("source", proxied)->undecodable);  // nothing remembered for the copy
    BuildProxy(proxied, d / "proxied_passes", "source");
    REQUIRE(ValidProxy(proxied, d / "proxied_passes", "source"));
    FakeNvdecEnv env("no-av1");
    {
        const auto verdict = FrameStore::VideoSource("source", proxied)->undecodable;  // what the window's store gets for it
        REQUIRE(verdict);
        CHECK(verdict->block == DecodeBlock::NoAv1);
    }
    MainWindow window(true);
    window.openPath(Q(proxied));
    const QString viaProxy =
        "\n" + HumanSourceName("source") + QString::fromUtf8(": показан по прокси перемотки; само видео на этом компьютере не декодируется, обработать его нельзя");
    QLabel* cell = nullptr;
    Pump(
        [&] {
            cell = CellLabel(window);
            return cell && cell->toolTip().contains(viaProxy) && !cell->text().contains(QString::fromUtf8("загрузка"));
        },
        20000);
    REQUIRE(cell);
    INFO("label: " << cell->text().toStdString() << "; tooltip: " << cell->toolTip().toStdString());
    CHECK(cell->toolTip().contains(viaProxy));
    CHECK_FALSE(cell->toolTip().contains(QString::fromUtf8("Видео AV1 не декодируется на этом компьютере:")));  // not the refusal: it shows
    CHECK_FALSE(cell->text().endsWith(SourceDecodeShort()));
}

TEST_CASE("AppModel: NVDEC failing to start although the driver takes the source is no verdict - the plan stands, Process stays on", "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_start_fails");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    FakeNvdecEnv fake("start-fails");  // the driver says yes; NVDEC does not start (out of memory, say)
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    model.store().WaitForCurrent();
    // the window's loads over
    SettleAny(model, 0, 6);
    model.store().Update();
    model.notifyFramesUpdated();  // the viewport's poll
    const auto failed = model.store().StartFailure("source");  // the viewport did meet it ...
    REQUIRE(failed);
    CHECK(failed->block == DecodeBlock::NvdecStartFailed);
    CHECK(model.frameStateOf("source") == FrameState::Missing);
    CHECK_FALSE(model.store().Undecodable("source"));  // ... and it is no verdict
    CHECK(model.sourceDecode().Ok());
    CHECK(model.sourceDecode().verified);
    CHECK(model.planError().isEmpty());
    CHECK_FALSE(model.plan().stages.empty());
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    QPushButton* process = ProcessButton(panel);
    REQUIRE(process);
    CHECK(process->isEnabled());
}

TEST_CASE("The main window's tooltip of an AV1 result not decodable here: the reason, the codec advice while the source decodes; through a proxy, nothing of processing",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_result_cell");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    const auto result = d / "clip_result.mp4";
    std::filesystem::copy_file(clip, result, std::filesystem::copy_options::overwrite_existing);
    const auto passes = d / "passes";
    // a project whose result is shown: of an FFV1 source (decodes everywhere), and of the AV1 source itself
    ClipSpec plain;
    plain.frames = 24;
    plain.width = 48;
    plain.height = 32;
    const auto ffv1 = WriteClip(d / "source_ffv1.mkv", plain);
    auto project = [&](const std::filesystem::path& source, const char* file) {
        Project p = Project::Create(source, passes);
        p.resultVideo = result;
        p.viewport.layers[0].source = "result";
        p.Save(d / file);
        return d / file;
    };
    const auto ofFfv1 = project(ffv1, "ffv1.dlssvid.json");
    const auto ofAv1 = project(clip, "av1.dlssvid.json");
    const QString advice =
        QString::fromUtf8("Результат можно записать заново в H.264 или HEVC: выберите кодек в карточке «Кодирование» и нажмите «Обработать».");
    for (const bool sourceDecodes : {true, false}) {
        INFO((sourceDecodes ? "FFV1 source" : "AV1 source"));
        FakeNvdecEnv env("no-av1");
        const DecodeSupport expected = CheckDecodeSupport(VideoDecoder(result, VideoDecoder::Probe()).Info());
        REQUIRE(expected.block == DecodeBlock::NoAv1);
        MainWindow window(true);
        window.openPath(Q(sourceDecodes ? ofFfv1 : ofAv1));
        const QString reason = "\n" + HumanSourceName("result") + ": " + SourceDecodeText(expected);
        QLabel* cell = nullptr;
        // the labels made at the open come before the plan's verdict on the source: wait for the tooltip the verdict gives (the next update)
        Pump(
            [&] {
                cell = CellLabel(window);
                return cell && cell->toolTip().contains(reason) && cell->text().endsWith(SourceDecodeShort()) &&
                       cell->toolTip().contains(advice) == sourceDecodes;
            },
            20000);
        REQUIRE(cell);
        INFO("label: " << cell->text().toStdString() << "; tooltip: " << cell->toolTip().toStdString());
        CHECK(cell->toolTip().contains(reason));
        CHECK(cell->text().endsWith(SourceDecodeShort()));
        if (sourceDecodes) CHECK(cell->toolTip().contains(reason + "\n" + advice));  // a run can write it again in another codec
        else CHECK_FALSE(cell->toolTip().contains(advice));                          // no run starts on this source: no advice to run one
    }
    // no CUDA or no NVDEC in the driver: no NVENC either - no advice to write the result again in H.264 or HEVC
    for (const char* value : {"no-cuda", "no-nvdec"}) {
        INFO(value);
        FakeNvdecEnv env(value);
        const DecodeSupport expected = CheckDecodeSupport(VideoDecoder(result, VideoDecoder::Probe()).Info());
        REQUIRE(expected.block == (std::string(value) == "no-cuda" ? DecodeBlock::NoCuda : DecodeBlock::NoNvdec));
        MainWindow window(true);
        window.openPath(Q(ofFfv1));
        const QString reason = "\n" + HumanSourceName("result") + ": " + SourceDecodeText(expected);
        QLabel* cell = nullptr;
        Pump(
            [&] {
                cell = CellLabel(window);
                return cell && cell->toolTip().contains(reason) && cell->text().endsWith(SourceDecodeShort());
            },
            20000);
        REQUIRE(cell);
        Pump([] { return false; }, 1500);  // the plan's verdict on the source and the labels after it
        cell = CellLabel(window);
        REQUIRE(cell);
        INFO("label: " << cell->text().toStdString() << "; tooltip: " << cell->toolTip().toStdString());
        CHECK(cell->toolTip().contains(reason));
        CHECK_FALSE(cell->toolTip().contains(advice));
    }
    // a proxy made where NVDEC decodes AV1: the frames show, the tooltip says what that means
    BuildProxy(result, passes, "result");
    REQUIRE(ValidProxy(result, passes, "result"));
    FakeNvdecEnv env("no-av1");
    MainWindow window(true);
    window.openPath(Q(ofFfv1));
    const QString viaProxy = "\n" + HumanSourceName("result") + QString::fromUtf8(": показан по прокси перемотки; само видео на этом компьютере не декодируется");
    QLabel* cell = nullptr;
    Pump(
        [&] {
            cell = CellLabel(window);
            return cell && cell->toolTip().contains(viaProxy) && !cell->text().contains(QString::fromUtf8("загрузка"));
        },
        20000);
    REQUIRE(cell);
    INFO("label: " << cell->text().toStdString() << "; tooltip: " << cell->toolTip().toStdString());
    CHECK(cell->toolTip().contains(viaProxy));
    CHECK_FALSE(cell->toolTip().contains(QString::fromUtf8("обработать его нельзя")));  // the result is not what a run reads
    CHECK_FALSE(cell->toolTip().contains(advice));                                       // it shows: nothing to advise
    CHECK_FALSE(cell->text().endsWith(SourceDecodeShort()));
}

TEST_CASE("AppModel: frames NVDEC could not start for while a task ran come back when the task ends - no reload", "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_retry");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    TaskQueue queue;
    ProjectTasks tasks(model, queue);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    QSignalSpy sources(&model, &AppModel::sourcesChanged);
    // the run holds the GPU's memory - longer than any wait below (a loaded machine: its own end under the stand-in would retry there);
    // cancelled at its end
    const int task = queue.enqueue("t", "ping", {"-n", "180", "127.0.0.1"});
    REQUIRE(task >= 0);
    fake.emplace("start-fails");  // NVDEC does not start meanwhile (out of memory)
    model.setTime(0.5);
    SettleAny(model, 12, 12);  // the shown frame alone is asked for while a task runs (no prefetch of an NVDEC-only video)
    CHECK(model.frameStateOf("source") == FrameState::Missing);
    REQUIRE(model.store().StartFailure("source"));
    CHECK(model.planError().isEmpty());  // no verdict: the plan stands
    // the loaders at rest (no load in flight reads the environment as it changes)
    auto atRest = [&] { LoadersAtRest(model, 24); };
    // the end of the tasks forgets the start failures at once (updateNvdecHold) - still under the stand-in: the frame fails again
    model.setTasksRunning(false);
    CHECK_FALSE(model.store().StartFailure("source"));
    model.setTasksRunning(true);  // the task runs still
    SettleAny(model, 12, 12);
    atRest();
    REQUIRE(model.store().StartFailure("source"));
    fake.reset();  // the memory would be there again - but nothing asks for those frames until the task ends
    Pump([] { return false; }, 300);
    REQUIRE(model.store().StartFailure("source"));  // not before
    REQUIRE_FALSE(queue.finished(task));  // still running: its end comes now
    queue.cancel(task);  // the task's real end (ProjectTasks: syncTasksRunning after taskFinished) brings it back
    Pump([&] { return queue.finished(task); }, 20000);
    REQUIRE(queue.finished(task));
    Pump([&] { return model.store().GetStatus(12, "source") == FrameStore::Status::Ready; }, 20000);  // asked again, loaded
    model.store().Update();
    CHECK(model.frameStateOf("source") == FrameState::Ready);
    Pump([&] { return !model.store().StartFailure("source"); }, 5000);  // cleared by the loader after the load whose frame shows
    CHECK_FALSE(model.store().StartFailure("source"));
    CHECK(sources.count() == 0);  // tried again in place: the sources not set again
    queue.stopAll(10000);
}

TEST_CASE("AppModel: the driver not answering for a CUDA error (query-fails) and the viewport's first frame refused - no verdict, the plan stands",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_query_fails");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    FakeNvdecEnv fake("query-fails");
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleAny(model, 0, 6);
    model.notifyFramesUpdated();  // the viewport's poll
    REQUIRE(model.store().StartFailure("source"));  // the viewport met it ...
    CHECK_FALSE(model.store().Undecodable("source"));  // ... no verdict
    CHECK(model.sourceDecode().Ok());
    CHECK(model.sourceDecode().caps.cudaError);
    CHECK(model.planError().isEmpty());
    CHECK_FALSE(model.plan().stages.empty());
}

TEST_CASE("AppModel: NVDEC refusing a frame after a few decoded ones (later-frame) is the source's verdict - the plan stops", "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_later_frame");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    FakeNvdecEnv fake("later-frame");
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleAny(model, 0, 6);  // the driver takes the stream; the viewport's decoder walks the first frames and NVDEC refuses one after three
    REQUIRE(model.store().Undecodable("source"));
    model.notifyFramesUpdated();
    INFO("planError: " << model.planError().toStdString());
    CHECK(model.sourceDecode().block == DecodeBlock::NvdecFailed);
    CHECK(model.planError() == SourceDecodeText(model.sourceDecode()));
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    QPushButton* process = ProcessButton(panel);
    REQUIRE(process);
    CHECK_FALSE(process->isEnabled());
}

TEST_CASE("AppModel: a new request of frames tries NVDEC again after a start failure - no task, no new frame, no reload needed", "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_request_retry");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    fake.emplace("start-fails");
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleAny(model, 0, 6);  // the window of time 0: every frame refused - and the loaders at rest
    CHECK(model.frameStateOf("source") == FrameState::Missing);
    REQUIRE(model.store().StartFailure("source"));
    QSignalSpy sources(&model, &AppModel::sourcesChanged);
    fake.reset();  // the memory came back
    // the same frames asked for again (a step within frame 0: no new frame - a load of a new one would retry by itself)
    model.setTime(0.001);
    Pump(
        [&] {
            model.store().Update();
            return model.store().GetStatus(0, "source") == FrameStore::Status::Ready;
        },
        20000);
    CHECK(model.frameStateOf("source") == FrameState::Ready);
    Pump([&] { return !model.store().StartFailure("source"); }, 5000);  // cleared by the loader after the load whose frame shows
    CHECK_FALSE(model.store().StartFailure("source"));
    CHECK(sources.count() == 0);  // tried again in place: the sources not set again
}

namespace {
// A main window's menu item by its text, triggered; false: no such item
bool TriggerAction(MainWindow& window, const char* text) {
    for (QAction* a : window.findChildren<QAction*>())
        if (a->text() == QString::fromUtf8(text)) {
            a->trigger();
            return true;
        }
    return false;
}

// Answers every QMessageBox as it shows (a modal dialog runs its own event loop: the timer runs in it) and keeps its title and text
struct BoxAnswerer {
    QTimer timer;
    QMessageBox::StandardButton answer = QMessageBox::Ok;
    QStringList titles, texts;
    BoxAnswerer() {
        timer.setInterval(50);
        QObject::connect(&timer, &QTimer::timeout, [this] {
            for (QWidget* w : QApplication::topLevelWidgets()) {
                auto* box = qobject_cast<QMessageBox*>(w);
                if (!box || !box->isVisible()) continue;
                titles << box->windowTitle();
                texts << box->text();
                if (QAbstractButton* b = box->button(answer)) b->click();
                else if (QAbstractButton* ok = box->button(QMessageBox::Ok)) ok->click();
                else box->reject();
            }
        });
        timer.start();
    }
    void clear() {
        titles.clear();
        texts.clear();
    }
};

// A project of `source` (and `result`) saved in `d` with passes of its own (the proxies of one do not show in another): its file and passes
std::pair<std::filesystem::path, std::filesystem::path> ProxyProject(const std::filesystem::path& d, const std::filesystem::path& source,
                                                                     const std::filesystem::path& result, const std::string& name) {
    const auto passes = d / (name + "_passes");
    Project p = Project::Create(source, passes);
    if (!result.empty()) p.resultVideo = result;
    const auto file = d / (name + ".dlssvid.json");
    p.Save(file);
    return {file, passes};
}
}  // namespace

TEST_CASE("The main window's menu item that builds the scrubbing proxies says in a message box why it builds none: each video not decodable here and without a proxy, with its reason",
          "[app][gpu][av1][proxy]") {
    App();
    const auto d = Dir("av1_proxy_menu");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    const auto result = d / "clip_result.mp4";
    std::filesystem::copy_file(clip, result, std::filesystem::copy_options::overwrite_existing);
    ClipSpec plain;
    plain.frames = 4;
    plain.width = 48;
    plain.height = 32;
    const auto ffv1 = WriteClip(d / "plain.mkv", plain);
    ClipSpec pqSpec = plain;  // TASK-0079; TC-2: an HDR source decodes and processes (into SDR) - the advice is a run, as of SDR
    pqSpec.pixFmt = "yuv420p10le";
    pqSpec.color = RawTags{9, 9, 16, 1, 0};
    const auto pq = WriteClip(d / "pq.mkv", pqSpec);
    const auto [pqSource, pqPasses] = ProxyProject(d, pq, result, "pq_source");
    ClipSpec p3Spec = pqSpec;  // TC-2: a P3 master - its processing waits (ProcessStopOf): the advice is a passthrough in HEVC
    p3Spec.color = RawTags{9, 12, 16, 1, 0};
    const auto [p3Source, p3Passes] = ProxyProject(d, WriteClip(d / "p3.mkv", p3Spec), result, "p3_source");
    ClipSpec dvSpec = plain;  // a Dolby Vision IPT base: nothing writes it - no advice
    DoviConf p5;
    p5.profile = 5;
    dvSpec.hdr.dovi = p5;
    dvSpec.color = RawTags{2, 2, 2, 2, 0};
    const auto [dvSource, dvPasses] = ProxyProject(d, WriteClip(d / "dv5.mkv", dvSpec), result, "dv5_source");
    const auto [both, bothPasses] = ProxyProject(d, clip, result, "both");
    const auto [ffv1Source, ffv1Passes] = ProxyProject(d, ffv1, result, "ffv1_source");
    const auto [plainOnly, plainPasses] = ProxyProject(d, ffv1, {}, "plain");
    // proxies made where NVDEC decodes AV1 (no stand-in yet)
    const auto [sourceProxied, sourceProxiedPasses] = ProxyProject(d, clip, result, "source_proxied");
    BuildProxy(clip, sourceProxiedPasses, "source");
    REQUIRE(ValidProxy(clip, sourceProxiedPasses, "source"));
    const auto [allProxied, allProxiedPasses] = ProxyProject(d, clip, result, "all_proxied");
    BuildProxy(clip, allProxiedPasses, "source");
    BuildProxy(result, allProxiedPasses, "result");
    REQUIRE(ValidProxy(result, allProxiedPasses, "result"));
    BoxAnswerer boxes;
    auto shownAfterBuild = [&](const std::filesystem::path& file) {
        boxes.clear();
        MainWindow window(true);
        window.openPath(Q(file));
        REQUIRE(TriggerAction(window, "Построить прокси для перемотки"));
        return boxes.texts;
    };
    FakeNvdecEnv env("no-av1");
    const DecodeSupport ofSource = CheckDecodeSupport(VideoDecoder(clip, VideoDecoder::Probe()).Info());
    const DecodeSupport ofResult = CheckDecodeSupport(VideoDecoder(result, VideoDecoder::Probe()).Info());
    REQUIRE(ofSource.block == DecodeBlock::NoAv1);
    REQUIRE(ofResult.block == DecodeBlock::NoAv1);
    const QString sourceWhy = HumanSourceName("source") + QString::fromUtf8(": прокси для перемотки не строится.\n") + SourceDecodeText(ofSource);
    const QString resultWhy = HumanSourceName("result") + QString::fromUtf8(": прокси для перемотки не строится.\n") + SourceDecodeText(ofResult);
    const QString advice =
        QString::fromUtf8("\nРезультат можно записать заново в H.264 или HEVC: выберите кодек в карточке «Кодирование» и нажмите «Обработать».");
    CHECK(shownAfterBuild(both) == QStringList{sourceWhy + "\n\n" + resultWhy});  // the source not decodable either: no run to advise
    CHECK(boxes.titles == QStringList{QString::fromUtf8("Прокси для перемотки")});
    CHECK_FALSE(boxes.texts.join("").contains(QString::fromUtf8("Кодирование")));
    CHECK(shownAfterBuild(ffv1Source) == QStringList{resultWhy + advice});  // the result alone: the source decodes - a run can write it again
    CHECK(shownAfterBuild(dvSource) == QStringList{resultWhy});
    CHECK(shownAfterBuild(pqSource) == QStringList{resultWhy + advice});
    CHECK(shownAfterBuild(p3Source) ==
          QStringList{resultWhy + QString::fromUtf8("\nРезультат можно записать заново в HEVC: выберите кодек в карточке «Кодирование», выключите все стадии и "
                                                    "нажмите «Обработать · только кодирование».")});
    CHECK(boxes.texts.join("").contains(QString::fromUtf8("«Кодирование»")));
    CHECK(shownAfterBuild(sourceProxied) == QStringList{resultWhy});  // the source shows by its proxy: nothing to say of it
    CHECK(shownAfterBuild(allProxied).isEmpty());                     // both show by their proxies
    CHECK(shownAfterBuild(plainOnly).isEmpty());                      // a source that decodes: the build starts, no box
}

TEST_CASE("The main window's menu item that removes the scrubbing proxies asks first, naming every video shown only by its proxy here: No keeps them, Yes removes them",
          "[app][gpu][av1][proxy]") {
    App();
    const auto d = Dir("av1_proxy_remove");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    const auto result = d / "clip_result.mp4";
    std::filesystem::copy_file(clip, result, std::filesystem::copy_options::overwrite_existing);
    ClipSpec plain;
    plain.frames = 4;
    plain.width = 48;
    plain.height = 32;
    const auto ffv1 = WriteClip(d / "plain.mkv", plain);
    // proxies made where NVDEC decodes AV1 (no stand-in yet)
    const auto [av1, av1Passes] = ProxyProject(d, clip, {}, "av1");
    BuildProxy(clip, av1Passes, "source");
    const auto [withResult, resultPasses] = ProxyProject(d, ffv1, result, "with_result");
    BuildProxy(ffv1, resultPasses, "source");
    BuildProxy(result, resultPasses, "result");
    const auto [both, bothPasses] = ProxyProject(d, clip, result, "both");
    BuildProxy(clip, bothPasses, "source");
    BuildProxy(result, bothPasses, "result");
    const auto [plainOnly, plainPasses] = ProxyProject(d, ffv1, {}, "plain");
    BuildProxy(ffv1, plainPasses, "source");
    REQUIRE(ValidProxy(clip, av1Passes, "source"));
    REQUIRE(ValidProxy(result, resultPasses, "result"));
    REQUIRE(ValidProxy(result, bothPasses, "result"));
    REQUIRE(ValidProxy(ffv1, plainPasses, "source"));
    BoxAnswerer boxes;
    auto question = [](const QString& names) {
        return names + (names.contains(", ") ? QString::fromUtf8(": на этом компьютере не декодируются и показываются только по прокси, а заново здесь не "
                                                                  "построятся. Удалить прокси?")
                                             : QString::fromUtf8(": на этом компьютере не декодируется и показывается только по прокси, а заново здесь не "
                                                                  "построится. Удалить прокси?"));
    };
    auto remove = [&](const std::filesystem::path& file, QMessageBox::StandardButton answer) {
        boxes.clear();
        boxes.answer = answer;
        MainWindow window(true);
        window.openPath(Q(file));
        REQUIRE(TriggerAction(window, "Удалить прокси для перемотки"));
        return boxes.texts;
    };
    {
        FakeNvdecEnv env("no-av1");
        CHECK(remove(av1, QMessageBox::No) == QStringList{question(HumanSourceName("source"))});
        CHECK(ValidProxy(clip, av1Passes, "source"));  // «Нет»: nothing removed
        CHECK(remove(av1, QMessageBox::Yes).size() == 1);
        CHECK_FALSE(ValidProxy(clip, av1Passes, "source"));  // «Да»: removed
        // the result shown only by its proxy: named; «Нет» keeps both proxies (the source's too)
        CHECK(remove(withResult, QMessageBox::No) == QStringList{question(HumanSourceName("result"))});
        CHECK(ValidProxy(result, resultPasses, "result"));
        CHECK(ValidProxy(ffv1, resultPasses, "source"));
        // both: one question naming both
        CHECK(remove(both, QMessageBox::No) == QStringList{question(HumanSourceName("source") + ", " + HumanSourceName("result"))});
        CHECK(ValidProxy(clip, bothPasses, "source"));
        CHECK(ValidProxy(result, bothPasses, "result"));
        CHECK(remove(both, QMessageBox::Yes).size() == 1);
        CHECK_FALSE(ValidProxy(clip, bothPasses, "source"));
        CHECK_FALSE(ValidProxy(result, bothPasses, "result"));
    }
    // every video decodes here: no question, the proxies go
    CHECK(remove(plainOnly, QMessageBox::No).isEmpty());
    CHECK_FALSE(ValidProxy(ffv1, plainPasses, "source"));
}

TEST_CASE("RecentPreviews: an AV1 project's thumbnail and size line - the source's frame, the AV1 result's frame (regression TASK-0076)",
          "[app][gpu][av1][previews][regression]") {
    App();
    const auto d = Dir("av1_previews");
    RecentPreviews::SetCacheDir(Q(d / "cache"));
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    auto varied = [](const QImage& image) {  // a frame, not a blank: the grey levels spread
        const QImage g = image.convertToFormat(QImage::Format_Grayscale8);
        int lo = 255, hi = 0;
        for (int y = 0; y < g.height(); ++y)
            for (int x = 0; x < g.width(); ++x) {
                const int v = qGray(g.pixel(x, y));
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
        return hi - lo > 16;
    };
    const RecentPreviews::Preview p = RecentPreviews::Make(Q(clip));
    CHECK(p.meta == QString::fromUtf8("320×192 24 fps"));
    REQUIRE_FALSE(p.image.isNull());  // before the task: no software AV1 decoder, no frame
    CHECK(p.image.width() == RecentPreviews::kWidth * RecentPreviews::kScale);
    CHECK(p.image.height() == RecentPreviews::kHeight * RecentPreviews::kScale);
    CHECK(varied(p.image));
    // an FFV1 source with an AV1 result: the result's line and frame
    ClipSpec plain;
    plain.frames = 3;
    plain.width = 48;
    plain.height = 32;
    const auto ffv1 = WriteClip(d / "plain.mkv", plain);
    const auto result = d / "clip_result.mp4";
    std::filesystem::copy_file(clip, result, std::filesystem::copy_options::overwrite_existing);
    const RecentPreviews::Preview both = RecentPreviews::Make(Q(ffv1), Q(result));
    CHECK(both.meta == QString::fromUtf8("48×32 24 fps → 320×192 24 fps"));
    REQUIRE_FALSE(both.image.isNull());
    CHECK(varied(both.image));
    // the start screen's way: a worker makes it, previewReady follows
    RecentPreviews previews;
    QSignalSpy ready(&previews, &RecentPreviews::previewReady);
    RecentPreviews::SetCacheDir(Q(d / "cache_async"));  // not from the disk cache above
    CHECK_FALSE(previews.get(Q(clip)).has_value());
    Pump([&] { return ready.count() > 0; }, 20000);
    REQUIRE(previews.get(Q(clip)).has_value());
    CHECK_FALSE(previews.get(Q(clip))->image.isNull());
}

TEST_CASE("AppModel: a background proxy build NVDEC did not serve says so - not now (a start failure) or not here (a verdict), the reasons whole in the log; no proxy needed says nothing",
          "[app][gpu][av1][proxy]") {
    App();
    const auto d = Dir("av1_proxy_process");
    AutoProxySetting autoProxy(true);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 24;
    spec.gop = 16;  // keyframes 16 frames apart: the proxy process builds one (more than kProxyMaxGop)
    spec.codec = "av1_nvenc";
    std::string why;
    const auto clip = WriteClipIfSupported(d / "clip.mp4", spec, &why);
    if (!clip) SKIP(why);
    const auto result = d / "clip_result.mp4";
    std::filesystem::copy_file(*clip, result, std::filesystem::copy_options::overwrite_existing);
    const auto [file, passes] = ProxyProject(d, *clip, result, "av1");
    const QString names = HumanSourceName("source") + ", " + HumanSourceName("result");
    // two videos: the plural (TASK-0076); the prefixes below stand for either number
    const QString notHere = QString::fromUtf8("Прокси для перемотки не построены (");
    const QString notNow = QString::fromUtf8("Прокси для перемотки сейчас не построены (");
    const QString notHereAny = QString::fromUtf8("Прокси для перемотки не построен");
    const QString notNowAny = QString::fromUtf8("Прокси для перемотки сейчас не построен");
    const QString verdictWords =
        QString::fromUtf8("): видео на этом компьютере не декодируются (подробности в логе) — перекодируйте их в H.264 или HEVC другой программой");
    auto messagesOf = [](const QSignalSpy& spy) {
        QStringList out;
        for (const auto& args : spy) out << args.at(0).toString();
        return out;
    };
    auto linesOf = [](const std::string& log, const std::string& start) {  // the log's lines that begin so (the level and the message)
        std::vector<std::string> out;
        std::istringstream in(log);
        for (std::string line; std::getline(in, line);) {
            if (!line.empty() && line.back() == '\r') line.pop_back();  // spdlog ends a line with CR LF here
            if (line.rfind(start, 0) == 0) out.push_back(line);
        }
        return out;
    };
    {
        // NVDEC does not start in the proxy process (it inherits the stand-in): no verdict - the viewport keeps both videos, the build is asked
        std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
        fake.emplace("start-fails");
        LogCapture capture;
        AppModel model(true);
        QSignalSpy messages(&model, &AppModel::message);
        model.openProject(Q(file));
        REQUIRE(model.hasProject());
        REQUIRE(model.proxyBuilding());
        Pump([&] { return !model.proxyBuilding(); }, 60000);
        REQUIRE_FALSE(model.proxyBuilding());
        const QStringList said = messagesOf(messages);
        INFO(said.join(" | ").toStdString());
        CHECK(said.contains(notNow + names +
                            QString::fromUtf8("): видеокарта не начала декодировать — постройте их позже (Вид → Построить прокси для перемотки)")));
        for (const QString& m : said) CHECK_FALSE(m.startsWith(notHereAny));  // not a verdict
        CHECK_FALSE(ValidProxy(*clip, passes, "source"));
        CHECK_FALSE(ValidProxy(result, passes, "result"));
        SettleAny(model, 0, 6);
        const std::string log = capture.Text();
        INFO(log);
        for (const char* name : {"source", "result"}) {  // the process's reason, whole: the line as it wrote it
            const auto lines = linesOf(log, std::string("warning viewport proxy: ") + name + ": no proxy now, NVDEC did not start (run it again later): ");
            REQUIRE(lines.size() == 1);
            CHECK_THAT(lines[0], Catch::Matchers::EndsWith(kStartFailedWhy));
        }
    }
    {
        // one video (a project without a result), NVDEC not starting for it: the singular
        const auto [single, singlePasses] = ProxyProject(d, *clip, {}, "single");
        std::optional<FakeNvdecEnv> fake;  // outlives the model
        fake.emplace("start-fails");
        AppModel model(true);
        QSignalSpy messages(&model, &AppModel::message);
        model.openProject(Q(single));
        REQUIRE(model.hasProject());
        REQUIRE(model.proxyBuilding());
        Pump([&] { return !model.proxyBuilding(); }, 60000);
        REQUIRE_FALSE(model.proxyBuilding());
        const QStringList said = messagesOf(messages);
        INFO(said.join(" | ").toStdString());
        CHECK(said.contains(QString::fromUtf8("Прокси для перемотки сейчас не построен (") + HumanSourceName("source") +
                            QString::fromUtf8("): видеокарта не начала декодировать — постройте его позже (Вид → Построить прокси для перемотки)")));
        CHECK_FALSE(ValidProxy(*clip, singlePasses, "source"));
        SettleAny(model, 0, 6);
    }
    // a verdict in the proxy process alone (the stand-in set while the viewport rests, after its sources were made): before the build
    // (no-av1: the process asks the driver) and on its first frame (first-frame: the driver says nothing in advance, NVDEC refuses - at once,
    // whatever the load: later-frame refuses only once 3 frames came back before the next packet, which a busy GPU may not give)
    for (const char* value : {"no-av1", "first-frame"}) {
        INFO(value);
        RemoveProxy(passes, "source");
        RemoveProxy(passes, "result");
        autoProxy.set(false);
        std::optional<FakeNvdecEnv> fake;  // outlives the model
        LogCapture capture;
        AppModel model(true);
        QSignalSpy messages(&model, &AppModel::message);
        model.openProject(Q(file));
        REQUIRE(model.hasProject());
        SettleFrames(model, 0, 6);  // the loaders at rest
        fake.emplace(value);
        autoProxy.set(true);
        model.startProxies();
        REQUIRE(model.proxyBuilding());
        Pump([&] { return !model.proxyBuilding(); }, 60000);
        REQUIRE_FALSE(model.proxyBuilding());
        const QStringList said = messagesOf(messages);
        INFO(said.join(" | ").toStdString());
        CHECK(said.contains(notHere + names + verdictWords));
        for (const QString& m : said) CHECK_FALSE(m.startsWith(notNowAny));
        CHECK_FALSE(ValidProxy(*clip, passes, "source"));
        const std::string log = capture.Text();
        INFO(log);
        // no-av1: the process's reason is the driver's answer as this process gets it too
        const std::string noAv1 = CheckDecodeSupport(VideoDecoder(*clip, VideoDecoder::Probe()).Info()).why;
        for (const char* name : {"source", "result"}) {
            const std::string start = std::string("warning viewport proxy: ") + name + ": no proxy, the video cannot be decoded here: ";
            const auto lines = linesOf(log, start);
            REQUIRE(lines.size() == 1);
            if (std::string(value) == "no-av1") CHECK(lines[0] == start + noAv1);
            else CHECK(lines[0] == start + "NVDEC refused this AV1 stream and this build has no software AV1 decoder (on the first frame)");  // whole
        }
        // the process's verdict is the viewport's too: the sources set again say it - the store, the plan - and the background build
        // leaves the videos alone
        const auto ofSource = model.store().Undecodable("source");
        const auto ofResult = model.store().Undecodable("result");
        REQUIRE(ofSource);
        REQUIRE(ofResult);
        if (std::string(value) == "no-av1") {
            // the driver's answer this process gets as well: the sources find it themselves, nothing is remembered for the files
            CHECK(ofSource->block == DecodeBlock::NoAv1);
            CHECK(ofResult->block == DecodeBlock::NoAv1);
        } else {
            // NVDEC refusing the stream in the process (this process's driver takes it): remembered for the files as a loader's refusal is,
            // in the process's words without its wrapper
            const std::string refusedWords = "NVDEC refused this AV1 stream and this build has no software AV1 decoder";
            for (const auto& r : {ofSource, ofResult}) {
                CHECK(r->block == DecodeBlock::NvdecFailed);
                CHECK(r->why == refusedWords + " (the proxy build: on the first frame)");  // the process's words said once
            }
            // remembered for the files - however their paths are written: the test's spelling, not the project's
            REQUIRE(clip->string() != model.project().sourceVideo.string());
            CHECK(FrameStore::VideoSource("source", *clip)->undecodable);
            CHECK(FrameStore::VideoSource("result", result)->undecodable);
        }
        CHECK(model.sourceDecode().block == ofSource->block);
        CHECK(model.planError() == SourceDecodeText(*ofSource));
        model.startProxies();
        CHECK_FALSE(model.proxyBuilding());
        if (std::string(value) == "first-frame") {
            // the files written again: tried again - the result another stream of another size with its time as before, the source only
            // touched (the same bytes, another time); the stand-in gone (the loaders at rest): the proxies are made
            SettleAny(model, 0, 6);
            fake.reset();
            const auto resultTime = std::filesystem::last_write_time(result);
            ClipSpec longer = spec;
            longer.frames = 32;
            const auto other = WriteClipIfSupported(d / "other.mp4", longer, &why);
            REQUIRE(other);
            REQUIRE(std::filesystem::file_size(*other) != std::filesystem::file_size(result));
            std::filesystem::copy_file(*other, result, std::filesystem::copy_options::overwrite_existing);
            std::filesystem::last_write_time(result, resultTime);
            model.reloadSources();  // the sources set again (the GUI does it when a result is written): the background build starts
            CHECK_FALSE(model.store().Undecodable("result"));
            CHECK(model.store().Undecodable("source"));  // the same file still
            REQUIRE(model.proxyBuilding());
            CHECK(model.proxyBuildSources() == QStringList{"result"});
            Pump([&] { return !model.proxyBuilding(); }, 60000);
            REQUIRE_FALSE(model.proxyBuilding());
            CHECK(ValidProxy(result, passes, "result"));
            std::filesystem::last_write_time(*clip, std::filesystem::last_write_time(*clip) + std::chrono::seconds(2));
            model.reloadSources();
            CHECK_FALSE(model.store().Undecodable("source"));
            REQUIRE(model.proxyBuilding());
            CHECK(model.proxyBuildSources() == QStringList{"source"});
            Pump([&] { return !model.proxyBuilding(); }, 60000);
            REQUIRE_FALSE(model.proxyBuilding());
            CHECK(ValidProxy(*clip, passes, "source"));
            CHECK(model.sourceDecode().Ok());
        }
        SettleAny(model, 0, 6);
        fake.reset();
    }
    // both videos decodable here (the files written since the verdicts) and without a proxy: one build makes both - «готовы», one message
    {
        RemoveProxy(passes, "source");
        RemoveProxy(passes, "result");
        AppModel model(true);
        QSignalSpy messages(&model, &AppModel::message);
        model.openProject(Q(file));
        REQUIRE(model.hasProject());
        REQUIRE(model.proxyBuilding());
        Pump([&] { return !model.proxyBuilding(); }, 60000);
        REQUIRE_FALSE(model.proxyBuilding());
        const QStringList said = messagesOf(messages);
        INFO(said.join(" | ").toStdString());
        CHECK(ValidProxy(*clip, passes, "source"));
        CHECK(ValidProxy(result, passes, "result"));
        CHECK(said.contains(QString::fromUtf8("Прокси для перемотки готовы: ") + names));
    }
    // a video that decodes and needs no proxy (keyframes at most 8 frames apart): the process says «source: no proxy needed» - nothing of it
    ClipSpec plain;
    plain.frames = 8;
    plain.width = 48;
    plain.height = 32;
    plain.gop = 4;
    const auto [plainFile, plainPasses] = ProxyProject(d, WriteClip(d / "plain.mkv", plain), {}, "plain");
    AppModel model(true);
    QSignalSpy messages(&model, &AppModel::message);
    model.openProject(Q(plainFile));
    REQUIRE(model.proxyBuilding());  // the GUI asks the proxy process; it decides whether one is needed
    Pump([&] { return !model.proxyBuilding(); }, 60000);
    REQUIRE_FALSE(model.proxyBuilding());
    const QStringList said = messagesOf(messages);
    INFO(said.join(" | ").toStdString());
    for (const QString& m : said) {
        CHECK_FALSE(m.startsWith(notHereAny));
        CHECK_FALSE(m.startsWith(notNowAny));
    }
}

TEST_CASE("AppModel: the viewport's refusal of an AV1 source is no verdict on a file written in its place in another codec - the plan made again runs",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_replaced_in_place");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 24;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto written = WriteClipIfSupported(d / "clip.mkv", spec, &why);  // MKV: FFV1 can take its place under the same name
    if (!written) SKIP(why);
    const std::filesystem::path clip = *written;
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    REQUIRE(model.planError().isEmpty());
    fake.emplace("later-frame");
    model.store().SetSources(model.store().Sources());  // the decoders open again under the stand-in
    model.setTime(20.0 / 24.0);  // a fresh decoder walks from frame 0 (within FrameStore's kWalkLimit) and NVDEC refuses after a few frames
    Pump(
        [&] {
            model.store().Update();
            model.notifyFramesUpdated();
            return model.sourceDecode().block == DecodeBlock::NvdecFailed;
        },
        20000);
    REQUIRE(model.sourceDecode().block == DecodeBlock::NvdecFailed);
    REQUIRE_FALSE(model.planError().isEmpty());
    SettleAny(model, 14, 23);  // the window of frame 20 (6 frames on either side): no load runs, the refused decoder is closed, the file free
    fake.reset();
    // the file written again in its place - FFV1 (a codec with a software decoder), the same name; the sources not set again
    ClipSpec plain;
    plain.width = 320;
    plain.height = 192;
    plain.frames = 24;
    std::filesystem::copy_file(WriteClip(d / "plain.mkv", plain), clip, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(model.store().Undecodable("source"));  // the viewport still holds its refusal of the AV1 stream
    model.refreshPlan();
    INFO("planError: " << model.planError().toStdString());
    CHECK(model.planError().isEmpty());  // not «Видео AV1 не декодируется»: the file is no AV1 any more
    CHECK(model.sourceDecode().Ok());
    CHECK_FALSE(model.sourceDecode().hardwareOnly);
    CHECK(model.sourceInfo().codec == "ffv1");
}

TEST_CASE("AppModel: the viewport's refusal heard after the file was written in its place in another codec - the plan probes it and runs, no AV1 verdict",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_replaced_before_poll");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 24;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto written = WriteClipIfSupported(d / "clip.mkv", spec, &why);  // MKV: FFV1 can take its place under the same name
    if (!written) SKIP(why);
    const std::filesystem::path clip = *written;
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    REQUIRE(model.sourceDecode().Ok());
    fake.emplace("later-frame");
    model.store().SetSources(model.store().Sources());  // the decoders open again under the stand-in
    model.store().SetCurrentTime(20.0 / 24.0, {"source"});
    // the store alone, no event loop until the poll below - the model hears nothing before it: the walk from the keyframe 16 refused after
    // a few frames, the window's loads over (6 frames on either side)
    auto atRest = [&] {
        for (int64_t f = 14; f <= 23; ++f) {
            const FrameStore::Status st = model.store().GetStatus(f, "source");
            if (st == FrameStore::Status::Loading || st == FrameStore::Status::Queued) return false;
        }
        return true;
    };
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
    while (!(model.store().Undecodable("source") && atRest()) && std::chrono::steady_clock::now() < deadline) {
        model.store().Update();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    REQUIRE(model.store().Undecodable("source"));
    REQUIRE(atRest());
    REQUIRE(model.sourceDecode().Ok());  // not heard of yet
    fake.reset();
    // the file written again in its place - FFV1 (a codec with a software decoder), the same name - before the viewport's poll
    ClipSpec plain;
    plain.width = 320;
    plain.height = 192;
    plain.frames = 24;
    std::filesystem::copy_file(WriteClip(d / "plain.mkv", plain), clip, std::filesystem::copy_options::overwrite_existing);
    QSignalSpy planChanged(&model, &AppModel::planChanged);
    model.store().Update();
    model.notifyFramesUpdated();  // the viewport's poll: the refusal heard - the plan probes the file now there
    INFO("planError: " << model.planError().toStdString());
    CHECK(model.sourceInfo().codec == "ffv1");
    CHECK(model.sourceDecode().Ok());  // no AV1 verdict kept for a file that is no AV1
    CHECK(model.planError().isEmpty());
    CHECK(planChanged.count() >= 1);
    // the viewport's polls go on (its refusal stays until the sources are set again): the plan is not made again on each
    const int said = static_cast<int>(planChanged.count());
    for (int i = 0; i < 3; ++i) {
        model.store().Update();
        model.notifyFramesUpdated();
    }
    CHECK(planChanged.count() == said);
}

TEST_CASE("AppModel: a background proxy build's verdict is its videos' - a project opened before the build ends keeps its own", "[app][gpu][av1][proxy]") {
    App();
    const auto d = Dir("av1_proxy_other_project");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 24;
    spec.gop = 16;  // keyframes 16 frames apart: the proxy process builds one
    spec.codec = "av1_nvenc";
    std::string why;
    const auto clip = WriteClipIfSupported(d / "clip.mp4", spec, &why);
    if (!clip) SKIP(why);
    const auto other = d / "other.mp4";  // the second project's video: the same stream, another file
    std::filesystem::copy_file(*clip, other);
    const auto [first, firstPasses] = ProxyProject(d, *clip, {}, "first");
    const auto [second, secondPasses] = ProxyProject(d, other, {}, "second");
    BuildProxy(other, secondPasses, "source");  // the second project shows its video by a proxy: no NVDEC, no build of its own
    REQUIRE(ValidProxy(other, secondPasses, "source"));
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    LogCapture capture;  // from before the model: the sinks are not changed while its loaders log
    AppModel model(true);
    model.openProject(Q(first));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    fake.emplace("first-frame");  // the proxy process: NVDEC refuses the stream's first frame - a verdict, at once
    autoProxy.set(true);
    model.startProxies();
    REQUIRE(model.proxyBuilding());
    const std::filesystem::path firstVideo = model.project().sourceVideo;  // the paths as the projects write them (the refusals are kept per path)
    model.openProject(Q(second));  // before the build ends: the second project's video has its proxy - the first's build goes on
    const std::filesystem::path secondVideo = model.project().sourceVideo;
    REQUIRE(model.hasProject());
    REQUIRE(model.proxyBuilding());
    QSignalSpy sources(&model, &AppModel::sourcesChanged);
    QSignalSpy messages(&model, &AppModel::message);
    Pump([&] { return !model.proxyBuilding(); }, 60000);
    REQUIRE_FALSE(model.proxyBuilding());
    {
        // the open project's videos: no word of the other's build (its proxy is there); that build's reasons in the log
        QStringList said;
        for (const auto& m : messages) said << m[0].toString();
        INFO("messages: " << said.join(" | ").toStdString());
        CHECK_FALSE(said.join(" | ").contains(QString::fromUtf8("Прокси для перемотки не построен")));
        const std::string log = capture.Text();  // (the line is written by the build's finish handler, in Pump)
        INFO(log);
        CHECK(log.find("viewport proxy: source: no proxy, the video cannot be decoded here: ") != std::string::npos);
    }
    CHECK(FrameStore::VideoSource("source", firstVideo)->undecodable);        // the verdict kept for the video it was on
    CHECK_FALSE(FrameStore::VideoSource("source", secondVideo)->undecodable);  // not for the open project's video
    CHECK(sources.count() == 0);  // the open project's sources not set again for another's verdict
    CHECK_FALSE(model.store().Undecodable("source"));
    CHECK(model.sourceDecode().Ok());
    CHECK(model.planError().isEmpty());
    SettleFrames(model, 0, 6);  // the loaders at rest before the stand-in goes
}

TEST_CASE("AppModel: the viewport's refusal is heard once per file as it is - the file written again with the same refusal is heard again",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_heard_again");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 24;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto written = WriteClipIfSupported(d / "clip.mkv", spec, &why);  // MKV: FFV1 can take its place under the same name
    if (!written) SKIP(why);
    const std::filesystem::path clip = *written;
    const auto av1 = d / "av1_copy.mkv";  // the AV1 stream, to write back
    std::filesystem::copy_file(clip, av1);
    ClipSpec plain;
    plain.width = 320;
    plain.height = 192;
    plain.frames = 24;
    const auto ffv1 = WriteClip(d / "plain.mkv", plain);
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    fake.emplace("first-frame");  // NVDEC refuses the viewport's first frame: a verdict the probe did not give
    model.store().SetSources(model.store().Sources());
    model.store().SetCurrentTime(model.time(), {"source"});
    model.store().WaitForCurrent();
    REQUIRE(model.store().Undecodable("source"));
    SettleAny(model, 0, 6);
    fake.reset();
    const DecodeSupport refused = *model.store().Undecodable("source");
    auto poll = [&] {  // the viewport's
        model.store().Update();
        model.notifyFramesUpdated();
    };
    poll();
    REQUIRE(model.planError() == SourceDecodeText(refused));  // heard
    // FFV1 in its place, a plan made again (an edit) runs on it and sets the sources again - deferred: the polls below run without the
    // event loop, the viewport keeps its refusal of the AV1 stream meanwhile; that refusal is the plan's already (it set the sources
    // again for it): the polls make no plan of their own
    std::filesystem::copy_file(ffv1, clip, std::filesystem::copy_options::overwrite_existing);
    model.refreshPlan();
    REQUIRE(model.planError().isEmpty());
    QSignalSpy planChanged(&model, &AppModel::planChanged);
    for (int i = 0; i < 3; ++i) poll();
    CHECK(planChanged.count() == 0);  // not made again on every poll - nor once for a refusal of a file no longer there
    CHECK(model.planError().isEmpty());
    // the AV1 stream written back in its place: the same refusal, another file as it is now - heard again: the plan says it
    std::filesystem::copy_file(av1, clip, std::filesystem::copy_options::overwrite_existing);
    planChanged.clear();
    poll();
    CHECK(planChanged.count() >= 1);
    INFO("planError: " << model.planError().toStdString());
    CHECK(model.planError() == SourceDecodeText(refused));
    CHECK(model.sourceDecode().block == refused.block);
}

TEST_CASE("AppModel: a proxy build that ends with an error after a video's verdict still takes that verdict - remembered and said",
          "[app][gpu][av1][proxy][regression]") {
    App();
    const auto d = Dir("av1_proxy_error_after_verdict");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 24;
    spec.gop = 16;  // a proxy is needed
    spec.codec = "av1_nvenc";
    std::string why;
    const auto clip = WriteClipIfSupported(d / "clip.mp4", spec, &why);
    if (!clip) SKIP(why);
    // the result: no video at all - the proxy process meets it after the source and ends with 1 (BuildMissingProxies goes on after a
    // refusal, not after other errors): the source's verdict line stands in an output that ends in an error
    const auto result = d / "result.mp4";
    std::ofstream(result, std::ios::binary) << "not a video";
    const auto [file, passes] = ProxyProject(d, *clip, result, "error_after");
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    LogCapture capture;  // before the model: the sinks are not changed while its loaders log
    AppModel model(true);
    QSignalSpy messages(&model, &AppModel::message);
    model.openProject(Q(file));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);  // the loaders at rest
    REQUIRE_FALSE(model.store().Undecodable("source"));
    fake.emplace("first-frame");  // the proxy process (it inherits the stand-in): NVDEC refuses the source's first frame - a verdict
    autoProxy.set(true);
    model.startProxies();
    REQUIRE(model.proxyBuilding());
    autoProxy.set(false);  // this build alone: the sources set again after it start none (its verdict is what is checked)
    Pump([&] { return !model.proxyBuilding(); }, 60000);
    REQUIRE_FALSE(model.proxyBuilding());
    QStringList said;
    for (const auto& m : messages) said << m[0].toString();
    INFO("messages: " << said.join(" | ").toStdString());
    const std::string log = capture.Text();
    INFO(log);
    auto count = [&](const std::string& what) {
        size_t n = 0;
        for (size_t at = log.find(what); at != std::string::npos; at = log.find(what, at + 1)) ++n;
        return n;
    };
    REQUIRE(count("viewport proxy: dlssvid proxy failed (1)") == 1);  // the process did end with the error - this one build
    CHECK(count("viewport proxy: building ") == 1);                   // no other build after it
    // its verdict on the source read all the same: remembered as the proxy build's, the sources set again say it, and said once
    const auto refused = model.store().Undecodable("source");
    REQUIRE(refused);
    CHECK(refused->block == DecodeBlock::NvdecFailed);
    CHECK_THAT(refused->why, Catch::Matchers::EndsWith("(the proxy build: on the first frame)"));
    CHECK(said.contains(QString::fromUtf8("Прокси для перемотки не построен (") + HumanSourceName("source") + QString::fromUtf8("): видео на этом компьютере не декодируется (подробности в логе) — перекодируйте его в H.264 или HEVC другой программой")));  // one video: the singular
    SettleAny(model, 0, 6);
    fake.reset();
}

TEST_CASE("AppModel: a background proxy build that made one video's proxy and refused the other's says both in one message - the ready one first",
          "[app][gpu][av1][proxy]") {
    App();
    const auto d = Dir("av1_proxy_one_message");
    AutoProxySetting autoProxy(true);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    // the source: 8-bit 4:2:0, then a 12-bit part the proxy build meets (refused there); the result: 8-bit throughout (its proxy made);
    // keyframes 16 frames apart - proxies are needed
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 32;
    spec.gop = 16;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto a = WriteClipIfSupported(d / "a.ivf", spec, &why);
    if (!a) SKIP(why);
    spec.frames = 16;
    const auto b = WriteClipIfSupported(d / "b.ivf", spec, &why);
    REQUIRE(b);
    const auto parts = ConcatIvf(*a, *b, d / "parts.ivf", TwelveBitTemporalUnit);
    const auto result = d / "result.ivf";
    std::filesystem::copy_file(*a, result);
    const auto [file, passes] = ProxyProject(d, parts, result, "mixed");
    LogCapture capture;  // before the model: the sinks are not changed while its loaders log
    AppModel model(true);
    QSignalSpy messages(&model, &AppModel::message);
    model.openProject(Q(file));
    REQUIRE(model.hasProject());
    REQUIRE(model.proxyBuilding());
    Pump([&] { return !model.proxyBuilding(); }, 60000);
    REQUIRE_FALSE(model.proxyBuilding());
    QStringList all, said;  // all the model said; those of the proxy build
    for (const auto& m : messages) all << m[0].toString();
    for (const QString& m : all)
        if (m.startsWith(QString::fromUtf8("Прокси для перемотки"))) said << m;
    INFO("messages: " << all.join(" | ").toStdString());
    REQUIRE(ValidProxy(result, passes, "result"));
    REQUIRE(model.store().Undecodable("source"));
    // one message: the status bar shows the last one only - «готов» would be replaced by the refusal in the same moment
    REQUIRE(said.size() == 1);
    // one video each: the singular
    CHECK(said[0] == QString::fromUtf8("Прокси для перемотки готов: ") + HumanSourceName("result") + ". " + QString::fromUtf8("Прокси для перемотки не построен (") + HumanSourceName("source") + QString::fromUtf8("): видео на этом компьютере не декодируется (подробности в логе) — перекодируйте его в H.264 или HEVC другой программой"));
    // «готов» in the log too (the status bar's line goes in 5 s): once, of the result alone
    const std::string log = capture.Text();
    INFO(log);
    std::vector<std::string> readyLines;
    std::istringstream lines(log);
    for (std::string line; std::getline(lines, line);) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.rfind("info viewport proxy ready: ", 0) == 0) readyLines.push_back(line);
    }
    REQUIRE(readyLines.size() == 1);
    CHECK(readyLines[0] == "info viewport proxy ready: " + HumanSourceName("result").toStdString());
}

TEST_CASE("AppModel: a background proxy build that met a part of the stream the GPU does not take (12-bit) remembers that part's verdict - the layout, not a refusal of NVDEC",
          "[app][gpu][av1][proxy][regression]") {
    App();
    const auto d = Dir("av1_proxy_part");
    AutoProxySetting autoProxy(true);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    // 8-bit 4:2:0, then a part whose sequence headers say 12-bit: the viewport shows the first part, the proxy build meets the second;
    // keyframes 16 frames apart - a proxy is needed
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 32;
    spec.gop = 16;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto a = WriteClipIfSupported(d / "a.ivf", spec, &why);
    if (!a) SKIP(why);
    spec.frames = 16;
    const auto b = WriteClipIfSupported(d / "b.ivf", spec, &why);
    REQUIRE(b);
    const auto parts = ConcatIvf(*a, *b, d / "parts.ivf", TwelveBitTemporalUnit);
    const auto [file, passes] = ProxyProject(d, parts, {}, "parts");
    AppModel model(true);
    QSignalSpy messages(&model, &AppModel::message);
    model.openProject(Q(file));
    REQUIRE(model.hasProject());
    REQUIRE(model.sourceDecode().Ok());  // the probe sees the first part
    REQUIRE(model.proxyBuilding());
    Pump([&] { return !model.proxyBuilding(); }, 60000);
    REQUIRE_FALSE(model.proxyBuilding());
    const auto refused = model.store().Undecodable("source");
    REQUIRE(refused);
    INFO("why: " << refused->why);
    CHECK(refused->block == DecodeBlock::Layout);  // the part's own block, as the decoder judged it
    CHECK_THAT(refused->why, Catch::Matchers::StartsWith("the proxy build: AV1 12-bit 4:2:0 (yuv420p12le) cannot be decoded here"));
    CHECK_THAT(refused->why, Catch::Matchers::EndsWith("on a part of the stream in other parameters (yuv420p12le 320x192))"));
    CHECK(model.sourceDecode().block == DecodeBlock::Layout);
    const QString text = model.planError();
    INFO("planError: " << text.toStdString());
    CHECK(text == SourceDecodeText(*refused));
    CHECK(text.contains(QString::fromUtf8("12 бит")));
    CHECK_FALSE(text.contains(QString::fromUtf8("обновите драйвер")));  // not «the GPU refused it»
    CHECK(model.sourceDecode().part);
    CHECK(text.contains(QString::fromUtf8("в нём есть часть, формат которой (12 бит 4:2:0)")));
    {
        TaskQueue queue;
        ProjectPanel panel(model, queue);
        panel.refresh();
        const QLabel* row = panel.findChild<QLabel*>("sourceFrame");
        REQUIRE(row);
        CHECK(row->toolTip() == QString::fromUtf8("Поток: 8 бит 4:2:0, в части — 12 бит 4:2:0; на этом компьютере не декодируется"));
    }
    const auto again = FrameStore::VideoSource("source", parts);  // remembered for the file
    REQUIRE(again);
    REQUIRE(again->undecodable);
    CHECK(again->undecodable->block == DecodeBlock::Layout);
    SettleAny(model, 0, 6);
}

TEST_CASE("AppModel asks NVDEC again for frames it could not start for on a jump or a step and for other sources shown - not on a pan or a zoom",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_retry_when");
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    ClipSpec plain;
    plain.frames = 24;
    plain.width = 320;
    plain.height = 192;
    const auto ffv1 = WriteClip(d / "result.mkv", plain);
    Project p = Project::Create(clip, d / "passes");
    p.resultVideo = ffv1;
    p.Save(d / "proj.dlssvid.json");
    LogCapture capture;
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    fake.emplace("start-fails");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.hasProject());
    SettleAny(model, 0, 6);
    REQUIRE(model.store().StartFailure("source"));
    auto tries = [&] {  // the loads of the source NVDEC did not start for, so far
        const std::string log = capture.Text();
        size_t n = 0;
        for (size_t at = log.find("'source': NVDEC did not start now"); at != std::string::npos; at = log.find("'source': NVDEC did not start now", at + 1)) ++n;
        return n;
    };
    // a pan, a zoom, an inspector edit (no new time, the same sources): not asked again
    size_t before = tries();
    for (int i = 0; i < 3; ++i) model.notifyStateChanged(false);
    SettleAny(model, 0, 6);
    CHECK(tries() == before);
    CHECK(model.store().StartFailure("source"));
    // a step (a new time within the same frame: no new frame to load): asked again
    before = tries();
    model.setTime(0.001);
    SettleAny(model, 0, 6);
    CHECK(tries() > before);
    // other sources shown (the result alone, same time): the start failures forgotten - the source's frames are asked for when shown again
    REQUIRE(model.store().StartFailure("source"));
    model.setSingleSource("result");
    CHECK_FALSE(model.store().StartFailure("source"));
    Pump(  // the result's frame on the GPU: its loads over (the source's frames are not asked for while it is not shown)
        [&] {
            model.store().Update();
            return model.store().GetStatus(0, "result") == FrameStore::Status::Ready;
        },
        20000);
    CHECK(model.store().GetStatus(0, "result") == FrameStore::Status::Ready);
    fake.reset();
}

TEST_CASE("The main window's tooltip of an AV1 result not decodable here while the source file is missing: the reason, no advice to process it again",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_result_no_source");
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    const auto result = d / "clip_result.mp4";
    std::filesystem::copy_file(clip, result, std::filesystem::copy_options::overwrite_existing);
    ClipSpec plain;
    plain.frames = 4;
    plain.width = 48;
    plain.height = 32;
    const auto source = WriteClip(d / "source.mkv", plain);
    Project p = Project::Create(source, d / "passes");
    p.resultVideo = result;
    p.viewport.layers[0].source = "result";
    p.Save(d / "proj.dlssvid.json");
    std::filesystem::remove(source);  // the source gone: no run can write the result again
    FakeNvdecEnv env("no-av1");
    const DecodeSupport expected = CheckDecodeSupport(VideoDecoder(result, VideoDecoder::Probe()).Info());
    REQUIRE(expected.block == DecodeBlock::NoAv1);
    const QString advice =
        QString::fromUtf8("Результат можно записать заново в H.264 или HEVC: выберите кодек в карточке «Кодирование» и нажмите «Обработать».");
    MainWindow window(true);
    window.openPath(Q(d / "proj.dlssvid.json"));
    const QString reason = "\n" + HumanSourceName("result") + ": " + SourceDecodeText(expected);
    QLabel* cell = nullptr;
    Pump(
        [&] {
            cell = CellLabel(window);
            return cell && cell->toolTip().contains(reason);
        },
        20000);
    REQUIRE(cell);
    Pump([] { return false; }, 1500);  // the plan (it stops: no video) and the labels after it
    cell = CellLabel(window);
    REQUIRE(cell);
    INFO("label: " << cell->text().toStdString() << "; tooltip: " << cell->toolTip().toStdString());
    CHECK(cell->toolTip().contains(reason));
    CHECK_FALSE(cell->toolTip().contains(advice));
}

TEST_CASE("ProjectPanel's source row of a stream whose layout the probe did not learn: known at the first frame; then the layout NVDEC refused, named",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_unknown_layout_row");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 16;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto a = WriteClipIfSupported(d / "a.ivf", spec, &why);
    if (!a) SKIP(why);
    // no sequence header before frame 160: the probe meets none (TestClips: the stream of the decoder's test of the same)
    const auto plain = RepeatIvf(*a, 13, d / "unknown.ivf", [](int i, const std::string& u) { return i < 160 ? WithoutSequenceHeaders(u) : u; });
    const auto twelve =
        RepeatIvf(*a, 13, d / "unknown12.ivf", [](int i, const std::string& u) { return i < 160 ? WithoutSequenceHeaders(u) : TwelveBitTemporalUnit(u); });
    {
        AppModel model(true);
        model.openVideo(Q(plain));
        REQUIRE(model.hasProject());
        REQUIRE(model.sourceInfo().pixelFormat == "unknown");
        REQUIRE(model.sourceDecode().Ok());
        TaskQueue queue;
        ProjectPanel panel(model, queue);
        panel.refresh();
        const QLabel* row = panel.findChild<QLabel*>("sourceFrame");
        REQUIRE(row);
        CHECK(row->toolTip() == QString::fromUtf8("Поток: формат заранее неизвестен (его узнаёт декодер на первом кадре)"));  // not the defaults
        INFO("row: " << row->text().toStdString());
        CHECK(row->text().endsWith(QString::fromUtf8(" · AV1, формат заранее неизвестен")));
        CHECK_FALSE(row->text().contains(QString::fromUtf8("8 бит 4:2:0")));
        SettleAny(model, 0, 6);
    }
    {
        // no AV1 in NVDEC here (no-av1): no decoder starts - nothing learns the layout at a first frame
        FakeNvdecEnv fake("no-av1");  // (a source refused so is never loaded: no loader reads the stand-in)
        AppModel model(true);
        model.openVideo(Q(plain));
        REQUIRE(model.hasProject());
        REQUIRE(model.sourceInfo().pixelFormat == "unknown");
        REQUIRE(model.sourceDecode().block == DecodeBlock::NoAv1);
        REQUIRE_FALSE(model.sourceDecode().part);
        TaskQueue queue;
        ProjectPanel panel(model, queue);
        panel.refresh();
        const QLabel* row = panel.findChild<QLabel*>("sourceFrame");
        REQUIRE(row);
        CHECK(row->toolTip() == QString::fromUtf8("Поток: формат заранее неизвестен; на этом компьютере не декодируется"));
        CHECK(row->text().endsWith(QString::fromUtf8(" · AV1, формат заранее неизвестен")));
    }
    AppModel model(true);
    model.openVideo(Q(twelve));
    REQUIRE(model.hasProject());
    REQUIRE(model.sourceInfo().pixelFormat == "unknown");
    model.setTime(170.0 / 24.0);  // the keyframe 168 has the (12-bit) sequence header: NVDEC meets the layout there
    Pump(
        [&] {
            model.store().Update();
            model.notifyFramesUpdated();
            return model.sourceDecode().block == DecodeBlock::Layout;
        },
        20000);
    REQUIRE(model.sourceDecode().block == DecodeBlock::Layout);
    CHECK_FALSE(model.sourceDecode().part);  // the stream's own layout, learned late - not a part in other parameters
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    const QLabel* row = panel.findChild<QLabel*>("sourceFrame");
    REQUIRE(row);
    CHECK(row->toolTip() == QString::fromUtf8("Поток: 12 бит 4:2:0; на этом компьютере не декодируется"));
    INFO("row: " << row->text().toStdString());
    CHECK(row->text().endsWith(QString::fromUtf8(" · AV1 12 бит 4:2:0")));  // the layout the refusal learned
    CHECK_FALSE(row->text().contains(QString::fromUtf8("неизвестен")));
    SettleAny(model, 164, 176);
}

TEST_CASE("A task queued while the background proxy build runs leaves the build alone - a proxy is no NVDEC decoder of the viewport", "[app][proxy]") {
    App();
    const auto d = Dir("proxy_task_queued");
    AutoProxySetting autoProxy(true);
    ClipSpec spec;
    spec.frames = 240;
    spec.width = 320;
    spec.height = 192;
    spec.gop = 240;  // one keyframe: a proxy is needed
    const auto clip = WriteClip(d / "clip.mkv", spec);
    Project::Create(clip, d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    TaskQueue queue;
    ProjectTasks tasks(model, queue);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.hasProject());
    REQUIRE(model.proxyBuilding());
    QSignalSpy queued(&queue, &TaskQueue::taskQueued);
    const int task = queue.enqueue("t", "ping", {"-n", "30", "127.0.0.1"});  // a run of the project (Main lane), as «Запустить отдельно»
    REQUIRE(task >= 0);
    REQUIRE(queued.count() == 1);
    CHECK(model.proxyBuilding());  // right after taskQueued
    Pump([] { return false; }, 50);
    CHECK(model.proxyBuilding());
    queue.cancel(task);
    Pump([&] { return queue.finished(task); }, 20000);
    model.cancelProxies();
    CHECK_FALSE(model.proxyBuilding());
}

TEST_CASE("AppModel playing does not ask NVDEC again on each tick for a video it could not start for - the frames played are asked for anyway",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_play_no_retry");
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    ClipSpec plain;
    plain.frames = 24;
    plain.width = 320;
    plain.height = 192;
    const auto ffv1 = WriteClip(d / "result.mkv", plain);
    Project p = Project::Create(clip, d / "passes");
    p.resultVideo = ffv1;
    p.viewport.mode = ViewMode::Grid;  // the result first: the base of the playback (it decodes), the AV1 source beside it
    p.viewport.gridSources = {"result", "source", "result", "source"};
    p.Save(d / "proj.dlssvid.json");
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    fake.emplace("start-fails");
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.hasProject());
    SettleAny(model, 0, 6);
    REQUIRE(model.store().StartFailure("source"));
    int64_t now = 0;
    model.setPlaybackClock([&] { return now; });
    model.setPlaying(true);
    int advanced = 0;
    double last = model.time();
    for (int i = 0; i < 400 && advanced < 6; ++i) {
        now += 20'000'000;
        model.playbackTick();
        if (model.time() > last + 1e-9) {  // a tick that showed the next frame: its new time asks for frames - not the failures again
            ++advanced;
            last = model.time();
            CHECK(model.store().StartFailure("source"));
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));  // the loaders at work: the next frames come or fail
    }
    model.setPlaying(false);
    CHECK(advanced >= 3);
    const int64_t at = static_cast<int64_t>(std::llround(model.time() * 24.0));  // the window of the frame shown (6 frames on either side)
    SettleAny(model, std::max<int64_t>(0, at - 6), std::min<int64_t>(23, at + 6));
    fake.reset();
}

TEST_CASE("ProjectPanel's source row of a video refused for the frame size of a part: the part's frame named", "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_part_size_row");  // its own clip: the verdict remembered for the process is for this file alone
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    // a part 384x224 where the GPU takes at most 320x192 (as a proxy build or a loader would have judged it), remembered for the file
    const VideoStreamInfo probe = VideoDecoder(clip, VideoDecoder::Probe()).Info();
    NvdecAv1Caps limits;
    limits.checked = true;
    limits.cuda = true;
    limits.supported = true;
    limits.gpu = "Test GPU";
    limits.minWidth = 16;
    limits.minHeight = 16;
    limits.maxWidth = 320;
    limits.maxHeight = 192;
    limits.maxMacroblocks = 1u << 20;
    DecodeSupport verdict = JudgeDecode(StreamPartInfo(probe, probe.pixelFormat, 384, 224), &limits);
    REQUIRE(verdict.block == DecodeBlock::Size);
    verdict.part = true;
    REQUIRE(FrameStore::RememberRefusedFile(clip, verdict));
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    REQUIRE(model.sourceDecode().block == DecodeBlock::Size);
    REQUIRE(model.sourceDecode().part);
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    const QLabel* row = panel.findChild<QLabel*>("sourceFrame");
    REQUIRE(row);
    CHECK(row->toolTip() == QString::fromUtf8("Поток: 8 бит 4:2:0, в части — кадр в файле 384×224; на этом компьютере не декодируется"));
    CHECK(model.planError() == SourceDecodeText(verdict));
    CHECK(model.planError().contains(QString::fromUtf8("в нём есть часть, где кадр в файле 384×224")));
}

TEST_CASE("ProjectPanel's source row of a video refused for its layout says the refused layout, and of a part of another layout and size says both",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_layout_row");  // its own clips: the verdicts remembered for the process are for these files alone
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    const auto other = d / "other.mp4";
    std::filesystem::copy_file(clip, other);
    const VideoStreamInfo probe = VideoDecoder(clip, VideoDecoder::Probe()).Info();
    NvdecAv1Caps caps;
    caps.checked = true;
    caps.cuda = true;
    caps.supported = true;
    caps.gpu = "Test GPU";
    caps.minWidth = 16;
    caps.minHeight = 16;
    caps.maxWidth = 320;
    caps.maxHeight = 192;
    caps.maxMacroblocks = 1u << 20;
    // the stream's own layout refused (10-bit grey, as a loader would judge a layout learned on its frame) - no gray AV1 clip can be
    // written here (av1_nvenc writes 4:2:0 only): the verdict remembered for the file stands for it
    DecodeSupport gray = JudgeDecode(StreamPartInfo(probe, "gray10le", 0, 0), &caps);
    REQUIRE(gray.block == DecodeBlock::Layout);
    REQUIRE_FALSE(gray.part);
    REQUIRE(FrameStore::RememberRefusedFile(clip, gray));
    {
        AppModel model(true);
        model.openVideo(Q(clip));
        REQUIRE(model.hasProject());
        REQUIRE(model.sourceDecode().block == DecodeBlock::Layout);
        TaskQueue queue;
        ProjectPanel panel(model, queue);
        panel.refresh();
        const QLabel* row = panel.findChild<QLabel*>("sourceFrame");
        REQUIRE(row);
        INFO("row: " << row->text().toStdString());
        CHECK(row->text().endsWith(QString::fromUtf8(" · AV1 10 бит, монохромный")));
        CHECK_FALSE(row->text().contains(QString::fromUtf8("8 бит 4:2:0")));  // not the layout the probe has
        CHECK(row->toolTip() == QString::fromUtf8("Поток: 10 бит, монохромный; на этом компьютере не декодируется"));
    }
    // a part in another layout and of another size, refused for its frame: both said
    DecodeSupport part = JudgeDecode(StreamPartInfo(probe, "yuv420p10le", 384, 224), &caps);
    REQUIRE(part.block == DecodeBlock::Size);
    part.part = true;
    REQUIRE(FrameStore::RememberRefusedFile(other, part));
    AppModel model(true);
    model.openVideo(Q(other));
    REQUIRE(model.hasProject());
    REQUIRE(model.sourceDecode().part);
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    const QLabel* row = panel.findChild<QLabel*>("sourceFrame");
    REQUIRE(row);
    CHECK(row->toolTip() == QString::fromUtf8("Поток: 8 бит 4:2:0, в части — 10 бит 4:2:0, кадр в файле 384×224; на этом компьютере не декодируется"));
    INFO("row: " << row->text().toStdString());
    CHECK(row->text().endsWith(QString::fromUtf8(" · AV1 8 бит 4:2:0")));  // the stream's own layout: a part is said in the tooltip
}

TEST_CASE("AppModel: an AV1 video refused in the viewport, then another AV1 written on its path - no old verdict, the sources loaded again",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_replaced_by_av1");
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    ClipSpec spec;  // another AV1 video: another frame count
    spec.width = 320;
    spec.height = 192;
    spec.frames = 16;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    const auto other = WriteClipIfSupported(d / "other.mp4", spec, &why);
    REQUIRE(other);
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    fake.emplace("first-frame");  // NVDEC refuses the viewport's first frame: a verdict the probe did not give
    model.store().SetSources(model.store().Sources());
    model.store().SetCurrentTime(model.time(), {"source"});
    model.store().WaitForCurrent();
    REQUIRE(model.store().Undecodable("source"));
    SettleAny(model, 0, 6);
    fake.reset();
    model.store().Update();
    model.notifyFramesUpdated();
    REQUIRE_FALSE(model.planError().isEmpty());  // heard
    // another AV1 video on that path (NVDEC decodes it): not the file refused
    std::filesystem::copy_file(*other, clip, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(model.store().SourceChanged("source"));
    model.refreshPlan();
    INFO("planError: " << model.planError().toStdString());
    CHECK(model.planError().isEmpty());
    CHECK(model.sourceDecode().Ok());
    // the sources loaded again (deferred): the new file judged on its own
    Pump([&] { return !model.store().Undecodable("source"); }, 10000);
    CHECK_FALSE(model.store().Undecodable("source"));
    CHECK_FALSE(model.store().SourceChanged("source"));
    CHECK(model.sourceInfo().frames == 16);
    SettleFrames(model, 0, 6);
}

namespace {
// An MP4 'free' box appended: the file grows - another size, another time - and stays a valid MP4 (a file still being written)
void GrowMp4(const std::filesystem::path& file) {
    std::ofstream grow(file, std::ios::binary | std::ios::app);
    grow << std::string("\0\0\0\x10" "free", 8) << std::string(8, '\0');
}
}  // namespace

TEST_CASE("AppModel: a source still being written after the viewport refused it is set again once, not on every plan or poll; one without a verdict is not",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_growing");
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    const auto plain = d / "plain.mp4";  // the same stream in a file of its own: no verdict on it
    std::filesystem::copy_file(clip, plain);
    auto poll = [](AppModel& m) {  // the viewport's
        m.store().Update();
        m.notifyFramesUpdated();
    };
    {
        FakeNvdecEnv fake("first-frame");  // NVDEC refuses every first frame, for the whole case (outlives the model)
        AppModel model(true);
        model.openVideo(Q(clip));
        REQUIRE(model.hasProject());
        Pump(
            [&] {
                poll(model);
                return !model.planError().isEmpty();
            },
            20000);
        REQUIRE(model.store().Undecodable("source"));
        const DecodeSupport refused = *model.store().Undecodable("source");
        REQUIRE(model.planError() == SourceDecodeText(refused));  // heard
        SettleAny(model, 0, 6);
        QSignalSpy sources(&model, &AppModel::sourcesChanged);
        QSignalSpy planChanged(&model, &AppModel::planChanged);
        for (int i = 0; i < 3; ++i) {
            INFO("the file grown " << i + 1 << " times");
            GrowMp4(clip);
            REQUIRE(model.store().SourceChanged("source"));
            model.refreshPlan();  // an edit's plan, on the file there now
            if (i == 0) Pump([&] { return sources.count() > 0; }, 10000);  // the sources set again (deferred)
            else Pump([] { return false; }, 300);                          // nothing set again: a chance for it anyway
            CHECK(sources.count() == 1);
            if (i == 0) {
                // set again: NVDEC refuses the file as it is now as well - the same refusal, heard once, a plan with it
                Pump(
                    [&] {
                        poll(model);
                        return model.store().Undecodable("source").has_value();
                    },
                    20000);
                REQUIRE(model.store().Undecodable("source"));
                CHECK(model.store().Undecodable("source")->why == refused.why);
                SettleAny(model, 0, 6);
                poll(model);
                CHECK(model.planError() == SourceDecodeText(refused));
            } else {
                // not set again (once per refusal of a file still being written): the viewport keeps its verdict on the file as it loaded it,
                // the plan probes the file there now - it runs; the refusal is not said of the grown file
                REQUIRE(model.store().Undecodable("source"));
                CHECK(model.store().Undecodable("source")->why == refused.why);
                CHECK(model.store().SourceChanged("source"));
                CHECK(model.planError().isEmpty());
                CHECK(model.sourceDecode().Ok());
                poll(model);
            }
            const auto plans = planChanged.count();
            for (int k = 0; k < 3; ++k) poll(model);
            CHECK(planChanged.count() == plans);  // no plan made again on every poll
        }
        CHECK(sources.count() == 1);  // once for that refusal of the file being written, not once per change
    }
    {
        // the same stream without a verdict, grown: its sources stay (the viewport decodes the file; nothing to judge again)
        AppModel model(true);
        model.openVideo(Q(plain));
        REQUIRE(model.hasProject());
        SettleFrames(model, 0, 6);
        REQUIRE_FALSE(model.store().Undecodable("source"));
        QSignalSpy sources(&model, &AppModel::sourcesChanged);
        GrowMp4(plain);
        REQUIRE(model.store().SourceChanged("source"));
        model.refreshPlan();
        Pump([] { return false; }, 300);
        for (int k = 0; k < 3; ++k) poll(model);
        CHECK(sources.count() == 0);
        CHECK(model.planError().isEmpty());
        CHECK_FALSE(model.store().Undecodable("source"));
        CHECK(model.store().GetStatus(0, "source") == FrameStore::Status::Ready);
    }
}

TEST_CASE("AppModel: a file written over an AV1 video the viewport refused - a broken copy, FFV1 - gets its sources set again: no old verdict in the store",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_written_over");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 24;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto av1 = WriteClipIfSupported(d / "av1.mkv", spec, &why);  // MKV: FFV1 can take its place under the same name
    if (!av1) SKIP(why);
    ClipSpec plainSpec;
    plainSpec.width = 320;
    plainSpec.height = 192;
    plainSpec.frames = 24;
    const auto ffv1 = WriteClip(d / "plain.mkv", plainSpec);
    const auto broken = d / "broken.mkv";
    std::ofstream(broken, std::ios::binary) << "not a video";
    struct Over {
        const char* what;
        std::filesystem::path file;
    };
    for (const Over& over : {Over{"a broken copy", broken}, Over{"FFV1", ffv1}}) {
        INFO(over.what);
        const auto clip = d / (std::string("clip_") + (over.file == ffv1 ? "ffv1" : "broken") + ".mkv");  // a path of its own each
        std::filesystem::copy_file(*av1, clip, std::filesystem::copy_options::overwrite_existing);
        std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
        AppModel model(true);
        model.openVideo(Q(clip));
        REQUIRE(model.hasProject());
        SettleFrames(model, 0, 6);
        fake.emplace("first-frame");  // NVDEC refuses the viewport's first frame: a verdict the probe did not give
        model.store().SetSources(model.store().Sources());
        model.store().SetCurrentTime(model.time(), {"source"});
        model.store().WaitForCurrent();
        REQUIRE(model.store().Undecodable("source"));
        SettleAny(model, 0, 6);
        fake.reset();
        model.store().Update();
        model.notifyFramesUpdated();
        REQUIRE_FALSE(model.planError().isEmpty());  // heard
        QSignalSpy sources(&model, &AppModel::sourcesChanged);
        std::filesystem::copy_file(over.file, clip, std::filesystem::copy_options::overwrite_existing);
        REQUIRE(model.store().SourceChanged("source"));
        model.refreshPlan();
        INFO("planError: " << model.planError().toStdString());
        CHECK_FALSE(model.planError().contains(QString::fromUtf8("Видео AV1")));
        // the sources set again (deferred), whatever the probe said of the file: the store judges the file there now
        Pump([&] { return sources.count() > 0; }, 10000);
        CHECK(sources.count() == 1);
        CHECK_FALSE(model.store().Undecodable("source"));
        if (over.file == ffv1) {
            CHECK(model.planError().isEmpty());
            CHECK(model.sourceInfo().codec == "ffv1");
            SettleFrames(model, 0, 6);
            CHECK(model.store().GetStatus(0, "source") == FrameStore::Status::Ready);
        } else {
            CHECK_FALSE(model.planError().isEmpty());  // the probe's error: no video there
        }
    }
}

TEST_CASE("A task queued while the background proxy build of an AV1 video runs leaves the build alone - its NVDEC is no decoder of the viewport",
          "[app][gpu][av1][proxy]") {
    App();
    const auto d = Dir("av1_proxy_task_queued");
    AutoProxySetting autoProxy(true);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why, 240, 240);  // one keyframe: a proxy is needed
    if (clip.empty()) SKIP(why);
    Project::Create(clip, d / "passes").Save(d / "proj.dlssvid.json");
    AppModel model(true);
    TaskQueue queue;
    ProjectTasks tasks(model, queue);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.hasProject());
    REQUIRE(model.proxyBuilding());
    QSignalSpy queued(&queue, &TaskQueue::taskQueued);
    const int task = queue.enqueue("t", "ping", {"-n", "30", "127.0.0.1"});  // a run of the project (Main lane), as «Запустить отдельно»
    REQUIRE(task >= 0);
    REQUIRE(queued.count() == 1);
    CHECK(model.proxyBuilding());  // right after taskQueued: the viewport let its NVDEC go, the build goes on
    Pump([] { return false; }, 50);
    CHECK(model.proxyBuilding());
    queue.cancel(task);
    Pump([&] { return queue.finished(task); }, 20000);
    model.cancelProxies();
    CHECK_FALSE(model.proxyBuilding());
}

namespace {
// ProjectPanel's source row (its text and tooltip) for a project of `video`
std::pair<QString, QString> SourceRowOf(const std::filesystem::path& video) {
    AppModel model(true);
    model.openVideo(Q(video));
    REQUIRE(model.hasProject());
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    const QLabel* row = panel.findChild<QLabel*>("sourceFrame");
    REQUIRE(row);
    return {row->text(), row->toolTip()};
}
}  // namespace

TEST_CASE("ProjectPanel's source row of a part refused for an odd frame height names the part's stored frame; with a layout the probe did not learn, no layout for the part",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_part_odd_row");  // its own files: the verdicts remembered for the process are for these alone
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    // a part of 320x191 after the probe's 320x192 (VideoDecoder::ReceiveFrame's refusal: the probe's layout, the part's size)
    const VideoStreamInfo probe = VideoDecoder(clip, VideoDecoder::Probe()).Info();
    DecodeSupport odd = RefusedDecode(StreamPartInfo(probe, "", 320, 191), DecodeBlock::OddHeight, "at frame 16");
    odd.part = true;
    REQUIRE(FrameStore::RememberRefusedFile(clip, odd));
    {
        AppModel model(true);
        model.openVideo(Q(clip));
        REQUIRE(model.hasProject());
        REQUIRE(model.sourceDecode().block == DecodeBlock::OddHeight);
        REQUIRE(model.sourceDecode().part);
        CHECK(model.planError() == SourceDecodeText(odd));
        CHECK(model.planError().contains(QString::fromUtf8("в нём есть часть, где высота кадра в файле нечётная (320×191)")));
    }
    const auto [text, tip] = SourceRowOf(clip);
    CHECK(tip == QString::fromUtf8("Поток: 8 бит 4:2:0, в части — кадр в файле 320×191; на этом компьютере не декодируется"));
    INFO("row: " << text.toStdString());
    CHECK(text.endsWith(QString::fromUtf8(" · AV1 8 бит 4:2:0")));
    // a stream whose layout the probe did not learn (no sequence header before frame 160): the part is named by its frame alone - the
    // probe's defaults (8 bits 4:2:0) are no layout of it
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 16;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    const auto a = WriteClipIfSupported(d / "a.ivf", spec, &why);
    REQUIRE(a);
    const auto unknownOdd = RepeatIvf(*a, 13, d / "unknown_odd.ivf", [](int i, const std::string& u) { return i < 160 ? WithoutSequenceHeaders(u) : u; });
    const auto unknownSize = d / "unknown_size.ivf";
    std::filesystem::copy_file(unknownOdd, unknownSize);
    const VideoStreamInfo unknownProbe = VideoDecoder(unknownOdd, VideoDecoder::Probe()).Info();
    REQUIRE(unknownProbe.pixelFormat == "unknown");
    // an odd height met at the first frame, as ReceiveFrame says it of a stream whose layout the probe did not learn: the stream's own
    // height (the probe's size is the container's), no part
    const DecodeSupport oddUnknown = RefusedDecode(StreamPartInfo(unknownProbe, "", 320, 191), DecodeBlock::OddHeight, "on the first frame");
    REQUIRE_FALSE(oddUnknown.part);
    REQUIRE(FrameStore::RememberRefusedFile(unknownOdd, oddUnknown));
    // a part refused for its frame size with the layout learned there (VideoDecoder::CheckDecode's: yuv420p)
    NvdecAv1Caps limits;
    limits.checked = true;
    limits.cuda = true;
    limits.supported = true;
    limits.gpu = "Test GPU";
    limits.minWidth = 16;
    limits.minHeight = 16;
    limits.maxWidth = 320;
    limits.maxHeight = 192;
    limits.maxMacroblocks = 1u << 20;
    DecodeSupport sizeLearned = JudgeDecode(StreamPartInfo(unknownProbe, "yuv420p", 384, 224), &limits);
    REQUIRE(sizeLearned.block == DecodeBlock::Size);
    REQUIRE(sizeLearned.pixelFormat == "yuv420p");
    sizeLearned.part = true;
    REQUIRE(FrameStore::RememberRefusedFile(unknownSize, sizeLearned));
    const QString unknownWords = QString::fromUtf8("Поток: формат заранее неизвестен (его узнаёт декодер на первом кадре)");
    for (const auto& [file, part] : {std::pair{unknownOdd, ""}, std::pair{unknownSize, ", в части — кадр в файле 384×224"}}) {
        INFO(file.filename().string());
        const auto [rowText, rowTip] = SourceRowOf(file);
        CHECK(rowTip == unknownWords + QString::fromUtf8(part) + QString::fromUtf8("; на этом компьютере не декодируется"));
        INFO("row: " << rowText.toStdString());
        CHECK(rowText.endsWith(QString::fromUtf8(" · AV1, формат заранее неизвестен")));
        CHECK_FALSE(rowText.contains(QString::fromUtf8("8 бит 4:2:0")));
        CHECK_FALSE(rowTip.contains(QString::fromUtf8("8 бит 4:2:0")));
    }
}

TEST_CASE("RecentPreviews: NVDEC not starting now leaves a preview without a frame to be made again (forgetRetries); a refusal of the video is no retry",
          "[app][gpu][av1][previews][regression]") {
    App();
    const auto d = Dir("av1_previews_retry");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    const auto refused = d / "refused.mp4";  // the same stream in a file of its own: its own key and cache file
    std::filesystem::copy_file(clip, refused);
    // made at once: NVDEC not started (the CUDA device not created, the decoder not started) - no frame, the line as any, a retry
    for (const char* value : {"device-fails", "start-fails"}) {
        INFO(value);
        RecentPreviews::SetCacheDir(Q(d / (std::string("cache_") + value)));
        FakeNvdecEnv fake(value);
        const RecentPreviews::Preview p = RecentPreviews::Make(Q(clip));
        CHECK(p.image.isNull());
        CHECK(p.retry);
        CHECK(p.meta == QString::fromUtf8("320×192 24 fps"));
        CHECK_FALSE(std::filesystem::exists(std::filesystem::path(RecentPreviews::CacheFile(Q(clip), {}).toStdWString())));  // nothing cached
    }
    {
        // the GPU has no AV1 decoder: a verdict - nothing to make again
        RecentPreviews::SetCacheDir(Q(d / "cache_no_av1"));
        FakeNvdecEnv fake("no-av1");
        const RecentPreviews::Preview p = RecentPreviews::Make(Q(clip));
        CHECK(p.image.isNull());
        CHECK_FALSE(p.retry);
    }
    // the start page's way: a worker, previewReady - once, no loop of makes
    RecentPreviews::SetCacheDir(Q(d / "cache_async"));
    RecentPreviews previews;
    QSignalSpy ready(&previews, &RecentPreviews::previewReady);
    {
        FakeNvdecEnv fake("start-fails");  // until the worker's preview is delivered (the worker reads it)
        CHECK_FALSE(previews.get(Q(clip)).has_value());
        Pump([&] { return ready.count() > 0; }, 20000);
        REQUIRE(ready.count() == 1);
    }
    const auto empty = previews.get(Q(clip));
    REQUIRE(empty);
    CHECK(empty->image.isNull());
    CHECK(empty->retry);
    Pump([] { return false; }, 300);
    CHECK(ready.count() == 1);  // not made again by itself
    // NVDEC would start now - without forgetRetries the preview made is kept (no new make)
    const auto kept = previews.get(Q(clip));
    REQUIRE(kept);
    CHECK(kept->image.isNull());
    Pump([] { return false; }, 300);
    CHECK(ready.count() == 1);
    // forgetRetries (the start page shown again): made again, now with its frame
    previews.forgetRetries();
    CHECK_FALSE(previews.get(Q(clip)).has_value());
    Pump([&] { return ready.count() > 1; }, 20000);
    REQUIRE(ready.count() == 2);
    const auto made = previews.get(Q(clip));
    REQUIRE(made);
    CHECK_FALSE(made->image.isNull());
    CHECK_FALSE(made->retry);
    previews.forgetRetries();  // a preview with its frame is no retry: kept
    CHECK(previews.get(Q(clip)).has_value());
    // a refusal (no AV1 decoder here): no frame, no retry - forgetRetries keeps it too
    {
        FakeNvdecEnv fake("no-av1");
        CHECK_FALSE(previews.get(Q(refused)).has_value());
        Pump([&] { return ready.count() > 2; }, 20000);
        REQUIRE(ready.count() == 3);
    }
    const auto verdict = previews.get(Q(refused));
    REQUIRE(verdict);
    CHECK(verdict->image.isNull());
    CHECK_FALSE(verdict->retry);
    previews.forgetRetries();
    CHECK(previews.get(Q(refused)).has_value());
    Pump([] { return false; }, 300);
    CHECK(ready.count() == 3);
}

TEST_CASE("StartPage shown again makes again a recent AV1 card's preview NVDEC did not start for: the frame then shown",
          "[app][gpu][av1][start][previews][regression]") {
    App();
    const auto d = Dir("av1_start_retry");
    RecentPreviews::SetCacheDir(Q(d / "cache"));
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AppModel model(true);
    model.clearRecents();
    dlssvid::StartPage page(model);  // qualified: <windows.h> has a GDI StartPage()
    auto* previews = page.findChild<RecentPreviews*>();
    REQUIRE(previews);
    QSignalSpy ready(previews, &RecentPreviews::previewReady);
    {
        FakeNvdecEnv fake("start-fails");  // until the worker's preview is delivered (the worker reads it)
        model.addRecent(Q(clip));          // the page refreshes: its card asks for the preview
        REQUIRE(page.cardTitles().size() == 1);
        Pump([&] { return ready.count() > 0; }, 20000);
        REQUIRE(ready.count() == 1);
    }
    CHECK_FALSE(page.cardHasPreview(0));  // NVDEC did not start: no frame
    Pump([] { return false; }, 300);
    CHECK(ready.count() == 1);  // not made again by itself
    // the page shown again (NVDEC starts now): the preview made again, its frame on the card
    page.refresh();
    Pump([&] { return ready.count() > 1 && page.cardHasPreview(0); }, 20000);
    CHECK(ready.count() == 2);
    CHECK(page.cardHasPreview(0));
    model.clearRecents();
}

TEST_CASE("AppModel: a refused AV1, a good one written over it, then the same refusal again and another good one - each good file gets its sources set again",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_refused_good_twice");
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);  // 24 frames
    if (clip.empty()) SKIP(why);
    const auto good1 = Av1AppClip(d / "good1.mp4", &why, 16);  // other AV1 videos (other sizes of file): what NVDEC decodes
    const auto good2 = Av1AppClip(d / "good2.mp4", &why, 20);
    REQUIRE_FALSE(good1.empty());
    REQUIRE_FALSE(good2.empty());
    auto poll = [](AppModel& m) {  // the viewport's
        m.store().Update();
        m.notifyFramesUpdated();
    };
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    // the viewport's loaders refuse the file at its first frame (the stand-in, set only while they start): a verdict
    auto refuseNow = [&] {
        fake.emplace("first-frame");
        model.store().SetSources(model.store().Sources());
        model.store().SetCurrentTime(model.time(), {"source"});
        model.store().WaitForCurrent();
        REQUIRE(model.store().Undecodable("source"));
        SettleAny(model, 0, 6);
        fake.reset();
        poll(model);
        return *model.store().Undecodable("source");
    };
    const DecodeSupport first = refuseNow();
    REQUIRE(model.planError() == SourceDecodeText(first));  // heard
    QSignalSpy sources(&model, &AppModel::sourcesChanged);
    // a good AV1 written over it: the sources set again for that refusal, its frames shown
    std::filesystem::copy_file(good1, clip, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(model.store().SourceChanged("source"));
    model.refreshPlan();
    Pump([&] { return sources.count() > 0; }, 10000);
    REQUIRE(sources.count() == 1);
    SettleFrames(model, 0, 6);
    poll(model);  // a frame of the file as loaded shown, no verdict: the refusal it was set again for is forgotten
    REQUIRE(model.sourceInfo().frames == 16);
    REQUIRE(model.planError().isEmpty());
    // the same refusal again (the same words) of the file there now, then another good AV1 written over it: set again too
    const DecodeSupport second = refuseNow();
    REQUIRE(second.why == first.why);
    REQUIRE(model.planError() == SourceDecodeText(second));
    std::filesystem::copy_file(good2, clip, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(model.store().SourceChanged("source"));
    model.refreshPlan();
    Pump([&] { return sources.count() > 1; }, 10000);
    CHECK(sources.count() == 2);
    CHECK_FALSE(model.store().Undecodable("source"));
    CHECK(model.sourceInfo().frames == 20);
    CHECK(model.planError().isEmpty());
    SettleFrames(model, 0, 6);
    CHECK(model.frameStateOf("source") == FrameState::Ready);
}

TEST_CASE("AppModel: a file refused by its probe (no AV1 decoder), another with the same refusal written over it, then a good one - set again each time",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_probe_refused_twice");
    AutoProxySetting autoProxy(false);
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);  // 24 frames
    if (clip.empty()) SKIP(why);
    const auto same = Av1AppClip(d / "same.mp4", &why, 16);  // another AV1 file: the same refusal under the stand-in
    const auto good = Av1AppClip(d / "good.mp4", &why, 20);  // another AV1 file, decoded once the stand-in is gone
    REQUIRE_FALSE(same.empty());
    REQUIRE_FALSE(good.empty());
    std::optional<FakeNvdecEnv> fake;
    fake.emplace("no-av1");  // the probe's verdict: the GPU has no AV1 decoder (no load is made of a source refused so)
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    REQUIRE(model.store().Undecodable("source"));
    const DecodeSupport refused = *model.store().Undecodable("source");
    REQUIRE(refused.block == DecodeBlock::NoAv1);
    REQUIRE(model.sourceDecode().block == DecodeBlock::NoAv1);
    QSignalSpy sources(&model, &AppModel::sourcesChanged);
    // another file with the same refusal: set again (once for that refusal), refused again
    std::filesystem::copy_file(same, clip, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(model.store().SourceChanged("source"));
    model.refreshPlan();
    Pump([&] { return sources.count() > 0; }, 10000);
    REQUIRE(sources.count() == 1);
    REQUIRE(model.store().Undecodable("source"));
    CHECK(model.store().Undecodable("source")->why == refused.why);
    CHECK(model.sourceInfo().frames == 16);
    // the GPU decodes AV1 now; a good file written over it: its probe says otherwise than the stale probe's verdict - set again, though
    // that refusal's words were set again for already
    fake.reset();
    std::filesystem::copy_file(good, clip, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(model.store().SourceChanged("source"));
    model.refreshPlan();
    Pump([&] { return sources.count() > 1; }, 10000);
    CHECK(sources.count() == 2);
    CHECK_FALSE(model.store().Undecodable("source"));
    CHECK(model.sourceInfo().frames == 20);
    CHECK(model.planError().isEmpty());
    SettleFrames(model, 0, 6);
    CHECK(model.frameStateOf("source") == FrameState::Ready);
}

TEST_CASE("AppModel: a broken copy over a refused AV1, the AV1 back refused with the same words, then FFV1 over it - set again for FFV1 though the key matches",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_broken_av1_ffv1");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 24;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto av1 = WriteClipIfSupported(d / "av1.mkv", spec, &why);  // MKV: FFV1 can take its place under the same name
    if (!av1) SKIP(why);
    ClipSpec plainSpec;
    plainSpec.width = 320;
    plainSpec.height = 192;
    plainSpec.frames = 24;
    const auto ffv1 = WriteClip(d / "plain.mkv", plainSpec);
    const auto broken = d / "broken.mkv";
    std::ofstream(broken, std::ios::binary) << "not a video";
    const auto clip = d / "clip.mkv";
    std::filesystem::copy_file(*av1, clip);
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    AppModel model(true);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    // NVDEC refuses the viewport's first frame: a loader's verdict (not one a probe gives), remembered for the file
    fake.emplace("first-frame");
    model.store().SetSources(model.store().Sources());
    model.store().SetCurrentTime(model.time(), {"source"});
    model.store().WaitForCurrent();
    REQUIRE(model.store().Undecodable("source"));
    SettleAny(model, 0, 6);
    fake.reset();
    const DecodeSupport first = *model.store().Undecodable("source");
    REQUIRE(first.block == DecodeBlock::NvdecFailed);
    QSignalSpy sources(&model, &AppModel::sourcesChanged);
    // a broken copy over it: set again for that refusal (the key set) - no frame of it shows, so the key stays
    std::filesystem::copy_file(broken, clip, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(model.store().SourceChanged("source"));
    model.refreshPlan();
    Pump([&] { return sources.count() > 0; }, 10000);
    REQUIRE(sources.count() == 1);
    REQUIRE_FALSE(model.store().Undecodable("source"));
    // the AV1 written back (the very file: its size and time) and opened again: refused with the same words (the process remembers it)
    std::filesystem::copy_file(*av1, clip, std::filesystem::copy_options::overwrite_existing);
    model.openVideo(Q(clip));
    REQUIRE(model.store().Undecodable("source"));
    REQUIRE(model.store().Undecodable("source")->why == first.why);
    REQUIRE(model.planError() == SourceDecodeText(first));
    const auto opened = sources.count();
    // FFV1 over it: the key of that refusal is set already - set again because the file there now is no AV1 (its probe)
    std::filesystem::copy_file(ffv1, clip, std::filesystem::copy_options::overwrite_existing);
    REQUIRE(model.store().SourceChanged("source"));
    model.refreshPlan();
    Pump([&] { return sources.count() > opened; }, 10000);
    CHECK(sources.count() == opened + 1);
    CHECK_FALSE(model.store().Undecodable("source"));
    CHECK(model.sourceInfo().codec == "ffv1");
    CHECK(model.planError().isEmpty());
    SettleFrames(model, 0, 6);
    CHECK(model.frameStateOf("source") == FrameState::Ready);
}

TEST_CASE("A task queued while a stage check runs keeps the viewport off NVDEC: frames NVDEC could not start for are not tried again meanwhile",
          "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_check_then_task");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    std::optional<FakeNvdecEnv> fake;  // outlives the model: its loaders never read the environment as it changes
    LogCapture capture;  // from before the model: the sinks are not changed while its loaders log
    AppModel model(false);  // the GPU's own adapter: a check (DLSS-G here) is offered only there
    TaskQueue queue;
    ProjectTasks tasks(model, queue);
    model.openVideo(Q(clip));
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 6);
    model.setStageEnabled("fg", true);
    model.setStageParam("fg", "backend", "dlssg");
    model.refreshPlan();
    if (!model.availability("fg").checkable) SKIP("DLSS-G cannot be checked here: " << model.availability("fg").text.toStdString());
    // a check that runs until it is cancelled (cmd.exe waits on its input whatever the check's arguments): the viewport lets NVDEC go
    model.setCheckProgramForTests("cmd.exe");
    model.checkStage("fg");
    Pump([] { return false; }, 300);
    REQUIRE(model.checkRunning());
    // NVDEC does not start meanwhile (start-fails): the frames of another time left out - a start failure
    fake.emplace("start-fails");
    model.setTime(0.5);
    SettleAny(model, 12, 12);  // the shown frame alone is asked for while the check runs (no prefetch of an NVDEC-only video)
    REQUIRE(model.store().StartFailure("source"));
    const size_t logged = capture.Text().size();  // the start failures before the task are in the text too
    const int task = queue.enqueue("t", "ping", {"-n", "30", "127.0.0.1"});  // a run of the project: the check goes, the run holds the GPU
    REQUIRE(task >= 0);
    CHECK_FALSE(model.checkRunning());
    Pump(
        [&] {
            model.store().Update();
            return false;
        },
        800);
    SettleAny(model, 12, 12);
    const std::string log = capture.Text().substr(logged);
    INFO(log);
    size_t tries = 0;
    for (size_t at = log.find("NVDEC did not start now"); at != std::string::npos; at = log.find("NVDEC did not start now", at + 1)) ++tries;
    CHECK(tries == 0);  // nothing tried again between the check's end and the run's start
    CHECK(model.store().StartFailure("source"));
    queue.cancel(task);
    Pump([&] { return queue.finished(task); }, 20000);
    Pump([] { return false; }, 300);  // the run's end: the frames are asked for again (still under the stand-in)
    SettleAny(model, 6, 18);
    fake.reset();
    queue.stopAll(10000);
    model.setCheckProgramForTests({});
}

TEST_CASE("The main window's cell tooltip says a source's reason once when two of its layers show it", "[app][gpu][av1]") {
    App();
    const auto d = Dir("av1_cell_two_layers");
    std::string why;
    const std::filesystem::path clip = Av1AppClip(d / "clip.mp4", &why);
    if (clip.empty()) SKIP(why);
    AutoProxySetting autoProxy(false);
    Project p = Project::Create(clip, d / "passes");
    p.viewport.mode = ViewMode::Overlay;
    p.viewport.layers = {LayerState{}, LayerState{}};  // «source» twice: the base and a layer over it
    p.viewport.layers[1].opacity = 0.5f;
    p.Save(d / "clip.dlssvid.json");
    FakeNvdecEnv env("no-av1");
    const DecodeSupport expected = CheckDecodeSupport(VideoDecoder(clip, VideoDecoder::Probe()).Info());
    REQUIRE(expected.block == DecodeBlock::NoAv1);
    const QString reason = SourceDecodeText(expected);
    MainWindow window(true);
    window.openPath(Q(d / "clip.dlssvid.json"));
    QLabel* cell = nullptr;
    Pump(
        [&] {
            cell = CellLabel(window);
            return cell && cell->toolTip().contains(reason);
        },
        20000);
    REQUIRE(cell);
    INFO("tooltip: " << cell->toolTip().toStdString());
    CHECK(cell->toolTip().startsWith("source + source"));  // both layers shown
    CHECK(cell->toolTip().count(reason) == 1);
}

TEST_CASE("AppModel: a source whose layout the probe did not learn, refused for it at its first frame (12-bit), set again once over three growths",
          "[app][gpu][av1][regression]") {
    App();
    const auto d = Dir("av1_unknown12_growing");
    AutoProxySetting autoProxy(false);
    {
        D3D12Device dev;
        if (dev.IsWarp() || !dev.IsNvidia() || !VideoEncoder::EncoderAvailable("av1_nvenc")) SKIP("no NVIDIA GPU with av1_nvenc");
    }
    ClipSpec spec;
    spec.width = 320;
    spec.height = 192;
    spec.frames = 16;
    spec.gop = 8;
    spec.codec = "av1_nvenc";
    std::string why;
    const auto a = WriteClipIfSupported(d / "a.ivf", spec, &why);
    if (!a) SKIP(why);
    // no sequence header before frame 160, 12-bit ones from there: the probe learns no layout; NVDEC meets 12-bit at the keyframe 168
    const auto twelve =
        RepeatIvf(*a, 13, d / "unknown12.ivf", [](int i, const std::string& u) { return i < 160 ? WithoutSequenceHeaders(u) : TwelveBitTemporalUnit(u); });
    auto poll = [](AppModel& m) {  // the viewport's
        m.store().Update();
        m.notifyFramesUpdated();
    };
    AppModel model(true);
    model.openVideo(Q(twelve));
    REQUIRE(model.hasProject());
    REQUIRE(model.sourceInfo().pixelFormat == "unknown");
    model.setTime(170.0 / 24.0);
    Pump(
        [&] {
            poll(model);
            return model.sourceDecode().block == DecodeBlock::Layout;
        },
        20000);
    REQUIRE(model.store().Undecodable("source"));
    const DecodeSupport refused = *model.store().Undecodable("source");
    REQUIRE(refused.block == DecodeBlock::Layout);
    REQUIRE_FALSE(IsProbeVerdict(refused));  // learned at the first frame: a decoder's verdict
    SettleAny(model, 164, 176);
    QSignalSpy sources(&model, &AppModel::sourcesChanged);
    for (int i = 0; i < 3; ++i) {
        INFO("the file grown " << i + 1 << " times");
        {
            std::ofstream grow(twelve, std::ios::binary | std::ios::app);  // 3 bytes: an IVF frame header cut short - the demuxer ends there
            grow << std::string(3, '\0');
        }
        REQUIRE(model.store().SourceChanged("source"));
        model.refreshPlan();  // its probe: the layout not known - no answer of a probe's to compare the old verdict with
        if (i == 0) Pump([&] { return sources.count() > 0; }, 10000);
        else Pump([] { return false; }, 300);
        CHECK(sources.count() == 1);
        if (i == 0) {  // set again: refused again at its first frame for the layout
            Pump(
                [&] {
                    poll(model);
                    return model.store().Undecodable("source").has_value();
                },
                20000);
            REQUIRE(model.store().Undecodable("source"));
            CHECK(model.store().Undecodable("source")->why == refused.why);
            SettleAny(model, 164, 176);
        }
    }
    CHECK(sources.count() == 1);
}

// ---- TASK-0078 (HDR TB-1): the «Цвет» row of the source card --------------------------------------------------------------------

namespace {
QString ColourRowOf(const std::filesystem::path& clip, bool* hidden, QString* tip = nullptr) {
    AppModel model(true);
    model.openVideo(Q(clip));
    model.refreshPlan();
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    auto* label = panel.findChild<QLabel*>("sourceColour");
    auto* name = panel.findChild<QLabel*>("sourceColourName");
    REQUIRE(label);
    REQUIRE(name);
    CHECK(name->isHidden() == label->isHidden());  // the row as a whole: no empty «Цвет» under an SDR video
    *hidden = label->isHidden();
    if (tip) *tip = label->toolTip();
    return label->text();
}
}  // namespace

TEST_CASE("Source card colour row is hidden for SDR and names HLG with Dolby Vision 8.4 and PQ with mastering; an IPT base reads as wrong colours, not a refusal",
          "[app][hdr]") {
    App();
    const auto d = Dir("colour_row");
    auto clip = [&](const char* name, RawTags tags, ClipHdr hdr = {}) {
        ClipSpec spec;
        spec.frames = 2;
        spec.width = 64;
        spec.height = 48;
        spec.pixFmt = "yuv420p10le";
        spec.color = tags;
        spec.hdr = hdr;
        return WriteClip(d / name, spec);
    };
    bool hidden = false;
    QString tip;
    CHECK(ColourRowOf(clip("sdr.mkv", RawTags{1, 1, 1, 1, 0}), &hidden).isEmpty());
    CHECK(hidden);

    ClipHdr dv84;
    DoviConf conf;
    conf.profile = 8;
    conf.level = 6;
    conf.blCompat = 4;
    conf.rpu = conf.bl = true;
    dv84.dovi = conf;
    CHECK(ColourRowOf(clip("hlg_dv84.mkv", RawTags{9, 9, 18, 1, 0}, dv84), &hidden, &tip) ==
          QString::fromUtf8("HDR HLG · BT.2020 · Dolby Vision 8.4 (будет снят)"));
    CHECK_FALSE(hidden);
    CHECK(tip.contains(QString::fromUtf8("Dolby Vision 8.4 снимается при любой записи")));
    CHECK(tip.contains(QString::fromUtf8("Обработка: SDR BT.709 из HDR (BT.2390, пик 1000 нит, белый 203 нит); без стадий — как есть, с HDR")));
    CHECK(tip.contains(QString::fromUtf8("кривая arib-std-b67 (поток)")));

    ClipHdr pq;
    Mdcv m;
    m.maxLum = {1000, 1};
    m.minLum = {1, 10000};
    m.hasLuminance = true;
    pq.mastering = m;
    pq.light = Cll{1000, 400};
    CHECK(ColourRowOf(clip("pq.mkv", RawTags{9, 9, 16, 1, 0}, pq), &hidden) ==
          QString::fromUtf8("HDR10 (PQ) · BT.2020 · мастеринг 1000 нит · MaxCLL 1000/400"));
    CHECK_FALSE(hidden);

    ClipHdr dv5;
    DoviConf ipt;
    ipt.profile = 5;
    ipt.level = 6;
    ipt.rpu = ipt.bl = true;
    dv5.dovi = ipt;
    QString iptTip;
    const QString iptText = ColourRowOf(clip("dv5.mkv", RawTags{2, 2, 2, 2, 0}, dv5), &hidden, &iptTip);
    CHECK(iptText == QString::fromUtf8("Dolby Vision 5 (база IPT) — не поддерживается"));  // TB-2: the refusal stands
    CHECK(iptTip.contains(QString::fromUtf8("Ни обработка, ни запись как есть: такой ролик не поддерживается")));
    CHECK_FALSE(iptTip.contains(QString::fromUtf8("в следующей версии")));
    // wide gamut SDR with a stale record of an HDR master: shown, said not carried
    ClipHdr stale;
    stale.light = Cll{1000, 400};
    Mdcv lum;
    lum.maxLum = {1000, 1};
    lum.minLum = {1, 10000};
    lum.hasLuminance = true;
    stale.mastering = lum;
    CHECK(ColourRowOf(clip("wide_stale.mkv", RawTags{9, 9, 14, 1, 0}, stale), &hidden) ==
          QString::fromUtf8("BT.2020 SDR · мастеринг 1000 нит (не переносится) · MaxCLL 1000/400 (не переносится)"));
    CHECK(ColourRowOf(clip("wide.mkv", RawTags{9, 9, 14, 1, 0}), &hidden) == QString::fromUtf8("BT.2020 SDR"));
}

TEST_CASE("Colour row texts: what cannot be read right, HDR10 only of BT.2020, notes in Russian", "[app][hdr]") {
    auto of = [](RawTags tags, std::string_view layout = "420", std::function<void(ColourLayers&)> more = {}) {
        ColourLayers in;
        in.stream = in.container = tags;
        if (more) more(in);
        return SourceColorOf(in, layout, "hevc");
    };
    QString tip;
    // the three a TB-1 source cannot get - said as wrong colours, never as a refusal
    const QString ictcp = SourceColourText(of(RawTags{14, 9, 16, 1, 0}), &tip);
    CHECK(ictcp == QString::fromUtf8("ICtCp (BT.2100) — обработка не поддерживается"));
    CHECK(tip.contains(QString::fromUtf8("Матрица ICtCp (BT.2100) читается как BT.709 / BT.601")));
    CHECK(tip.contains(QString::fromUtf8("Обработка этой матрицы не поддерживается; без стадий («только кодирование») ролик пишется как есть, с HDR")));
    CHECK_FALSE(tip.contains(QString::fromUtf8("в следующей версии")));
    // another gamut (PQ under Display P3, TC-2): its processing comes with HDR results, passthrough keeps its HDR
    const SourceColor p3 = of(RawTags{9, 12, 16, 1, 0});
    CHECK(ColourStopText(ColourStop::OtherGamut, p3)
              .startsWith(QString::fromUtf8("HDR (PQ) с охватом Display P3: перевод в SDR умеет только BT.2020 и BT.709 — обработка появится вместе с "
                                            "HDR-результатом")));
    CHECK(ColourStopText(ColourStop::OtherGamut, p3).endsWith(QString::fromUtf8("как есть, с HDR")));
    CHECK(ColourStopShortText(ColourStop::OtherGamut, p3) == QString::fromUtf8("обработка HDR с охватом Display P3 — в следующей версии"));
    // a log curve: «ролик с лог-кривой»
    const SourceColor log = of(RawTags{9, 9, 8, 1, 0});
    CHECK(ColourStopText(ColourStop::NoContainerTags, log)
              .startsWith(QString::fromUtf8("Этот контейнер не хранит теги цвета: ролик с лог-кривой пишется только в .mp4, .mov или .mkv")));
    CHECK(ColourStopText(ColourStop::NoContainerTags, of(RawTags{9, 1, 1, 1, 0})).contains(QString::fromUtf8("ролик SDR с матрицей BT.2020 пишется")));
    // layers that disagree: the layer in the sentence's case, «;» between the layers
    const SourceColor split = of(RawTags{9, 9, 16, 1, 0}, "422", [](ColourLayers& in) {
        FirstLookColor f;
        f.how = FirstLook::Decode;
        f.tags = RawTags{1, 1, 1, 1, 0};
        in.first = f;
    });
    REQUIRE(split.Note("source.layers_differ"));
    CHECK(ColourStopText(ColourStop::LayersDiffer, split)
              .startsWith(QString::fromUtf8("Слои ролика размечены по-разному (первый кадр: SDR; параметры кодека: HDR (PQ)): обработка такого ролика не "
                                            "поддерживается")));
    // the matrix stop: not supported, no later version; RGB HDR in both forms; an IPT base named by its record
    const SourceColor ictcpColour = of(RawTags{14, 9, 16, 1, 0});
    CHECK(ColourStopText(ColourStop::Matrix, ictcpColour).startsWith(QString::fromUtf8("Матрица ICtCp (BT.2100): обработка не поддерживается.")));
    CHECK_FALSE(ColourStopText(ColourStop::Matrix, ictcpColour).contains(QString::fromUtf8("в следующей версии")));
    CHECK(ColourStopShortText(ColourStop::Matrix, ictcpColour) == QString::fromUtf8("обработка этой матрицы не поддерживается"));
    CHECK(ColourStopText(ColourStop::RgbHdr, of(RawTags{0, 9, 16, 1, 0}, "rgb")).startsWith(QString::fromUtf8("RGB-поток HDR / BT.2020 не поддерживается")));
    CHECK(ColourStopText(ColourStop::RgbHdr, of(RawTags{0, 9, 16, 1, 0})).startsWith(QString::fromUtf8("Поток YUV помечен матрицей RGB")));
    CHECK(ColourStopShortText(ColourStop::RgbHdr, ictcpColour) == QString::fromUtf8("цвет источника не поддерживается"));
    const SourceColor known = of(RawTags{2, 2, 2, 1, 0}, "420", [](ColourLayers& in) {
        DoviConf d;
        d.profile = 5;
        in.dovi = d;
    });
    REQUIRE_FALSE(known.iptAssumed);
    CHECK(ColourStopText(ColourStop::DolbyVisionIpt, known).startsWith(QString::fromUtf8("Dolby Vision 5 с базой IPT не поддерживается")));
    // a Dolby Vision base nobody names, no matrix nor transfer said: taken for IPT - said as taken, as the source row says it
    const SourceColor assumed = of(RawTags{2, 2, 2, 1, 0}, "420", [](ColourLayers& in) {
        DoviConf d;
        d.profile = 8;
        d.blCompat = 3;
        in.dovi = d;
    });
    REQUIRE(assumed.iptAssumed);
    CHECK(ColourStopText(ColourStop::DolbyVisionIpt, assumed).contains(QString::fromUtf8("база не распознана, а матрица и кривая не указаны — принята база IPT")));
    CHECK_FALSE(ColourStopText(ColourStop::DolbyVisionIpt, assumed).contains(QString::fromUtf8("с базой IPT не поддерживается")));
    // every encode note has its Russian text (the integration tests tie these keys to the core's notes: HasKey); TC-2 (A5): and every
    // note of processing, of the inputs of a stage off, of a result written as it is or into a container without tags
    for (const char* key : {"encode.tags_filled", "encode.hdr_8bit", "encode.range_lost", "encode.mdcv_lost", "encode.mdcv_unfit", "encode.mdcv_invalid",
                            "encode.cll_invalid", "encode.no_amve", "encode.unchecked", "encode.records_dropped", "convert.to_sdr",
                            "convert.above_1000", "convert.twelve_bit", "convert.full_range", "convert.nr_curve_not_applied",
                            "convert.guide_unlabelled", "convert.scenes_before", "encode.as_is", "encode.untagged_matrix"}) {
        INFO(key);
        const std::string scope = std::string(key).rfind("convert.", 0) == 0 ? "convert" : "encode";
        CHECK(PlanNoteText(log, PlanNote{key, "warning", scope, "english"}) != QString("english"));
        CHECK_FALSE(PlanNoteText(log, PlanNote{key, "warning", scope, "english"}).isEmpty());
    }
    {  // TC-2: the texts that follow the source - PQ of a 4000-nit master, 12 bits; HLG; wide gamut and log written as they are
        const SourceColor pq = of(RawTags{9, 9, 16, 1, 0}, "420", [](ColourLayers& in) {
            in.containerRecords.cll = Cll{4000, 400};
            in.containerRecords.mdcv = Mdcv{};
            in.containerRecords.mdcv->maxLum = {4000, 1};
            in.containerRecords.mdcv->hasLuminance = true;
        });
        auto text = [](const SourceColor& c, const char* key, const std::string& english = "english") {
            return PlanNoteText(c, PlanNote{key, "note", std::string(key).rfind("convert.", 0) == 0 ? "convert" : "encode", english});
        };
        CHECK(text(pq, "convert.to_sdr") == QString::fromUtf8("Результат — SDR BT.709 из HDR PQ (BT.2390, пик 1000 нит, белый 203 нит), с тегами BT.709 и "
                                                              "диапазоном источника; без стадий — как есть, с HDR"));
        CHECK(text(of(RawTags{9, 9, 18, 1, 0}), "convert.to_sdr").startsWith(QString::fromUtf8("Результат — SDR BT.709 из HDR HLG (BT.2390")));
        CHECK(text(pq, "convert.above_1000") == QString::fromUtf8("Источник ярче 1000 нит (мастеринг до 4000 нит, MaxCLL 4000): перевод в SDR берёт пик "
                                                                  "1000 нит — блики ярче станут белыми"));
        const SourceColor cll = of(RawTags{9, 9, 16, 1, 0}, "420", [](ColourLayers& in) { in.containerRecords.cll = Cll{1001, 400}; });
        CHECK(text(cll, "convert.above_1000").startsWith(QString::fromUtf8("Источник ярче 1000 нит (MaxCLL 1001): ")));
        SourceColor twelve = pq;
        twelve.bitDepth = 12;
        CHECK(text(twelve, "convert.twelve_bit") == QString::fromUtf8("Источник в 12 бит: пассы (EXR half) хранят около 11 бит"));
        // processing keeps it; the tag is the file's (encode.range_lost where it keeps none) - not claimed (review r1 of TC-2)
        CHECK(text(pq, "convert.full_range") == QString::fromUtf8("Полный диапазон источника: обработка его сохраняет (о кодеке или контейнере, "
                                                                  "которые диапазон не хранят, — отдельное предупреждение)"));
        CHECK(text(pq, "convert.nr_curve_not_applied") ==
              QString::fromUtf8("Улучшение: входная кривая не применяется — на вход приходят кадры SDR BT.709 из HDR"));
        // the guide named as the core's text starts (ProcessRunner's CheckInputsColour), its stage as the cards say it
        const std::string unlabelled = " carries no label of the source's colour (an earlier version's or imported): if it was made from this source, ...";
        CHECK(text(pq, "convert.guide_unlabelled", "depth_dlss" + unlabelled)
                  .startsWith(QString::fromUtf8("Пасс depth_dlss (стадия «Глубина») без метки цвета источника (из прежней версии или импортирован)")));
        CHECK(text(pq, "convert.guide_unlabelled", "mv_dlss" + unlabelled).startsWith(QString::fromUtf8("Пасс mv_dlss (стадия «Векторы движения») без метки")));
        CHECK(text(pq, "convert.guide_unlabelled").startsWith(QString::fromUtf8("Пасс глубины или векторов движения без метки")));  // no pass to name
        CHECK(text(pq, "convert.scenes_before").endsWith(QString::fromUtf8("включите стадию «Склейки», чтобы найти склейки заново")));
        // as it is: with its HDR only of PQ / HLG (ред. №22)
        CHECK(text(pq, "encode.as_is") == QString::fromUtf8("Цветового пасса нет: ролик пишется как есть, с HDR"));
        CHECK(text(of(RawTags{9, 9, 14, 1, 0}), "encode.as_is") == QString::fromUtf8("Цветового пасса нет: ролик пишется как есть, с его тегами цвета"));
        CHECK(text(log, "encode.as_is") == QString::fromUtf8("Цветового пасса нет: ролик пишется как есть, с его тегами цвета"));
        CHECK(text(pq, "encode.untagged_matrix")
                  .startsWith(QString::fromUtf8("Этот контейнер не хранит теги цвета: плееры возьмут матрицу по высоте кадра (BT.601 ниже 720 строк), а "
                                                "результат — BT.709")));
    }
    CHECK(PlanNoteText(log, PlanNote{"encode.mdcv_unfit", "warning", "encode", ""}).endsWith(QString::fromUtf8("они не перенесутся")));
    CHECK(PlanNoteText(log, PlanNote{"encode.mdcv_invalid", "warning", "encode", ""}).contains(QString::fromUtf8("минимальная яркость ниже 0")));
    CHECK(PlanNoteText(log, PlanNote{"encode.unchecked", "note", "encode", ""}).startsWith(QString::fromUtf8("Кодер не из списка программы")));
    {  // the dropped records named as the source has them, its class said
        const SourceColor stale = of(RawTags{9, 9, 14, 1, 0}, "420", [](ColourLayers& in) { in.containerRecords.cll = Cll{1000, 400}; });
        CHECK(PlanNoteText(stale, PlanNote{"encode.records_dropped", "note", "encode", ""}) ==
              QString::fromUtf8("Ролик не HDR (BT.2020 SDR): уровень света (MaxCLL / MaxFALL) источника не записывается"));
        const SourceColor two = of(RawTags{9, 9, 14, 1, 0}, "420", [](ColourLayers& in) {
            in.containerRecords.cll = Cll{1000, 400};
            in.containerRecords.mdcv = Mdcv{};
            in.containerRecords.mdcv->maxLum = {1000, 1};
            in.containerRecords.mdcv->hasLuminance = true;
        });
        CHECK(PlanNoteText(two, PlanNote{"encode.records_dropped", "note", "encode", ""}) ==
              QString::fromUtf8("Ролик не HDR (BT.2020 SDR): мастеринг, уровень света (MaxCLL / MaxFALL) источника не записываются"));
    }
    CHECK(SourceColourText(of(RawTags{10, 9, 14, 1, 0})) == QString::fromUtf8("BT.2020 CL — обработка не поддерживается"));
    const QString rgb = SourceColourText(of(RawTags{0, 9, 1, 2, 0}, "rgb"));  // RGB BT.2020 with an SDR curve: no «HDR» claimed
    CHECK(rgb == QString::fromUtf8("RGB-поток HDR / BT.2020 — не поддерживается"));
    // HDR10 is PQ of BT.2020 with its records; a P3 master is PQ with its gamut
    const auto withLight = [](ColourLayers& in) { in.containerRecords.cll = Cll{1000, 400}; };
    CHECK(SourceColourText(of(RawTags{9, 9, 16, 1, 0}, "420", withLight)) == QString::fromUtf8("HDR10 (PQ) · BT.2020 · MaxCLL 1000/400"));
    CHECK(SourceColourText(of(RawTags{2, 2, 16, 1, 0}, "420", withLight)) == QString::fromUtf8("HDR10 (PQ) · BT.2020 (не указан) · MaxCLL 1000/400"));
    CHECK(SourceColourText(of(RawTags{9, 12, 16, 1, 0}, "420", withLight)) == QString::fromUtf8("HDR (PQ) · Display P3 · MaxCLL 1000/400"));
    {  // 8-bit PQ is no HDR10
        SourceColor eight = of(RawTags{9, 9, 16, 1, 0}, "420", withLight);
        eight.bitDepth = 8;
        CHECK(SourceColourText(eight) == QString::fromUtf8("HDR (PQ) · BT.2020 · MaxCLL 1000/400"));
        eight.bitDepth = 10;
        CHECK(SourceColourText(eight) == QString::fromUtf8("HDR10 (PQ) · BT.2020 · MaxCLL 1000/400"));
    }
    // a note about an unsaid gamut keeps its words
    SourceColourText(of(RawTags{9, 2, 1, 1, 0}), &tip);
    CHECK(tip.contains(QString::fromUtf8("Матрица BT.2020, охват не указан — принят широкий охват")));
    CHECK(SourceColourText(of(RawTags{9, 2, 1, 1, 0})) == QString::fromUtf8("SDR, матрица BT.2020"));
    // wide gamut by the matrix alone under BT.709 primaries: not «BT.2020 SDR · BT.709»
    CHECK(SourceColourText(of(RawTags{9, 1, 1, 1, 0}), &tip) == QString::fromUtf8("SDR, матрица BT.2020 · BT.709"));
    CHECK(tip.contains(QString::fromUtf8("Матрица BT.2020 при охвате BT.709 — принят широкий охват")));
    // colr = the codec parameters (ProRes), the header otherwise: the first frame named, one note
    ColourLayers prores;
    prores.stream = prores.container = RawTags{9, 9, 16, 1, 0};
    FirstLookColor header;
    header.how = FirstLook::Decode;
    header.tags = RawTags{1, 1, 1, 1, 0};
    prores.first = header;
    SourceColourText(SourceColorOf(prores, "422", "prores"), &tip);
    CHECK(tip.contains(QString::fromUtf8("Первый кадр (SDR) и параметры кодека (HDR (PQ)) размечены по-разному")));
    CHECK_FALSE(tip.contains(QString::fromUtf8("Контейнер размечен иначе")));
    // a legacy source whose look failed: the row says so
    ColourLayers sdr;
    sdr.stream = sdr.container = RawTags{1, 1, 1, 1, 0};
    FirstLookColor broken;
    broken.how = FirstLook::Decode;
    broken.error = "no frame";
    sdr.first = broken;
    CHECK(SourceColourText(SourceColorOf(sdr, "420", "hevc"), &tip) == QString::fromUtf8("SDR · BT.709"));
    CHECK(tip.contains(QString::fromUtf8("Первый кадр не прочитан")));
    // layers that differ - in Russian, no English sentence
    ColourLayers layers;
    layers.stream = RawTags{9, 9, 16, 1, 0};
    layers.container = RawTags{9, 1, 16, 1, 0};
    SourceColourText(SourceColorOf(layers, "420", "hevc"), &tip);
    CHECK(tip.contains(QString::fromUtf8("Контейнер размечен иначе, взяты поток или кадр (контейнер / взято): охват bt709 / bt2020")));
    CHECK_FALSE(tip.contains(QString::fromUtf8("the container")));
    FirstLookColor first;
    first.how = FirstLook::Decode;
    first.tags = RawTags{9, 12, 16, 1, 0};
    layers.container = RawTags{};
    layers.first = first;
    SourceColourText(SourceColorOf(layers, "420", "hevc"), &tip);
    CHECK(tip.contains(QString::fromUtf8("Первый кадр и поток размечены по-разному (кадр / поток): охват smpte432 / bt2020")));
    CHECK_FALSE(tip.contains(QString::fromUtf8("the first frame")));
    // a failed look names what failed
    FirstLookColor failed;
    failed.how = FirstLook::Packet;
    failed.error = "no video packet";
    layers.first = failed;
    SourceColourText(SourceColorOf(layers, "420", "ffv1"), &tip);
    CHECK(tip.contains(QString::fromUtf8("Первый видеопакет не прочитан")));
}

TEST_CASE("Colour row: Dolby Vision from an RPU, the RGB matrix on YUV, layers of a wide gamut by the matrix", "[app][hdr]") {
    auto withRpu = [](int vdrProfile, bool full) {
        ColourLayers in;
        in.stream = in.container = RawTags{9, 9, 16, 1, 0};
        FirstLookColor first;
        first.how = FirstLook::Decode;
        first.tags = in.stream;
        DoviRpu rpu;
        rpu.vdrRpuProfile = vdrProfile;
        rpu.blFullRange = full;
        first.rpu = rpu;
        in.first = first;
        return SourceColorOf(in, "420", "hevc");
    };
    CHECK(SourceColourText(withRpu(1, false)) == QString::fromUtf8("HDR (PQ) · BT.2020 · Dolby Vision 8 (будет снят)"));
    CHECK(SourceColourText(withRpu(0, false)) == QString::fromUtf8("HDR (PQ) · BT.2020 · Dolby Vision неизвестного профиля (будет снят)"));
    CHECK(SourceColourText(withRpu(0, true)) == QString::fromUtf8("Dolby Vision 5 (база IPT) — не поддерживается"));
    {  // a base nobody names, no colour tags: taken for IPT - said so
        ColourLayers in;
        DoviConf d;
        d.profile = 8;
        d.blCompat = 3;
        in.dovi = d;
        QString tip;
        CHECK(SourceColourText(SourceColorOf(in, "420", "hevc"), &tip) ==
              QString::fromUtf8("Dolby Vision 8.3 (база не распознана, принята IPT) — не поддерживается"));
        CHECK(tip.contains(QString::fromUtf8("База Dolby Vision не распознана, а матрица и кривая не указаны — принята база IPT")));
        // a record that names no base (compatibility 0 of a profile with one): the class from the tags, said as the record's lack
        ColourLayers shortRecord;
        DoviConf p8;
        p8.profile = 8;
        shortRecord.dovi = p8;
        SourceColourText(SourceColorOf(shortRecord, "420", "hevc"), &tip);
        CHECK(tip.contains(QString::fromUtf8("Dolby Vision 8.0: запись не называет базу")));
        ColourLayers unknown;
        DoviConf p83;
        p83.profile = 8;
        p83.blCompat = 3;
        unknown.dovi = p83;
        unknown.stream = RawTags{9, 9, 16, 1, 0};
        SourceColourText(SourceColorOf(unknown, "420", "hevc"), &tip);
        CHECK(tip.contains(QString::fromUtf8("Dolby Vision 8.3: база не распознана — цвет по тегам")));
    }
    // the RGB matrix on a Y'CbCr stream
    ColourLayers yuv;
    yuv.stream = yuv.container = RawTags{0, 9, 16, 1, 0};
    QString tip;
    CHECK(SourceColourText(SourceColorOf(yuv, "420", "hevc"), &tip) == QString::fromUtf8("Матрица RGB при YUV-раскладке (HDR / BT.2020) — не поддерживается"));
    CHECK(tip.contains(QString::fromUtf8("Поток YUV помечен матрицей RGB (0)")));
    CHECK_FALSE(tip.contains(QString::fromUtf8("8-битный")));
    // colr says the BT.2020 matrix, the VUI only BT.709 primaries and curve: both classes as the row says them
    ColourLayers layers;
    layers.container = RawTags{9, 1, 1, 1, 0};
    layers.stream = RawTags{2, 1, 1, 1, 0};
    SourceColourText(SourceColorOf(layers, "420", "hevc"), &tip);
    CHECK(tip.contains(QString::fromUtf8("Контейнер (SDR, матрица BT.2020) и параметры кодека (SDR) размечены по-разному")));
}

// ---- TASK-0079 (HDR step TB-2): the stop in the GUI ------------------------------------------------------------------------------

namespace {
std::filesystem::path PqClip(const std::filesystem::path& dir, const char* name, RawTags tags) {
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 64;
    spec.height = 48;
    spec.pixFmt = "yuv420p10le";
    spec.color = tags;
    return WriteClip(dir / name, spec);
}
QPushButton* ButtonStarting(QWidget& w, const QString& text) {
    for (QPushButton* b : w.findChildren<QPushButton*>())
        if (b->text().startsWith(text)) return b;
    return nullptr;
}
}  // namespace

// TASK-0082 (HDR step TC-2, A2): PQ under BT.2020 processes into SDR BT.709 - no stop, the runs and the preview on, the plan's note says
// what the result is
TEST_CASE("A PQ source with bicubic processes: no error, runs enabled, the SDR note shown", "[app][hdr]") {
    App();
    const auto d = Dir("hdr_process");
    AppModel model(true);
    model.openVideo(Q(PqClip(d, "pq.mkv", RawTags{9, 9, 16, 1, 0})));
    for (const char* s : {"depth", "flow", "nr", "fg", "scenes"}) model.setStageEnabled(s, false);
    model.setStageEnabled("upscale", true);
    model.setStageParams("upscale", {{"backend", "bicubic"}});
    model.refreshPlan();
    CHECK(model.colourStop() == ColourStop::None);
    CHECK(model.colourStopAll() == ColourStop::None);
    CHECK_FALSE(model.colourStopSaid());
    CHECK(model.planError().isEmpty());
    const QString toSdr = QString::fromUtf8("Результат — SDR BT.709 из HDR PQ (BT.2390, пик 1000 нит, белый 203 нит), с тегами BT.709 и диапазоном "
                                            "источника; без стадий — как есть, с HDR");
    CHECK(model.planNotes().contains(toSdr));
    for (const QString& n : model.planNotes()) CHECK_FALSE(n.startsWith(QString::fromUtf8("Цветового пасса нет")));  // a colour pass: no as-is
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    QPushButton* process = ButtonStarting(panel, QString::fromUtf8("Обработать"));
    REQUIRE(process);
    CHECK(process->isEnabled());
    CHECK(process->text() == QString::fromUtf8("Обработать · 1 стадия"));
    auto* notes = panel.findChild<QLabel*>("outNotes");
    REQUIRE(notes);
    CHECK_FALSE(notes->isHidden());
    CHECK(notes->text().contains(QString::fromUtf8("SDR BT.709 из HDR")));
    const std::vector<QPushButton*> runs = RunAloneButtons(panel);
    CHECK(runs.size() >= 4);
    for (QPushButton* b : runs) {
        CHECK(b->isEnabled());
        CHECK(b->toolTip().startsWith(QString::fromUtf8("Только эта стадия")));
    }
    CHECK(model.cardState("upscale").state == QString::fromUtf8("будет посчитано"));
    CHECK(EncodeStateOf(panel).contains(QString::fromUtf8("обновится")));
    PreviewRunner runner(model, queue);
    const PreviewRunner::Availability preview = runner.availability({PreviewRunner::Kind::Frame, 0});
    CHECK(preview.text == QString::fromUtf8("Стадия «Улучшение» выключена"));  // past the colour block: NR's own gate
}

// TASK-0082 (A3): the stops TC-2 keeps - another gamut, a matrix the reading has no Y'CbCr for (ICtCp, YCgCo), layers that disagree -
// in the plan's words, and the source card's tooltip names the same stop ResolveColor takes (ProcessStopOf), not «SDR BT.709 из HDR»
TEST_CASE("Other gamut, ICtCp and layers-differ stops speak Russian, and so does the source card's tooltip", "[app][hdr]") {
    auto of = [](RawTags tags, std::string_view layout = "420", std::function<void(ColourLayers&)> more = {}) {
        ColourLayers in;
        in.stream = in.container = tags;
        if (more) more(in);
        return SourceColorOf(in, layout, "hevc");
    };
    const QString sdrLine = QString::fromUtf8("Обработка: SDR BT.709 из HDR");
    const QString viewport = QString::fromUtf8("Вьюпорт пока показывает HDR без перевода — файл это не затрагивает");
    const SourceColor p3 = of(RawTags{9, 12, 16, 1, 0});
    REQUIRE(ProcessStopOf(p3) == ColourStop::OtherGamut);
    const SourceColor ycgco = of(RawTags{8, 9, 16, 1, 0});  // D5: no Y'CbCr of this matrix off the legacy path - not a refusal of the source
    REQUIRE(ProcessStopOf(ycgco) == ColourStop::Matrix);
    REQUIRE(ycgco.refuseProcessing == ColourRefusal::None);
    const SourceColor ictcp = of(RawTags{14, 9, 16, 1, 0});
    REQUIRE(ProcessStopOf(ictcp) == ColourStop::Matrix);
    const SourceColor split = of(RawTags{9, 9, 16, 1, 0}, "422", [](ColourLayers& in) {  // ProRes: the frame header SDR, colr PQ
        FirstLookColor f;
        f.how = FirstLook::Decode;
        f.tags = RawTags{1, 1, 1, 1, 0};
        in.first = f;
    });
    REQUIRE(ProcessStopOf(split) == ColourStop::LayersDiffer);
    // the long text and the short line of each kind (no compiler warns of a kind without its case)
    CHECK(ColourStopText(ColourStop::OtherGamut, p3) ==
          QString::fromUtf8("HDR (PQ) с охватом Display P3: перевод в SDR умеет только BT.2020 и BT.709 — обработка появится вместе с HDR-результатом. "
                            "«Обработать» без стадий («только кодирование») запишет ролик как есть, с HDR"));
    CHECK(ColourStopShortText(ColourStop::OtherGamut, p3) == QString::fromUtf8("обработка HDR с охватом Display P3 — в следующей версии"));
    CHECK(ColourStopText(ColourStop::LayersDiffer, split) ==
          QString::fromUtf8("Слои ролика размечены по-разному (первый кадр: SDR; параметры кодека: HDR (PQ)): обработка такого ролика не поддерживается. "
                            "«Обработать» без стадий («только кодирование») запишет ролик как есть, с его тегами цвета"));
    CHECK(ColourStopShortText(ColourStop::LayersDiffer, split) == QString::fromUtf8("обработка ролика с разной разметкой слоёв не поддерживается"));
    CHECK(ColourStopText(ColourStop::Matrix, ycgco) ==
          QString::fromUtf8("Матрица ycgco: обработка не поддерживается. «Обработать» без стадий («только кодирование») запишет ролик как есть, с HDR"));
    CHECK(ColourStopShortText(ColourStop::Matrix, ictcp) == QString::fromUtf8("обработка этой матрицы не поддерживается"));
    // the card's row and tooltip by the stop
    QString tip;
    CHECK(SourceColourText(p3, &tip) == QString::fromUtf8("HDR (PQ) · Display P3"));
    CHECK(tip.contains(QString::fromUtf8("Перевод в SDR умеет только охваты BT.2020 и BT.709: обработка HDR с охватом Display P3 — в следующей версии; без "
                                         "стадий («только кодирование») ролик пишется как есть, с HDR")));
    CHECK_FALSE(tip.contains(sdrLine));
    CHECK(tip.contains(viewport));
    CHECK(SourceColourText(ycgco, &tip) == QString::fromUtf8("ycgco — обработка не поддерживается"));
    CHECK(tip.contains(QString::fromUtf8("Обработка этой матрицы не поддерживается; без стадий («только кодирование») ролик пишется как есть, с HDR")));
    CHECK_FALSE(tip.contains(sdrLine));
    CHECK(SourceColourText(ictcp, &tip) == QString::fromUtf8("ICtCp (BT.2100) — обработка не поддерживается"));
    CHECK_FALSE(tip.contains(sdrLine));
    SourceColourText(split, &tip);
    CHECK(tip.contains(QString::fromUtf8("Обработка ролика с разной разметкой слоёв не поддерживается; без стадий («только кодирование») ролик пишется как "
                                         "есть, с его тегами цвета")));
    CHECK_FALSE(tip.contains(sdrLine));
    CHECK_FALSE(tip.contains(QString::fromUtf8("Обработка: коды как есть")));
    CHECK_FALSE(tip.contains(viewport));  // an SDR class by its frame: no «HDR» said of the viewport
    SourceColourText(of(RawTags{9, 9, 16, 1, 0}), &tip);  // what processes: SDR from HDR, the viewport line
    CHECK(tip.contains(QString::fromUtf8("Обработка: SDR BT.709 из HDR (BT.2390, пик 1000 нит, белый 203 нит); без стадий — как есть, с HDR")));
    CHECK(tip.contains(viewport));

    // the GUI on a P3 master: the plan's error in these words, Process, the runs and the preview off; every stage off - passed through,
    // the said stop cleared, the stop itself stands (the runs, the preview)
    App();
    const auto d = Dir("hdr_other_gamut");
    AppModel model(true);
    model.openVideo(Q(PqClip(d, "p3.mkv", RawTags{9, 12, 16, 1, 0})));
    for (const char* s : {"depth", "flow", "nr", "fg", "scenes"}) model.setStageEnabled(s, false);
    model.setStageEnabled("upscale", true);
    model.setStageParams("upscale", {{"backend", "bicubic"}});
    model.refreshPlan();
    CHECK(model.colourStop() == ColourStop::OtherGamut);
    CHECK(model.colourStopSaid());
    CHECK(model.colourStopSaidKind() == ColourStop::OtherGamut);
    CHECK(model.planError() == ColourStopText(ColourStop::OtherGamut, model.sourceInfo().color));
    CHECK(model.planError().startsWith(QString::fromUtf8("HDR (PQ) с охватом Display P3: перевод в SDR умеет только BT.2020 и BT.709")));
    const QString shortLine = QString::fromUtf8("обработка HDR с охватом Display P3 — в следующей версии");
    CHECK(model.cardState("upscale").state == shortLine);
    TaskQueue queue;
    {
        ProjectPanel panel(model, queue);
        panel.refresh();
        QPushButton* process = ButtonStarting(panel, QString::fromUtf8("Обработать"));
        REQUIRE(process);
        CHECK_FALSE(process->isEnabled());
        CHECK(process->text() == QString::fromUtf8("Обработать"));
        CHECK(EncodeStateOf(panel) == shortLine);
        CHECK_FALSE(RunAloneButtons(panel).empty());
        for (QPushButton* b : RunAloneButtons(panel)) {
            CHECK_FALSE(b->isEnabled());
            CHECK(b->toolTip().startsWith(QString::fromUtf8("Не запустить: HDR (PQ) с охватом Display P3")));
        }
        StageCard* upscale = CardOf(panel, "upscale");
        REQUIRE(upscale);
        emit upscale->runRequested("upscale");  // a press that came before the refresh: nothing queued
        CHECK_FALSE(queue.mainBusy());
    }
    PreviewRunner runner(model, queue);
    CHECK(runner.availability({PreviewRunner::Kind::Frame, 0}).text == QString::fromUtf8("Превью недоступно: ") + shortLine);
    model.setStageEnabled("upscale", false);
    model.refreshPlan();
    CHECK(model.planError().isEmpty());
    CHECK_FALSE(model.colourStopSaid());
    CHECK(model.colourStopSaidKind() == ColourStop::None);
    CHECK(model.colourStop() == ColourStop::OtherGamut);
    ProjectPanel panel(model, queue);
    panel.refresh();
    QPushButton* process = ButtonStarting(panel, QString::fromUtf8("Обработать"));
    REQUIRE(process);
    CHECK(process->isEnabled());
    CHECK(process->text() == QString::fromUtf8("Обработать · только кодирование"));
    for (QPushButton* b : RunAloneButtons(panel)) CHECK_FALSE(b->isEnabled());
    CHECK(runner.availability({PreviewRunner::Kind::Frame, 0}).text == QString::fromUtf8("Превью недоступно: ") + shortLine);
}

TEST_CASE("An HDR source with every stage off is passed through and its stage cards run; a plan note shows the soft label", "[app][hdr]") {
    App();
    const auto d = Dir("hdr_passthrough");
    AppModel model(true);
    model.openVideo(Q(PqClip(d, "pq.mkv", RawTags{2, 9, 16, 1, 0})));  // no matrix: BT.2020 assumed, the tag filled
    for (const char* s : {"depth", "flow", "nr", "fg", "scenes", "upscale"}) model.setStageEnabled(s, false);
    model.refreshPlan();
    CHECK(model.planError().isEmpty());
    CHECK(model.colourStop() == ColourStop::None);  // TC-2: PQ processes
    CHECK_FALSE(model.colourStopSaid());
    const QStringList notes = model.planNotes();
    CHECK(notes.contains(QString::fromUtf8("Матрица или охват не указаны — принят BT.2020")));
    CHECK(notes.contains(QString::fromUtf8("Неуказанные теги цвета записываются как BT.2020, чтобы плееры узнали HDR")));
    for (const QString& n : notes) {  // passed through as it is: nothing of SDR from HDR, no as-is (no stage on)
        CHECK_FALSE(n.contains(QString::fromUtf8("SDR BT.709 из HDR")));
        CHECK_FALSE(n.startsWith(QString::fromUtf8("Цветового пасса нет")));
    }
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    QPushButton* process = ButtonStarting(panel, QString::fromUtf8("Обработать"));
    REQUIRE(process);
    CHECK(process->isEnabled());
    CHECK(process->text() == QString::fromUtf8("Обработать · только кодирование"));
    auto* label = panel.findChild<QLabel*>("outNotes");
    REQUIRE(label);
    CHECK_FALSE(label->isHidden());
    CHECK(label->text().contains(QString::fromUtf8("принят BT.2020")));
    CHECK_FALSE(RunAloneButtons(panel).empty());
    for (QPushButton* b : RunAloneButtons(panel)) {  // TC-2: a stage of a PQ source runs alone too
        CHECK(b->isEnabled());
        CHECK(b->toolTip().startsWith(QString::fromUtf8("Только эта стадия")));
    }
    CHECK(EncodeStateOf(panel).contains(QString::fromUtf8("обновится")));  // the encode card: the run is on
    PreviewRunner runner(model, queue);
    const PreviewRunner::Availability preview = runner.availability({PreviewRunner::Kind::Frame, 0});
    CHECK_FALSE(preview.ok);
    CHECK(preview.text == QString::fromUtf8("Стадия «Улучшение» выключена"));  // NR's own gate, no colour block
    // an SDR source: no notes, the label hidden, the run on
    AppModel sdr(true);
    sdr.openVideo(Q(PqClip(d, "sdr.mkv", RawTags{1, 1, 1, 1, 0})));
    for (const char* s : {"depth", "flow", "nr", "fg", "scenes", "upscale"}) sdr.setStageEnabled(s, false);
    sdr.refreshPlan();
    CHECK(sdr.planNotes().isEmpty());
    CHECK(sdr.colourStop() == ColourStop::None);
    ProjectPanel sdrPanel(sdr, queue);
    sdrPanel.refresh();
    CHECK(sdrPanel.findChild<QLabel*>("outNotes")->isHidden());
    CHECK_FALSE(RunAloneButtons(sdrPanel).empty());
    for (QPushButton* b : RunAloneButtons(sdrPanel)) CHECK(b->isEnabled());
}

// TC-2 review r3: the viewport reads the source as its probe does from the first open in a process on. It takes the look a probe cached
// (FrameStore::VideoSource looks at no frame itself), and openVideo / openProject set the sources before their plan probes the source -
// reloadSources probes first. A mixed-signalling source (codec parameters PQ BT.2020, frames SDR BT.709: LayersDiffer) is shown by the
// SDR reading, not through the BT.2020 matrix of its tags; PQ keeps BT.2020; an SDR source reads as before
TEST_CASE("AppModel: the viewport reads a mixed-signalling source as its probe does from the first open on", "[app][hdr][regression]") {
    App();
    const auto d = Dir("hdr_viewport_look");
    // I24's clip: ProRes, colr 9/9/16, frame headers 1/1/1 - of an hour ago (a look at a file written in the last 2 s is not cached)
    const auto mixedClip = [&](const char* name) {
        ClipSpec s = Small("prores_ks", "yuv422p10le", 2);
        s.color = Tags(9, 9, 16);
        s.frameColor = [](int64_t) { return Tags(1, 1, 1); };
        const auto clip = WriteClip(d / name, s);
        std::filesystem::last_write_time(clip, std::filesystem::file_time_type::clock::now() - std::chrono::minutes(60));
        REQUIRE_FALSE(FirstLookIfCached(clip, FirstLook::Decode));  // nothing in this process has looked at it
        return clip;
    };
    const auto probed = [](const std::filesystem::path& clip) { return ResolveColor(VideoDecoder(clip, VideoDecoder::Probe()).Info()); };
    const auto viewportColour = [](AppModel& m) {
        const ViewportSource* s = m.store().FindSource("source");
        REQUIRE(s);
        REQUIRE(s->hasColor);
        return s->color;
    };
    {
        INFO("openVideo");
        const auto clip = mixedClip("mixed.mov");
        AppModel model(true);
        model.openVideo(Q(clip));
        const ColorInfo shown = viewportColour(model);
        const ColorPlan plan = probed(clip);
        REQUIRE(plan.codes == ColourStop::LayersDiffer);
        CHECK(model.colourStop() == ColourStop::LayersDiffer);
        CHECK(shown == plan.View());
        CHECK(shown.matrix != ColorMatrix::Bt2020);
    }
    {
        INFO("openProject");
        const auto clip = mixedClip("mixed_project.mov");
        Project p = Project::Create(clip, d / "passes");
        p.Save(d / "mixed.dlssvid.json");
        AppModel model(true);
        model.openProject(Q(d / "mixed.dlssvid.json"));
        const ColorInfo shown = viewportColour(model);
        const ColorPlan plan = probed(clip);
        REQUIRE(plan.codes == ColourStop::LayersDiffer);
        CHECK(shown == plan.View());
        CHECK(shown.matrix != ColorMatrix::Bt2020);
    }
    {
        INFO("PQ");
        const auto clip = PqClip(d, "pq.mkv", RawTags{9, 9, 16, 1, 0});
        AppModel model(true);
        model.openVideo(Q(clip));
        const ColorInfo shown = viewportColour(model);
        CHECK(shown == probed(clip).View());
        CHECK(shown.matrix == ColorMatrix::Bt2020);
    }
    {
        INFO("SDR");
        const auto clip = PqClip(d, "sdr.mkv", RawTags{1, 1, 1, 1, 0});
        AppModel model(true);
        model.openVideo(Q(clip));
        const ColorInfo shown = viewportColour(model);
        REQUIRE(probed(clip).legacy);
        CHECK(shown == ColorInfoFromStream(VideoDecoder(clip, VideoDecoder::Probe()).Info()));  // as before TC
        CHECK(shown.matrix == ColorMatrix::Bt709);
    }
}

// TC-2 review r10: the result video too - reloadSources probes it before the sources are set, as the source (FrameStore::VideoSource takes
// a cached look for every video: unprobed, the result read by its tags, or by whatever look another reader had cached). A mixed-signalling
// result (I24's clip) beside an SDR source is shown by its probe's View(), not through the BT.2020 matrix of its tags
TEST_CASE("AppModel: the viewport reads a mixed-signalling result as its probe does", "[app][hdr][regression]") {
    App();
    const auto d = Dir("hdr_viewport_result_look");
    ClipSpec s = Small("prores_ks", "yuv422p10le", 2);
    s.color = Tags(9, 9, 16);
    s.frameColor = [](int64_t) { return Tags(1, 1, 1); };
    const auto result = WriteClip(d / "mixed_result.mov", s);
    std::filesystem::last_write_time(result, std::filesystem::file_time_type::clock::now() - std::chrono::minutes(60));  // settled
    REQUIRE_FALSE(FirstLookIfCached(result, FirstLook::Decode));  // nothing in this process has looked at it
    const auto source = PqClip(d, "sdr.mkv", RawTags{1, 1, 1, 1, 0});
    Project p = Project::Create(source, d / "passes");
    p.resultVideo = result;
    p.Save(d / "result.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "result.dlssvid.json"));
    const ViewportSource* shownSource = model.store().FindSource("result");
    REQUIRE(shownSource);
    REQUIRE(shownSource->hasColor);
    const ColorInfo shown = shownSource->color;
    const ColorPlan plan = ResolveColor(VideoDecoder(result, VideoDecoder::Probe()).Info());
    REQUIRE(plan.codes == ColourStop::LayersDiffer);
    CHECK(shown == plan.View());
    CHECK(shown.matrix != ColorMatrix::Bt2020);
}

// TASK-0082 (A6): wide gamut SDR processes as its codes under its tags - no stop, no SDR from HDR, the tooltip says it; into a container
// without colour tags it is refused before any stage, and the cards say the output's refusal (the said kind - not the source's stop)
TEST_CASE("A wide-gamut source processes as codes with its tooltip", "[app][hdr]") {
    App();
    const auto d = Dir("hdr_wide");
    const auto wide = PqClip(d, "wide.mkv", RawTags{9, 9, 2, 1, 0});  // BT.2020 without a curve: BT.709's filled
    auto bicubic = [](AppModel& m) {
        for (const char* s : {"depth", "flow", "nr", "fg", "scenes"}) m.setStageEnabled(s, false);
        m.setStageEnabled("upscale", true);
        m.setStageParams("upscale", {{"backend", "bicubic"}});
        m.refreshPlan();
    };
    AppModel model(true);
    model.openVideo(Q(wide));
    bicubic(model);
    CHECK(model.colourStop() == ColourStop::None);
    CHECK(model.colourStopAll() == ColourStop::None);
    CHECK_FALSE(model.colourStopSaid());
    CHECK(model.planError().isEmpty());
    CHECK(model.planNotes().contains(QString::fromUtf8("Неуказанные теги цвета записываются по классу источника: матрица bt2020nc, охват bt2020, кривая bt709")));
    for (const QString& n : model.planNotes()) {
        CHECK_FALSE(n.contains(QString::fromUtf8("SDR BT.709 из HDR")));
        CHECK_FALSE(n.contains(QString::fromUtf8("HDR")));  // no HDR promised of an SDR grade
    }
    TaskQueue queue;
    {
        ProjectPanel panel(model, queue);
        panel.refresh();
        QPushButton* process = ButtonStarting(panel, QString::fromUtf8("Обработать"));
        REQUIRE(process);
        CHECK(process->isEnabled());
        CHECK(process->text() == QString::fromUtf8("Обработать · 1 стадия"));
        CHECK_FALSE(RunAloneButtons(panel).empty());
        for (QPushButton* b : RunAloneButtons(panel)) CHECK(b->isEnabled());
    }
    CHECK(model.cardState("upscale").state == QString::fromUtf8("будет посчитано"));
    PreviewRunner runner(model, queue);
    CHECK(runner.availability({PreviewRunner::Kind::Frame, 0}).text == QString::fromUtf8("Стадия «Улучшение» выключена"));
    QString tip;
    CHECK(SourceColourText(model.sourceInfo().color, &tip) == QString::fromUtf8("BT.2020 SDR"));
    CHECK(tip.contains(QString::fromUtf8("Обработка: коды как есть, под тегами источника")));
    CHECK_FALSE(tip.contains(QString::fromUtf8("SDR BT.709 из HDR")));
    CHECK_FALSE(tip.contains(QString::fromUtf8("Вьюпорт пока показывает HDR")));
    // into AVI: refused by Prepare before any stage (I31) - every card says the container, as the encode card does
    Project p = Project::Create(wide, d / "passes_avi");
    p.resultVideo = d / "wide_result.avi";
    p.Save(d / "avi.dlssvid.json");
    AppModel avi(true);
    avi.openProject(Q(d / "avi.dlssvid.json"));
    bicubic(avi);
    CHECK(avi.colourStop() == ColourStop::None);
    CHECK(avi.colourStopAll() == ColourStop::None);
    CHECK(avi.colourStopSaid());
    CHECK(avi.colourStopSaidKind() == ColourStop::NoContainerTags);
    CHECK(avi.planError().startsWith(QString::fromUtf8("Этот контейнер не хранит теги цвета: ролик BT.2020 SDR пишется только в .mp4, .mov или .mkv")));
    CHECK(avi.cardState("upscale").state == QString::fromUtf8("контейнер не хранит теги цвета"));
    ProjectPanel aviPanel(avi, queue);
    aviPanel.refresh();
    CHECK(EncodeStateOf(aviPanel) == QString::fromUtf8("контейнер не хранит теги цвета"));
}

// TASK-0082 (A4): a pass of the same file read in another colour (made before TC-2: labelled by the layout alone) - the stage card and the
// NR preview say so, not «другой исходник» / «входы пересчитаны»; another layout or turn, or another file at the path (review r1 of TC-2),
// is still said as before
TEST_CASE("The card and the NR preview name a changed colour reading", "[app][hdr]") {
    // the NR preview's key: its colour pass remade under the new label changes the inputs too - the colour reading is named first
    auto key = [](const char* label, const char* input) {
        return std::string(R"({"inputs":{"color_sr":")") + input + R"("},"masks":{},"params":{"intensity":1},"source_format":")" + label +
               R"(","tool":{"dll":"d1"}})";
    };
    const QString hdr = QString::fromUtf8("изменилось чтение цвета HDR-источника");
    const QString other = QString::fromUtf8("изменилось чтение цвета источника");
    const QString inputs = QString::fromUtf8("входы пересчитаны");
    NrPreviewJob shown, now;
    shown.keyJson = key("yuv420p10", "a");
    now.keyJson = key("yuv420p10+c.pq.sdr1", "b");
    CHECK(NrPreviewStaleReason(shown, now, false) == hdr);
    now.keyJson = key("yuv420p10+c.pq.sdr1", "a");  // the label alone
    CHECK(NrPreviewStaleReason(shown, now, false) == hdr);
    now.keyJson = key("yuv420p10+c.2020", "b");  // wide gamut, log: no «HDR»
    CHECK(NrPreviewStaleReason(shown, now, false) == other);
    now.keyJson = key("yuv420p10+c.log", "b");
    CHECK(NrPreviewStaleReason(shown, now, false) == other);
    shown.keyJson = key("yuv420p10+c.pq.sdr1", "a");  // PQ read as HLG now: HDR on both sides
    now.keyJson = key("yuv420p10+c.hlg.sdr1", "b");
    CHECK(NrPreviewStaleReason(shown, now, false) == hdr);
    shown.keyJson = key("yuv420p", "a");  // the 8-bit layout of a pass without a label: another source's
    now.keyJson = key("yuv420p10+c.pq.sdr1", "b");
    CHECK(NrPreviewStaleReason(shown, now, false) == inputs);
    shown.keyJson = key("yuv420p10", "a");  // turned as well
    now.keyJson = key("yuv420p10+r90+c.pq.sdr1", "b");
    CHECK(NrPreviewStaleReason(shown, now, false) == inputs);
    now.keyJson = key("yuv420p10", "b");  // the same reading, other inputs
    CHECK(NrPreviewStaleReason(shown, now, false) == inputs);
    // another file at the source's path (its hash in the key, as the stage card's): not a colour reading of the same file
    auto keyOf = [&](const char* label, const char* input, const char* source) {
        return std::string(R"({"source":")") + source + R"(",)" + key(label, input).substr(1);
    };
    shown.keyJson = keyOf("yuv420p10", "a", "h1");
    now.keyJson = keyOf("yuv420p10+c.pq.sdr1", "b", "h2");
    CHECK(NrPreviewStaleReason(shown, now, false) == inputs);
    now.keyJson = keyOf("yuv420p10+c.pq.sdr1", "a", "h2");  // the label and the file alone
    CHECK(NrPreviewStaleReason(shown, now, false) == inputs);
    now.keyJson = keyOf("yuv420p10+c.pq.sdr1", "b", "h1");  // the same file
    CHECK(NrPreviewStaleReason(shown, now, false) == hdr);

    // the stage card: a PQ project whose depth the build before made (its label without the guide token)
    App();
    const auto d = Dir("colour_reading_cards");
    Project p = Project::Create(PqClip(d, "pq.mkv", RawTags{9, 9, 16, 1, 0}), d / "passes");
    for (auto& st : p.stages) {
        st.enabled = st.name == "depth";
        if (st.name == "depth") st.params["backend"] = "stub";
    }
    p.resultVideo = d / "result.mkv";
    p.codec = "ffv1";
    p.Save(d / "proj.dlssvid.json");
    std::string out;
    REQUIRE(Subprocess::Run({DLSSVID_CLI_PATH, "process", "--project", (d / "proj.dlssvid.json").string(), "--warp", "--disable-unavailable"}, &out) == 0);
    auto relabel = [&](const std::string& label) {
        Manifest m = Manifest::Load(d / "passes" / "depth_dlss");
        m.sourceFormat = label;
        m.fingerprint = ComputeFingerprint("depth", m.sourceHash, m.paramsCanonical, m.inputs, ToolInfo::FromJson(m.tool), label).value;
        m.Save(d / "passes" / "depth_dlss");
    };
    auto depthCard = [&] {
        AppModel model(true);
        model.openProject(Q(d / "proj.dlssvid.json"));
        model.refreshPlan();
        return model.cardState("depth").state;
    };
    REQUIRE(Manifest::Load(d / "passes" / "depth_dlss").sourceFormat == "yuv420p10+g.pq.sdr1");
    CHECK(depthCard() == QString::fromUtf8("переиспользуется"));
    relabel("yuv420p10");
    CHECK(depthCard() == QString::fromUtf8("пересчёт: ") + hdr);
    relabel("yuv420p");  // the layout differs too: another source, as before TC-2
    CHECK(depthCard() == QString::fromUtf8("другой исходник"));
}

// ---- TASK-0083 (HDR step TC-3): the result's colour and the versions of another reading in the GUI ------------------------------------

namespace {
// The versions panel's state labels by {the pass as the panel names it, whether the version is the current one} (column 5 of its grid)
std::map<std::pair<QString, bool>, QLabel*> VersionStates(ProjectPanel& panel) {
    std::map<std::pair<QString, bool>, QLabel*> out;
    for (QLabel* l : panel.findChildren<QLabel*>()) {
        const bool current = l->text().startsWith(QString::fromUtf8("текущая"));
        if (!current && !l->text().startsWith(QString::fromUtf8("предыдущая"))) continue;
        auto* grid = l->parentWidget() ? qobject_cast<QGridLayout*>(l->parentWidget()->layout()) : nullptr;
        if (!grid || grid->indexOf(l) < 0) continue;
        int row = 0, col = 0, rows = 0, cols = 0;
        grid->getItemPosition(grid->indexOf(l), &row, &col, &rows, &cols);
        QLayoutItem* name = grid->itemAtPosition(row, 0);
        if (col != 5 || !name || !qobject_cast<QLabel*>(name->widget())) continue;
        out[{qobject_cast<QLabel*>(name->widget())->text(), current}] = l;
    }
    return out;
}
// A pass of `kind` (two frames) in `dir` whose manifest records the source label `label`
void WriteLabelledPass(const std::filesystem::path& dir, PassKind kind, const char* label) {
    {
        PassWriter w(dir, Manifest::ForPass(kind, 64, 48, FileFormat::Exr));
        for (int f = 0; f < 2; ++f) w.WriteFrame(f, MakePassImage(kind, 64, 48));
        w.Finish();
    }
    Manifest m = Manifest::Load(dir);
    m.sourceFormat = label;
    m.Save(dir);
}
// A project of the clip `name`.mkv in `d` (its colour tags `tags`) over the same passes in `name`_passes - versions of each stage's
// passes made from several readings of the source's colour, an unlabelled one, a folder of the user's -, every stage off, opened in
// `model` with its plan built
void OpenVersionsProject(AppModel& model, const std::filesystem::path& d, const std::string& name, RawTags tags) {
    const auto root = d / (name + "_passes");
    WriteLabelledPass(root / "color_sr", PassKind::ColorSr, "yuv420p10+c.pq.sdr1");
    REQUIRE(RetirePassVersion(root, "color_sr"));
    WriteLabelledPass(root / "color_sr", PassKind::ColorSr, "yuv420p10");  // current: `process` before TC-2
    WriteLabelledPass(root / "color_nr", PassKind::ColorNr, "yuv420p10");
    REQUIRE(RetirePassVersion(root, "color_nr"));
    WriteLabelledPass(root / "color_nr", PassKind::ColorNr, "yuv420p10+c.pq.sdr1");
    WriteLabelledPass(root / "depth_dlss", PassKind::DepthDlss, "yuv420p10+g.pq.sdr1");
    REQUIRE(RetirePassVersion(root, "depth_dlss"));
    WriteLabelledPass(root / "depth_dlss", PassKind::DepthDlss, "yuv420p10+c.pq.sdr1");  // a guide with the colour stages' token
    WriteLabelledPass(root / "mv_dlss", PassKind::MvDlss, "yuv420p10");
    WriteLabelledPass(root / "color_fg", PassKind::ColorFg, "");
    WriteLabelledPass(root / "my_pass", PassKind::ColorSr, "yuv420p10");  // a folder of the user's: no stage
    Project p = Project::Create(PqClip(d, (name + ".mkv").c_str(), tags), root);
    for (auto& st : p.stages) st.enabled = false;
    p.resultVideo = d / (name + "_result.mkv");
    p.codec = "ffv1";
    p.Save(d / (name + ".dlssvid.json"));
    model.openProject(Q(d / (name + ".dlssvid.json")));
    model.refreshPlan();
    REQUIRE(model.planError().isEmpty());
}
}  // namespace

// TASK-0083 (A8): «Что получится» names the result's colour off the SDR path - SDR BT.709 from HDR, the codes under the source's tags, the
// source as it is (with its HDR for PQ / HLG only: ред. №22) - in TC-2's words, and hides the row for an SDR source and without a plan
TEST_CASE("The outcome card names the result's colour", "[app][hdr]") {
    using D = PlanColour::Domain;
    auto of = [](RawTags tags, std::string_view layout = "420", std::function<void(ColourLayers&)> more = {}) {
        ColourLayers in;
        in.stream = in.container = tags;
        if (more) more(in);
        return SourceColorOf(in, layout, "hevc");
    };
    const QString sdrPq = QString::fromUtf8("SDR BT.709 из HDR PQ");
    const QString codes = QString::fromUtf8("коды как есть, под тегами источника");
    const QString asIsHdr = QString::fromUtf8("как есть, с HDR");
    const QString asIsTags = QString::fromUtf8("как есть, с его тегами цвета");
    // the texts of every domain (no compiler warns of a domain without its case)
    const SourceColor pq = of(RawTags{9, 9, 16, 1, 0}), hlg = of(RawTags{9, 9, 18, 1, 0}), p3 = of(RawTags{9, 12, 16, 1, 0});
    const SourceColor wide = of(RawTags{9, 9, 2, 1, 0}), wideByMatrix = of(RawTags{9, 12, 1, 1, 0}), log = of(RawTags{9, 9, 9, 1, 0});
    const SourceColor split = of(RawTags{9, 9, 16, 1, 0}, "422", [](ColourLayers& in) {  // ProRes: the frame header SDR, colr PQ
        FirstLookColor f;
        f.how = FirstLook::Decode;
        f.tags = RawTags{1, 1, 1, 1, 0};
        in.first = f;
    });
    REQUIRE(pq.cls == SourceClass::Pq);
    REQUIRE(hlg.cls == SourceClass::Hlg);
    REQUIRE(wide.cls == SourceClass::Wide);
    REQUIRE(wideByMatrix.cls == SourceClass::Wide);  // BT.2020's matrix under P3 primaries
    REQUIRE(log.cls == SourceClass::Log);
    REQUIRE(ProcessStopOf(p3) == ColourStop::OtherGamut);
    REQUIRE(ProcessStopOf(split) == ColourStop::LayersDiffer);
    CHECK(ResultColourText(pq, PlanColour{D::SdrFromHdr, ColorTags{1, 1, 1, 1}}) == sdrPq);
    CHECK(ResultColourText(hlg, PlanColour{D::SdrFromHdr, ColorTags{1, 1, 1, 1}}) == QString::fromUtf8("SDR BT.709 из HDR HLG"));
    for (const SourceColor* c : {&wide, &wideByMatrix, &log}) {
        CHECK(ResultColourText(*c, PlanColour{D::Codes, WrittenTags(*c)}) == codes);  // no «BT.2020»: P3 primaries keep theirs
        CHECK(ResultColourText(*c, PlanColour{D::AsIs, WrittenTags(*c)}) == asIsTags);  // no «HDR» of an SDR grade
    }
    for (const SourceColor* c : {&pq, &hlg, &p3}) CHECK(ResultColourText(*c, PlanColour{D::AsIs, WrittenTags(*c)}) == asIsHdr);
    CHECK(ResultColourText(split, PlanColour{D::AsIs, WrittenTags(split)}) == asIsTags);  // read by its first frame: SDR

    App();
    const auto d = Dir("outcome_colour");
    TaskQueue queue;
    auto stages = [](AppModel& m, const char* on) {  // `on` alone (nullptr: every stage off)
        for (const char* s : {"depth", "flow", "nr", "fg", "scenes", "upscale"}) m.setStageEnabled(s, false);
        if (on) m.setStageEnabled(on, true);
        m.setStageParams("upscale", {{"backend", "bicubic"}});
        m.refreshPlan();
    };
    // PQ, bicubic: SDR BT.709 from HDR, tagged BT.709 with the source's range
    AppModel model(true);
    model.openVideo(Q(PqClip(d, "pq.mkv", RawTags{9, 9, 16, 1, 0})));
    stages(model, "upscale");
    REQUIRE(model.planError().isEmpty());
    REQUIRE(model.plan().colour);
    CHECK(*model.plan().colour == PlanColour{D::SdrFromHdr, ColorTags{1, 1, 1, 1}});
    ProjectPanel panel(model, queue);
    panel.refresh();
    auto* row = panel.findChild<QLabel*>("outColour");
    auto* name = panel.findChild<QLabel*>("outColourName");
    REQUIRE(row);
    REQUIRE(name);
    CHECK(name->text() == QString::fromUtf8("Цвет"));
    CHECK_FALSE(row->isHidden());
    CHECK_FALSE(name->isHidden());
    CHECK(row->text() == sdrPq);
    // every stage off: passed through as it is - with no stage there is no encode.as_is note, the row is what says it
    stages(model, nullptr);
    panel.refresh();
    REQUIRE(model.plan().colour);
    CHECK(model.plan().colour->domain == D::AsIs);
    CHECK(model.plan().colour->tags == WrittenTags(model.sourceInfo().color));
    CHECK(row->text() == asIsHdr);
    CHECK_FALSE(row->isHidden());
    CHECK_FALSE(name->isHidden());
    // the scenes alone (a guide, no colour pass): as it is again
    stages(model, "scenes");
    panel.refresh();
    CHECK(model.planError().isEmpty());
    REQUIRE(model.plan().colour);
    CHECK(model.plan().colour->domain == D::AsIs);
    CHECK(row->text() == asIsHdr);
    CHECK_FALSE(row->isHidden());
    // review r1 of TC-3: a stage's refusal is no plan error - the plan is built and says the result's colour, so the row stays, as
    // «Видео» and «Время» do, and `process --plan` prints its `colour:` (NR reads a depth of the stage off made by `process` before TC-2)
    {
        const auto guide = model.project().passesRoot / "depth_dlss";
        {
            PassWriter w(guide, Manifest::ForPass(PassKind::DepthDlss, 64, 48, FileFormat::Exr));
            for (int f = 0; f < 2; ++f) w.WriteFrame(f, MakePassImage(PassKind::DepthDlss, 64, 48));
            w.Finish();
        }
        Manifest m = Manifest::Load(guide);
        m.sourceFormat = "yuv420p10";
        m.Save(guide);
        stages(model, "nr");
        model.setStageParams("nr", {{"backend", "stub"}});
        model.refreshPlan();
        panel.refresh();
        CHECK(model.planError().isEmpty());
        CHECK(model.planBlocker() ==
              QString::fromUtf8("Пасс depth_dlss (стадия «Глубина») сделан до учёта цвета HDR-источника: включите эту стадию или удалите пасс"));
        REQUIRE(model.plan().colour);
        CHECK(*model.plan().colour == PlanColour{D::SdrFromHdr, ColorTags{1, 1, 1, 1}});
        CHECK(row->text() == sdrPq);
        CHECK_FALSE(row->isHidden());
        CHECK_FALSE(name->isHidden());
        CHECK(panel.findChild<QLabel*>("outVideo")->text() != QString("—"));
        bool blockerShown = false;  // the refusal under «Что получится», with the row
        for (QLabel* l : panel.findChildren<QLabel*>())
            if (l->text() == model.planBlocker() && !l->isHidden()) blockerShown = true;
        CHECK(blockerShown);
        std::filesystem::remove_all(guide);
    }
    // P3 PQ in the same panel: bicubic stops it - no plan, the row hidden; with every stage off it is passed through with its HDR
    model.openVideo(Q(PqClip(d, "p3.mkv", RawTags{9, 12, 16, 1, 0})));
    stages(model, "upscale");
    panel.refresh();
    CHECK_FALSE(model.planError().isEmpty());
    CHECK_FALSE(model.plan().colour);
    CHECK(row->isHidden());
    CHECK(name->isHidden());
    stages(model, nullptr);
    panel.refresh();
    CHECK(model.planError().isEmpty());
    REQUIRE(model.plan().colour);
    CHECK(model.plan().colour->domain == D::AsIs);
    CHECK(row->text() == asIsHdr);
    CHECK_FALSE(row->isHidden());
    // an SDR source in the same panel: no colour, the shown row hidden again - with a stage and without
    model.openVideo(Q(PqClip(d, "sdr.mkv", RawTags{1, 1, 1, 1, 0})));
    for (const char* on : {"upscale", static_cast<const char*>(nullptr)}) {
        stages(model, on);
        panel.refresh();
        CHECK(model.planError().isEmpty());
        CHECK_FALSE(model.plan().colour);
        CHECK(row->isHidden());
        CHECK(name->isHidden());
    }

    // wide gamut: its codes with a stage, as it is with its tags without one - and no «HDR» in the row or the notes (ред. №22)
    AppModel wideModel(true);
    wideModel.openVideo(Q(PqClip(d, "wide.mkv", RawTags{9, 9, 2, 1, 0})));
    ProjectPanel widePanel(wideModel, queue);
    auto* wideRow = widePanel.findChild<QLabel*>("outColour");
    REQUIRE(wideRow);
    for (const bool upscale : {true, false}) {
        stages(wideModel, upscale ? "upscale" : nullptr);
        widePanel.refresh();
        REQUIRE(wideModel.planError().isEmpty());
        REQUIRE(wideModel.plan().colour);
        CHECK(*wideModel.plan().colour == PlanColour{upscale ? D::Codes : D::AsIs, ColorTags{1, 9, 9, 1}});  // BT.709's curve filled
        CHECK(wideRow->text() == (upscale ? codes : asIsTags));
        CHECK_FALSE(wideRow->isHidden());
        CHECK_FALSE(widePanel.findChild<QLabel*>("outColourName")->isHidden());
        CHECK_FALSE(wideRow->text().contains(QString::fromUtf8("HDR")));
        CHECK_FALSE(widePanel.findChild<QLabel*>("outNotes")->text().contains(QString::fromUtf8("HDR")));
    }
}

// TASK-0083 (A9): the versions panel marks a version of a stage's pass made from another reading of the source's colour, in TC-2's words -
// its label against the one the plan's reading gives the passes of the stage's role; the current version too (a stage that is off says it
// nowhere else). No mark for a folder of the user's (no stage), another layout or turn, an SDR source and a stopped one
TEST_CASE("The versions panel marks passes made before HDR was read", "[app][hdr]") {
    const QString hdr = QString::fromUtf8("сделан до учёта цвета HDR-источника");
    const QString before = QString::fromUtf8("сделан до учёта цвета источника");
    const QString other = QString::fromUtf8("сделан при другом чтении цвета источника");
    const QString unlabelled = QString::fromUtf8("без метки цвета источника");
    // the rule
    CHECK(VersionColourText("yuv420p10", "yuv420p10+c.pq.sdr1") == hdr);  // `process` before TC-2
    CHECK(VersionColourText("yuv420p10", "yuv420p10+g.hlg.sdr1") == hdr);
    CHECK(VersionColourText("yuv420p10+r90", "yuv420p10+r90+g.pq.sdr1") == hdr);  // the same turn: a turn is no token
    CHECK(VersionColourText("yuv420p10", "yuv420p10+c.2020") == before);  // wide gamut, log: not «HDR»
    CHECK(VersionColourText("yuv420p10", "yuv420p10+g.log") == before);
    CHECK(VersionColourText("yuv420p10+c.hlg.sdr1", "yuv420p10+c.pq.sdr1") == other);
    CHECK(VersionColourText("yuv420p10+c.pq.sdr1", "yuv420p10+g.pq.sdr1") == other);  // the other role
    CHECK(VersionColourText("yuv420p10+c.pq.sdr1", "yuv420p10+c.2020") == other);
    CHECK(VersionColourText("", "yuv420p10+c.pq.sdr1") == unlabelled);  // an earlier standalone command's, imported
    CHECK(VersionColourText("", "yuv420p10+g.2020") == unlabelled);
    CHECK(VersionColourText("yuv420p10+c.pq.sdr1", "yuv420p10+c.pq.sdr1").isEmpty());
    CHECK(VersionColourText("yuv420p", "yuv420p10+c.pq.sdr1").isEmpty());  // another layout: another source
    CHECK(VersionColourText("yuv444p10+c.hlg.sdr1", "yuv420p10+c.pq.sdr1").isEmpty());
    CHECK(VersionColourText("yuv420p10+r90", "yuv420p10+c.pq.sdr1").isEmpty());  // another turn: it says itself
    CHECK(VersionColourText("yuv420p10", "yuv420p10+r90+c.pq.sdr1").isEmpty());
    for (const char* made : {"", "yuv420p", "yuv420p10", "yuv420p10+c.pq.sdr1"}) CHECK(VersionColourText(made, "").isEmpty());  // SDR, a stop

    // a project of each source over the same passes, every stage off
    App();
    const auto d = Dir("versions_colour");
    auto stateOf = [](const std::map<std::pair<QString, bool>, QLabel*>& states, const char* pass, bool current) {
        const auto it = states.find({HumanSourceName(pass), current});
        return it == states.end() ? QString("(no row)") : it->second->text();
    };
    auto toneOf = [](const std::map<std::pair<QString, bool>, QLabel*>& states, const char* pass, bool current) {
        const auto it = states.find({HumanSourceName(pass), current});
        return it == states.end() ? QString("(no row)") : it->second->property("role").toString();
    };
    const QString now = QString::fromUtf8("текущая"), previous = QString::fromUtf8("предыдущая"), sep = QString::fromUtf8(" · ");
    TaskQueue queue;

    // PQ: the labels of the two roles, a mark for each version made otherwise
    AppModel pq(true);
    OpenVersionsProject(pq, d, "pq", RawTags{9, 9, 16, 1, 0});
    CHECK(pq.colourLabel() == "yuv420p10+c.pq.sdr1");
    CHECK(pq.guideLabel() == "yuv420p10+g.pq.sdr1");
    {
        ProjectPanel panel(pq, queue);
        panel.refresh();
        const auto states = VersionStates(panel);
        CHECK(states.size() == 9);
        CHECK(stateOf(states, "color_sr", true) == now + sep + hdr);  // the stage off: said here only
        CHECK(toneOf(states, "color_sr", true) == "warn");
        CHECK(stateOf(states, "color_sr", false) == previous);
        CHECK(stateOf(states, "color_nr", true) == now);
        CHECK(toneOf(states, "color_nr", true) == "muted");  // unmarked: as before TC-3
        CHECK(stateOf(states, "color_nr", false) == previous + sep + hdr);
        CHECK(toneOf(states, "color_nr", false) == "muted");  // a marked previous version: the stage does not read it
        CHECK(stateOf(states, "depth_dlss", true) == now + sep + other);  // the guides' reading, not the colour stages'
        CHECK(toneOf(states, "depth_dlss", true) == "warn");
        CHECK(stateOf(states, "depth_dlss", false) == previous);
        CHECK(stateOf(states, "mv_dlss", true) == now + sep + hdr);
        CHECK(stateOf(states, "color_fg", true) == now + sep + unlabelled);
        CHECK(stateOf(states, "my_pass", true) == now);
        CHECK(toneOf(states, "my_pass", true) == "muted");
    }
    // upscale on: its current version is replaced, and the mark stays - the longest state; a marked state wraps by words, the others
    // keep one line (that it fits the panel at its least width, 900 px, is measured with the system's fonts: the next TEST_CASE)
    pq.setStageEnabled("upscale", true);
    pq.setStageParams("upscale", {{"backend", "bicubic"}});
    pq.refreshPlan();
    REQUIRE(pq.planError().isEmpty());
    {
        ProjectPanel panel(pq, queue);
        panel.refresh();
        const auto states = VersionStates(panel);
        CHECK(stateOf(states, "color_sr", true) == now + QString::fromUtf8(" · будет заменена") + sep + hdr);
        CHECK(toneOf(states, "color_sr", true) == "warn");
        CHECK(states.size() == 9);
        for (const auto& [key, label] : states) {
            const bool marked = label->text().contains(QString::fromUtf8("сделан")) || label->text().contains(QString::fromUtf8("метки"));
            CHECK(label->wordWrap() == marked);
        }
    }
    // the same model on a project of those passes whose video is missing: no probe, no labels (nor their hash) - the versions are listed
    // unmarked (a plan failing after the probe keeps the labels: review r2 below)
    {
        Project p = Project::Create(d / "missing.mkv", d / "pq_passes");
        p.Save(d / "missing.dlssvid.json");
        REQUIRE_FALSE(pq.labelsHash().empty());  // the PQ project's, as it was
        pq.openProject(Q(d / "missing.dlssvid.json"));
        pq.refreshPlan();
        CHECK_FALSE(pq.planError().isEmpty());
        CHECK(pq.colourLabel().empty());
        CHECK(pq.guideLabel().empty());
        CHECK(pq.labelsHash().empty());
        ProjectPanel panel(pq, queue);
        panel.refresh();
        const auto states = VersionStates(panel);
        CHECK(states.size() == 9);
        for (const auto& [key, label] : states) CHECK_FALSE(label->text().contains(QString::fromUtf8("сделан")));
    }
    // review r1 of TC-3: the versions of another file at the source's path (their hash; the stage card says «другой исходник») are not
    // marked - those of this file are, as those that record no hash above
    {
        auto rehash = [&](const std::string& hash) {
            for (const auto& v : ListPassVersions(d / "pq_passes")) {
                Manifest m = Manifest::Load(v.dir);
                m.sourceHash = hash;
                m.Save(v.dir);
            }
        };
        AppModel model(true);
        model.openProject(Q(d / "pq.dlssvid.json"));
        model.refreshPlan();
        REQUIRE(model.planError().isEmpty());
        REQUIRE_FALSE(model.plan().sourceHash.empty());
        REQUIRE(model.colourLabel() == "yuv420p10+c.pq.sdr1");
        CHECK(model.labelsHash() == model.plan().sourceHash);  // the labels' hash: the plan's
        rehash("sha256:" + std::string(64, 'e'));
        for (const auto& v : ListPassVersions(d / "pq_passes")) CHECK(v.sourceHash == "sha256:" + std::string(64, 'e'));
        {
            ProjectPanel panel(model, queue);
            panel.refresh();
            const auto states = VersionStates(panel);
            CHECK(states.size() == 9);
            CHECK(stateOf(states, "color_sr", true) == now);
            CHECK(toneOf(states, "color_sr", true) == "muted");
            CHECK(stateOf(states, "color_nr", false) == previous);
            CHECK(stateOf(states, "depth_dlss", true) == now);
            CHECK(stateOf(states, "color_fg", true) == now);
            for (const auto& [key, label] : states) {
                CHECK_FALSE(label->text().contains(QString::fromUtf8("сделан")));
                CHECK_FALSE(label->text().contains(QString::fromUtf8("метки")));
            }
        }
        rehash(model.plan().sourceHash);  // this file's: marked as without a hash
        {
            ProjectPanel panel(model, queue);
            panel.refresh();
            const auto states = VersionStates(panel);
            CHECK(stateOf(states, "color_sr", true) == now + sep + hdr);
            CHECK(toneOf(states, "color_sr", true) == "warn");
            CHECK(stateOf(states, "color_nr", false) == previous + sep + hdr);
            CHECK(stateOf(states, "depth_dlss", true) == now + sep + other);
            CHECK(stateOf(states, "color_fg", true) == now + sep + unlabelled);
        }
        // review r2 of TC-3: a plan that fails after the probe - a result in a container without colour tags (every stage off), a
        // parameter the schema refuses - has no hash of its own and keeps the labels: the hash they were read with tells the versions of
        // another file apart all the same, and those of this file are marked
        const std::string mine = model.plan().sourceHash;
        {
            Project p = Project::Load(d / "pq.dlssvid.json");
            p.resultVideo = d / "pq_result.avi";
            p.Save(d / "pq_avi.dlssvid.json");
        }
        AppModel avi(true);
        avi.openProject(Q(d / "pq_avi.dlssvid.json"));
        avi.refreshPlan();
        CHECK(avi.colourStopSaidKind() == ColourStop::NoContainerTags);
        model.setStageEnabled("nr", true);
        model.setStageParams("nr", nlohmann::json{{"backend", "stub"}, {"intensity", 9}});
        model.refreshPlan();
        CHECK(model.planError().contains("nr.intensity"));
        for (AppModel* failed : {&avi, &model}) {
            INFO((failed == &avi ? "avi" : "nr.intensity"));
            CHECK_FALSE(failed->planError().isEmpty());
            CHECK(failed->plan().sourceHash.empty());  // the plan's own: none
            CHECK(failed->colourLabel() == "yuv420p10+c.pq.sdr1");
            CHECK(failed->guideLabel() == "yuv420p10+g.pq.sdr1");
            CHECK(failed->labelsHash() == mine);
            rehash("sha256:" + std::string(64, 'e'));
            {
                ProjectPanel panel(*failed, queue);
                panel.refresh();
                const auto states = VersionStates(panel);
                CHECK(states.size() == 9);
                CHECK(stateOf(states, "color_sr", true) == now);
                CHECK(toneOf(states, "color_sr", true) == "muted");
                CHECK(stateOf(states, "color_nr", false) == previous);
                CHECK(stateOf(states, "depth_dlss", true) == now);
                for (const auto& [key, label] : states) {
                    CHECK_FALSE(label->text().contains(QString::fromUtf8("сделан")));
                    CHECK_FALSE(label->text().contains(QString::fromUtf8("метки")));
                }
            }
            rehash(mine);
            {
                ProjectPanel panel(*failed, queue);
                panel.refresh();
                const auto states = VersionStates(panel);
                CHECK(stateOf(states, "color_sr", true) == now + sep + hdr);
                CHECK(toneOf(states, "color_sr", true) == "warn");
                CHECK(stateOf(states, "color_nr", false) == previous + sep + hdr);
                CHECK(stateOf(states, "depth_dlss", true) == now + sep + other);
                CHECK(stateOf(states, "color_fg", true) == now + sep + unlabelled);
            }
        }
        rehash("");
    }
    // review r1 of TC-3: a restore - «Вернуть» on the version `process` made before TC-2, its run of the stage in the history under the
    // fingerprint the plan wants: the card is «вернётся версия …» (tone ok), the current version is marked - never «совпадает» with it
    {
        const auto root = d / "restore_passes";
        Project p = Project::Create(PqClip(d, "restore.mkv", RawTags{9, 9, 16, 1, 0}), root);
        for (auto& st : p.stages) {
            st.enabled = st.name == "upscale";
            if (st.name == "upscale") st.params["backend"] = "bicubic";
        }
        p.resultVideo = d / "restore_result.mkv";
        p.codec = "ffv1";
        p.Save(d / "restore.dlssvid.json");
        auto upscaleOf = [](const AppModel& model) -> const StageDecision* {
            for (const auto& s : model.plan().stages)
                if (s.name == "upscale") return &s;
            return nullptr;
        };
        std::string fp, hash;
        {
            AppModel model(true);
            model.openProject(Q(d / "restore.dlssvid.json"));
            model.refreshPlan();
            REQUIRE(model.planError().isEmpty());
            REQUIRE(upscaleOf(model));
            REQUIRE(upscaleOf(model)->sourceFormat == "yuv420p10+c.pq.sdr1");
            fp = upscaleOf(model)->fingerprint;
            hash = model.plan().sourceHash;
        }
        auto signed_ = [&](const char* label, const std::string& fingerprint) {
            WriteLabelledPass(root / "color_sr", PassKind::ColorSr, label);
            Manifest m = Manifest::Load(root / "color_sr");
            m.fingerprint = fingerprint;
            m.sourceHash = hash;
            m.Save(root / "color_sr");
        };
        signed_("yuv420p10+c.pq.sdr1", fp);  // TC-2's run of the stage
        REQUIRE(RetirePassVersion(root, "color_sr"));
        signed_("yuv420p10", "sha256:" + std::string(64, 'a'));  // brought back by «Вернуть»
        AppModel model(true);
        model.openProject(Q(d / "restore.dlssvid.json"));
        model.refreshPlan();
        REQUIRE(model.planError().isEmpty());
        REQUIRE(upscaleOf(model));
        REQUIRE(upscaleOf(model)->action == "restore");
        const AppModel::StageCardState card = model.cardState("upscale");
        REQUIRE(card.tone == "ok");
        REQUIRE(card.state == QString::fromUtf8("вернётся версия ") + VersionLabel(upscaleOf(model)->version));
        ProjectPanel panel(model, queue);
        panel.refresh();
        const auto states = VersionStates(panel);
        CHECK(states.size() == 2);
        CHECK(stateOf(states, "color_sr", true) == now + sep + card.state + sep + hdr);
        CHECK_FALSE(stateOf(states, "color_sr", true).contains(QString::fromUtf8("совпадает")));
        CHECK(toneOf(states, "color_sr", true) == "warn");
        CHECK(stateOf(states, "color_sr", false) == previous);  // the version the run brings back: this reading's
        CHECK(toneOf(states, "color_sr", false) == "muted");
    }
    // review r2 of TC-3: the other way a card «ok» meets a marked current version - depth decides by its last pass (depth_dlss of this
    // reading, reused) while its first one is of before TC-2 (a depth_raw brought back by «Вернуть»): «текущая · <mark>», warned, with
    // neither «совпадает» nor the card's «переиспользуется»; the reused depth_dlss «совпадает» as before
    {
        const auto root = d / "reuse_passes";
        Project p = Project::Create(PqClip(d, "reuse.mkv", RawTags{9, 9, 16, 1, 0}), root);
        for (auto& st : p.stages) {
            st.enabled = st.name == "depth";
            if (st.name == "depth") st.params["backend"] = "stub";
        }
        p.resultVideo = d / "reuse_result.mkv";
        p.codec = "ffv1";
        p.Save(d / "reuse.dlssvid.json");
        auto depthOf = [](const AppModel& model) -> const StageDecision* {
            for (const auto& s : model.plan().stages)
                if (s.name == "depth") return &s;
            return nullptr;
        };
        std::string fp, hash;
        {
            AppModel model(true);
            model.openProject(Q(d / "reuse.dlssvid.json"));
            model.refreshPlan();
            REQUIRE(model.planError().isEmpty());
            REQUIRE(depthOf(model));
            REQUIRE(depthOf(model)->outputs.back() == "depth_dlss");  // the stage decides by this pass alone
            REQUIRE(depthOf(model)->sourceFormat == "yuv420p10+g.pq.sdr1");
            fp = depthOf(model)->fingerprint;
            hash = model.plan().sourceHash;
        }
        auto signed_ = [&](const char* name, PassKind kind, const char* label, const std::string& fingerprint) {
            WriteLabelledPass(root / name, kind, label);
            Manifest m = Manifest::Load(root / name);
            m.fingerprint = fingerprint;
            m.sourceHash = hash;
            m.Save(root / name);
        };
        signed_("depth_raw", PassKind::DepthRaw, "yuv420p10", "sha256:" + std::string(64, 'b'));  // `process` before TC-2, brought back
        signed_("depth_dlss", PassKind::DepthDlss, "yuv420p10+g.pq.sdr1", fp);                    // TC-2's run of the stage
        AppModel model(true);
        model.openProject(Q(d / "reuse.dlssvid.json"));
        model.refreshPlan();
        REQUIRE(model.planError().isEmpty());
        REQUIRE(depthOf(model));
        REQUIRE(depthOf(model)->action == "reuse");
        const AppModel::StageCardState card = model.cardState("depth");
        REQUIRE(card.tone == "ok");
        REQUIRE(card.state == QString::fromUtf8("переиспользуется"));
        ProjectPanel panel(model, queue);
        panel.refresh();
        const auto states = VersionStates(panel);
        CHECK(states.size() == 2);
        CHECK(stateOf(states, "depth_raw", true) == now + sep + hdr);
        CHECK_FALSE(stateOf(states, "depth_raw", true).contains(QString::fromUtf8("совпадает")));
        CHECK(toneOf(states, "depth_raw", true) == "warn");
        CHECK(stateOf(states, "depth_dlss", true) == now + QString::fromUtf8(" · совпадает"));
        CHECK(toneOf(states, "depth_dlss", true) == "ok");
    }

    // wide gamut: the same versions said without «HDR»
    AppModel wide(true);
    OpenVersionsProject(wide, d, "wide", RawTags{9, 9, 2, 1, 0});
    CHECK(wide.colourLabel() == "yuv420p10+c.2020");
    CHECK(wide.guideLabel() == "yuv420p10+g.2020");
    {
        ProjectPanel panel(wide, queue);
        panel.refresh();
        const auto states = VersionStates(panel);
        CHECK(states.size() == 9);
        CHECK(stateOf(states, "color_sr", true) == now + sep + before);
        CHECK(stateOf(states, "color_sr", false) == previous + sep + other);
        CHECK(toneOf(states, "color_sr", true) == "warn");
        CHECK(toneOf(states, "color_sr", false) == "muted");  // a marked previous version: the stage does not read it
        CHECK(stateOf(states, "mv_dlss", true) == now + sep + before);
        for (const auto& [key, label] : states) CHECK_FALSE(label->text().contains(QString::fromUtf8("HDR")));
    }

    // an SDR source and a P3 master (stopped): nothing reads them by a colour token - no version is marked
    for (const auto& [name, tags] : {std::pair<std::string, RawTags>{"sdr", RawTags{1, 1, 1, 1, 0}}, {"p3", RawTags{9, 12, 16, 1, 0}}}) {
        INFO(name);
        AppModel model(true);
        OpenVersionsProject(model, d, name, tags);
        CHECK(model.colourLabel().empty());
        CHECK(model.guideLabel().empty());
        ProjectPanel panel(model, queue);
        panel.refresh();
        const auto states = VersionStates(panel);
        CHECK(states.size() == 9);
        for (const auto& [key, label] : states) {
            CHECK_FALSE(label->text().contains(QString::fromUtf8("сделан")));
            CHECK_FALSE(label->text().contains(QString::fromUtf8("метки")));
            CHECK_FALSE(label->wordWrap());  // the grid as before TC-3
        }
    }
}

// TASK-0083 (A9, R11): the versions card fits the project panel at its least width (900 px) under the app's theme with its longest state -
// A9's PQ project with upscale on, «текущая · будет заменена · сделан до учёта цвета HDR-источника»: its least width (a marked state on
// one line made it 998 px) from its place in the content up to the content's right margin is within the viewport (review r2 of TC-3: not
// the card's right edge - the content takes the width of its widest card, which the versions card then fills; nor its least width against
// its own width - the scroll area widens its content to that); a marked state wraps within its cell and is shown whole, the others keep
// one line. Measured with the system's fonts: ctest runs it as app.real_fonts on the windows platform (tests/CMakeLists.txt) - on the
// offscreen one every glyph is a box as wide as the font's pixel size (the card asked for 1096 px of 886). Its only tag is the hidden one.
TEST_CASE("The versions panel's marked states fit 900 px with the system's fonts", "[.real-fonts]") {
    App();
    INFO("platform " << QGuiApplication::platformName().toStdString() << ": the widths of text need a font database (QT_QPA_PLATFORM=windows)");
    REQUIRE_FALSE(QFontInfo(QApplication::font()).family().isEmpty());
    ApplyTheme(App());  // the app's look, whichever [.real-fonts] case runs first in the process
    const auto d = Dir("versions_fit");
    AppModel pq(true);
    OpenVersionsProject(pq, d, "pq", RawTags{9, 9, 16, 1, 0});
    pq.setStageEnabled("upscale", true);
    pq.setStageParams("upscale", {{"backend", "bicubic"}});
    pq.refreshPlan();
    REQUIRE(pq.planError().isEmpty());
    TaskQueue queue;
    // laid out off screen as a child of a hidden window: it takes the size it is given (as the stage cards' fit below)
    QWidget host;
    host.setAttribute(Qt::WA_DontShowOnScreen);
    auto& panel = *new ProjectPanel(pq, queue, &host);
    panel.setGeometry(0, 0, 900, 700);
    host.show();
    panel.refresh();
    for (int i = 0; i < 8; ++i) QApplication::processEvents();  // the wrapped rows get their height for the width on later passes
    REQUIRE(panel.size() == QSize(900, 700));
    const auto states = VersionStates(panel);
    REQUIRE(states.size() == 9);
    const auto longest = states.find({HumanSourceName("color_sr"), true});
    REQUIRE(longest != states.end());
    CHECK(longest->second->text() == QString::fromUtf8("текущая · будет заменена · сделан до учёта цвета HDR-источника"));
    QWidget* card = longest->second->parentWidget()->parentWidget();
    REQUIRE(card);
    QScrollArea* area = nullptr;
    for (QWidget* w = card; w && !area; w = w->parentWidget()) area = qobject_cast<QScrollArea*>(w);
    REQUIRE(area);
    REQUIRE(area->widget());
    REQUIRE(area->widget()->layout());
    const int from = card->mapTo(area->widget(), QPoint(0, 0)).x(), margin = area->widget()->layout()->contentsMargins().right();
    INFO("the versions card at x " << from << ": least width " << card->minimumSizeHint().width() << ", viewport " << area->viewport()->width());
    CHECK(from + card->minimumSizeHint().width() + margin <= area->viewport()->width());
    for (const auto& [key, label] : states) {
        INFO("«" << label->text().toStdString() << "» " << label->width() << " x " << label->height());
        const bool marked = label->text().contains(QString::fromUtf8("сделан")) || label->text().contains(QString::fromUtf8("метки"));
        CHECK(label->wordWrap() == marked);
        CHECK(label->mapTo(card, QPoint(label->width(), 0)).x() <= card->width());
        CHECK(label->width() >= label->minimumSizeHint().width());
        CHECK(label->height() >= (marked ? label->heightForWidth(label->width()) : label->sizeHint().height()));
    }
}

TEST_CASE("The encode card names the reason a plan was refused: a container without colour tags, a Dolby Vision IPT base", "[app][hdr]") {
    App();
    const auto d = Dir("hdr_encode_reason");
    // a project whose result is an AVI: every stage off, the container refused - not «processing in a later version»
    const auto pq = PqClip(d, "pq.mkv", RawTags{9, 9, 16, 1, 0});
    Project p = Project::Create(pq, d / "passes");
    p.resultVideo = d / "pq_result.avi";
    p.Save(d / "avi.dlssvid.json");
    AppModel model(true);
    model.openProject(Q(d / "avi.dlssvid.json"));
    for (const char* s : {"depth", "flow", "nr", "fg", "scenes", "upscale"}) model.setStageEnabled(s, false);
    model.refreshPlan();
    CHECK(model.colourStopSaid());
    CHECK(model.colourStopSaidKind() == ColourStop::NoContainerTags);
    CHECK(model.planError().startsWith(QString::fromUtf8("Этот контейнер не хранит теги цвета")));
    TaskQueue queue;
    ProjectPanel panel(model, queue);
    panel.refresh();
    auto* encode = panel.findChild<QLabel*>("encodeState");
    REQUIRE(encode);
    CHECK(encode->text() == QString::fromUtf8("контейнер не хранит теги цвета"));
    // a Dolby Vision 5 base: refused in every mode, every stage off too
    ClipSpec spec;
    spec.frames = 2;
    spec.width = 64;
    spec.height = 48;
    spec.pixFmt = "yuv420p10le";
    spec.color = RawTags{2, 2, 2, 2, 0};
    DoviConf p5;
    p5.profile = 5;
    spec.hdr.dovi = p5;
    AppModel dv(true);
    dv.openVideo(Q(WriteClip(d / "dv5.mkv", spec)));
    for (const char* s : {"depth", "flow", "nr", "fg", "scenes", "upscale"}) dv.setStageEnabled(s, false);
    dv.refreshPlan();
    CHECK(dv.colourStopAll() == ColourStop::DolbyVisionIpt);
    CHECK(dv.colourStopSaidKind() == ColourStop::DolbyVisionIpt);
    ProjectPanel dvPanel(dv, queue);
    dvPanel.refresh();
    QPushButton* process = ButtonStarting(dvPanel, QString::fromUtf8("Обработать"));
    REQUIRE(process);
    CHECK_FALSE(process->isEnabled());
    CHECK(dvPanel.findChild<QLabel*>("encodeState")->text() == QString::fromUtf8("цвет источника не поддерживается"));
    dv.setStageEnabled("upscale", true);  // a stage on: its card's line says the refusal (an off one says it is off)
    dv.refreshPlan();
    CHECK(dv.cardState("upscale").state == QString::fromUtf8("цвет источника не поддерживается"));
}

TEST_CASE("Passthrough notes follow the project's encoder: hevc_nvenc gives no 8-bit warning, h264_nvenc does", "[app][hdr]") {
    App();
    const auto d = Dir("hdr_encoder_notes");
    AppModel model(true);
    model.openVideo(Q(PqClip(d, "pq.mkv", RawTags{9, 9, 16, 1, 0})));
    for (const char* s : {"depth", "flow", "nr", "fg", "scenes", "upscale"}) model.setStageEnabled(s, false);
    const QString eight = QString::fromUtf8("HDR в 8 битах: плавные переходы станут ступеньками — лучше HEVC или AV1 10 бит, или ProRes");
    model.setEncode("hevc_nvenc", {});
    model.refreshPlan();
    CHECK_FALSE(model.planNotes().contains(eight));
    CHECK_FALSE(model.planNotes().contains(QString::fromUtf8("Неуказанные теги цвета записываются как BT.2020, чтобы плееры узнали HDR")));  // 9/9/16
    model.setEncode("h264_nvenc", {});
    model.refreshPlan();
    CHECK(model.planNotes().contains(eight));
    model.setEncode("hevc_nvenc", {}, OutputFormatRequest{8, "auto"});  // the project's output format reaches the plan
    model.refreshPlan();
    CHECK(model.planNotes().contains(eight));
    // a full-range source into ProRes: the range noted in Russian
    AppModel full(true);
    full.openVideo(Q(PqClip(d, "full.mkv", RawTags{9, 9, 16, 2, 0})));
    for (const char* s : {"depth", "flow", "nr", "fg", "scenes", "upscale"}) full.setStageEnabled(s, false);
    full.setEncode("prores_ks", {});
    full.refreshPlan();
    CHECK(full.planNotes().contains(QString::fromUtf8("Полный диапазон: результат его не хранит — плееры и декодеры прочтут ограниченный")));
}

// TASK-0085: under the app's theme the stage cards fit the project panel at its least width (900 px). Before, the NR card asked for
// 918 px of the 866 its viewport leaves a card (its head's «Пресет ▾» and «Сбросить» side by side), «Глубина» 884 and «Склейки» 873
// (their subtitles on one line), «Склейки» with eight chips of cuts 1462 px and with five near ones 1374: the content went wider than
// the scroll area's viewport and the panel scrolled sideways. Each card's least width with the content's margins fits the viewport -
// with the vertical scroll bar and without, «Ещё настройки» open, the engineer mode, a shown NR preview with the cursor outside it,
// the chips of cuts and of near ones; the head's subtitle and buttons wrap without running into each other, and keep one line where
// the panel is wide; no wrapped text of a card is cut at fewer lines than it needs; the NR preview's rows are never wider than their
// widest control. Measured with the system's fonts: ctest runs it as app.real_fonts on the windows platform (tests/CMakeLists.txt) -
// the offscreen one draws every glyph as a box. Its only tag is the hidden one: an «[app]» run on the offscreen platform leaves it out.
TEST_CASE("ProjectPanel at 900 px under the theme: every stage card fits the viewport, nothing scrolls sideways", "[.real-fonts]") {
    App();
    INFO("platform " << QGuiApplication::platformName().toStdString() << ": the widths of text need a font database (QT_QPA_PLATFORM=windows)");
    REQUIRE_FALSE(QFontInfo(QApplication::font()).family().isEmpty());
    ApplyTheme(App());
    const auto d = Dir("panel_fit");
    // a cut every two frames: «dlssvid scenes» (FFV1 decodes on the CPU) lists 11 - eight chips and «ещё 3…»
    ClipSpec spec;
    spec.frames = 24;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClipWith(d / "clip.mkv", spec, [&](int64_t i) {
        CpuFrame f = SyntheticFrame(i, spec.width, spec.height);
        uint8_t* y = f.Plane(0);
        for (uint32_t r = 0; r < spec.height; ++r)
            for (uint32_t c = 0; c < spec.width; ++c) y[r * spec.width + c] = static_cast<uint8_t>((i / 2) % 2 == 0 ? 40 + c : 220 - c);
        return f;
    });
    std::string out;
    REQUIRE(Subprocess::Run({DLSSVID_CLI_PATH, "scenes", "-i", clip.string(), "-o", (d / "passes").string()}, &out) == 0);
    Project::Create(clip, d / "passes").Save(d / "proj.dlssvid.json");
    auto more = [](bool open) {  // «Ещё настройки» of every card, read when a card is made
        for (const std::string& s : PipelineStageNames()) QSettings().setValue(QString("card/%1/more").arg(QString::fromStdString(s)), open);
    };
    more(false);
    AppModel model(true);
    model.openProject(Q(d / "proj.dlssvid.json"));
    REQUIRE(model.planError().isEmpty());
    model.setStageParam("nr", "intensity", 1.4);  // «Сбросить» beside «Пресет ▾»
    model.refreshPlan();
    TaskQueue queue;
    PreviewRunner runner(model, queue);
    const QString reset = QString::fromUtf8("Сбросить"), preset = QString::fromUtf8("Пресет");
    // the panel as the main window has it (with the NR preview's row), laid out off screen - a child of a hidden window: a window of
    // its own would be no taller than the screen allows (900 x 4000 on a 1080p screen at 150 %), a child takes the size it is given
    auto fit = [&](const char* state, int width, int height, const std::function<void(ProjectPanel&)>& also = {}) {
        INFO(state << ", the panel " << width << " x " << height);
        QWidget host;
        host.setAttribute(Qt::WA_DontShowOnScreen);
        auto& panel = *new ProjectPanel(model, queue, &host);
        panel.setPreviewRunner(&runner);
        panel.setGeometry(0, 0, width, height);
        host.show();
        panel.refresh();
        for (int i = 0; i < 8; ++i) QApplication::processEvents();  // the wrapped rows get their height for the width on later passes
        REQUIRE(panel.size() == QSize(width, height));
        auto* area = panel.findChild<QScrollArea*>();
        REQUIRE(area);
        REQUIRE(area->widget());
        REQUIRE(area->widget()->layout());
        const QMargins m = area->widget()->layout()->contentsMargins();
        const int viewport = area->viewport()->width();
        const bool wide = width > 900;
        const auto cards = panel.findChildren<StageCard*>();
        CHECK(cards.size() == static_cast<qsizetype>(PipelineStageNames().size()));
        for (StageCard* card : cards) {
            INFO("card " << card->stage() << ": least width " << card->minimumSizeHint().width() << " of " << viewport - m.left() - m.right());
            CHECK(m.left() + card->minimumSizeHint().width() + m.right() <= viewport);
            // the head: the subtitle whole (all its lines), the buttons side by side or one under the other, all within its column
            const StageSchema* schema = FindStageSchema(card->stage());
            REQUIRE(schema);
            QLabel *title = nullptr, *subtitle = nullptr;
            for (QLabel* l : card->findChildren<QLabel*>()) {
                if (l->text() == QString::fromStdString(schema->title)) title = l;
                if (l->text() == QString::fromStdString(schema->subtitle)) subtitle = l;
            }
            REQUIRE(title);
            REQUIRE(subtitle);
            auto* grid = qobject_cast<QGridLayout*>(card->layout());
            REQUIRE(grid);
            REQUIRE(grid->itemAtPosition(0, 1));
            const QRect head = grid->itemAtPosition(0, 1)->geometry();  // the head's column, beside the switch and before the form
            CHECK(head.contains(title->geometry()));
            CHECK(head.contains(subtitle->geometry()));
            // every wrapped text of the card has the lines it needs at its width: the subtitle, the states of the side column (laid
            // out at the top of their cell, they get their size hint's height), the notes, the preview's status
            for (QLabel* l : card->findChildren<QLabel*>())
                if (l->isVisible() && l->wordWrap()) {
                    INFO("«" << l->text().toStdString() << "» " << l->width() << " x " << l->height());
                    CHECK(l->height() >= l->heightForWidth(l->width()));
                }
            QList<QPushButton*> tools;
            for (QPushButton* b : card->findChildren<QPushButton*>(Qt::FindDirectChildrenOnly))
                if (b->isVisible() && (b->text() == reset || b->text() == preset)) tools << b;
            if (card->stage() == "nr") CHECK(tools.size() == 2);
            for (QPushButton* b : tools) CHECK(head.contains(b->geometry()));
            if (tools.size() == 2) {
                CHECK_FALSE(tools[0]->geometry().intersects(tools[1]->geometry()));
                if (wide) CHECK(tools[0]->y() == tools[1]->y());  // one line where the panel has the room
            }
            // a subtitle of up to the head column of the mockup (190 px) keeps one line there: «guide для DLSS, NR и FG»
            if (wide && subtitle->fontMetrics().horizontalAdvance(subtitle->text()) < 180) CHECK(subtitle->height() < 2 * subtitle->fontMetrics().lineSpacing());
        }
        CHECK(area->widget()->minimumSizeHint().width() <= viewport);  // nor does anything else widen the content
        CHECK(area->horizontalScrollBar()->maximum() == 0);
        if (also) also(panel);
    };
    auto visibleChips = [](ProjectPanel& panel) {  // how many, each within its row
        int n = 0;
        if (auto* view = panel.findChild<SceneCutsView*>())
            for (QToolButton* chip : view->findChildren<QToolButton*>())
                if (chip->isVisible()) {
                    ++n;
                    CHECK(chip->parentWidget()->rect().contains(chip->geometry()));
                }
        return n;
    };
    fit("the vertical scroll bar shown", 900, 700, [&](ProjectPanel& panel) {
        CHECK(panel.findChild<QScrollArea*>()->verticalScrollBar()->isVisible());
        CHECK(visibleChips(panel) == 9);  // eight cuts and «ещё 3…»
    });
    fit("no vertical scroll bar", 900, 4000, [](ProjectPanel& panel) { CHECK_FALSE(panel.findChild<QScrollArea*>()->verticalScrollBar()->isVisible()); });
    fit("a wide panel", 1300, 700);
    more(true);
    model.setEngineerMode(true);
    fit("«Ещё настройки» open, the engineer mode", 900, 700);
    more(false);
    model.setEngineerMode(false);
    // a shown NR preview of frame 0 with the cursor on frame 10: «До:» with its list, «Сохранить кадр…», «Убрать», «К превью»
    AppModel::NrPreviewShown shown;
    shown.dir = d / "passes" / ".preview" / "nr" / "fake";
    shown.root = d / "passes";
    shown.key = "fake";
    model.showNrPreview(shown, false);
    model.seekToSourceFrame(10);
    fit("a shown NR preview, the cursor outside it", 900, 700, [](ProjectPanel& panel) {
        auto* bar = panel.findChild<NrPreviewBar*>();
        REQUIRE(bar);
        REQUIRE_FALSE(bar->toPreviewButton()->isHidden());
        REQUIRE(bar->beforeBox()->isVisible());
        int widest = 0;  // its controls wrap: the row is no wider than the widest of them, each within it
        for (QWidget* w : bar->findChildren<QWidget*>(Qt::FindDirectChildrenOnly))
            if (w->isVisible()) {
                widest = std::max(widest, w->minimumSizeHint().width());
                CHECK(bar->rect().contains(w->geometry()));
            }
        CHECK(bar->minimumSizeHint().width() <= widest);
    });
    model.clearNrPreview();
    // the threshold over the cuts' scores: no cuts, five near ones
    model.setStageParam("scenes", "threshold", 0.9);
    model.refreshPlan();
    fit("five near cuts", 900, 700, [&](ProjectPanel& panel) { CHECK(visibleChips(panel) == 5); });
}

// TASK-0085: FlowLayout, the row the stage cards wrap with - never wider than its widest shown item, the rest on the next lines, its
// height for the width; a hidden item takes no place unless its size policy keeps it; its preferred size is its least one unless
// asked for one line (the card's head)
TEST_CASE("FlowLayout: the least width is the widest shown item, the rest wraps, a hidden item takes no place unless kept", "[app][layout]") {
    App();
    {
        const FlowLayout empty;  // no item shown (the NR preview's second row when idle): no size, not an invalid one
        CHECK(empty.minimumSize() == QSize(0, 0));
        CHECK(empty.sizeHint() == QSize(0, 0));
        CHECK(empty.heightForWidth(100) == 0);
    }
    QWidget host;
    host.setAttribute(Qt::WA_DontShowOnScreen);
    auto* flow = new FlowLayout(&host, 6, 4);
    auto item = [&](int width) {
        auto* w = new QWidget(&host);
        w->setFixedSize(width, 20);
        flow->addWidget(w);
        return w;
    };
    QWidget* a = item(100);
    QWidget* b = item(60);
    QWidget* c = item(80);
    host.show();
    CHECK(flow->minimumSize().width() == 100);
    CHECK(flow->sizeHint() == flow->minimumSize());  // a row in a stretching column asks its column for no more
    CHECK(flow->heightForWidth(252) == 20);          // 100 + 6 + 60 + 6 + 80: one line
    CHECK(flow->heightForWidth(251) == 20 + 4 + 20);  // the last one on the next
    CHECK(flow->heightForWidth(100) == 3 * 20 + 2 * 4);
    flow->setGeometry(QRect(0, 0, 170, flow->heightForWidth(170)));
    CHECK(a->geometry() == QRect(0, 0, 100, 20));
    CHECK(b->geometry() == QRect(106, 0, 60, 20));
    CHECK(c->geometry() == QRect(0, 24, 80, 20));
    flow->setOneLineHint(true);
    CHECK(flow->sizeHint() == QSize(252, 20));
    // a hidden item takes no place, one whose size policy keeps it does
    QWidget* wide = item(300);
    wide->hide();
    CHECK(flow->minimumSize().width() == 100);
    CHECK(flow->sizeHint() == QSize(252, 20));
    CHECK(flow->heightForWidth(252) == 20);
    QSizePolicy keep = wide->sizePolicy();
    keep.setRetainSizeWhenHidden(true);
    wide->setSizePolicy(keep);
    CHECK(flow->minimumSize().width() == 300);
    CHECK(flow->heightForWidth(300) == 20 + 4 + 20);  // a, b, c, then its place
    // the items of a line are centred on it: «Почти склейки:» beside the taller chips
    QWidget row;
    row.setAttribute(Qt::WA_DontShowOnScreen);
    auto* nearRow = new FlowLayout(&row, 6, 4);
    auto* label = new QWidget(&row);
    label->setFixedSize(30, 10);
    nearRow->addWidget(label);
    auto* chip = new QWidget(&row);
    chip->setFixedSize(40, 20);
    nearRow->addWidget(chip);
    row.show();
    nearRow->setGeometry(QRect(0, 0, 100, 20));
    CHECK(label->geometry() == QRect(0, 5, 30, 10));
    CHECK(chip->geometry() == QRect(36, 0, 40, 20));
    nearRow->setSpacing(10);  // QLayout's own setter sets both spacings
    CHECK(nearRow->spacing() == 10);
    CHECK(nearRow->heightForWidth(60) == 10 + 10 + 20);  // the label's line, then the chip's
    nearRow->setGeometry(QRect(0, 0, 100, 20));
    CHECK(chip->x() == 40);
}

// TASK-0086: the window's members go before ~QWidget deletes its children, and the model (with the D3D12 device) is a member: at exit
// the viewport's renderer waited for a device already destroyed - an access violation, which ends this process (a failed run)
TEST_CASE("MainWindow deleted: its viewport with the renderer and every child that holds the model go while the model and its device stand (regression TASK-0086)",
          "[app][regression]") {
    App();
    const auto d = Dir("window_exit");
    AutoProxySetting autoProxy(false);
    ClipSpec spec;
    spec.frames = 6;
    spec.width = 48;
    spec.height = 32;
    const auto clip = WriteClip(d / "clip.mkv", spec);
    std::vector<std::string> gone;  // what went, in order (before the window: a case that stops early deletes the window after it)
    auto window = std::make_unique<MainWindow>(true);
    window->openPath(Q(clip));
    AppModel& model = window->modelForTests();
    REQUIRE(model.hasProject());
    SettleFrames(model, 0, 0);
    // the viewport is a QWindow in a window container: no QObject child of the window
    std::vector<ViewportWindow*> viewports;
    for (QWindow* w : QGuiApplication::allWindows())
        if (auto* v = qobject_cast<ViewportWindow*>(w)) viewports.push_back(v);
    REQUIRE(viewports.size() == 1);
    ViewportWindow* viewport = viewports.front();
    // its renderer on the model's device, as the first expose or a screenshot makes it (offscreen: no native window for the swap chain -
    // the renderer is made before that fails)
    try {
        (void)viewport->screenshot();
    } catch (const std::exception& e) {
        UNSCOPED_INFO("screenshot: " << e.what());
    }
    REQUIRE(viewport->hasRenderer());
    auto watch = [&gone](QObject* o, const char* name) {
        INFO(name);
        REQUIRE(o);
        QObject::connect(o, &QObject::destroyed, [&gone, name] { gone.emplace_back(name); });
    };
    watch(viewport, "viewport");
    watch(window->findChild<dlssvid::StartPage*>(), "start page");  // wingdi.h has a StartPage too
    watch(window->findChild<CompareBar*>(), "compare bar");
    watch(window->findChild<ResultBar*>(), "result bar");
    watch(window->findChild<TimelineWidget*>(), "timeline");
    watch(window->findChild<ProjectPanel*>(), "project panel");
    watch(window->findChild<InspectorPanel*>(), "inspector");
    watch(window->findChild<PreviewRunner*>(), "preview runner");
    ProjectTasks* projectTasks = nullptr;  // no Q_OBJECT: no findChild
    for (QObject* o : window->children())
        if (auto* p = dynamic_cast<ProjectTasks*>(o)) projectTasks = p;
    watch(projectTasks, "project tasks");
    watch(&model, "model");
    window.reset();
    std::string order;
    for (const auto& name : gone) order += (order.empty() ? "" : ", ") + name;
    INFO("gone: " << order);
    REQUIRE(gone.size() == 10);
    CHECK(gone.back() == "model");
}
