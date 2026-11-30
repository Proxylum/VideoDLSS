#include "ProjectPanel.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileDialog>
#include <QFileInfo>
#include <QFrame>
#include <QHBoxLayout>
#include <QMessageBox>
#include <QScrollArea>
#include <QShortcut>
#include <QSignalBlocker>
#include <QStandardItemModel>
#include <QVBoxLayout>
#include <algorithm>
#include <cmath>
#include <optional>
#include <map>

#include "AppModel.h"
#include "ColourText.h"
#include "ControlMaskText.h"
#include "DecodeText.h"
#include "SceneCutsView.h"
#include "SourceNames.h"
#include "PresetMenu.h"
#include "NrPreviewBar.h"
#include "PreviewRunner.h"
#include "StageCard.h"
#include "Theme.h"
#include "TaskQueue.h"
#include "io/EncodeDefaults.h"
#include "io/OutputFormat.h"
#include "io/VideoDecoder.h"
#include "passes/ScenesPass.h"
#include "pipeline/PassFingerprint.h"
#include "pipeline/PassVersions.h"
#include "stages/ParamSchema.h"
#include "util/Log.h"

namespace dlssvid {

namespace {

QLabel* Muted(const QString& text, QWidget* parent) {
    auto* l = new QLabel(text, parent);
    SetRole(l, "muted");
    return l;
}

QLabel* Value(QWidget* parent) {
    auto* l = new QLabel(parent);
    l->setWordWrap(true);
    l->setTextInteractionFlags(Qt::TextSelectableByMouse);
    return l;
}

QFrame* Card(QWidget* parent) {
    auto* f = new QFrame(parent);
    f->setFrameShape(QFrame::NoFrame);
    SetRole(f, "card");
    return f;
}

QLabel* Title(const QString& text, QWidget* parent) {
    auto* l = new QLabel(text, parent);
    SetRole(l, "title");
    return l;
}

QString ShortHash(const std::string& hash) {
    const size_t colon = hash.find(':');
    const std::string hex = colon == std::string::npos ? hash : hash.substr(colon + 1);
    if (hex.size() < 12) return QString::fromStdString(hash);
    return "sha256 " + QString::fromStdString(hex.substr(0, 4)) + "…" + QString::fromStdString(hex.substr(hex.size() - 4));
}

}  // namespace

QString HumanStageParams(const std::string& stage, const nlohmann::json& rawParams, QString* tip) {
    QStringList basic, more, engineer, all;
    const nlohmann::json params = NormalizeStageParams(stage, rawParams);
    const std::string backend = StageBackend(stage, params);
    if (const StageSchema* schema = FindStageSchema(stage); schema && params.is_object())
        for (const auto& spec : schema->params) {
            if (!params.contains(spec.key)) continue;
            // the keys of this backend only (depth.window is VDA's); depth.model counts for every backend, DA3 included
            if (!spec.backends.empty() && std::find(spec.backends.begin(), spec.backends.end(), backend) == spec.backends.end()) continue;
            const nlohmann::json& v = params[spec.key];
            const QString value = QString::fromStdString(ParamValueLabel(spec, v, backend));
            all << QString("%1 = %2").arg(QString::fromStdString(spec.key), value);
            const bool isDefault = v.is_number() && spec.def.is_number() ? std::fabs(v.get<double>() - spec.def.get<double>()) < 1e-9 : v == spec.def;
            const bool always = !spec.advanced && (spec.key == "backend" || spec.key == "scale" || spec.key == "multiplier" || spec.key == "intensity");
            if (isDefault && !always) continue;
            const ParamLevel level = LevelOf(spec);
            (level == ParamLevel::Engineer ? engineer : level == ParamLevel::More ? more : basic) << QString("%1 %2").arg(QString::fromStdString(spec.label), value);
        }
    QStringList parts = basic + more + engineer;
    if (parts.size() > 6) parts = parts.mid(0, 6) << QString::fromUtf8("…");
    if (tip) *tip = all.join("\n");
    return parts.join(" · ");
}

ProjectPanel::ProjectPanel(AppModel& model, TaskQueue& tasks, QWidget* parent) : QWidget(parent), model_(model), tasks_(tasks) {
    setMinimumWidth(900);  // the mockup's stage grid (44 + 190 + form + 216 with 14 px gaps) plus the card paddings
    auto* outer = new QVBoxLayout(this);
    outer->setContentsMargins(0, 0, 0, 0);
    auto* scroll = new QScrollArea(this);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);  // the content adapts to the dock's width
    auto* content = new QWidget(scroll);
    auto* layout = new QVBoxLayout(content);
    layout->setContentsMargins(12, 10, 12, 10);
    layout->setSpacing(10);
    scroll->setWidget(content);
    outer->addWidget(scroll);

    // ---- source ----
    auto* sourceCard = Card(content);
    auto* sg = new QGridLayout(sourceCard);
    sg->setContentsMargins(14, 9, 14, 9);
    sg->setHorizontalSpacing(12);
    sg->setVerticalSpacing(3);
    sg->addWidget(Title(tr("Источник"), sourceCard), 0, 0, 1, 2);
    sourceFile_ = Value(sourceCard);
    sourceFrame_ = Value(sourceCard);
    sourceFrame_->setObjectName("sourceFrame");
    sourceColour_ = Value(sourceCard);
    sourceColour_->setObjectName("sourceColour");
    sourceAudio_ = Value(sourceCard);
    sourcePasses_ = Value(sourceCard);
    sourceHash_ = Value(sourceCard);
    int row = 1, passesRow = 0;
    for (auto [name, value] : std::initializer_list<std::pair<QString, QLabel*>>{{tr("Файл"), sourceFile_},
                                                                                 {tr("Кадр"), sourceFrame_},
                                                                                 {tr("Цвет"), sourceColour_},
                                                                                 {tr("Звук"), sourceAudio_},
                                                                                 {tr("Пассы"), sourcePasses_},
                                                                                 {tr("Хэш"), sourceHash_}}) {
        QLabel* label = Muted(name, sourceCard);
        if (value == sourceColour_) {
            sourceColourName_ = label;
            label->setObjectName("sourceColourName");
        }
        if (value == sourcePasses_) passesRow = row;
        sg->addWidget(label, row, 0, Qt::AlignTop);
        sg->addWidget(value, row, 1);
        ++row;
    }
    sourceColourName_->setVisible(false);
    sourceColour_->setVisible(false);
    changePasses_ = new QPushButton(tr("изменить…"), sourceCard);
    SetRole(changePasses_, "small");
    changePasses_->setToolTip(tr("Другая папка для пассов: промежуточные кадры стадий занимают десятки гигабайт"));
    connect(changePasses_, &QPushButton::clicked, this, &ProjectPanel::choosePassesRoot);
    sg->addWidget(changePasses_, passesRow, 2, Qt::AlignTop);
    sg->setColumnStretch(1, 1);
    layout->addWidget(sourceCard);

    // ---- what the run gives ----
    auto* outCard = Card(content);
    auto* og = new QGridLayout(outCard);
    og->setContentsMargins(14, 9, 14, 9);
    og->setHorizontalSpacing(12);
    og->setVerticalSpacing(3);
    og->addWidget(Title(tr("Что получится"), outCard), 0, 0, 1, 2);
    outVideo_ = Value(outCard);
    outVideo_->setObjectName("outVideo");
    outColour_ = Value(outCard);
    outColour_->setObjectName("outColour");
    outTime_ = Value(outCard);
    outReused_ = Value(outCard);
    outDisk_ = Value(outCard);
    row = 1;
    for (auto [name, value] : std::initializer_list<std::pair<QString, QLabel*>>{
             {tr("Видео"), outVideo_}, {tr("Цвет"), outColour_}, {tr("Время"), outTime_}, {tr("Готово"), outReused_}, {tr("Диск"), outDisk_}}) {
        QLabel* label = Muted(name, outCard);
        if (value == outColour_) {
            outColourName_ = label;
            label->setObjectName("outColourName");
        }
        og->addWidget(label, row, 0, Qt::AlignTop);
        og->addWidget(value, row, 1);
        ++row;
    }
    outColourName_->setVisible(false);  // TASK-0083: shown off the SDR path only (refresh)
    outColour_->setVisible(false);
    outError_ = new QLabel(outCard);
    outError_->setWordWrap(true);
    SetRole(outError_, "warn");
    og->addWidget(outError_, row++, 0, 1, 2);
    outNotes_ = new QLabel(outCard);  // TASK-0079: what the colour loses or assumes - a note, «Обработать» stays on
    outNotes_->setObjectName("outNotes");
    outNotes_->setWordWrap(true);
    SetRole(outNotes_, "hint");
    outNotes_->setVisible(false);
    og->addWidget(outNotes_, row++, 0, 1, 2);
    process_ = new QPushButton(tr("Обработать"), outCard);
    process_->setDefault(true);
    SetRole(process_, "primary-big");
    process_->setToolTip(tr("Сохранить проект и прогнать пайплайн (dlssvid process --project): готовые пассы переиспользуются (Ctrl+Enter)"));
    og->addWidget(process_, row, 0, 1, 2);
    og->setColumnStretch(1, 1);
    layout->addWidget(outCard);
    connect(process_, &QPushButton::clicked, this, &ProjectPanel::processAll);
    new QShortcut(QKeySequence("Ctrl+Return"), this, [this] { processAll(); });

    // ---- stages ----
    auto* stagesHead = new QHBoxLayout();
    stagesHead->addWidget(Title(tr("Стадии"), content));
    stagesHead->addWidget(Muted(tr("порядок выполнения сверху вниз · готовые пассы переиспользуются"), content), 1);
    // PR-9: the whole processing's presets next to what they change; after «Обработать» and before the cards in the Tab order
    pipelinePresets_ = new PresetButton(tr("Пресет &обработки"), content);
    SetRole(pipelinePresets_, "small");
    pipelinePresets_->setProperty("menu", "1");
    pipelineMenu_ = new PresetMenu(model_, kPipelineTarget, pipelinePresets_);
    pipelinePresets_->setMenu(pipelineMenu_);
    pipelinePresets_->setAccessibleName(tr("Пресеты обработки"));
    pipelinePresets_->setToolTip(tr("Пресеты обработки: включение и настройки всех стадий и кодирование разом — применить, сохранить текущие, импорт и "
                                    "экспорт. Перед применением прежние настройки сохраняются сами. Alt+О, Space — открыть"));
    stagesHead->addWidget(pipelinePresets_, 0, Qt::AlignVCenter);
    layout->addLayout(stagesHead);
    for (const std::string& stage : PipelineStageNames()) {  // the run order, one table (PR-13)
        auto* card = new StageCard(model_, stage, content);
        if (stage == kScenesPass) card->setExtra(new SceneCutsView(model_, card));  // the list: chips to check it (PR-13)
        card->setBusyCheck([this] { return tasks_.busy() || model_.controlMaskBusy(); });  // PR-8: the mask's row waits for both
        connect(card, &StageCard::runRequested, this, &ProjectPanel::runStage);
        connect(card, &StageCard::patchDllRequested, this, &ProjectPanel::patchDll);
        layout->addWidget(card);
        cards_.push_back(card);
    }
    // encode: always last, the project's encoder
    auto* encodeCard = Card(content);
    SetRole(encodeCard, "card-dashed");
    auto* eg = new QGridLayout(encodeCard);
    eg->setContentsMargins(14, 9, 14, 9);
    eg->setHorizontalSpacing(12);
    auto* encodeHead = new QVBoxLayout();
    encodeHead->setSpacing(0);
    encodeHead->addWidget(Title(tr("Кодирование"), encodeCard));
    encodeHead->addWidget(Muted(tr("всегда последним"), encodeCard));
    eg->addLayout(encodeHead, 0, 0, Qt::AlignTop);
    auto* encodeForm = new QHBoxLayout();
    codec_ = new QComboBox(encodeCard);
    codec_->addItem("H.264 NVENC", "h264_nvenc");
    codec_->addItem("HEVC NVENC", "hevc_nvenc");
    codec_->addItem("AV1 NVENC", "av1_nvenc");
    codec_->addItem(tr("ProRes (422 HQ / 4444)"), "prores_ks");
    codec_->addItem(tr("FFV1 (без потерь)"), "ffv1");
    codec_->setToolTip(tr("Кодер результата. H.264 NVENC — только 8 бит; HEVC и AV1 NVENC — до 10 бит; ProRes — 10 бит, 4:2:2 или 4:4:4, файл .mov; "
                          "FFV1 — без потерь, любая разрядность, файл .mkv"));
    codecItems_ = codec_->count();
    bitDepth_ = new QComboBox(encodeCard);
    bitDepth_->addItem(tr("Авто"), 0);
    bitDepth_->addItem(tr("8 бит"), 8);
    bitDepth_->addItem(tr("10 бит"), 10);
    bitDepth_->addItem(tr("12 бит"), 12);
    bitDepth_->setToolTip(tr("Разрядность результата. «Авто» — как у исходника в пределах кодека: 10-битный исходник даёт 10-битный HEVC / AV1 / ProRes / FFV1 "
                             "и 8-битный H.264"));
    chroma_ = new QComboBox(encodeCard);
    chroma_->addItem(tr("Авто"), "auto");
    chroma_->addItem("4:2:0", "420");
    chroma_->addItem("4:2:2", "422");
    chroma_->addItem("4:4:4", "444");
    chroma_->setToolTip(tr("Цветовая субдискретизация результата. «Авто» — 4:2:0 для NVENC, 4:2:2 для ProRes (4:4:4 при 4:4:4-исходнике), как у исходника для FFV1"));
    bitrate_ = new QComboBox(encodeCard);
    bitrate_->addItem(tr("Авто"), -1);
    for (int mbps : {20, 35, 50, 80, 120, 200}) bitrate_->addItem(tr("%1 Мбит/с").arg(mbps), mbps);
    bitrate_->addItem(tr("Свой…"), 0);
    bitrate_->setToolTip(tr("Битрейт видео (опция кодера b). «Авто» — по разрешению, частоте и кодеку результата: для H.264 1080p30 ≈ 16, 4K30 ≈ 45, "
                            "4K60 ≈ 70 Мбит/с; HEVC ≈ 0,65×, AV1 ≈ 0,55× от этого"));
    bitrateCustom_ = new QSpinBox(encodeCard);
    bitrateCustom_->setRange(1, 400);
    bitrateCustom_->setSuffix(tr(" Мбит/с"));
    bitrateCustom_->setValue(50);
    bitrateCustom_->setVisible(false);
    encodeAudio_ = Muted("", encodeCard);
    encodeAudio_->setMinimumWidth(60);
    encodeAudio_->setWordWrap(true);
    codec_->setSizeAdjustPolicy(QComboBox::AdjustToMinimumContentsLengthWithIcon);
    codec_->setMinimumContentsLength(10);
    encodeForm->addWidget(codec_);
    encodeForm->addWidget(bitDepth_);
    encodeForm->addWidget(chroma_);
    encodeForm->addWidget(bitrate_);
    encodeForm->addWidget(bitrateCustom_);
    encodeForm->addWidget(encodeAudio_, 1);  // «10 бит 4:2:0 · ≈ 45 Мбит/с · файл ≈ 54 МБ · звук копируется»
    eg->addLayout(encodeForm, 0, 1);
    encodeState_ = new QLabel(encodeCard);
    encodeState_->setObjectName("encodeState");
    encodeState_->setWordWrap(true);
    SetRole(encodeState_, "warn");
    eg->addWidget(encodeState_, 0, 2, Qt::AlignTop);
    eg->setColumnStretch(1, 1);
    eg->setColumnMinimumWidth(2, 200);
    layout->addWidget(encodeCard);
    auto applyEncode = [this] {
        if (updating_) return;
        std::map<std::string, std::string> options = model_.project().codecOptions;
        const int choice = bitrate_->currentData().toInt();  // -1 auto, 0 custom, else Mbit/s
        if (choice < 0) options.erase("b");
        else options["b"] = BitrateOption(choice > 0 ? choice : bitrateCustom_->value());
        OutputFormatRequest format;
        format.bitDepth = bitDepth_->currentData().toInt();
        format.chroma = chroma_->currentData().toString().toStdString();
        // a choice the new codec cannot make falls back to «Авто» instead of a plan error
        if (const CodecCaps* caps = FindCodecCaps(codec_->currentData().toString().toStdString())) {
            if (format.bitDepth != 0 && std::find(caps->bitDepths.begin(), caps->bitDepths.end(), format.bitDepth) == caps->bitDepths.end()) format.bitDepth = 0;
            if (format.chroma != "auto" && std::find(caps->chromas.begin(), caps->chromas.end(), format.chroma) == caps->chromas.end()) format.chroma = "auto";
        }
        model_.setEncode(codec_->currentData().toString(), options, format);
    };
    connect(codec_, qOverload<int>(&QComboBox::currentIndexChanged), this, [applyEncode](int) { applyEncode(); });
    connect(bitDepth_, qOverload<int>(&QComboBox::currentIndexChanged), this, [applyEncode](int) { applyEncode(); });
    connect(chroma_, qOverload<int>(&QComboBox::currentIndexChanged), this, [applyEncode](int) { applyEncode(); });
    connect(bitrate_, qOverload<int>(&QComboBox::currentIndexChanged), this, [this, applyEncode](int) {
        bitrateCustom_->setVisible(bitrate_->currentData().toInt() == 0);
        applyEncode();
    });
    connect(bitrateCustom_, &QSpinBox::editingFinished, this, applyEncode);
    footer_ = Muted(tr("Улучшение и Генерация кадров используют глубину и векторы: без них качество ниже. Пасс переиспользуется при совпадении "
                       "отпечатка (исходник, параметры, входы, версия инструмента)."),
                    content);
    footer_->setWordWrap(true);
    layout->addWidget(footer_);

    // ---- versions on disk ----
    auto* versionsCard = Card(content);
    auto* vl = new QVBoxLayout(versionsCard);
    vl->setContentsMargins(10, 6, 10, 6);
    vl->setSpacing(4);
    auto* vh = new QHBoxLayout();
    vh->addWidget(Title(tr("Версии пассов на диске"), versionsCard));
    versionsInfo_ = Muted("", versionsCard);
    versionsInfo_->setWordWrap(true);
    versionsInfo_->setMinimumWidth(120);
    vh->addWidget(versionsInfo_, 1);
    gc_ = new QPushButton(tr("Очистить старые"), versionsCard);
    SetRole(gc_, "small");
    gc_->setToolTip(tr("Удалить предыдущие версии сверх хранимых (pass_versions_keep); версии, на которые ссылаются другие, остаются"));
    vh->addWidget(gc_);
    vl->addLayout(vh);
    versionsRows_ = new QWidget(versionsCard);
    versionsGrid_ = new QGridLayout(versionsRows_);
    versionsGrid_->setContentsMargins(0, 0, 0, 0);
    versionsGrid_->setHorizontalSpacing(10);
    versionsGrid_->setVerticalSpacing(2);
    vl->addWidget(versionsRows_);
    // PR-10: the previews' cache - not versions of passes, its own line (set up by setPreviewRunner)
    previewLine_ = new QWidget(versionsCard);
    auto* ph = new QHBoxLayout(previewLine_);
    ph->setContentsMargins(0, 2, 0, 0);
    previewInfo_ = Muted("", previewLine_);
    previewInfo_->setWordWrap(true);
    ph->addWidget(previewInfo_, 1);
    previewClear_ = new QPushButton(tr("Очистить превью"), previewLine_);
    SetRole(previewClear_, "small");
    ph->addWidget(previewClear_);
    previewLine_->setVisible(false);
    vl->addWidget(previewLine_);
    layout->addWidget(versionsCard);
    connect(gc_, &QPushButton::clicked, this, [this] {
        if (tasks_.busy() || model_.controlMaskBusy()) return;  // the state may have changed since the button was enabled
        try {
            const PassGcReport r = GcPassVersions(model_.project().passesRoot, model_.project().passVersionsKeep);
            Log()->info("gc: {} version(s) removed, {} bytes", r.removed.size(), r.bytes);
        } catch (const std::exception& e) {
            QMessageBox::warning(this, tr("Очистка версий"), QString::fromUtf8(e.what()));
        }
        model_.reloadSources();
    });
    layout->addStretch(1);

    connect(&model_, &AppModel::projectChanged, this, &ProjectPanel::refresh);
    connect(&model_, &AppModel::sourcesChanged, this, &ProjectPanel::refresh);
    connect(&model_, &AppModel::planChanged, this, &ProjectPanel::refresh);
    connect(&model_, &AppModel::engineerModeChanged, this, [this](bool) { refresh(); });
    connect(&tasks_, &TaskQueue::taskStarted, this, [this](int) { refresh(); });  // «Обработать» waits for the running task
    // PR-10: a preview runs for seconds - the versions panel and the mask's row wait for it, nothing else
    connect(&tasks_, &TaskQueue::previewStarted, this, [this](int) { updateGates(); });
    connect(&tasks_, &TaskQueue::previewFinished, this, [this](int, bool) { updateGates(); });
    // PR-8: an import of the control mask - «Обработать», the folder of passes and the versions panel wait for it
    connect(&model_, &AppModel::controlMaskChanged, this, &ProjectPanel::refresh);
    connect(&model_, &AppModel::controlMaskFinished, this, [this](bool, bool, const QString&) { refresh(); });
    refresh();
}

void ProjectPanel::refresh() {
    updating_ = true;
    const Project& p = model_.project();
    const SourceInfo& src = model_.sourceInfo();
    const RunOutcome& out = model_.outcome();
    const bool hasSource = !p.sourceVideo.empty();
    sourceFile_->setText(hasSource ? QString::fromStdWString(p.sourceVideo.filename().wstring()) : tr("не задан — откройте видео (Ctrl+O)"));
    sourceFile_->setToolTip(hasSource ? QString::fromStdWString(p.sourceVideo.wstring()) : QString());
    if (src.width > 0) {
        QString frame = tr("%1×%2 · %3 fps · %4 кадров · %5 с")
                            .arg(src.width)
                            .arg(src.height)
                            .arg(QString::number(src.fps, 'g', 5))
                            .arg(src.frames)
                            .arg(QString::number(src.fps > 0 ? src.frames / src.fps : 0.0, 'f', 1));
        // TASK-0076: a layout the probe did not learn is not shown as the defaults it has - the one a refusal learned, else «not known»;
        // a layout refused (gray, 12-bit ...) in the refusal's words, not as the layout a decoder would fall back to
        const DecodeSupport& decode = model_.sourceDecode();
        const bool unknown = src.pixelFormat == "unknown";
        const bool learned = unknown && !decode.Ok() && !decode.part && !decode.pixelFormat.empty() && decode.pixelFormat != "unknown";
        const bool refusedLayout = learned || (!decode.Ok() && !decode.part && decode.block == DecodeBlock::Layout);
        if (!src.codec.empty())
            frame += " · " + (refusedLayout ? AppModel::codecLabel(src.codec) + " " + DecodeLayoutText(decode.bitDepth, decode.chroma, decode.pixelFormat)
                              : unknown     ? AppModel::codecLabel(src.codec) + tr(", формат заранее неизвестен")
                                            : AppModel::formatLabel(src.codec, src.layout.width ? src.layout : src.decoded));  // «HEVC 10 бит 4:4:4»
        // TASK-0072: a phone video stored landscape, shown turned - as in a player
        if (!src.orientation.Identity())
            frame += src.orientation.rotate ? tr(" · повёрнут на %1°").arg(src.orientation.rotate) + (src.orientation.hflip ? tr(" и отражён") : QString())
                                            : tr(" · отражён");
        // TASK-0073: non-square pixels (DVD, HDV) - the frame is shown stretched, as in a player
        const auto [shownW, shownH] = src.sar.DisplaySize(src.width, src.height);
        if (!src.sar.Square()) frame += tr(" · пиксель %1, показ %2×%3").arg(QString::fromStdString(src.sar.Token())).arg(shownW).arg(shownH);
        sourceFrame_->setText(frame);
        // TASK-0076: the same reading in the tooltip (a refusal learned the layout, or it is not known in advance); a refusal of a part
        // names that part
        // (no decoder starts here - no CUDA, no nvcuvid, no AV1 in NVDEC: no first frame to learn the layout from)
        const bool noDecoder = !decode.Ok() && !decode.part &&
                               (decode.block == DecodeBlock::NoCuda || decode.block == DecodeBlock::NoNvdec || decode.block == DecodeBlock::NoAv1);
        QString stream = refusedLayout          ? DecodeLayoutText(decode.bitDepth, decode.chroma, decode.pixelFormat)
                         : unknown && noDecoder ? tr("формат заранее неизвестен")
                         : unknown              ? tr("формат заранее неизвестен (его узнаёт декодер на первом кадре)")
                                                : DecodeLayoutText(src.bitDepth, src.chroma, src.pixelFormat);
        if (!decode.Ok() && decode.part) {  // what the part was refused for: its frame as stored (Size, OddHeight), else its layout
            const bool otherLayout = decode.pixelFormat != src.pixelFormat && !unknown;
            if (decode.block == DecodeBlock::Size || decode.block == DecodeBlock::OddHeight)
                stream += otherLayout ? tr(", в части — %1, кадр в файле %2×%3").arg(DecodeLayoutText(decode.bitDepth, decode.chroma, decode.pixelFormat)).arg(decode.width).arg(decode.height)
                                      : tr(", в части — кадр в файле %1×%2").arg(decode.width).arg(decode.height);
            else
                stream += tr(", в части — %1").arg(DecodeLayoutText(decode.bitDepth, decode.chroma, decode.pixelFormat));
        }
        QString tip = src.codec.empty() ? QString()
                      : !decode.Ok()    ? tr("Поток: %1; на этом компьютере не декодируется").arg(stream)
                      : unknown         ? tr("Поток: %1").arg(stream)
                                        : tr("Поток: %1; декодируется как %2").arg(stream, QString::fromStdString(src.decoded.Name()));
        if (!src.orientation.Identity()) {
            const QString how = src.orientation.rotate ? (src.orientation.hflip ? tr("повёрнутым и отражённым") : tr("повёрнутым")) : tr("отражённым");
            const QString by = src.orientationFrom == "rotate tag" ? tr("по тегу rotate") : tr("по матрице дисплея");
            tip += tr("\nХранится %1×%2, показывается %3 %4, как в плеере; обработка и результат — в этом виде")
                       .arg(src.codedWidth)
                       .arg(src.codedHeight)
                       .arg(how, by);
        }
        if (!src.sar.Square()) {
            // without a colour stage the source passes through: its grid and pixels (review of TASK-0073)
            const bool passthrough = out.gridWidth && model_.planError().isEmpty() && model_.plan().finalPass.empty();  // no colour pass to encode
            tip += tr("\nПиксели не квадратные (%1, %2): кадр %3×%4 показывается %5×%6, как в плеере. Стадии работают в пикселях источника; %7")
                       .arg(QString::fromStdString(src.sar.Token()))
                       .arg(src.sarFrom == "container" ? tr("по контейнеру") : tr("по потоку"))
                       .arg(src.width)
                       .arg(src.height)
                       .arg(shownW)
                       .arg(shownH)
                       .arg(passthrough ? tr("без цветовых стадий результат пишется как есть — в этой сетке, с теми же пропорциями пикселя")
                                        : tr("результат пишется в квадратных пикселях — в пропорциях показа"));
        }
        sourceFrame_->setToolTip(tip);
    } else {
        sourceFrame_->setText("—");
        sourceFrame_->setToolTip(QString());
    }
    {  // TASK-0078: HDR, wide gamut, Dolby Vision, notes - hidden for an SDR video with nothing to say
        QString tip;
        const QString colour = src.width > 0 ? SourceColourText(src.color, &tip) : QString();
        sourceColour_->setText(colour);
        sourceColour_->setToolTip(tip);
        sourceColour_->setVisible(!colour.isEmpty());
        sourceColourName_->setVisible(!colour.isEmpty());
    }
    sourceAudio_->setText(!hasSource ? "—" : src.audio ? tr("есть — будет скопирован") : tr("нет"));
    sourcePasses_->setText(hasSource ? QString::fromStdWString(p.passesRoot.wstring()) : "—");
    changePasses_->setEnabled(hasSource && !tasks_.mainBusy() && !model_.controlMaskBusy());  // a preview is cancelled by the switch
    const std::string hash = model_.plan().sourceHash;
    sourceHash_->setText(hash.empty() ? "—" : ShortHash(hash) + " · " + model_.sourceHashStatus());
    sourceHash_->setToolTip(QString::fromStdString(hash));

    if (src.width > 0 && model_.planError().isEmpty()) {
        outVideo_->setText(tr("%1×%2 · %3 fps · %4 · %5")
                               .arg(out.width)
                               .arg(out.height)
                               .arg(QString::number(out.fps, 'g', 5))
                               .arg(AppModel::formatLabel(out.codec, out.format))
                               .arg(out.audio ? tr("со звуком") : tr("без звука")));
        // TASK-0073: an anamorphic source - the stages make its grid, the result is it stretched to square pixels
        outVideo_->setToolTip(out.gridWidth && (out.gridWidth != out.width || out.gridHeight != out.height)
                                  ? tr("Стадии работают в кадре %1×%2 (пиксели источника %3); при записи он растягивается до %4×%5 с квадратными пикселями")
                                        .arg(out.gridWidth)
                                        .arg(out.gridHeight)
                                        .arg(QString::fromStdString(src.sar.Token()))
                                        .arg(out.width)
                                        .arg(out.height)
                                  : QString());
        {  // TASK-0083 (HDR step TC-3): the result's colour - nullopt on the legacy path (the row hidden), the source's class by its probe
            const std::optional<PlanColour>& colour = model_.plan().colour;
            const QString text = colour ? ResultColourText(src.color, *colour) : QString();
            outColour_->setText(text);
            outColour_->setVisible(!text.isEmpty());
            outColourName_->setVisible(!text.isEmpty());
        }
        outTime_->setText(tr("%1 · к запуску %2 из %3 (полный прогон — %4)")
                              .arg(FormatDuration(out.seconds))
                              .arg(out.stagesToRun)
                              .arg(out.stagesTotal)
                              .arg(FormatDuration(out.fullSeconds)));
        QStringList reused;
        for (const auto& s : out.reused) reused << (FindStageSchema(s) ? QString::fromStdString(FindStageSchema(s)->title).toLower() : QString::fromStdString(s));
        outReused_->setText(reused.isEmpty() ? tr("— (всё будет посчитано)") : tr("%1 — совпали по отпечатку").arg(reused.join(", ")));
        QString disk = out.newBytes > 0 ? tr("+%1 (предыдущие версии остаются рядом)").arg(HumanBytes(out.newBytes)) : tr("без новых пассов");
        if (const unsigned long long free = model_.freeSpace()) disk += tr(" · свободно %1").arg(HumanBytes(free));
        outDisk_->setText(disk);
    } else {
        for (QLabel* l : {outVideo_, outTime_, outReused_, outDisk_}) l->setText("—");
        outVideo_->setToolTip(QString());
        outColour_->clear();  // TASK-0083: a plan error after PlanProcess may leave plan().colour set - no plan, no colour
        outColour_->setVisible(false);
        outColourName_->setVisible(false);
    }
    outError_->setText(model_.planError());
    outError_->setVisible(!model_.planError().isEmpty() && hasSource);
    {
        const QStringList notes = model_.planNotes();
        outNotes_->setText(notes.join("\n"));
        outNotes_->setVisible(hasSource && !notes.isEmpty());
    }
    const int toRun = std::max(0, out.stagesToRun - 1);  // the encode is not a «stage» for the button
    process_->setText(!model_.sourceDecode().Ok() || model_.colourStopSaid() ? tr("Обработать")  // TASK-0076/0079: nothing runs on such a source
                      : toRun > 0                 ? tr("Обработать · %1").arg(Plural(toRun, tr("стадия"), tr("стадии"), tr("стадий")))
                                                  : tr("Обработать · только кодирование"));
    // a preview does not hold processing back: «Обработать» preempts it (TaskQueue)
    process_->setEnabled(hasSource && canProcess());
    if (hasSource && model_.planError().isEmpty() && !model_.planBlocker().isEmpty()) {  // a stage the run would refuse
        outError_->setText(model_.planBlocker());
        outError_->setVisible(true);
    }

    for (StageCard* c : cards_) c->refresh();
    pipelinePresets_->setEnabled(model_.hasProject());
    {
        const QSignalBlocker b1(codec_), b2(bitrate_), b3(bitrateCustom_), b4(bitDepth_), b5(chroma_);
        // a codec outside the list (libx264 from the JSON or --codec) is an item of its own (PR-9): shown as H.264 NVENC before, choosing
        // H.264 NVENC changed no index and the project kept libx264 - the advice «choose a codec in the card» of a preset's error did nothing
        while (codec_->count() > codecItems_) codec_->removeItem(codec_->count() - 1);
        int idx = codec_->findData(QString::fromStdString(p.codec));
        if (idx < 0) {
            codec_->addItem(tr("%1 (из файла проекта)").arg(QString::fromStdString(p.codec)), QString::fromStdString(p.codec));
            idx = codec_->count() - 1;
        }
        codec_->setCurrentIndex(idx);
        // bit depth and chroma: the project's choice; the items the codec cannot make are greyed out
        const CodecCaps* caps = FindCodecCaps(p.codec);
        auto enableItem = [](QComboBox* combo, int i, bool on) {
            if (auto* m = qobject_cast<QStandardItemModel*>(combo->model()))
                if (QStandardItem* item = m->item(i)) item->setEnabled(on);
        };
        for (int i = 0; i < bitDepth_->count(); ++i) {
            const int d = bitDepth_->itemData(i).toInt();
            enableItem(bitDepth_, i, d == 0 || !caps || std::find(caps->bitDepths.begin(), caps->bitDepths.end(), d) != caps->bitDepths.end());
        }
        for (int i = 0; i < chroma_->count(); ++i) {
            const std::string c = chroma_->itemData(i).toString().toStdString();
            enableItem(chroma_, i, c == "auto" || !caps || std::find(caps->chromas.begin(), caps->chromas.end(), c) != caps->chromas.end());
        }
        bitDepth_->setCurrentIndex(std::max(0, bitDepth_->findData(p.outputFormat.bitDepth)));
        chroma_->setCurrentIndex(std::max(0, chroma_->findData(QString::fromStdString(p.outputFormat.chroma))));
        bitDepth_->setEnabled(hasSource);
        chroma_->setEnabled(hasSource);
        const auto b = p.codecOptions.find("b");
        const std::optional<double> mbps = b == p.codecOptions.end() ? std::nullopt : ParseBitrateMbps(b->second);
        int choice = -1;  // auto
        if (mbps) {
            choice = 0;  // custom unless a preset matches
            for (int i = 0; i < bitrate_->count(); ++i)
                if (bitrate_->itemData(i).toInt() > 0 && std::fabs(bitrate_->itemData(i).toInt() - *mbps) < 0.01) choice = bitrate_->itemData(i).toInt();
            if (choice == 0) bitrateCustom_->setValue(std::max(1, static_cast<int>(std::lround(*mbps))));
        }
        bitrate_->setCurrentIndex(std::max(0, bitrate_->findData(choice)));
        bitrateCustom_->setVisible(choice == 0);
        const bool lossy = LossyCodec(p.codec);
        const bool rated = lossy && HasBitrateControl(p.codec);  // ProRes: the profile sets the rate
        bitrate_->setEnabled(rated && hasSource);
        bitrateCustom_->setEnabled(rated && hasSource);
        // what the run will use and roughly how big the file gets
        QString info;
        if (hasSource && model_.planError().isEmpty() && out.width > 0) info = AppModel::formatLabel({}, out.format);  // «10 бит 4:2:0»
        if (!lossy) info += (info.isEmpty() ? QString() : QString(" · ")) + tr("без потерь");
        else if (!rated) info += (info.isEmpty() ? QString() : QString(" · ")) + tr("поток задаёт профиль");
        else if (hasSource && out.width > 0) {
            const double used = mbps ? *mbps : RecommendedBitrateMbps(p.codec, out.width, out.height, out.fps);
            const double seconds = src.fps > 0.0 ? static_cast<double>(src.frames) / src.fps : 0.0;
            if (!mbps) info += (info.isEmpty() ? QString() : QString(" · ")) + tr("≈ %1 Мбит/с").arg(QString::number(used, 'g', 3));
            if (seconds > 0.0 && used > 0.0) info += (info.isEmpty() ? QString() : QString(" · ")) + tr("файл ≈ %1").arg(HumanBytes(static_cast<unsigned long long>(used * 1e6 / 8.0 * seconds)));
        }
        const QString audio = src.audio ? tr("звук копируется") : (hasSource ? tr("без звука") : QString());
        encodeAudio_->setText(info.isEmpty() ? audio : (audio.isEmpty() ? info : info + " · " + audio));
    }
    const StageEstimate* enc = nullptr;
    for (const auto& e : out.stages)
        if (e.stage == "encode") enc = &e;
    const QString result = p.resultVideo.empty() ? tr("результат") : QString::fromStdWString(p.resultVideo.filename().wstring());
    // TASK-0076: a source this machine cannot decode - no «обновится»: no run starts (as the stages' cards say)
    encodeState_->setText(!hasSource                    ? QString()
                          : model_.sourceRefusalSaid() ? SourceRefusedShortText()
                          : model_.colourStopSaid()    ? ColourStopShortText(model_.colourStopSaidKind(), model_.sourceInfo().color)
                                                       : tr("пересчёт · %1 · %2 обновится").arg(enc ? FormatDuration(enc->seconds) : "—").arg(result));
    refreshVersions();
    updating_ = false;
}

void ProjectPanel::refreshVersions() {
    while (QLayoutItem* item = versionsGrid_->takeAt(0)) {
        delete item->widget();
        delete item;
    }
    const Project& p = model_.project();
    std::vector<PassVersionInfo> versions;
    if (!p.passesRoot.empty()) {
        try {
            versions = ListPassVersions(p.passesRoot);
        } catch (const std::exception& e) {
            Log()->warn("versions: {}", e.what());
        }
    }
    unsigned long long total = 0, history = 0;
    for (const auto& v : versions) {
        total += v.bytes;
        if (!v.current) history += v.bytes;
    }
    versionsInfo_->setText(versions.empty() ? tr("пока ничего не посчитано")
                                            : tr("%1 · %2 на диске, %3 в предыдущих версиях · хранятся %4 на стадию")
                                                  .arg(QString::fromStdWString(p.passesRoot.wstring()), HumanBytes(total), HumanBytes(history),
                                                       Plural(p.passVersionsKeep, tr("последняя"), tr("последние"), tr("последних"))));
    // PR-8: while a task runs or a mask is imported «Вернуть», «Удалить» and gc wait - one could swap the mask under a run or take
    // mask_control before the import's rename, and the import's way back to the previous mask needs its version; PR-10: a preview
    // reads the passes too (updateGates when it starts and ends)
    const bool versionsBusy = tasks_.busy() || model_.controlMaskBusy();
    const QString busyTip = tr("Недоступно во время обработки, превью или загрузки маски");
    historyOnDisk_ = history > 0;
    versionButtons_.clear();
    gc_->setEnabled(history > 0 && !versionsBusy);
    if (versionsBusy) gc_->setToolTip(busyTip);
    else gc_->setToolTip(tr("Удалить предыдущие версии сверх хранимых (pass_versions_keep); версии, на которые ссылаются другие, остаются"));
    if (versions.empty()) return;
    int row = 0, col = 0;
    for (const QString& h : {tr("Стадия"), tr("Версия"), tr("Параметры"), tr("Когда"), tr("Размер"), tr("Состояние"), QString()}) versionsGrid_->addWidget(Muted(h, versionsRows_), row, col++);
    ++row;
    std::map<std::string, int> seen;  // pass -> versions listed so far (the current one is the newest)
    for (const auto& v : versions) {
        const std::string stage = StageForPass(v.pass);
        const int n = ++seen[v.pass];
        int total_n = 0;
        for (const auto& o : versions)
            if (o.pass == v.pass) ++total_n;
        versionsGrid_->addWidget(new QLabel(HumanSourceName(v.pass), versionsRows_), row, 0);
        auto* ver = new QLabel(QString("v%1").arg(total_n - n + 1), versionsRows_);
        SetRole(ver, "mono");
        ver->setToolTip(v.current ? tr("текущая версия") : QString::fromStdString(v.id));
        versionsGrid_->addWidget(ver, row, 1);
        QString tip;
        QString paramsText = stage.empty() ? QString::fromStdString(v.params.dump()) : HumanStageParams(stage, v.params, &tip);
        if (v.pass == kControlMaskPass) {  // no stage, no parameters: the image (PR-8)
            try {
                paramsText = HumanControlMaskParams(Manifest::Load(v.dir).stageParams);
                tip = paramsText;
            } catch (const std::exception&) {
            }
        }
        auto* params = Muted(paramsText, versionsRows_);
        params->setToolTip(tip.isEmpty() ? QString::fromStdString(v.params.dump()) : tip);
        params->setWordWrap(true);
        params->setMinimumWidth(90);
        versionsGrid_->addWidget(params, row, 2);
        versionsGrid_->addWidget(Muted(HumanWhen(v.created), versionsRows_), row, 3);
        versionsGrid_->addWidget(new QLabel(HumanBytes(v.bytes), versionsRows_), row, 4);
        // TASK-0083 (HDR step TC-3): a version of a stage's pass made from another reading of the source's colour (before TC-2, by the
        // other role) - the current one too: a stage that is off says it nowhere else. A mask, a folder of the user's: no stage, no mark;
        // a version of another file at the source's path neither (its hash: the stage card's «другой исходник», not another reading) -
        // against the hash the labels were read with, which a plan failing after the probe keeps with them (its own is "") (review r2)
        const std::string want = stage.empty() ? std::string() : StageReadsGuideColour(stage) ? model_.guideLabel() : model_.colourLabel();
        const std::string& hashNow = model_.labelsHash();
        const bool otherFile = !v.sourceHash.empty() && !hashNow.empty() && v.sourceHash != hashNow;
        const QString colour = otherFile ? QString() : VersionColourText(v.sourceFormat, want);
        QString state;
        const char* tone = "muted";
        if (v.current) {
            const AppModel::StageCardState st = stage.empty() ? AppModel::StageCardState{} : model_.cardState(stage);
            state = tr("текущая");
            if (st.runs) {
                state += tr(" · будет заменена");
                tone = "warn";
            } else if (st.tone == "ok" && colour.isEmpty()) {
                state += tr(" · совпадает");
                tone = "ok";
            } else if (st.tone == "ok") {
                // a card «ok» whose current version is marked: not the version the stage reads - a restore brings another one back
                // («Вернуть» on a version of before TC-2), or the stage decides by its last pass (depth_dlss) and this is the first
                bool restore = false;
                for (const auto& s : model_.plan().stages)
                    if (s.name == stage) restore = s.action == "restore";
                if (restore) state += " · " + st.state;  // the card's «вернётся версия …»
            }
        } else {
            state = tr("предыдущая");
        }
        if (!colour.isEmpty()) {
            state += " · " + colour;
            if (v.current) tone = "warn";  // a previous version stays muted: the stage does not read it
        }
        auto* stateLabel = new QLabel(state, versionsRows_);
        // a marked state wraps: on one line it would widen the grid past the panel's 900 px (the other states keep theirs)
        if (!colour.isEmpty()) stateLabel->setWordWrap(true);
        SetRole(stateLabel, tone);
        versionsGrid_->addWidget(stateLabel, row, 5);
        auto* actions = new QWidget(versionsRows_);
        auto* ah = new QHBoxLayout(actions);
        ah->setContentsMargins(0, 0, 0, 0);
        ah->setSpacing(4);
        const std::string name = v.current ? v.pass : v.pass + "@" + v.id;
        if (v.pass != kScenesPass) {  // the list of cuts has no frames to show (a data pass, PR-13)
            auto* compare = new QPushButton(tr("Сравнить"), actions);
            SetRole(compare, "small");
            compare->setToolTip(tr("Показать эту версию на стороне «после» шторки"));
            connect(compare, &QPushButton::clicked, this, [this, name] {
                if (model_.compareView() != AppModel::CompareView::BeforeAfter) model_.setCompareView(AppModel::CompareView::BeforeAfter);
                model_.showSource(name);
            });
            ah->addWidget(compare);
        }
        if (!v.current) {
            const std::string pass = v.pass, id = v.id;
            auto* use = new QPushButton(tr("Вернуть"), actions);
            SetRole(use, "small");
            use->setToolTip(versionsBusy ? busyTip : tr("Сделать эту версию текущей; нынешняя останется в истории"));
            use->setEnabled(!versionsBusy);
            versionButtons_.push_back(use);
            connect(use, &QPushButton::clicked, this, [this, pass, id] {
                if (tasks_.busy() || model_.controlMaskBusy()) return;
                try {
                    UsePassVersion(model_.project().passesRoot, pass, id);
                } catch (const std::exception& e) {
                    QMessageBox::warning(this, tr("Версии пассов"), QString::fromUtf8(e.what()));
                }
                model_.reloadSources();
            });
            ah->addWidget(use);
            const auto dir = v.dir;
            auto* remove = new QPushButton(tr("Удалить"), actions);
            SetRole(remove, "small");
            remove->setEnabled(!versionsBusy);
            if (versionsBusy) remove->setToolTip(busyTip);
            versionButtons_.push_back(remove);
            connect(remove, &QPushButton::clicked, this, [this, dir, pass, id] {
                if (tasks_.busy() || model_.controlMaskBusy()) return;
                if (QMessageBox::question(this, tr("Удалить версию"), tr("Удалить %1 (%2) с диска?").arg(HumanSourceName(pass), VersionLabel(id))) != QMessageBox::Yes) return;
                if (tasks_.busy() || model_.controlMaskBusy()) {  // started while the question was open (PR-10: a preview)
                    updateGates();
                    QMessageBox::information(this, tr("Удалить версию"), tr("Идёт обработка или превью улучшения — удалите версию, когда они закончатся"));
                    return;
                }
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
                if (ec) QMessageBox::warning(this, tr("Версии пассов"), QString::fromStdString(ec.message()));
                model_.reloadSources();
            });
            ah->addWidget(remove);
        }
        ah->addStretch(1);
        versionsGrid_->addWidget(actions, row, 6);
        ++row;
    }
    versionsGrid_->setColumnStretch(2, 1);
}

StageCard* ProjectPanel::card(const std::string& stage) const {
    for (StageCard* c : cards_)
        if (c->stage() == stage) return c;
    return nullptr;
}

void ProjectPanel::setPreviewRunner(PreviewRunner* runner) {
    preview_ = runner;
    if (!runner) return;
    if (StageCard* nr = card("nr")) nr->setExtra(new NrPreviewBar(model_, *runner, nr));
    connect(previewClear_, &QPushButton::clicked, this, [this] { preview_->clearCache(); });
    auto line = [this] {
        const NrPreviewUsage u = preview_->usage();
        previewLine_->setVisible(u.entries > 0);
        previewInfo_->setText(tr("Превью улучшения: %1 шт. · %2 — не версии пассов; старые удаляются сами (до 16 шт. и 4 ГБ)").arg(u.entries).arg(HumanBytes(u.bytes)));
        const bool busy = tasks_.previewBusy() || preview_->housekeeping();
        previewClear_->setEnabled(!busy);
        previewClear_->setToolTip(busy ? tr("Недоступно, пока считается превью") : tr("Удалить с диска все посчитанные превью этого проекта"));
    };
    connect(preview_, &PreviewRunner::changed, this, line);
    line();
}

void ProjectPanel::updateGates() {
    const bool versionsBusy = tasks_.busy() || model_.controlMaskBusy();
    const QString busyTip = tr("Недоступно во время обработки, превью или загрузки маски");
    gc_->setEnabled(historyOnDisk_ && !versionsBusy);
    gc_->setToolTip(versionsBusy ? busyTip : tr("Удалить предыдущие версии сверх хранимых (pass_versions_keep); версии, на которые ссылаются другие, остаются"));
    for (QPushButton* b : versionButtons_) {
        b->setEnabled(!versionsBusy);
        if (versionsBusy) b->setToolTip(busyTip);
        else if (b->text() == tr("Вернуть")) b->setToolTip(tr("Сделать эту версию текущей; нынешняя останется в истории"));
        else b->setToolTip(QString());
    }
    for (StageCard* card : cards_) card->refreshBusy();
}

bool ProjectPanel::canProcess() const {
    // PR-8: the mask's import (its plan would read the folder being renamed); PR-10: a run waiting for a preempted preview's process to exit;
    // TASK-0076: a plan error (an AV1 source this machine cannot decode among them) holds Ctrl+Return as it holds the button
    return model_.planError().isEmpty() && model_.planBlocker().isEmpty() && !tasks_.mainBusy() && !model_.controlMaskBusy();
}

void ProjectPanel::processAll() {
    Project& p = model_.project();
    if (p.sourceVideo.empty()) return;
    model_.refreshPlanIfPending();  // Ctrl+Return right after an edit: the verdict of the plan it would run
    if (!canProcess()) return;
    if (!model_.saveForRun()) return;
    std::vector<TaskQueue::StagePlan> plan;
    for (const StageEstimate& e : model_.outcome().stages) {
        TaskQueue::StagePlan s;
        s.name = QString::fromStdString(e.stage);
        s.title = model_.stageTitle(e.stage);
        s.seconds = e.seconds;
        s.reused = e.action != "run";
        plan.push_back(s);
    }
    model_.cancelProxies();  // the run rewrites the result while the proxy would be reading it (started again afterwards)
    const int id = tasks_.enqueue(tr("Обработка"), model_.cliPath(), model_.processArgs(), plan);
    refresh();  // off at once: the run starts after a preempted preview's process exited (taskStarted then)
    emit processQueued(id, QString("%1 → %2").arg(QString::fromStdWString(p.sourceVideo.filename().wstring()), QString::fromStdWString(p.resultVideo.filename().wstring())));
}

void ProjectPanel::runStage(const std::string& stage) {
    const Project& p = model_.project();
    const StageEntry* st = nullptr;
    for (const auto& s : p.stages)
        if (s.name == stage) st = &s;
    if (!st || p.sourceVideo.empty()) return;
    if (!model_.sourceDecode().Ok()) return;  // TASK-0076: the plan says why (the stage would refuse the source at once)
    if (model_.colourStop() != ColourStop::None) return;  // TASK-0079: likewise its colour (the card's tooltip says why)
    QStringList args{QString::fromStdString(st->name), "-i", QString::fromStdWString(p.sourceVideo.wstring()), "-o", QString::fromStdWString(p.passesRoot.wstring())};
    // one mapping of the schema keys to the command's options, checked against every command (tests/integration/test_cli.cpp)
    for (const std::string& a : StageCliArgs(st->name, st->params)) args << QString::fromStdString(a);
    tasks_.enqueue(QString::fromStdString(st->name), model_.cliPath(), args);
}

void ProjectPanel::choosePassesRoot() {
    if (!model_.hasProject()) return;
    if (tasks_.mainBusy()) {
        QMessageBox::information(this, tr("Идёт обработка"), tr("Папку пассов можно сменить после окончания обработки."));
        return;
    }
    const QString current = QString::fromStdWString(model_.project().passesRoot.wstring());
    const QString dir = QFileDialog::getExistingDirectory(this, tr("Папка пассов (промежуточные кадры стадий, десятки ГБ)"), current.isEmpty() ? model_.lastDir("passes") : current);
    if (dir.isEmpty()) return;
    model_.rememberDir("passes", QDir(dir).filePath("."));
    model_.setPassesRoot(dir);
}

void ProjectPanel::patchDll() {
    const QString dll = QFileDialog::getOpenFileName(this, tr("Оригинальная nvngx_dlssnr.dll"), QString(), tr("nvngx_dlssnr.dll (nvngx_dlssnr.dll);;DLL (*.dll)"));
    if (dll.isEmpty()) return;
    QStringList args{"nr-patch", "--input", dll};
    // the CLI finds the patcher through DLSSNR_PATCHER_ROOT or tools/dlssnr-patcher near the executable; otherwise ask
    bool patcherKnown = !qEnvironmentVariableIsEmpty("DLSSNR_PATCHER_ROOT");
    QDir dir(QCoreApplication::applicationDirPath());
    for (int up = 0; up < 4 && !patcherKnown; ++up) {
        patcherKnown = QFileInfo::exists(dir.filePath("tools/dlssnr-patcher/dlssnr_patcher.py"));
        if (!dir.cdUp()) break;
    }
    if (!patcherKnown) {
        const QString patcher = QFileDialog::getExistingDirectory(this, tr("Папка dlssnr-patcher (git clone https://github.com/dev-camo/dlssnr-patcher)"));
        if (patcher.isEmpty()) return;
        args << "--patcher" << patcher;
    }
    if (qEnvironmentVariableIsEmpty("CUDA_PATH_V13_3")) {
        const QString cuda = QFileDialog::getExistingDirectory(this, tr("Папка bin CUDA Toolkit 13.3 (ptxas, fatbinary, cuobjdump); Отмена — искать в PATH"));
        if (!cuda.isEmpty()) args << "--cuda-bin" << cuda;
    }
    tasks_.enqueue(tr("nr-patch"), model_.cliPath(), args);
}

}  // namespace dlssvid
