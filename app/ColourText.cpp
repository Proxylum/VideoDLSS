#include "ColourText.h"

#include <QCoreApplication>
#include <QStringList>

#include <cmath>

#include "ParamText.h"
#include "pipeline/PassFingerprint.h"

namespace dlssvid {

namespace {
QString Tr(const char* s) { return QCoreApplication::translate("ColourText", s); }
QString Q(const std::string& s) { return QString::fromStdString(s); }

QString GamutText(int primaries) {
    switch (primaries) {
        case 1: return "BT.709";
        case 9: return "BT.2020";
        case 11: return "DCI-P3";
        case 12: return "Display P3";
        case 5: case 6: return "BT.601";
        case 2: return QString();
        default: return Q(PrimariesName(primaries));
    }
}

QString MatrixText(int matrix) {
    switch (matrix) {
        case 10: return "BT.2020 CL";
        case 14: return "ICtCp (BT.2100)";
        default: return Q(MatrixName(matrix));
    }
}

QString LayersText(const SourceColor& c) {  // as LayersWords
    const std::string_view w = LayersWords(c);
    return w == "the first frame says" ? Tr("Первый кадр") : w == "the container says" ? Tr("Контейнер") : Tr("Первый кадр и контейнер");
}
QString LayersTextInside(const SourceColor& c) {  // the same within a sentence
    QString t = LayersText(c);
    if (!t.isEmpty()) t[0] = t[0].toLower();
    return t;
}

QString FieldText(std::string_view field) {
    if (field == "matrix") return Tr("матрица");
    if (field == "primaries") return Tr("охват");
    return Tr("кривая");
}

// «кривая arib-std-b67 / bt2020-10, охват ...» - FFmpeg's names of the values
QString DifferencesText(const std::vector<TagDifference>& d) {
    QStringList parts;
    for (const TagDifference& x : d)
        parts << QString("%1 %2 / %3").arg(FieldText(x.field), Q(TagValueName(x.field, x.a)), Q(TagValueName(x.field, x.b)));
    return parts.join(", ");
}

QString Nits(double v) { return QString::number(std::round(v * 10.0) / 10.0, 'g', 6); }

// «8.4»: profile and the base layer's compatibility, as Dolby Vision's names go
QString DoviName(const SourceColor& c) {
    if (c.doviConf) {  // the profiles with variants by their base (8.1, 8.4, 10.0); the others by their number (5, 7)
        const int p = c.doviConf->profile;
        return p == 8 || p == 9 || p == 10 ? QString("%1.%2").arg(p).arg(c.doviConf->blCompat) : QString::number(p);
    }
    return c.doviProfile ? QString::number(c.doviProfile) : Tr("неизвестного профиля");
}

QString FromText(TagFrom from) {
    switch (from) {
        case TagFrom::Container: return Tr("контейнер");
        case TagFrom::Stream: return Tr("поток");
        case TagFrom::Frame: return Tr("первый кадр");
        case TagFrom::Packet: return Tr("первый пакет");
        case TagFrom::None: break;
    }
    return Tr("не указано");
}

// A class as the row says it: wide gamut by the matrix alone (BT.2020's matrix under other primaries) is not «BT.2020 SDR»
QString ClassText(SourceClass c, int primaries);

QString ClassText(SourceClass c) {
    switch (c) {
        case SourceClass::Legacy: return "SDR";
        case SourceClass::Pq: return Tr("HDR (PQ)");
        case SourceClass::Hlg: return Tr("HDR HLG");
        case SourceClass::Wide: return Tr("BT.2020 SDR");
        case SourceClass::Log: return Tr("лог-кривая");
    }
    return "SDR";
}

QString ClassText(SourceClass c, int primaries) { return c == SourceClass::Wide && primaries != 9 ? Tr("SDR, матрица BT.2020") : ClassText(c); }

// TASK-0079: «… ролик %1 пишется …» - the class as it reads after «ролик(а)»
QString ClipClassText(const SourceColor& c) {
    if (c.cls == SourceClass::Log) return Tr("с лог-кривой");
    if (c.cls == SourceClass::Wide && c.effective.primaries != 9) return Tr("SDR с матрицей BT.2020");
    return ClassText(c.cls, c.effective.primaries);
}

// what processing waits for (ColourStop::OtherGamut: PQ / HLG under primaries the SDR reading does not convert): «обработка %1 — в
// следующей версии»
QString OtherGamutText(const SourceColor& c) { return Tr("HDR с охватом %1").arg(GamutText(c.effective.primaries)); }

// passthrough writes the effective tags - and the HDR records of PQ / HLG only
QString AsItIsText(const SourceColor& c) { return c.Hdr() ? Tr("как есть, с HDR") : Tr("как есть, с его тегами цвета"); }

// TASK-0082 (HDR step TC-2): what SDR from HDR is read from (convert.to_sdr) - «HDR PQ», «HDR HLG»
QString HdrFromText(const SourceColor& c) { return c.cls == SourceClass::Hlg ? Tr("HDR HLG") : Tr("HDR PQ"); }

// TASK-0082: «мастеринг до 4000 нит, MaxCLL 4000» - what is brighter than the peak of 1000 nits the SDR reading takes, as ProcessingNotes
// finds it (convert.above_1000: the mastering's maximum, MaxCLL); empty when neither is above
QString AboveText(const SourceColor& c) {
    QStringList parts;
    if (c.hdr.mdcv && c.hdr.mdcv->hasLuminance && c.hdr.mdcv->maxLum.Value() > 1000.0)
        parts << Tr("мастеринг до %1 нит").arg(Nits(c.hdr.mdcv->maxLum.Value()));
    if (c.hdr.cll && c.hdr.cll->maxCll > 1000) parts << QString("MaxCLL %1").arg(c.hdr.cll->maxCll);
    return parts.join(", ");
}

// TASK-0082: the guide a note names (convert.guide_unlabelled: the core's text starts with its pass - "depth_dlss carries no label ...",
// ProcessRunner's CheckInputsColour), with its stage in the cards' words; empty when the text starts with no guide's pass
QString GuideOfNote(const PlanNote& n, QString* stage) {
    const std::string pass = n.text.substr(0, n.text.find(' '));
    const std::string owner = pass.rfind("depth_", 0) == 0 || pass.rfind("mv_", 0) == 0 ? StageForPass(pass) : std::string();
    if (owner.empty()) return QString();
    *stage = StageName(owner);
    return Q(pass);
}

// TASK-0083 (TC-3): whether a colour token reads SDR from HDR - "c.pq.sdr1", "g.hlg.sdr1": the domain after the role is pq or hlg
// (ColourReadingChangeText, VersionColourText)
bool HdrToken(std::string_view t) {
    if (t.size() < 2) return false;
    const std::string_view domain = t.substr(2, t.find('.', 2) - 2);
    return domain == "pq" || domain == "hlg";
}
}  // namespace

QString ColourNoteText(const SourceColor& c, const ColourNote& n) {
    const RawTags& e = c.effective;
    if (n.key == "source.dv_removed") return Tr("Dolby Vision %1 снимается при любой записи: остаётся базовый слой").arg(DoviName(c));
    if (n.key == "source.dv_record_short")
        return Tr("Dolby Vision %1: запись не называет базу (старая или короче 5 байт) — цвет по тегам; Dolby Vision снимается при любой записи")
            .arg(DoviName(c));
    if (n.key == "source.dv_unknown")
        return Tr("Dolby Vision %1: база не распознана — цвет по тегам; Dolby Vision снимается при любой записи").arg(DoviName(c));
    if (n.key == "source.dv_ipt")
        return c.iptAssumed ? Tr("База Dolby Vision не распознана, а матрица и кривая не указаны — принята база IPT: без RPU её цвета неверны, а RPU эта "
                                 "программа не применяет")
                            : Tr("База Dolby Vision в IPT: без RPU цвета неверны, а RPU эта программа не применяет — цвета при обработке будут неверны");
    if (n.key == "source.matrix_unsupported")
        return Tr("Матрица %1 читается как BT.709 / BT.601 — цвета при обработке будут неверны").arg(MatrixText(e.matrix));
    if (n.key == "source.rgb_hdr")
        return c.rgbLayout ? Tr("RGB-поток HDR / BT.2020 читается как 8-битный SDR — цвета будут неверны")
                           : Tr("Поток YUV помечен матрицей RGB (0) — ни одна матрица YUV к нему не подходит, цвета будут неверны");
    if (n.key == "source.bt2020_assumed") return Tr("Матрица или охват не указаны — принят BT.2020");
    if (n.key == "source.trc_unspecified") return Tr("Охват BT.2020 без кривой — принята кривая SDR");
    if (n.key == "source.trc_not_converted") return Tr("Кривая %1 при охвате BT.2020 (лог камеры?) не переводится").arg(Q(TrcName(e.trc)));
    if (n.key == "source.matrix_2020")
        return e.primaries == 2 ? Tr("Матрица BT.2020, охват не указан — принят широкий охват")
                                : Tr("Матрица BT.2020 при охвате %1 — принят широкий охват").arg(GamutText(e.primaries));
    if (n.key == "source.av1_stream_metadata")
        return Tr("Метаданные HDR внутри потока AV1 здесь не читаются и в результат не переносятся") +
               (c.hdr.Empty() ? Tr("; в контейнере их нет") : Tr("; в контейнере есть"));
    if (n.key == "source.no_hdr_metadata") return Tr("PQ без метаданных мастеринга и уровня света");
    if (n.key == "source.hdr10plus") return Tr("Динамические метаданные HDR10+ в результат не переносятся");
    if (n.key == "source.layers_differ")
        return Tr("%1 (%2) и параметры кодека (%3) размечены по-разному")
            .arg(LayersText(c), ClassText(c.cls, c.effective.primaries), ClassText(c.rawCls, c.stream.primaries));
    if (n.key == "source.frame_differs") return Tr("Первый кадр и поток размечены по-разному (кадр / поток): %1").arg(DifferencesText(FrameDifferences(c)));
    if (n.key == "source.container_differs")
        return Tr("Контейнер размечен иначе, взяты поток или кадр (контейнер / взято): %1").arg(DifferencesText(ContainerDifferences(c)));
    if (n.key == "source.probe_failed")
        return c.lookFailed == FirstLook::Packet ? Tr("Первый видеопакет не прочитан — HDR10+ не проверен")
                                                  : Tr("Первый кадр не прочитан — цвет только по тегам потока и контейнера, записи HDR кадра не прочитаны");
    return Q(n.detail);
}

QString ColourStopShortText(ColourStop stop, const SourceColor& c) {
    switch (stop) {
        case ColourStop::None: return QString();
        case ColourStop::Matrix: return Tr("обработка этой матрицы не поддерживается");
        case ColourStop::DolbyVisionIpt:
        case ColourStop::RgbHdr: return Tr("цвет источника не поддерживается");
        case ColourStop::NoContainerTags: return Tr("контейнер не хранит теги цвета");
        case ColourStop::OtherGamut: return Tr("обработка %1 — в следующей версии").arg(OtherGamutText(c));
        case ColourStop::LayersDiffer: return Tr("обработка ролика с разной разметкой слоёв не поддерживается");
    }
    return QString();
}

QString ColourStopText(ColourStop stop, const SourceColor& c) {
    const QString passthrough = Tr("«Обработать» без стадий («только кодирование») запишет ролик %1").arg(AsItIsText(c));
    switch (stop) {
        case ColourStop::None: return QString();
        case ColourStop::Matrix:
            return Tr("Матрица %1: обработка не поддерживается. %2").arg(MatrixText(c.effective.matrix), passthrough);
        case ColourStop::DolbyVisionIpt:
            return c.iptAssumed ? Tr("Dolby Vision %1: база не распознана, а матрица и кривая не указаны — принята база IPT; без RPU её цвета неверны — "
                                     "ни обработка, ни запись как есть")
                                      .arg(DoviName(c))
                                : Tr("Dolby Vision %1 с базой IPT не поддерживается: без RPU её цвета неверны — ни обработка, ни запись как есть").arg(DoviName(c));
        case ColourStop::RgbHdr:
            return c.rgbLayout ? Tr("RGB-поток HDR / BT.2020 не поддерживается: он читается как 8-битный SDR — ни обработка, ни запись как есть")
                               : Tr("Поток YUV помечен матрицей RGB: ни одна матрица YUV к нему не подходит — ни обработка, ни запись как есть");
        case ColourStop::NoContainerTags:  // the GUI keeps the project's result extension: it is set with the project (project --result)
            return Tr("Этот контейнер не хранит теги цвета: ролик %1 пишется только в .mp4, .mov или .mkv — укажите такой результат проекта")
                .arg(ClipClassText(c));
        case ColourStop::OtherGamut:  // TC-2: the SDR reading converts BT.2020 and BT.709 only
            return Tr("%1 с охватом %2: перевод в SDR умеет только BT.2020 и BT.709 — обработка появится вместе с HDR-результатом. %3")
                .arg(ClassText(c.cls), GamutText(c.effective.primaries), passthrough);
        case ColourStop::LayersDiffer:  // TC-2: the user's decision 2026-11-27 - no processing
            return Tr("Слои ролика размечены по-разному (%1: %2; параметры кодека: %3): обработка такого ролика не поддерживается. %4")
                .arg(LayersTextInside(c), ClassText(c.cls, c.effective.primaries), ClassText(c.rawCls, c.stream.primaries), passthrough);
    }
    return QString();
}

QString PlanNoteText(const SourceColor& c, const PlanNote& n) {
    if (n.scope == "source") return ColourNoteText(c, ColourNote{n.key, n.text, true});
    if (n.key == "encode.tags_filled") {
        const ColorTags t = WrittenTags(c);
        return c.Hdr() ? Tr("Неуказанные теги цвета записываются как BT.2020, чтобы плееры узнали HDR")
                       : Tr("Неуказанные теги цвета записываются по классу источника: матрица %1, охват %2, кривая %3")
                             .arg(Q(MatrixName(t.matrix)), Q(PrimariesName(t.primaries)), Q(TrcName(t.transfer)));
    }
    if (n.key == "encode.hdr_8bit") return Tr("HDR в 8 битах: плавные переходы станут ступеньками — лучше HEVC или AV1 10 бит, или ProRes");
    if (n.key == "encode.range_lost") return Tr("Полный диапазон: результат его не хранит — плееры и декодеры прочтут ограниченный");
    if (n.key == "encode.mdcv_lost") return Tr("Данные мастеринга неполные, а этот контейнер пишет их только целиком — они не перенесутся");
    if (n.key == "encode.mdcv_unfit") return Tr("Данные мастеринга не помещаются в поля этого контейнера — они не перенесутся");
    if (n.key == "encode.mdcv_invalid")
        return Tr("В данных мастеринга нулевая координата, минимальная яркость ниже 0 или max не выше min — читатели этого контейнера отбросят эту "
                  "часть (или их целиком)");
    if (n.key == "encode.records_dropped") {  // the records the source has, the class it is
        QStringList what;
        if (c.hdr.mdcv) what << Tr("мастеринг");
        if (c.hdr.cll) what << Tr("уровень света (MaxCLL / MaxFALL)");
        if (c.hdr.amve) what << Tr("условия просмотра");
        const bool plural = what.size() > 1 || (!c.hdr.mdcv && !c.hdr.cll);  // «условия просмотра» alone are plural too
        return (plural ? Tr("Ролик не HDR (%1): %2 источника не записываются") : Tr("Ролик не HDR (%1): %2 источника не записывается"))
            .arg(ClassText(c.cls, c.effective.primaries), what.join(", "));
    }
    if (n.key == "encode.unchecked")  // the program's list of encoders (the encode card's), not the project's
        return Tr("Кодер не из списка программы (карточка «Кодирование»): цвет результата пишется по плану, но не сверяется");
    if (n.key == "encode.cll_invalid")
        return Tr("Уровень света (MaxCLL / MaxFALL) с одним нулём или вне полей этого контейнера — он не перенесётся");
    if (n.key == "encode.no_amve") return Tr("Условия просмотра (ambient viewing environment) в этот контейнер не переносятся");
    // TASK-0082 (HDR step TC-2): what processing does to a source off the SDR path (scope "convert"), the inputs of a stage off made
    // from another colour reading, and how such a result is written
    if (n.key == "convert.to_sdr")
        return Tr("Результат — SDR BT.709 из %1 (BT.2390, пик 1000 нит, белый 203 нит), с тегами BT.709 и диапазоном источника; без стадий — как "
                  "есть, с HDR")
            .arg(HdrFromText(c));
    if (n.key == "convert.above_1000") {  // PQ only: HLG's OOTF peaks at 1000 nits
        const QString above = AboveText(c);
        return (above.isEmpty() ? Tr("Источник ярче 1000 нит") : Tr("Источник ярче 1000 нит (%1)").arg(above)) +
               Tr(": перевод в SDR берёт пик 1000 нит — блики ярче станут белыми");
    }
    if (n.key == "convert.twelve_bit")
        return (c.bitDepth > 0 ? Tr("Источник в %1 бит").arg(c.bitDepth) : Tr("Источник в 12 бит и больше")) +
               Tr(": пассы (EXR half) хранят около 11 бит");
    if (n.key == "convert.full_range")  // what the container keeps of it is encode.range_lost's
        return Tr("Полный диапазон источника: обработка его сохраняет (о кодеке или контейнере, которые диапазон не хранят, — отдельное предупреждение)");
    if (n.key == "convert.nr_curve_not_applied")  // the curve asked is on the card: not repeated
        return Tr("Улучшение: входная кривая не применяется — на вход приходят кадры SDR BT.709 из HDR");
    if (n.key == "convert.guide_unlabelled") {
        QString stage;
        const QString pass = GuideOfNote(n, &stage);
        return (pass.isEmpty() ? Tr("Пасс глубины или векторов движения") : Tr("Пасс %1 (стадия «%2»)").arg(pass, stage)) +
               Tr(" без метки цвета источника (из прежней версии или импортирован): если он сделан из этого ролика, включите его стадию — она "
                  "переделает пасс по картинке, которую стадии читают сейчас");
    }
    if (n.key == "convert.scenes_before")
        return Tr("Список склеек найден при другом чтении цвета источника (или прежней версией), а не на картинке, которую стадии читают сейчас: "
                  "включите стадию «Склейки», чтобы найти склейки заново");
    if (n.key == "encode.as_is") return Tr("Цветового пасса нет: ролик пишется %1").arg(AsItIsText(c));  // only guides on
    if (n.key == "encode.untagged_matrix")  // SDR from HDR into a container without colour tags (AVI)
        return Tr("Этот контейнер не хранит теги цвета: плееры возьмут матрицу по высоте кадра (BT.601 ниже 720 строк), а результат — BT.709; "
                  "укажите результат проекта .mp4, .mov или .mkv");
    return Q(n.text);
}

QString ColourReadingChangeText(std::string_view was, std::string_view now) {
    const SourceFormatParts a = ParseSourceFormat(was), b = ParseSourceFormat(now);
    if (a.layout != b.layout || !(a.orientation == b.orientation) || a.colour == b.colour) return QString();
    return HdrToken(a.colour) || HdrToken(b.colour) ? Tr("изменилось чтение цвета HDR-источника") : Tr("изменилось чтение цвета источника");
}

QString ResultColourText(const SourceColor& c, const PlanColour& result) {
    switch (result.domain) {  // no default: A8 holds every domain (no compiler warns of a missing case)
        case PlanColour::Domain::SdrFromHdr: return Tr("SDR BT.709 из %1").arg(HdrFromText(c));
        case PlanColour::Domain::Codes: return Tr("коды как есть, под тегами источника");
        case PlanColour::Domain::AsIs: return AsItIsText(c);
    }
    return QString();
}

QString VersionColourText(std::string_view made, std::string_view want) {
    if (want.empty()) return QString();  // an SDR source, a stopped one: nothing reads it by a colour token now
    if (made.empty()) return Tr("без метки цвета источника");  // an earlier standalone command's, imported
    const SourceFormatParts a = ParseSourceFormat(made), b = ParseSourceFormat(want);
    if (a.layout != b.layout || !(a.orientation == b.orientation) || a.colour == b.colour) return QString();
    if (a.colour.empty())  // the label of `process` before TC-2: HDR by the reading now only, as CheckInputsColour says it
        return HdrToken(b.colour) ? Tr("сделан до учёта цвета HDR-источника") : Tr("сделан до учёта цвета источника");
    return Tr("сделан при другом чтении цвета источника");
}

QString SourceColourText(const SourceColor& c, QString* tip) {
    bool planNote = false;
    for (const ColourNote& n : c.notes) planNote = planNote || n.plan;
    if (tip) tip->clear();
    if (c.legacyPath && !c.doviConf && !c.doviRpu && c.hdr.Empty() && !c.hdr10Plus && !planNote) return QString();
    const RawTags& e = c.effective;
    QString text;
    // what cannot be read right comes first and alone: the rest would read as fine
    if (c.refuseAll == ColourRefusal::DolbyVisionIpt) {
        text = c.iptAssumed ? Tr("Dolby Vision %1 (база не распознана, принята IPT) — не поддерживается").arg(DoviName(c))
                            : Tr("Dolby Vision %1 (база IPT) — не поддерживается").arg(DoviName(c));
    } else if (c.refuseAll == ColourRefusal::RgbHdr) {
        text = c.rgbLayout ? Tr("RGB-поток HDR / BT.2020 — не поддерживается")
                           : Tr("Матрица RGB при YUV-раскладке (HDR / BT.2020) — не поддерживается");
    } else if (ProcessStopOf(c) == ColourStop::Matrix) {  // 10 / 14, and off the legacy path a matrix the reading has no Y'CbCr for
        text = Tr("%1 — обработка не поддерживается").arg(MatrixText(e.matrix));
    } else {
        QStringList parts;
        // HDR10: PQ of BT.2020 (said or assumed) with its static metadata; a P3 or BT.709 master is «HDR (PQ)» with its gamut beside
        const bool hdr10 = c.cls == SourceClass::Pq && (e.primaries == 9 || e.primaries == 2) && (c.hdr.mdcv || c.hdr.cll) &&
                           (c.bitDepth == 0 || c.bitDepth >= 10);  // 8-bit PQ is no HDR10
        // wide gamut by the matrix alone (BT.2020's matrix under other primaries): said as such, the primaries beside it
        parts << (hdr10 ? Tr("HDR10 (PQ)") : ClassText(c.cls, e.primaries));
        const QString gamut = GamutText(e.primaries);
        if (!gamut.isEmpty() && !(c.cls == SourceClass::Wide && e.primaries == 9)) parts << gamut;  // «BT.2020 SDR» says it already
        else if (c.Hdr()) parts << Tr("BT.2020 (не указан)");
        const QString dropped = c.Hdr() ? QString() : Tr(" (не переносится)");  // TASK-0079: a stale record under an SDR grade
        if (c.hdr.mdcv && c.hdr.mdcv->hasLuminance) parts << Tr("мастеринг %1 нит").arg(Nits(c.hdr.mdcv->maxLum.Value())) + dropped;
        if (c.hdr.cll) parts << QString("MaxCLL %1/%2").arg(c.hdr.cll->maxCll).arg(c.hdr.cll->maxFall) + dropped;
        if (c.doviConf || c.doviRpu) parts << Tr("Dolby Vision %1 (будет снят)").arg(DoviName(c));
        if (c.hdr10Plus) parts << Tr("HDR10+ (не переносится)");
        text = parts.join(" · ");
    }
    if (tip) {
        QStringList lines;
        lines << Tr("Матрица %1 (%2), охват %3 (%4), кривая %5 (%6), диапазон %7 (%8)")
                     .arg(Q(MatrixName(e.matrix)), FromText(c.matrixFrom), Q(PrimariesName(e.primaries)), FromText(c.primariesFrom), Q(TrcName(e.trc)),
                          FromText(c.trcFrom), Q(RangeName(e.range)), FromText(c.rangeFrom));
        // what processing gives - the stop ResolveColor takes (ProcessStopOf), so the card promises no SDR where the plan stops
        const ColourStop stop = ProcessStopOf(c);
        if (c.refuseAll != ColourRefusal::None)
            lines << Tr("Ни обработка, ни запись как есть: такой ролик не поддерживается");
        else if (stop == ColourStop::Matrix)  // no later version lifts it
            lines << Tr("Обработка этой матрицы не поддерживается; без стадий («только кодирование») ролик пишется %1").arg(AsItIsText(c));
        else if (stop == ColourStop::OtherGamut)
            lines << Tr("Перевод в SDR умеет только охваты BT.2020 и BT.709: обработка %1 — в следующей версии; без стадий («только кодирование») "
                        "ролик пишется %2")
                         .arg(OtherGamutText(c), AsItIsText(c));
        else if (stop == ColourStop::LayersDiffer)
            lines << Tr("Обработка ролика с разной разметкой слоёв не поддерживается; без стадий («только кодирование») ролик пишется %1")
                         .arg(AsItIsText(c));
        else if (c.Hdr())  // PQ / HLG under BT.2020 or BT.709 primaries
            lines << Tr("Обработка: SDR BT.709 из HDR (BT.2390, пик 1000 нит, белый 203 нит); без стадий — как есть, с HDR");
        else if (!c.legacyPath)  // wide gamut, log
            lines << Tr("Обработка: коды как есть, под тегами источника");
        // TC-2: the viewport reads the codes (ColorPlan::View) - an HDR source shows washed out there until the viewport converts
        if (!c.legacyPath && c.Hdr()) lines << Tr("Вьюпорт пока показывает HDR без перевода — файл это не затрагивает");
        for (const ColourNote& n : c.notes) lines << ColourNoteText(c, n);
        *tip = lines.join('\n');
    }
    return text;
}

}  // namespace dlssvid
