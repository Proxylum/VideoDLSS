#pragma once

#include <QString>
#include <string_view>

#include "convert/ColorPlan.h"
#include "io/SourceColor.h"

namespace dlssvid {

// TASK-0078 (HDR TB-1): the «Цвет» row of the source card - «HDR10 (PQ) · BT.2020 · мастеринг 1000 нит · MaxCLL 1000/400», «HDR HLG ·
// BT.2020 · Dolby Vision 8.4 (будет снят)», «BT.2020 SDR», «лог-кривая · BT.2020», what cannot be read right («ICtCp: цвета при
// обработке будут неверны»). Empty for a source on the legacy path with nothing to say (an SDR video: the row is hidden). `tip`: the tags
// with where each was read, and every note in Russian.
QString SourceColourText(const SourceColor& colour, QString* tip = nullptr);
// A note in Russian, by its key (ColourNote::key); the English detail when the key is not known here.
QString ColourNoteText(const SourceColor& colour, const ColourNote& note);

// TASK-0079 (HDR step TB-2; TC-2: another gamut, layers that disagree): the stop of a source's processing (or of everything) in the
// plan's words - what the source is, why, what still works («Обработать · только кодирование» writes it as it is) - and the short line of
// a card or a button.
QString ColourStopText(ColourStop stop, const SourceColor& colour);
QString ColourStopShortText(ColourStop stop, const SourceColor& colour);
// A note of the plan (PlanNote: the source's by ColourNoteText, the encoding's and - TC-2 - processing's by its key) in Russian.
QString PlanNoteText(const SourceColor& colour, const PlanNote& note);
// TASK-0082 (HDR step TC-2): why a pass of this source is recomputed when its label (source_format) differs from the plan's by the colour
// token alone - the layout and the turn the same («yuv420p10» of a pass made before TC-2 against «yuv420p10+c.pq.sdr1»): «изменилось
// чтение цвета HDR-источника» (a PQ / HLG token on either side), «изменилось чтение цвета источника» (wide gamut, log). Empty when the
// tokens are the same or the layout or the turn differ too (another source; a turn says itself).
QString ColourReadingChangeText(std::string_view was, std::string_view now);
// TASK-0083 (HDR step TC-3): the «Цвет» row of «Что получится» - the result's colour off the SDR path (ProcessPlan::colour): «SDR BT.709 из
// HDR PQ» / «… HDR HLG» (the conversion's details are the convert.to_sdr note's), «коды как есть, под тегами источника» (wide gamut, log),
// «как есть, с HDR» / «как есть, с его тегами цвета» (no colour pass). The tags are not said: a container without colour tags (AVI) keeps
// none of them, and its encode.* note says so.
QString ResultColourText(const SourceColor& colour, const PlanColour& result);
// TASK-0083 (TC-3): what the versions panel says of a version of a pass a stage writes - its label (`source.format`, `made`) against the
// label this reading gives the passes of the stage's role (`want`: AppModel::colourLabel / guideLabel, "" for an SDR source and a stopped
// one): «без метки цвета источника» (no label), «сделан до учёта цвета HDR-источника» (a label without a colour token, PQ / HLG read now -
// by `want` alone; «… цвета источника» for wide gamut, log), «сделан при другом чтении цвета источника» (another token, another role).
// Empty when `want` is, when the tokens agree, and when the layout or the turn differ (another source; a turn says itself).
QString VersionColourText(std::string_view made, std::string_view want);

}  // namespace dlssvid
