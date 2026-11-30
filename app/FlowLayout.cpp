#include "FlowLayout.h"

#include <QWidget>
#include <algorithm>

namespace dlssvid {

FlowLayout::FlowLayout(QWidget* parent, int hSpacing, int vSpacing) : QLayout(parent), hSpacing_(hSpacing), vSpacing_(vSpacing) {
    setContentsMargins(0, 0, 0, 0);
}

FlowLayout::~FlowLayout() {
    while (QLayoutItem* item = takeAt(0)) delete item;
}

void FlowLayout::addItem(QLayoutItem* item) {
    items_.append(item);
    invalidate();
}

int FlowLayout::count() const { return static_cast<int>(items_.size()); }

QLayoutItem* FlowLayout::itemAt(int index) const { return index >= 0 && index < items_.size() ? items_.at(index) : nullptr; }

QLayoutItem* FlowLayout::takeAt(int index) {
    if (index < 0 || index >= items_.size()) return nullptr;
    QLayoutItem* item = items_.takeAt(index);
    invalidate();
    return item;
}

Qt::Orientations FlowLayout::expandingDirections() const { return {}; }

bool FlowLayout::hasHeightForWidth() const { return true; }

int FlowLayout::heightForWidth(int width) const { return arrange(QRect(0, 0, width, 0), false); }

QSize FlowLayout::minimumSize() const {
    QSize size(0, 0);  // no item shown (the NR preview's second row when idle): no size, not an invalid one
    for (const QLayoutItem* item : items_)
        if (!item->isEmpty()) size = size.expandedTo(item->minimumSize());
    const QMargins m = contentsMargins();
    return size + QSize(m.left() + m.right(), m.top() + m.bottom());
}

void FlowLayout::setOneLineHint(bool on) {
    oneLineHint_ = on;
    invalidate();
}

void FlowLayout::setSpacing(int spacing) {
    hSpacing_ = vSpacing_ = spacing;
    invalidate();
}

int FlowLayout::spacing() const { return hSpacing_; }

QSize FlowLayout::sizeHint() const {
    if (!oneLineHint_) return minimumSize();
    int width = 0, height = 0;
    bool first = true;
    for (const QLayoutItem* item : items_) {
        if (item->isEmpty()) continue;
        const QSize s = item->sizeHint();
        width += (first ? 0 : hSpacing_) + s.width();
        height = std::max(height, s.height());
        first = false;
    }
    const QMargins m = contentsMargins();
    return QSize(width + m.left() + m.right(), height + m.top() + m.bottom());
}

void FlowLayout::setGeometry(const QRect& rect) {
    QLayout::setGeometry(rect);
    arrange(rect, true);
}

int FlowLayout::arrange(const QRect& rect, bool place) const {
    const QMargins m = contentsMargins();
    const QRect area = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom());
    // an item's width on its line: its preferred one, down to its least where the line is narrower
    auto widthOf = [&area](const QLayoutItem* item) { return std::max(item->minimumSize().width(), std::min(item->sizeHint().width(), area.width())); };
    int y = area.y();
    bool firstLine = true;
    for (qsizetype i = 0; i < items_.size();) {
        // the items of this line: as many as fit, at least one
        QList<QLayoutItem*> line;
        int used = 0, lineHeight = 0;
        for (; i < items_.size(); ++i) {
            QLayoutItem* item = items_.at(i);
            if (item->isEmpty()) continue;
            const int w = widthOf(item);
            const int next = line.isEmpty() ? w : used + hSpacing_ + w;
            if (!line.isEmpty() && next > area.width()) break;
            line.append(item);
            used = next;
            lineHeight = std::max(lineHeight, item->sizeHint().height());
        }
        if (line.isEmpty()) break;
        if (!firstLine) y += vSpacing_;
        if (place) {
            int x = area.x();
            for (QLayoutItem* item : line) {
                const int w = widthOf(item);
                const int h = std::min(item->sizeHint().height(), lineHeight);
                item->setGeometry(QRect(x, y + (lineHeight - h) / 2, w, h));
                x += w + hSpacing_;
            }
        }
        y += lineHeight;
        firstLine = false;
    }
    return y - rect.y() + m.bottom();
}

}  // namespace dlssvid
