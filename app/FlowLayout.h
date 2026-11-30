#pragma once

#include <QLayout>
#include <QList>

namespace dlssvid {

// A row of widgets that goes on to the next line where the width runs out (after Qt's flow layout example), for rows whose
// length the content sets: the stage card's «Пресет ▾» / «Сбросить», the NR preview's buttons, the scene list's chips. Its least
// width is its widest item and its height follows the width (heightForWidth). So such a row never makes the project panel wider
// than its widest button - the card wraps it instead (TASK-0085: under the theme eight chips of cuts on one line made their card
// 1462 px wide, of the 866 the 900 px panel has for a card). The items of a line are centred on it vertically, each at the height of
// its size hint - so no item whose height follows its width (a wrapped label): it would be cut; a hidden item takes no place unless
// its size policy keeps it (retainSizeWhenHidden). No stretch: the lines start at the left.
class FlowLayout : public QLayout {
public:
    explicit FlowLayout(QWidget* parent = nullptr, int hSpacing = 6, int vSpacing = 4);
    ~FlowLayout() override;
    // The preferred size: by default the least one, as in Qt's example - a row in a stretching column (the chips, the preview's
    // buttons) takes no width from its neighbours; `true`: all the items on one line - a row in a column that gets its preferred
    // width where the card has room (the head's «Пресет ▾» / «Сбросить»: on one line then, wrapped only at the panel's least width)
    void setOneLineHint(bool on);
    void setSpacing(int spacing) override;  // both, between the items of a line and between the lines
    int spacing() const override;           // between the items of a line

    void addItem(QLayoutItem* item) override;
    int count() const override;
    QLayoutItem* itemAt(int index) const override;
    QLayoutItem* takeAt(int index) override;
    Qt::Orientations expandingDirections() const override;
    bool hasHeightForWidth() const override;
    int heightForWidth(int width) const override;
    QSize minimumSize() const override;
    QSize sizeHint() const override;
    void setGeometry(const QRect& rect) override;

private:
    int arrange(const QRect& rect, bool place) const;  // the height the items take at rect's width; `place`: set their geometry

    QList<QLayoutItem*> items_;
    int hSpacing_;
    int vSpacing_;
    bool oneLineHint_ = false;
};

}  // namespace dlssvid
