"""
Marks drawn on the map by the Ruler and the Rugosity transect tools (Round 17): labels and point crosses that keep their
size on screen when zooming.
"""

from PyQt5.QtCore import Qt, QPointF
from PyQt5.QtGui import QPen, QFont, QBrush, QColor
from PyQt5.QtWidgets import QGraphicsItem, QGraphicsRectItem, QGraphicsSimpleTextItem

Z_VALUE = 6
LABEL_BACKGROUND = QColor(0, 0, 0, 170)


def addLabel(scene, x, y, text, anchor="center", color=Qt.white, point_size=9):
    """
    A label at the scene point (x, y): white text (several lines allowed) in a dark box. anchor "center" centres the
    box on the point; "below-right" puts it 10 screen pixels below and right of it. Returns the item (to remove with
    scene.removeItem).
    """
    box = QGraphicsRectItem()
    box.setPen(QPen(Qt.NoPen))
    box.setBrush(QBrush(LABEL_BACKGROUND))
    box.setFlag(QGraphicsItem.ItemIgnoresTransformations)
    box.setAcceptedMouseButtons(Qt.NoButton)
    box.setZValue(Z_VALUE)

    label = QGraphicsSimpleTextItem(text, box)
    label.setFont(QFont("Roboto", point_size, QFont.Bold))
    label.setBrush(QBrush(color))
    rect = label.boundingRect()
    pad = 3
    w = rect.width() + 2 * pad
    h = rect.height() + 2 * pad
    if anchor == "center":
        ox, oy = -w / 2.0, -h / 2.0
    else:
        ox, oy = 10.0, 10.0
    box.setRect(ox, oy, w, h)
    label.setPos(ox + pad, oy + pad)
    box.setPos(QPointF(x, y))
    scene.addItem(box)
    return box


def addCross(scene, x, y, color, size=6, width=2):
    """A cross on the scene point (x, y), as the points of the other tools (PickPoints). Returns the item."""
    pen = QPen(color)
    pen.setWidth(width)
    pen.setCosmetic(True)
    point = scene.addEllipse(x, y, 0, 0, pen)
    point.setZValue(Z_VALUE)
    for (ax, ay, bx, by) in ((-size, -size, size, size), (-size, size, size, -size)):
        line = scene.addLine(ax, ay, bx, by, pen)
        line.setPos(QPointF(x, y))
        line.setParentItem(point)
        line.setFlag(QGraphicsItem.ItemIgnoresTransformations)
        line.setZValue(Z_VALUE)
    return point


def addLine(scene, p0, p1, color, width=2, style=Qt.SolidLine):
    """A line from p0 to p1 (scene points) with a pen of constant screen width. Returns the item."""
    pen = QPen(color)
    pen.setWidth(width)
    pen.setCosmetic(True)
    pen.setStyle(style)
    line = scene.addLine(p0[0], p0[1], p1[0], p1[1], pen)
    line.setZValue(Z_VALUE - 1)
    return line


def addDot(scene, x, y, color, radius=2.5):
    """A small filled dot of constant screen size on the scene point (x, y). Returns the item."""
    pen = QPen(Qt.black)
    pen.setWidth(1)
    pen.setCosmetic(True)
    dot = scene.addEllipse(-radius, -radius, 2 * radius, 2 * radius, pen, QBrush(QColor(color)))
    dot.setFlag(QGraphicsItem.ItemIgnoresTransformations)
    dot.setPos(QPointF(x, y))
    dot.setZValue(Z_VALUE)
    return dot


def removeItems(scene, items):
    """Remove the items (None entries are skipped) from the scene."""
    for item in items:
        if item is not None and item.scene() is scene:
            scene.removeItem(item)


def cm(value):
    """A length in cm as shown on the map: 2 decimals below 10 cm, else 1."""
    return "{:.2f}".format(value) if abs(value) < 10.0 else "{:.1f}".format(value)
