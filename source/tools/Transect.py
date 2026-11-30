import html

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QColor

from source.tools.Tool import Tool
from source.tools import MapMarks
from source import Shortcuts
from source import Transects


class Transect(Tool):
    """
    Rugosity transect (Round 17): SHIFT + click the start of a line, SHIFT + click its end. The line is kept in the map
    (image.metadata["transects"], see source/Transects.py) with the number of points chosen in the Rugosity
    Transects window (source/QtTransectWidget.py), which shows its profile and rugosity. ESC or CTRL + Z cancel a line
    being drawn. While the tool is on, the lines of the map are drawn (the selected one with its points).
    """

    transectAdded = pyqtSignal(str)     # name of the new line

    LINE_COLOR = QColor(255, 140, 0)
    SELECTED_COLOR = QColor(255, 220, 0)
    POINT_COLOR = QColor(255, 220, 0)
    START_COLOR = Qt.cyan
    MAX_DOTS = 1000                     # the points of the selected line are drawn up to this number

    # points of a new line: the value last chosen in the window (shared by the two viewers)
    points_for_new = Transects.DEFAULT_POINTS

    def __init__(self, viewerplus):
        super(Transect, self).__init__(viewerplus)
        self.start = None           # first click of the line being drawn
        self.start_item = None
        self.items = []             # the drawn lines
        self.selected = None        # name of the selected line
        self.active = False
        self.notice = None          # a message shown once in the panel (e.g. the map has no DEM)

    # ---- tool interface ---------------------------------------------------------------------------------------------

    def activate(self):
        self.active = True
        self.cancelStart()
        self.notice = None
        self.redraw()
        self.showMessage()

    def deactivate(self):
        self.active = False
        self.cancelStart()
        self.undraw()
        self.viewerplus.clearMessage()

    def reset(self):
        """ESC (and every change of tool): cancel the line being drawn."""
        self.cancelStart()
        if self.active:
            self.showMessage()

    def mapChanged(self):
        """The viewer shows another map (or none)."""
        self.cancelStart()
        self.selected = None
        self.notice = None
        self.undraw()
        if self.active:
            self.redraw()
            self.showMessage()

    def hasPoints(self):
        return self.start is not None

    def undo_click(self):
        self.cancelStart()
        if self.active:
            self.showMessage()

    def leftPressed(self, x, y, mods=None):
        image = self.viewerplus.image
        if image is None:
            return
        if image.getDEMChannel() is None:
            self.notice = "This map has no DEM: add one in Project > Maps Editor... to draw rugosity transects."
            self.showMessage()
            return
        self.notice = None
        x = float(x)
        y = float(y)
        if self.start is None:
            self.start = (x, y)
            self.start_item = MapMarks.addCross(self.viewerplus.scene, x, y, self.START_COLOR)
            self.showMessage()
            return
        if (x, y) == self.start:
            return
        start = self.start
        self.cancelStart()
        entry = Transects.addTransect(image, start, (x, y), Transect.points_for_new)
        self.selected = entry["name"]
        self.log.emit("[TOOL][TRANSECT] Transect {:s} added on map {:s}: ({:.1f}, {:.1f}) -> ({:.1f}, {:.1f}) px, "
                      "{:d} points.".format(entry["name"], str(image.name), start[0], start[1], x, y, entry["n"]))
        self.redraw()
        self.showMessage()
        self.transectAdded.emit(entry["name"])

    # ---- drawing ----------------------------------------------------------------------------------------------------

    def cancelStart(self):
        MapMarks.removeItems(self.viewerplus.scene, [self.start_item])
        self.start = None
        self.start_item = None

    def undraw(self):
        MapMarks.removeItems(self.viewerplus.scene, self.items)
        self.items = []

    def setSelected(self, name):
        """The window selected a line (None: no line)."""
        if name == self.selected:
            return
        self.selected = name
        if self.active:
            self.redraw()

    def redraw(self):
        """Draw the lines of the map in the viewer (only while the tool is on)."""
        self.undraw()
        image = self.viewerplus.image
        if not self.active or image is None:
            return
        scene = self.viewerplus.scene
        for entry in Transects.transectsOf(image):
            p0, p1 = entry["p0"], entry["p1"]
            selected = entry["name"] == self.selected
            color = self.SELECTED_COLOR if selected else self.LINE_COLOR
            self.items.append(MapMarks.addLine(scene, p0, p1, color, width=3 if selected else 2))
            if selected and entry["n"] <= self.MAX_DOTS:
                t, xs, ys = Transects.linePoints(p0, p1, entry["n"])
                for x, y in zip(xs, ys):
                    self.items.append(MapMarks.addDot(scene, x, y, self.POINT_COLOR))
            self.items.append(MapMarks.addLabel(scene, p0[0], p0[1], entry["name"], anchor="below-right",
                                                color=color))

    # ---- message panel ----------------------------------------------------------------------------------------------

    def showMessage(self):
        if not self.active:
            return
        undo_key = Shortcuts.bindings.text("undo") or "the Undo key"
        message = "<p><i>Rugosity transect: a straight line sampled on the DEM</i></p>"
        message += "<p>- SHIFT + LMB: click the start of the line, then its end</p>"
        message += "<p>- " + html.escape(undo_key) + " or ESC: cancel the line being drawn</p>"
        message += "<p>The window <b>DEM &gt; Rugosity Transects...</b> shows the profile and the rugosity, sets the " \
                   "number of points and exports the x, y, z values.</p>"
        if self.start is not None:
            message += "<p><b>Start set: SHIFT + click the end of the line.</b></p>"
        if self.notice:
            message += "<p><b>" + html.escape(self.notice) + "</b></p>"
        self.viewerplus.showMessage('<div style="text-align: left;">' + message + '</div>')
