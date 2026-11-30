import html

from PyQt5.QtCore import Qt
from PyQt5.QtGui import QColor

from source.tools.Tool import Tool
from source.tools import MapMarks
from source import Shortcuts
from source import Transects


class ChainRuler(Tool):
    """
    The Ruler (Round 17): distances from click to click. SHIFT + click adds a point; each segment shows its length and
    the last point the total. On a map with a DEM, it also shows the distance over the surface (the DEM followed at
    its resolution) and the height change. CTRL + Z removes the last point, SPACEBAR ends the chain (the next click
    starts a new one), ESC clears it. Distances use the pixel size of the map, as every TagLab measure. It never snaps
    to regions (the Measure tool, used to set the pixel size, does).
    """

    LINE_COLOR = QColor(255, 220, 0)
    POINT_COLOR = Qt.cyan
    MAX_ROWS = 5            # segments listed in the message panel (the last ones; every segment has its map label)

    def __init__(self, viewerplus):
        super(ChainRuler, self).__init__(viewerplus)

        self.points = []            # [(x, y)] scene coordinates (map pixels)
        self.segments = []          # Transects.segmentMeasure of each segment
        self.point_items = []       # the cross of each point
        self.segment_items = []     # [line, label] of each segment
        self.total_item = None
        self.finished = False       # SPACEBAR ended the chain: the next click starts a new one
        self.image = None           # the map of the chain
        self.active = False

        # the DEM of the map in the viewer (opened when first needed, closed when the tool is left)
        self.reader = None
        self.reader_image = None
        self.dem_warning = None
        self.dem_problem = None

    # ---- tool interface ---------------------------------------------------------------------------------------------

    def activate(self):
        self.active = True
        self.clearChain()
        self.showMessage()

    def deactivate(self):
        self.active = False
        self.clearChain()
        self.closeDem()
        self.viewerplus.clearMessage()

    def reset(self):
        """ESC (and every change of tool): clear the chain."""
        self.clearChain()
        if self.active:
            self.showMessage()

    def mapChanged(self):
        """The viewer shows another map (or none): the chain belonged to the old one."""
        self.clearChain()
        self.closeDem()
        if self.active:
            self.showMessage()

    def leftPressed(self, x, y, mods=None):
        image = self.viewerplus.image
        if image is None:
            return
        if self.finished or (self.image is not None and image is not self.image):
            self.clearChain()
        self.image = image
        self.addPoint(float(x), float(y))

    def apply(self):
        """SPACEBAR: end the chain (it stays on the map until the next click)."""
        if len(self.points) < 2 or self.finished:
            return
        self.finished = True
        total = self.totals()
        message = "[TOOL][RULER] Chain of {:d} segments: {:.2f} cm".format(len(self.segments), total["flat_cm"])
        if total["surface_cm"] is not None:
            message += ", surface {:.2f} cm".format(total["surface_cm"])
        if total["dz_cm"] is not None:
            message += ", dz {:+.2f} cm".format(total["dz_cm"])
        self.log.emit(message)
        self.showMessage()

    def hasPoints(self):
        return len(self.points) > 0

    def undo_click(self):
        """CTRL + Z: remove the last point."""
        if not self.points:
            return
        scene = self.viewerplus.scene
        self.points.pop()
        MapMarks.removeItems(scene, [self.point_items.pop()])
        if self.segments:
            self.segments.pop()
            MapMarks.removeItems(scene, self.segment_items.pop())
        self.finished = False
        if not self.points:
            self.image = None
        self.updateTotal()
        self.showMessage()

    # ---- chain ------------------------------------------------------------------------------------------------------

    def addPoint(self, x, y):
        scene = self.viewerplus.scene
        self.points.append((x, y))
        self.point_items.append(MapMarks.addCross(scene, x, y, self.POINT_COLOR))
        if len(self.points) >= 2:
            p0, p1 = self.points[-2], self.points[-1]
            seg = Transects.segmentMeasure(self.demReader(), p0, p1, self.image.pixelSize())
            self.segments.append(seg)
            line = MapMarks.addLine(scene, p0, p1, self.LINE_COLOR)
            label = MapMarks.addLabel(scene, (p0[0] + p1[0]) / 2.0, (p0[1] + p1[1]) / 2.0, self.segmentText(seg))
            self.segment_items.append([line, label])
        self.updateTotal()
        self.showMessage()

    def clearChain(self):
        scene = self.viewerplus.scene
        MapMarks.removeItems(scene, self.point_items)
        for items in self.segment_items:
            MapMarks.removeItems(scene, items)
        MapMarks.removeItems(scene, [self.total_item])
        self.points = []
        self.segments = []
        self.point_items = []
        self.segment_items = []
        self.total_item = None
        self.finished = False
        self.image = None

    def totals(self):
        """{flat_cm, surface_cm, dz_cm} of the whole chain (surface and dz None without a DEM value)."""
        flat = sum(seg["flat_cm"] for seg in self.segments)
        surfaces = [seg["surface_cm"] for seg in self.segments]
        surface = sum(surfaces) if surfaces and all(s is not None for s in surfaces) else None
        dz = None
        reader = self.demReader() if self.segments else None
        if reader is not None and len(self.points) >= 2:
            first, last = self.points[0], self.points[-1]
            z, valid = Transects.sampleDem(reader, [first[0], last[0]], [first[1], last[1]])
            if valid.all():
                dz = float(z[1] - z[0]) * 100.0
        return {"flat_cm": flat, "surface_cm": surface, "dz_cm": dz}

    def updateTotal(self):
        scene = self.viewerplus.scene
        MapMarks.removeItems(scene, [self.total_item])
        self.total_item = None
        if len(self.segments) < 2:
            return
        total = self.totals()
        text = "Total " + MapMarks.cm(total["flat_cm"]) + " cm"
        if total["surface_cm"] is not None:
            text += "\nsurface " + MapMarks.cm(total["surface_cm"]) + " cm"
        if total["dz_cm"] is not None:
            text += "\nΔz {:+.1f} cm".format(total["dz_cm"])
        last = self.points[-1]
        self.total_item = MapMarks.addLabel(scene, last[0], last[1], text, anchor="below-right",
                                            color=self.LINE_COLOR)

    @staticmethod
    def segmentText(seg):
        text = MapMarks.cm(seg["flat_cm"]) + " cm"
        if seg["surface_cm"] is not None:
            text += "\nsurface " + MapMarks.cm(seg["surface_cm"])
            if seg["dz_cm"] is not None:
                text += ", Δz {:+.1f}".format(seg["dz_cm"])
            if seg["valid_pct"] is not None and seg["valid_pct"] < 100.0:
                text += " *"
        return text

    # ---- DEM --------------------------------------------------------------------------------------------------------

    def demReader(self):
        """The DemReader of the map in the viewer, or None (no DEM, or it can't be read)."""
        image = self.viewerplus.image
        if image is not self.reader_image:
            self.closeDem()
            self.reader_image = image
            if image is not None and image.getDEMChannel() is not None:
                try:
                    self.reader = Transects.openReader(image, self.viewerplus.taglab_dir)
                    self.dem_warning = Transects.demWarning(self.reader, image)
                except Exception as e:
                    self.reader = None
                    self.dem_problem = "The DEM of this map can't be read ({:s}): flat distances only.".format(str(e))
        return self.reader

    def closeDem(self):
        if self.reader is not None:
            try:
                self.reader.close()
            except Exception:
                pass
        self.reader = None
        self.reader_image = None
        self.dem_warning = None
        self.dem_problem = None

    # ---- message panel ----------------------------------------------------------------------------------------------

    def showMessage(self):
        if not self.active:
            return
        undo_key = Shortcuts.bindings.text("undo") or "the Undo key"
        message = "<p><i>Ruler: distances from click to click</i></p>"
        message += "<p>- SHIFT + LMB: add a point; " + html.escape(undo_key) + ": remove the last one</p>"
        message += "<p>- SPACEBAR: end the chain; ESC: clear</p>"

        reader = self.demReader()
        if self.dem_problem:
            message += "<p>" + html.escape(self.dem_problem) + "</p>"
        elif reader is None:
            message += "<p>No DEM on this map: flat distances only.</p>"
        else:
            message += "<p>With the DEM: also the distance over the surface and the height change (Δz).</p>"
            if self.dem_warning:
                message += "<p><b>" + html.escape(self.dem_warning) + "</b></p>"

        if self.segments:
            dem = any(seg["surface_cm"] is not None for seg in self.segments)
            rows = "<tr><th align='left'>#&nbsp;</th><th align='right'>cm&nbsp;</th>"
            if dem:
                rows += "<th align='right'>3D cm&nbsp;</th><th align='right'>surface cm&nbsp;</th>" \
                        "<th align='right'>Δz cm</th>"
            rows += "</tr>"
            first = max(0, len(self.segments) - self.MAX_ROWS)
            partial = False
            for i in range(first, len(self.segments)):
                seg = self.segments[i]
                rows += "<tr><td>{:d}&nbsp;</td><td align='right'>{:.2f}&nbsp;</td>".format(i + 1, seg["flat_cm"])
                if dem:
                    dz = seg["dz_cm"]
                    d3 = "" if dz is None else "{:.2f}".format((seg["flat_cm"] ** 2 + dz ** 2) ** 0.5)
                    surface = "" if seg["surface_cm"] is None else "{:.2f}".format(seg["surface_cm"])
                    mark = ""
                    if seg["valid_pct"] is not None and seg["valid_pct"] < 100.0:
                        mark = " *"
                        partial = True
                    rows += "<td align='right'>{:s}&nbsp;</td><td align='right'>{:s}{:s}&nbsp;</td>" \
                            "<td align='right'>{:s}</td>".format(d3, surface, mark,
                                                                 "" if dz is None else "{:+.2f}".format(dz))
                rows += "</tr>"
            if first > 0:
                message += "<p>({:d} earlier segments not listed)</p>".format(first)
            message += "<table cellspacing='0' cellpadding='1'>" + rows + "</table>"

            total = self.totals()
            text = "Total: {:.2f} cm".format(total["flat_cm"])
            if total["surface_cm"] is not None:
                text += ", over the surface {:.2f} cm".format(total["surface_cm"])
            if total["dz_cm"] is not None:
                text += ", Δz (last - first point) {:+.2f} cm".format(total["dz_cm"])
            message += "<p><b>" + text + "</b></p>"
            if partial:
                message += "<p>* part of the segment has no DEM value: that part counts flat.</p>"
            if self.finished:
                message += "<p>Chain ended: the next SHIFT + click starts a new one.</p>"

        self.viewerplus.showMessage('<div style="text-align: left;">' + message + '</div>')
