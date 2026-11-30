"""
The window of DEM > Rugosity Transects (Round 17): the rugosity transects of the map in the active viewer, their
profile and rugosity, the number of points of each line and the CSV export. The lines are drawn with the Rugosity
transect tool (source/tools/Transect.py); the values come from source/Transects.py.
"""

import html
import os

import numpy as np

from PyQt5.QtCore import Qt, pyqtSignal, pyqtSlot
from PyQt5.QtWidgets import QWidget, QLabel, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QHeaderView, \
    QHBoxLayout, QVBoxLayout, QAbstractItemView, QMenu, QFileDialog, QMessageBox, QApplication, QSizePolicy

from matplotlib.figure import Figure
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg

from source import Transects
from source.tools.Transect import Transect

COL_NAME, COL_POINTS, COL_LENGTH, COL_RUGOSITY, COL_RELIEF = range(5)
HEADERS = ["Name", "Points", "Length (cm)", "Rugosity", "Relief (cm)"]

DARK = {"face": "#373737", "axes": "#2b2b2b", "text": "white", "grid": "#777777", "full": "#9a9a9a",
        "line": "#ffb000"}
LIGHT = {"face": "white", "axes": "white", "text": "black", "grid": "#bbbbbb", "full": "#888888", "line": "#d35400"}


def drawProfile(figure, title, profile, full, n, colors):
    """Draw the profile of a line (Transects.Profile of its n points and at full resolution) on the figure."""
    figure.clear()
    figure.set_facecolor(colors["face"])
    ax = figure.add_subplot(111)
    ax.set_facecolor(colors["axes"])
    for spine in ax.spines.values():
        spine.set_color(colors["text"])
    ax.tick_params(colors=colors["text"], labelsize=8)
    ax.set_xlabel("Distance along the line (cm)", color=colors["text"], fontsize=9)
    ax.set_ylabel("Height (m)", color=colors["text"], fontsize=9)
    ax.set_title(title, color=colors["text"], fontsize=9)
    ax.grid(True, color=colors["grid"], alpha=0.4, linewidth=0.5)

    if profile is None or not np.any(profile.valid):
        ax.text(0.5, 0.5, "No DEM values on this line", ha="center", va="center", color=colors["text"],
                transform=ax.transAxes)
        return

    if full is not None:
        ax.plot(full.d_m * 100.0, full.z, color=colors["full"], linewidth=0.8, label="DEM (every pixel)")
    marker = "o" if n <= 300 else None
    ax.plot(profile.d_m * 100.0, profile.z, color=colors["line"], linewidth=1.2, marker=marker, markersize=3,
            label="{:d} points".format(n))
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    legend = ax.legend(fontsize=8, loc="best", frameon=False)
    for text in legend.get_texts():
        text.set_color(colors["text"])
    figure.tight_layout()


def exportTransects(parent, filename, images, taglab_dir):
    """
    Write the two CSV files of the lines of the maps (Transects.exportCSV) and tell the user what was written.
    Returns exportCSV's result, or None if it failed.
    """
    QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        result = Transects.exportCSV(filename, images, taglab_dir)
    except Exception as e:
        QApplication.restoreOverrideCursor()
        QMessageBox.critical(parent, "Rugosity Transects", "The export failed: " + str(e))
        return None
    QApplication.restoreOverrideCursor()
    points_filename, count, no_dem = result
    if count == 0:
        text = "There are no rugosity transects to export"
        text += " on the maps with a DEM." if no_dem else "."
    else:
        text = "{:d} lines exported:\n{:s} (one row per line)\n{:s} (one row per point)".format(
            count, filename, points_filename)
    if no_dem:
        text += "\n\nMaps with lines but without a DEM (skipped): " + ", ".join(no_dem)
    box = QMessageBox(parent)
    box.setWindowTitle("Rugosity Transects")
    box.setText(text)
    box.exec()
    return result


class QtTransectWidget(QWidget):
    """
    The window shows the lines of one map (setMap). Signals: closed; selectionChanged(name, "" for none);
    transectsChanged (a line was renamed, deleted or got another number of points: the tools redraw).
    """

    closed = pyqtSignal()
    selectionChanged = pyqtSignal(str)
    transectsChanged = pyqtSignal()

    def __init__(self, project, taglab_dir, parent=None):
        super(QtTransectWidget, self).__init__(parent)
        self.setWindowFlags(Qt.Window)
        self.setWindowTitle("Rugosity Transects")
        self.setAttribute(Qt.WA_DeleteOnClose)

        self.project = project
        self.taglab_dir = taglab_dir
        self.image = None
        self.reader = None
        self.dem_warning = None
        self.dem_problem = None
        self.entries = []           # the lines of the map, in table order
        self.values = {}            # name -> (profile, stats) of its n points
        self.filling = False

        self.lblMap = QLabel()
        self.lblMap.setWordWrap(True)

        self.table = QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.DoubleClicked | QAbstractItemView.EditKeyPressed)
        self.table.verticalHeader().setVisible(False)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(COL_NAME, QHeaderView.Stretch)
        for col in range(1, len(HEADERS)):
            header.setSectionResizeMode(col, QHeaderView.ResizeToContents)
        header.setMinimumSectionSize(64)     # the Name column stays readable
        self.table.setMinimumWidth(430)

        self.spinPoints = QSpinBox()
        self.spinPoints.setRange(Transects.MIN_POINTS, Transects.MAX_POINTS)
        self.spinPoints.setValue(Transect.points_for_new)
        self.spinPoints.setKeyboardTracking(False)
        self.spinPoints.setToolTip("Number of evenly spaced points from the start to the end of the selected line "
                                   "(both included). New lines use it too.")
        points = QHBoxLayout()
        points.addWidget(QLabel("Points along the line:"))
        points.addWidget(self.spinPoints)
        points.addStretch(1)

        hint = QLabel("Draw a line with the Rugosity transect tool: SHIFT + click its start, then its end. "
                      "Double-click a name to rename it.")
        hint.setWordWrap(True)

        left = QVBoxLayout()
        left.addWidget(self.table, 1)
        left.addLayout(points)
        left.addWidget(hint)

        self.figure = Figure(figsize=(6, 3.5), dpi=100)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.canvas.setMinimumSize(420, 260)

        top = QHBoxLayout()
        top.addLayout(left, 2)
        top.addWidget(self.canvas, 3)

        self.lblStats = QLabel()
        self.lblStats.setWordWrap(True)
        self.lblStats.setTextFormat(Qt.RichText)
        self.lblStats.setTextInteractionFlags(Qt.TextSelectableByMouse)

        self.btnExport = QPushButton("Export CSV")
        menu = QMenu(self.btnExport)
        self.actExportMap = menu.addAction("This map...")
        self.actExportAll = menu.addAction("All maps...")
        self.btnExport.setMenu(menu)
        self.btnExport.setToolTip("Two files: one row per line (rugosity, lengths, relief) and one row per point "
                                  "(x, y, z)")
        self.btnChart = QPushButton("Save Chart...")
        self.btnDelete = QPushButton("Delete")
        self.btnClose = QPushButton("Close")
        buttons = QHBoxLayout()
        buttons.addWidget(self.btnExport)
        buttons.addWidget(self.btnChart)
        buttons.addWidget(self.btnDelete)
        buttons.addStretch(1)
        buttons.addWidget(self.btnClose)

        layout = QVBoxLayout()
        layout.addWidget(self.lblMap)
        layout.addLayout(top, 1)
        layout.addWidget(self.lblStats)
        layout.addLayout(buttons)
        self.setLayout(layout)
        self.resize(1000, 620)

        self.table.itemSelectionChanged.connect(self.rowChanged)
        self.table.itemChanged.connect(self.itemEdited)
        self.spinPoints.valueChanged.connect(self.pointsChanged)
        self.actExportMap.triggered.connect(lambda: self.exportDialog(all_maps=False))
        self.actExportAll.triggered.connect(lambda: self.exportDialog(all_maps=True))
        self.btnChart.clicked.connect(self.saveChartDialog)
        self.btnDelete.clicked.connect(self.deleteSelected)
        self.btnClose.clicked.connect(self.close)

        self.setMap(None)

    # ---- map --------------------------------------------------------------------------------------------------------

    def setMap(self, image):
        """Show the lines of this map (None: no map). The same map only refreshes the values."""
        if image is not self.image:
            self.closeDem()
            self.image = image
            self.values = {}
            if image is not None and image.getDEMChannel() is not None:
                try:
                    self.reader = Transects.openReader(image, self.taglab_dir)
                    self.dem_warning = Transects.demWarning(self.reader, image)
                except Exception as e:
                    self.reader = None
                    self.dem_problem = "The DEM of this map can't be read: " + str(e)
        self.refresh()

    def closeDem(self):
        if self.reader is not None:
            try:
                self.reader.close()
            except Exception:
                pass
        self.reader = None
        self.dem_warning = None
        self.dem_problem = None

    # ---- table ------------------------------------------------------------------------------------------------------

    def selectedName(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        row = rows[0].row()
        if 0 <= row < len(self.entries):
            return self.entries[row]["name"]
        return None

    def selectedEntry(self):
        name = self.selectedName()
        return Transects.find(self.entries, name) if name is not None else None

    def lineValues(self, entry):
        """(profile, stats) of the n points of the line (cached by its ends and n); (None, None) without a DEM."""
        if self.reader is None:
            return None, None
        key = (tuple(entry["p0"]), tuple(entry["p1"]), int(entry["n"]))
        cached = self.values.get(entry["name"])
        if cached is not None and cached[0] == key:
            return cached[1], cached[2]
        profile = Transects.sampleLine(self.reader, entry["p0"], entry["p1"], entry["n"], self.image.pixelSize())
        stats = Transects.profileStats(profile)
        self.values[entry["name"]] = (key, profile, stats)
        return profile, stats

    def refresh(self, select=None):
        """Fill the table again; select the line named select (default: keep the selected line)."""
        keep = select if select is not None else self.selectedName()
        image = self.image
        self.entries = Transects.transectsOf(image) if image is not None else []

        if image is None:
            self.lblMap.setText("No map is shown.")
        elif image.getDEMChannel() is None:
            self.lblMap.setText("<b>Map: {:s}</b> - this map has no DEM: rugosity transects need one (Project > "
                                "Maps Editor...).".format(html.escape(str(image.name))))
        else:
            self.lblMap.setText("<b>Map: {:s}</b> ({:s}), pixel size {:.3f} mm".format(
                html.escape(str(image.name)), html.escape(str(image.acquisition_date or "no date")),
                image.pixelSize()))

        self.filling = True
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.entries))
        for row, entry in enumerate(self.entries):
            profile, stats = self.lineValues(entry)
            texts = [entry["name"], str(entry["n"]), "", "", ""]
            length_cm = Transects.lengthPx(entry["p0"], entry["p1"]) * image.pixelSize() / 10.0
            texts[COL_LENGTH] = "{:.2f}".format(length_cm)
            if stats is not None:
                texts[COL_RUGOSITY] = "-" if stats["rugosity"] is None else "{:.3f}".format(stats["rugosity"])
                texts[COL_RELIEF] = "-" if stats["relief_cm"] is None else "{:.2f}".format(stats["relief_cm"])
            for col, text in enumerate(texts):
                item = QTableWidgetItem(text)
                flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled
                if col == COL_NAME:
                    flags |= Qt.ItemIsEditable
                else:
                    item.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                item.setFlags(flags)
                self.table.setItem(row, col, item)
        self.table.clearSelection()
        names = [entry["name"] for entry in self.entries]
        if keep in names:
            self.table.selectRow(names.index(keep))
        elif names:
            self.table.selectRow(len(names) - 1)
        self.table.blockSignals(False)
        self.filling = False

        enabled = image is not None
        self.spinPoints.setEnabled(enabled)
        self.btnExport.setEnabled(enabled)
        self.btnDelete.setEnabled(bool(self.entries))
        self.rowChanged()

    @pyqtSlot()
    def rowChanged(self):
        if self.filling:
            return
        entry = self.selectedEntry()
        if entry is not None:
            self.spinPoints.blockSignals(True)
            self.spinPoints.setValue(int(entry["n"]))
            self.spinPoints.blockSignals(False)
        self.btnChart.setEnabled(entry is not None and self.reader is not None)
        self.updateProfile()
        self.selectionChanged.emit(entry["name"] if entry is not None else "")

    @pyqtSlot(QTableWidgetItem)
    def itemEdited(self, item):
        if self.filling or item.column() != COL_NAME:
            return
        row = item.row()
        if not (0 <= row < len(self.entries)):
            return
        old = self.entries[row]["name"]
        new = item.text().strip()
        if new == old:
            return
        try:
            Transects.renameTransect(self.image, old, new)
        except ValueError as e:
            QMessageBox.warning(self, "Rugosity Transects", str(e))
            self.refresh(select=old)
            return
        if old in self.values:
            self.values[new] = self.values.pop(old)
        self.refresh(select=new)
        self.transectsChanged.emit()

    @pyqtSlot(int)
    def pointsChanged(self, n):
        Transect.points_for_new = int(n)
        entry = self.selectedEntry()
        if entry is None or self.image is None:
            return
        if int(entry["n"]) == int(n):
            return
        Transects.setPoints(self.image, entry["name"], n)
        self.refresh(select=entry["name"])
        self.transectsChanged.emit()

    @pyqtSlot()
    def deleteSelected(self):
        entry = self.selectedEntry()
        if entry is None:
            return
        reply = QMessageBox.question(self, "Rugosity Transects", "Delete the line {:s}? This can't be undone."
                                     .format(entry["name"]), QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
        Transects.removeTransect(self.image, entry["name"])
        self.values.pop(entry["name"], None)
        self.refresh()
        self.transectsChanged.emit()

    # ---- profile and stats ------------------------------------------------------------------------------------------

    def fullProfile(self, entry):
        """The profile of the line sampled at every pixel (the DEM's resolution)."""
        if self.reader is None:
            return None
        return Transects.sampleLine(self.reader, entry["p0"], entry["p1"],
                                    Transects.fullResolutionPoints(entry["p0"], entry["p1"]), self.image.pixelSize())

    def chartTitle(self, entry, stats):
        title = "{:s} - {:s}".format(str(self.image.name), entry["name"])
        if stats is not None and stats["rugosity"] is not None:
            title += ": rugosity {:.3f} ({:d} points)".format(stats["rugosity"], int(entry["n"]))
        return title

    def updateProfile(self):
        entry = self.selectedEntry()
        if entry is None or self.image is None:
            self.figure.clear()
            self.figure.set_facecolor(DARK["face"])
            self.canvas.draw_idle()
            if self.image is not None and self.image.getDEMChannel() is not None and not self.entries:
                self.lblStats.setText("No lines on this map yet.")
            else:
                self.lblStats.setText("")
            return

        profile, stats = self.lineValues(entry)
        full = self.fullProfile(entry)
        full_stats = Transects.profileStats(full) if full is not None else None
        drawProfile(self.figure, self.chartTitle(entry, stats), profile, full, int(entry["n"]), DARK)
        self.canvas.draw_idle()
        self.lblStats.setText(self.statsText(entry, stats, full, full_stats))

    def statsText(self, entry, stats, full, full_stats):
        px = self.image.pixelSize()
        p0, p1 = entry["p0"], entry["p1"]
        text = "<b>{:s}</b>: from ({:.2f}, {:.2f}) to ({:.2f}, {:.2f}) cm (from the top-left corner of the map)" \
            .format(html.escape(entry["name"]), p0[0] * px / 10.0, p0[1] * px / 10.0, p1[0] * px / 10.0,
                    p1[1] * px / 10.0)
        if self.dem_problem:
            return text + "<br>" + html.escape(self.dem_problem)
        if stats is None:
            return text + "<br>This map has no DEM."
        text += "<br>Straight length {:.2f} cm".format(stats["length_cm"])
        if stats["rugosity"] is None:
            text += "<br><b>Not enough DEM values on this line to compute the rugosity.</b>"
        else:
            text += ", over the surface {:.2f} cm".format(stats["surface_cm"])
            text += "<br>Rugosity <b>{:.3f}</b> with {:d} points".format(stats["rugosity"], int(entry["n"]))
            if full_stats is not None and full_stats["rugosity"] is not None:
                text += "; {:.3f} at the DEM's resolution ({:d} points, one per pixel)".format(
                    full_stats["rugosity"], int(full_stats["points"]))
            text += "<br>Relief {:.2f} cm".format(stats["relief_cm"])
            if stats["dz_cm"] is not None:
                text += ", Δz (end - start) {:+.2f} cm".format(stats["dz_cm"])
            text += ", heights {:.4f} to {:.4f} m".format(stats["z_min_m"], stats["z_max_m"])
        if stats["valid_pct"] < 100.0:
            text += "<br><b>{:.1f}% of the points have no DEM value</b> (gaps in the chart): the steps next to them " \
                    "are left out of the lengths and the rugosity.".format(100.0 - stats["valid_pct"])
        if self.dem_warning:
            text += "<br><b>" + html.escape(self.dem_warning) + "</b>"
        text += "<br><span style='color:#aaaaaa'>Rugosity = length over the surface / straight length. Fewer " \
                "points follow the surface less closely and give a lower rugosity.</span>"
        return text

    # ---- files ------------------------------------------------------------------------------------------------------

    def defaultFolder(self):
        if self.project is not None and self.project.filename:
            return os.path.dirname(self.project.filename)
        return ""

    def exportDialog(self, all_maps):
        if self.image is None and not all_maps:
            return
        base = "rugosity_transects.csv" if all_maps else "{:s}_transects.csv".format(str(self.image.name))
        filename, _ = QFileDialog.getSaveFileName(self, "Export Rugosity Transects",
                                                  os.path.join(self.defaultFolder(), base), "CSV files (*.csv)")
        if not filename:
            return
        if not filename.lower().endswith(".csv"):
            filename += ".csv"
        self.export(filename, all_maps)

    def export(self, filename, all_maps):
        """Write the two CSV files and say what was written. Returns Transects.exportCSV's result (or None)."""
        images = list(self.project.images) if all_maps else [self.image]
        return exportTransects(self, filename, images, self.taglab_dir)

    def saveChartDialog(self):
        entry = self.selectedEntry()
        if entry is None or self.reader is None:
            return
        base = "{:s}_{:s}_profile.png".format(str(self.image.name), entry["name"])
        filename, _ = QFileDialog.getSaveFileName(self, "Save Chart", os.path.join(self.defaultFolder(), base),
                                                  "PNG image (*.png);;SVG image (*.svg);;PDF (*.pdf)")
        if filename:
            self.saveChart(filename)

    def saveChart(self, filename):
        """The profile of the selected line on a white background (200 dpi for PNG)."""
        entry = self.selectedEntry()
        if entry is None or self.reader is None:
            return False
        if os.path.splitext(filename)[1].lower() not in (".png", ".svg", ".pdf"):
            filename += ".png"
        profile, stats = self.lineValues(entry)
        figure = Figure(figsize=(8, 4), dpi=100)
        drawProfile(figure, self.chartTitle(entry, stats), profile, self.fullProfile(entry), int(entry["n"]), LIGHT)
        figure.savefig(filename, dpi=200)
        return filename

    def closeEvent(self, event):
        self.closeDem()
        self.closed.emit()
        super(QtTransectWidget, self).closeEvent(event)
