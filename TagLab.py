#!/usr/bin/python3
# # TagLab
# A semi-automatic segmentation tool
#
# Copyright(C) 2019
# Visual Computing Lab
# ISTI - Italian National Research Council
# All rights reserved.

# This program is free software; you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation; either version 2 of the License, or
# (at your option) any later version.

# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
#GNU General Public License (http://www.gnu.org/licenses/gpl.txt)
# for more details.

import sys
import os
# rasterio (GDAL/PROJ) must be loaded before PyQt5: on some Windows PCs, loading it after PyQt5 crashes Python
# without any message (access violation while rasterio sets up PROJ)
import rasterio
import datetime
import shutil
import json
import numpy as np
import urllib
import platform
import pandas as pd
import importlib
import time
import hashlib
from collections import Counter

from PyQt5.QtCore import Qt, QSize, QMargins, QDir, QPoint, QPointF, QRectF, QTimer, pyqtSlot, pyqtSignal, QSettings, QFileInfo, QModelIndex, \
    QObject, QThread, QEventLoop
from PyQt5.QtGui import QFontDatabase, QFont, QPixmap, QIcon, QKeySequence, QPen, QImageReader, QImage
from PyQt5.QtWidgets import QApplication, QWidget, QMainWindow, QFileDialog, QComboBox, QMenuBar, QMenu, QSizePolicy, QScrollArea, \
    QLabel, QToolButton, QPushButton, QSlider, QCheckBox, \
    QMessageBox, QGroupBox, QLayout, QHBoxLayout, QVBoxLayout, QFrame, QDockWidget, QTextEdit, QAction, \
    QDialog, QProgressDialog

from source.QtExportDXF import QtDXFExport  # Import the dxf export dialog
from source.QtExportSVG import QtSVGExport  # Import the svg export dialog



import pprint
# PYTORCH
from source.QtAlignmentToolWidget import QtAlignmentToolWidget

try:
    import torch
    from torch.nn.functional import upsample
except Exception as e:
    print("Incompatible version between pytorch, cuda and python.\n" +
          "Knowing working version combinations are\n: Cuda 10.0, pytorch 1.0.0, python 3.6.8" + str(e))
   # exit()

# CUSTOM
import csv
import source.Mask as Mask
import source.RasterOps as rasterops
from source import DemMetrics
from source import PointsFromRegions
from source import CarryOver
from source import Georeference
from source import Transects
from source.QtCarryOverWidget import QtCarryOverWidget
from source.QtCarryOverReview import QtCarryOverReview
from source.QtImageViewerPlus import QtImageViewerPlus
from source.QtMapViewer import QtMapViewer
from source.QtSettingsWidget import QtSettingsWidget, AUTOSAVE_KEY
from source.QtMapSettingsWidget import QtMapSettingsWidget
from source.QtScaleWidget import QtScaleWidget
from source.QtWorkingAreaWidget import QtWorkingAreaWidget
from source.QtCropWidget import QtCropWidget
from source.QtLayersWidget import QtLayersWidget

from source.QtHelpWidget import QtHelpWidget
from source.QtShortcutsWidget import QtShortcutsWidget
from source import Shortcuts

from source.QtProgressBarCustom import QtProgressBarCustom
from source.QtHistogramWidget import QtHistogramWidget
from source.QtClassifierWidget import QtClassifierWidget
from source.QtNewDatasetWidget import QtNewDatasetWidget
from source.QtSampleWidget import QtSampleWidget
from source.QtPointsFromRegionsWidget import QtPointsFromRegionsWidget
from source.QtGeoreferencingWidget import QtGeoreferencingWidget
from source.QtSetGeoreferenceWidget import QtSetGeoreferenceWidget
from source.QtTransectWidget import QtTransectWidget, exportTransects
from source.QtGeoPackageExportWidget import QtGeoPackageExportWidget
from source import GeoExport
from source.QtTrainingResultsWidget import QtTrainingResultsWidget
from source.QtTYNWidget import QtTYNWidget
from source.QtDatasetManagerWidget import QtDatasetManagerWidget
from source.QtComparePanel import QtComparePanel
from source.QtTablePanel import QtTablePanel
from source.QtExportAnnAsTable import QtExportAnnAsTable
from source.QtTableLabel import QtTableLabel
from source.QtProjectWidget import QtProjectWidget
from source.QtProjectEditor import QtProjectEditor
from source.Project import Project, loadProject, writeTextSafely
from source.Point import Point
from source.Image import Image
from source.MapClassifier import MapClassifier, classifierLabels
from source.NewDataset import NewDataset, mergedTargetClasses, exportLabels, mergeErrors, mergeSummary, BACKGROUND
from source.QtClassMergeWidget import QtClassMergeWidget
from source.QtGridWidget import QtGridWidget
from source.QtDictionaryWidget import QtDictionaryWidget
from source.QtRegionAttributesWidget import QtRegionAttributesWidget
from source.QtShapefileAttributeWidget import QtAttributeWidget
from source.QtGeometricInfoWidget import QtGeometricInfoWidget
from source.QtCourseAnalysis import QtCourseAnalysis

from source.QtSelection import QtSelectByPropertiesWidget

import math

from source.QtPanelInfo import QtPanelInfo
from source.Sampler import Sampler

from source.QtImportViscoreWidget import QtImportViscoreWidget
from source.QtCoralNetToolboxWidget import QtCoralNetToolboxWidget
from source.QtExportCoralNetDataWidget import QtExportCoralNetDataWidget

from source import genutils
from source.Blob import Blob
from source.Shape import Layer, Shape

from source.Tools import Tools

# training modules
from models.coral_dataset import CoralsDataset
import models.training as training


# LOGGING
import logging

# configure the logger
now = datetime.datetime.now()
#LOG_FILENAME = "tool" + now.strftime("%Y-%m-%d-%H-%M") + ".log"
LOG_FILENAME = "TagLab.log"
logging.basicConfig(level=logging.DEBUG, filemode='w', filename=LOG_FILENAME, format = '%(asctime)s %(levelname)-8s %(message)s')
# rasterio/GDAL debug output floods the log, keep only warnings from it
logging.getLogger("rasterio").setLevel(logging.WARNING)
logfile = logging.getLogger("tool-logger")

class ClassifierWorker(QObject):
    """
    Runs MapClassifier.run in a worker thread (see TagLab.runClassifierInBackground). An error is kept and raised
    again in the main thread.
    """

    finished = pyqtSignal()

    def __init__(self, classifier, run_args):
        super(ClassifierWorker, self).__init__()
        self.classifier = classifier
        self.run_args = run_args
        self.error = None

    @pyqtSlot()
    def run(self):
        try:
            self.classifier.run(1026, 513, 256, **self.run_args)
        except BaseException as e:
            self.error = e
        finally:
            self.finished.emit()


class BackgroundWorker(QObject):
    """
    Runs function(progress, stop) in a worker thread (see TagLab.runInBackground). The function reports the
    percentage done with progress(value) and stops when stop() returns True. The result, or the error, is kept for
    the main thread.
    """

    finished = pyqtSignal()
    progressChanged = pyqtSignal(float)

    def __init__(self, function):
        super(BackgroundWorker, self).__init__()
        self.function = function
        self.result = None
        self.error = None
        self.stop_requested = False

    @pyqtSlot()
    def run(self):
        try:
            self.result = self.function(self.progressChanged.emit, lambda: self.stop_requested)
        except BaseException as e:
            self.error = e
        finally:
            self.finished.emit()


class MainWindow(QMainWindow):

    def __init__(self, parent=None):
        super(MainWindow, self).__init__(parent)
        pass

    def closeEvent(self, event):
        taglab = self.centralWidget()
        if taglab.project.filename is not None:
            box = QMessageBox()
            reply = box.question(self, taglab.TAGLAB_VERSION, "Do you want to save changes to " + taglab.project.filename,
                                 QMessageBox.Cancel | QMessageBox.Yes | QMessageBox.No)

            if reply == QMessageBox.Yes:
                taglab.saveProject()

            if reply == QMessageBox.Cancel:
                event.ignore()
                return

        super(MainWindow, self).closeEvent(event)


class TagLab(QMainWindow):
    

    def __init__(self, screen_size, parent=None):
        super(TagLab, self).__init__(parent)

        ##### CUSTOM STYLE #####

        self.setStyleSheet("background-color: rgb(55,55,55); color: white")

        current_version, need_to_update = self.checkNewVersion()
        self.lab_update_available = need_to_update
        if need_to_update:
            print("--- A NEW VERSION OF TAGLAB (FIU) IS AVAILABLE ON GITHUB ---")
            print("Close TagLab and double-click update.bat to install it.")
            print("------------------------------------------------------------")

        ##### DATA INITIALIZATION AND SETUP #####

        self.taglab_dir = os.path.dirname(__file__)

        self.TAGLAB_VERSION = "TagLab " + current_version

        print(self.TAGLAB_VERSION)

        # SETTINGS
        self.settings_widget = QtSettingsWidget(self.taglab_dir)

        # LOAD CONFIGURATION FILE

        f = open(os.path.join(self.taglab_dir, "config.json"), "r")
        config_dict = json.load(f)
        self.available_classifiers = config_dict["Available Classifiers"]

        logfile.info("[INFO] Initizialization begins..")

        self.project = Project()         # current project
        self.last_image_loaded = None

        self.map_3D_filename = None    #refactor THIS!
        self.map_image_filename = None #"map.png"  #REFACTOR to project.map_filename
        self.map_acquisition_date = None #"YYYY-MM-DD"

        self.recentFileActs = []  #refactor to self.maxRecentProjects
        self.maxRecentFiles = 6   #refactor to maxRecentProjects
        self.separatorRecentFilesAct = None    #refactor to separatorRecentFiles
        
        ##### INTERFACE #####
        #####################

        self.mapWidget = None
        self.projectEditor = None
        self.align_tool_widget = None
        self.edit_project_widget = None
        self.sample_point_widget = None
        self.points_from_regions_widget = None
        self.georeferencing_tool_widget = None
        self.georeference_widget = None
        self.transect_widget = None       # DEM > Rugosity Transects (source/QtTransectWidget.py)
        self.scale_widget = None
        self.dictionary_widget = None
        self.working_area_widget = None
        self.dataset_train_info = None
        self.region_attributes_widget = None
        self.crop_widget = None
        self.classifierWidget = None
        self.newDatasetWidget = None
        self.help_widget = None

        # keyboard and mouse shortcuts (File > Keyboard and Mouse Shortcuts; source/Shortcuts.py)
        Shortcuts.bindings.load()
        self.shortcut_actions = {}       # shortcut id -> menu QAction (its key is the QAction shortcut)
        self.suspended_shortcuts = []    # menu shortcuts switched off while the review panel is open

        # carry-over (Compare > Carry Regions Over)
        self.background_worker = None
        self.background_progress = None
        self.classifier_progress = None
        self.carryover_review = None
        self.carryover_reasons = {}   # image id -> {region id: reasons}, for the review panel (not saved)
        self.ritm_refit = None        # RITM network of the Move Region tool's re-fit (freed when the tool changes)

        self.trainYourNetworkWidget = None
        self.datasetManagerWidget = None
        self.trainResultsWidget = None
        self.progress_bar = None
        self.gridWidget = None
        self.contextMenuPosition = None

        ##### TOP LAYOUT

        ##### LAYOUT EDITING TOOLS (VERTICAL)

        flatbuttonstyle = """
        QPushButton:checked { background-color: rgb(100,100,100); }
        QPushButton:hover   { border: 1px solid darkgray;         }
        QToolTip { background-color: white; color: rgb(100,100,100); }
        """

        flatbuttonstyle_red = """
        QPushButton:checked { background-color: rgb(100,100,100); }
        QPushButton:hover   { border: 1px solid rgb(255,100,100); }
        QToolTip { background-color: white; color: rgb(100,100,100); }
        """

        self.btnMove               = self.newButton("move.png",     "Pan/Zoom",               flatbuttonstyle, self.move)
        self.btnPoint              = self.newButton("point.png",    "Place annotation point", flatbuttonstyle, self.placeAnnPoint)
        self.btnFreehand           = self.newButton("pencil.png",   "Freehand segmentation",  flatbuttonstyle, self.freehandSegmentation)
        self.btnCreateCrack        = self.newButton("crack.png",    "Create crack",           flatbuttonstyle, self.createCrack)
        self.btnWatershed          = self.newButton("watershed.png",    "Watershed segmentation", flatbuttonstyle, self.watershedSegmentation)
        self.btnBricksSegmentation = self.newButton("brick.png",    "Bricks segmentation",    flatbuttonstyle, self.bricksSegmentation)
        self.btnSamInteractive     = self.newButton("saminteractive2.png", "SAM - positive/negative clicks in an area", flatbuttonstyle, self.saminteractive)
        self.btnSam                = self.newButton("sam.png", "SAM - all instances in an area", flatbuttonstyle, self.sam)
        self.btnFourClicks         = self.newButton("dexter.png",   "4-clicks segmentation",  flatbuttonstyle, self.fourClicks)
        self.btnRitm               = self.newButton("ritm.png",     "Positive/negative clicks segmentation", flatbuttonstyle, self.ritm)
        self.btnRows               = self.newButton("brick.png",     "Rows analysis",      flatbuttonstyle, self.rows)

        self.btnAssign             = self.newButton("bucket.png",   "Assign class to region",   flatbuttonstyle, self.assign)
        self.btnEditBorder         = self.newButton("edit.png",     "Edit region border",       flatbuttonstyle, self.editBorder)
        self.btnCut                = self.newButton("scissors.png", "Cut region",               flatbuttonstyle, self.cut)
        self.btnMoveRegion         = self.newButton("moveregion.png", "Move region (SHIFT + drag or arrow keys; SPACE re-fits the outline)", flatbuttonstyle, self.moveRegion)
        self.btnRuler             = self.newButton("ruler.png",    "Measure and set pixel size", flatbuttonstyle, self.ruler)
        self.btnChainRuler        = self.newButton("chainruler.png", "Ruler: distances from click to click (with a DEM, also over the surface)", flatbuttonstyle, self.chainRuler)
        self.btnTransect          = self.newButton("transect.png", "Rugosity transect: a line sampled on the DEM (profile, rugosity, x y z)", flatbuttonstyle, self.transectTool)

        # Split blob operation removed from the toolbar
        # self.btnSplitBlob   = self.newButton("split.png",    "Split Blob",            flatbuttonstyle1, self.splitBlob)

        self.btnAutoClassification = self.newButton("auto.png", "Fully auto semantic segmentation", flatbuttonstyle, self.selectClassifier)
        self.btnCreateGrid         = self.newButton("grid.png", "Create grid",                flatbuttonstyle, self.createGrid)
        self.btnGrid               = self.newButton("grid-edit.png", "Active/disactive grid operations", flatbuttonstyle, self.toggleGrid)
        self.btnSplitScreen        = self.newButton("split.png", "Split screen",              flatbuttonstyle, self.toggleComparison)
        self.btnAutoMatch          = self.newButton("automatch.png", "Compute automatic matches", flatbuttonstyle, self.autoCorrespondences)
        self.btnAutoMatch.setCheckable(False) # WARNING: Automatic matches button is not checkable
        self.btnMatch              = self.newButton("manualmatch.png", "Edit matches ", flatbuttonstyle, self.matchTool)


        # separator
        pxmapSeparator = QPixmap("icons/separator.png")
        labelSeparator1 = QLabel()
        labelSeparator1.setPixmap(pxmapSeparator.scaled(QSize(35, 30)))
        labelSeparator2 = QLabel()
        labelSeparator2.setPixmap(pxmapSeparator.scaled(QSize(35, 30)))
        labelSeparator3 = QLabel()
        labelSeparator3.setPixmap(pxmapSeparator.scaled(QSize(35, 30)))
        labelSeparator4 = QLabel()
        labelSeparator4.setPixmap(pxmapSeparator.scaled(QSize(35, 30)))
        """
        separatorLine = QFrame()
        separatorLine.setFrameShape(QFrame.HLine) 
        separatorLine.setFrameShadow(QFrame.Raised)
        separatorLine.setLineWidth(3)
        """

        #filling the layout
        layout_tools = QVBoxLayout()
        layout_tools.setSpacing(0)
        layout_tools.addWidget(self.btnMove)
        layout_tools.addWidget(self.btnPoint)
        layout_tools.addWidget(self.btnFourClicks)
        layout_tools.addWidget(self.btnRitm)
        layout_tools.addWidget(self.btnFreehand)
        layout_tools.addWidget(self.btnWatershed)
        #layout_tools.addWidget(self.btnBricksSegmentation)
        layout_tools.addWidget(self.btnSam)
        layout_tools.addWidget(self.btnSamInteractive)
        layout_tools.addWidget(self.btnRows)
        layout_tools.addWidget(labelSeparator1) #separator-----------------------------------        
        layout_tools.addWidget(self.btnAssign)        
        layout_tools.addWidget(self.btnEditBorder)
        layout_tools.addWidget(self.btnCut)
        layout_tools.addWidget(self.btnMoveRegion)
        #layout_tools.addWidget(self.btnCreateCrack)
        layout_tools.addWidget(self.btnRuler)
        layout_tools.addWidget(self.btnChainRuler)
        layout_tools.addWidget(self.btnTransect)
        layout_tools.addWidget(labelSeparator2) #separator-----------------------------------        
        layout_tools.addWidget(self.btnAutoClassification)
        layout_tools.addWidget(labelSeparator3) #separator-----------------------------------
        layout_tools.addWidget(self.btnCreateGrid)
        layout_tools.addWidget(self.btnGrid)
        layout_tools.addWidget(labelSeparator4) #separator-----------------------------------
        layout_tools.addWidget(self.btnSplitScreen)
        layout_tools.addWidget(self.btnAutoMatch)
        layout_tools.addWidget(self.btnMatch)

        layout_tools.addStretch()
        

        # CONTEXT MENU ACTIONS

        self.markEmpty = self.newAction("Mark cell as empty",  "",   self.markEmptyOperation)
        self.markIncomplete = self.newAction("Mark cell as incomplete", "",   self.markIncompleteOperation)
        self.markComplete = self.newAction("Mark cell as complete", "",   self.markCompleteOperation)
        self.addNote = self.newAction("Add/edit note", "",   self.addNoteOperation)

        self.assignAction       = self.newAction("Assign Class to Region",    "A",   self.assignOperation)
        self.deleteAction       = self.newAction("Delete Region",             "Del", self.deleteSelectedBlobs)
        self.mergeAction        = self.newAction("Merge Overlapping Regions", "M",   self.union)
        self.divideAction       = self.newAction("Divide Regions",            "D",   self.divide)
        self.subtractAction     = self.newAction("Subtract Regions",          "S",   self.subtract)
        self.refineAction       = self.newAction("Refine Border",             "R",   self.refineBorderOperation)
        self.refineAllAction    = self.newAction("Refine All Borders",        "",    self.refineBorderAll)
        self.dilateAction       = self.newAction("Dilate Border",             "+",   self.dilate)
        self.erodeAction        = self.newAction("Erode Border",              "-",   self.erode)
        self.attachBoundariesAction = self.newAction("Snap Borders",          "B",   self.attachBoundaries)
        self.fillAction         = self.newAction("Fill Region",               "F",   self.fillLabel)
        self.createNegative = self.newAction("Create a Background Region using the WA", "N", self.createNegative)
        self.computeGeometricInfo = self.newAction("Compute Geometric Info", None, self.computeGeometricInfo)
        self.rowAnalysis = self.newAction("Course Analysis", None, self.rowAnalysis)

        # SELECTION ACTIONS
        self.selectAllAction           = self.newAction("Select All",              "Ctrl+A", self.selectAll)
        self.selectNoneAction          = self.newAction("Select None",             "Ctrl+D", self.selectNone)
        self.selectInvertAction        = self.newAction("Invert Selection",        "Ctrl+I", self.selectInvert)
        self.selectByClassAction       = self.newAction("Select by current Class",       "", self.selectByClass)
        self.selectByWorkingAreaAction = self.newAction("Select by Working Area",        "", self.selectByWorkingArea)
        self.selectByPropertiesAction  = self.newAction("Select by Properties",          "", self.selectByProperties)

        self.shortcut_actions.update({"assign": self.assignAction, "delete": self.deleteAction,
                                      "merge": self.mergeAction, "divide": self.divideAction,
                                      "subtract": self.subtractAction, "refine": self.refineAction,
                                      "dilate": self.dilateAction, "erode": self.erodeAction,
                                      "snap": self.attachBoundariesAction, "fill": self.fillAction,
                                      "background_region": self.createNegative, "select_all": self.selectAllAction,
                                      "select_none": self.selectNoneAction, "select_invert": self.selectInvertAction})

        # VIEWERPLUS

        # main viewer
        self.viewerplus = QtImageViewerPlus(self.taglab_dir)
        self.viewerplus.logfile = logfile
        self.viewerplus.viewUpdated.connect(self.updateViewInfo, type=Qt.UniqueConnection)
        self.viewerplus.activated.connect(self.setActiveViewer)
        self.viewerplus.updateInfoPanel.connect(self.updatePanelInfo)
        self.viewerplus.activeImageChanged[Image].connect(self.setActiveImage)
        self.viewerplus.mouseMoved[float, float].connect(self.updateMousePos)
        self.viewerplus.selectionChanged.connect(self.updateEditActions)
        self.viewerplus.selectionReset.connect(self.resetPanelInfo)

        # secondary viewer in SPLIT MODE
        self.viewerplus2 = QtImageViewerPlus(self.taglab_dir)
        # each viewer runs its own copy of the current tool: its instructions are shown once, on the left map
        self.viewerplus2.show_tool_messages = False
        self.viewerplus2.logfile = logfile
        self.viewerplus2.viewUpdated.connect(self.updateViewInfo, type=Qt.UniqueConnection)
        self.viewerplus2.activated.connect(self.setActiveViewer)
        self.viewerplus2.updateInfoPanel.connect(self.updatePanelInfo)
        self.viewerplus2.mouseMoved[float, float].connect(self.updateMousePos)
        self.viewerplus2.selectionChanged.connect(self.updateEditActions)
        # a line drawn with the Rugosity transect tool (in either viewer) is shown in the Rugosity Transects window
        for viewer in (self.viewerplus, self.viewerplus2):
            viewer.tools.tools["TRANSECT"].transectAdded[str].connect(self.transectAdded)
        self.viewerplus2.selectionReset.connect(self.resetPanelInfo)

        self.viewerplus.newSelection.connect(self.showMatch)
        self.viewerplus2.newSelection.connect(self.showMatch)

        self.viewerplus.newSelection.connect(self.showBlobOnTable)

        self.viewerplus.newSelectionPoint.connect(self.showPointOnTable)

        # SAM-related tool connections
        #self.viewerplus.tools.tools["SAM"].samEnded.connect(self.resetSam)
        #self.viewerplus2.tools.tools["SAM"].samEnded.connect(self.resetSam)

        # last activated viewerplus: redirect here context menu commands and keyboard commands
        self.activeviewer = None
        self.inactiveviewer = None

        ###### LAYOUT MAIN VIEW

        self.comboboxSourceImage = QComboBox()
        self.comboboxSourceImage.setMinimumWidth(200)
        self.comboboxTargetImage = QComboBox()
        self.comboboxTargetImage.setMinimumWidth(200)

        self.comboboxSourceImage.currentIndexChanged.connect(self.sourceImageChanged)
        self.comboboxTargetImage.currentIndexChanged.connect(self.targetImageChanged)

        self.lblSlider = QLabel("Transparency: 0%")
        self.sliderTransparency = QSlider(Qt.Horizontal)
        self.sliderTransparency.setFocusPolicy(Qt.StrongFocus)
        self.sliderTransparency.setMinimumWidth(200)
        self.sliderTransparency.setStyleSheet(slider_style2)
        self.sliderTransparency.setMinimum(0)
        self.sliderTransparency.setMaximum(100)
        self.sliderTransparency.setValue(0)
        self.sliderTransparency.setTickInterval(10)
        self.sliderTransparency.valueChanged[int].connect(self.sliderTransparencyChanged)

        self.checkBoxFill = QCheckBox("Fill")
        self.checkBoxFill.setChecked(True)
        self.checkBoxFill.setFocusPolicy(Qt.NoFocus)
        self.checkBoxFill.setMinimumWidth(60)
        self.checkBoxFill.stateChanged[int].connect(self.viewerplus.toggleFill)
        self.checkBoxFill.stateChanged[int].connect(self.viewerplus2.toggleFill)
        self.checkBoxFill.stateChanged[int].connect(self.saveGuiPreferences)

        self.checkBoxBorders = QCheckBox("Boundaries")
        self.checkBoxBorders.setChecked(True)
        self.checkBoxBorders.setFocusPolicy(Qt.NoFocus)
        self.checkBoxBorders.setMinimumWidth(120)
        self.checkBoxBorders.stateChanged[int].connect(self.viewerplus.toggleBorders)
        self.checkBoxBorders.stateChanged[int].connect(self.viewerplus2.toggleBorders)
        self.checkBoxBorders.stateChanged[int].connect(self.saveGuiPreferences)

        self.checkBoxIds = QCheckBox("Ids")
        self.checkBoxIds.setChecked(True)
        self.checkBoxIds.setFocusPolicy(Qt.NoFocus)
        self.checkBoxIds.setMinimumWidth(60)
        self.checkBoxIds.stateChanged[int].connect(self.viewerplus.toggleIds)
        self.checkBoxIds.stateChanged[int].connect(self.viewerplus2.toggleIds)
        self.checkBoxIds.stateChanged[int].connect(self.saveGuiPreferences)

        self.checkBoxGrid = QCheckBox("Grid")
        self.checkBoxGrid.setMinimumWidth(60)
        self.checkBoxGrid.setFocusPolicy(Qt.NoFocus)
        self.checkBoxGrid.stateChanged[int].connect(self.viewerplus.toggleGrid)
        self.checkBoxGrid.stateChanged[int].connect(self.viewerplus2.toggleGrid)
        self.checkBoxGrid.stateChanged[int].connect(self.saveGuiPreferences)

        self.checkBoxMap = QCheckBox("Map")
        self.checkBoxMap.setChecked(True)
        self.checkBoxMap.setMinimumWidth(60)
        self.checkBoxMap.setFocusPolicy(Qt.NoFocus)
        self.checkBoxMap.stateChanged[int].connect(self.viewerplus.toggleImage)
        self.checkBoxMap.stateChanged[int].connect(self.viewerplus2.toggleImage)
        self.checkBoxMap.stateChanged[int].connect(self.saveGuiPreferences)

        self.labelZoom = QLabel("Zoom:")
        self.labelMouseLeft = QLabel("x:")
        self.labelMouseTop = QLabel("y:")

        self.labelZoomInfo = QLabel("100%")
        self.labelMouseLeftInfo = QLabel("0")
        self.labelMouseTopInfo = QLabel("0")
        self.labelZoomInfo.setMinimumWidth(70)
        self.labelMouseLeftInfo.setMinimumWidth(70)
        self.labelMouseTopInfo.setMinimumWidth(70)


        layout_header = QHBoxLayout()
        layout_header.addWidget(QLabel("Map:  "))
        layout_header.addWidget(self.comboboxSourceImage)
        layout_header.addWidget(self.comboboxTargetImage)
        layout_header.addStretch()
        layout_header.addWidget(self.lblSlider)
        layout_header.addWidget(self.sliderTransparency)
        layout_header.addStretch()
        layout_header.addWidget(self.checkBoxFill)
        layout_header.addWidget(self.checkBoxBorders)
        layout_header.addWidget(self.checkBoxIds)
        layout_header.addWidget(self.checkBoxGrid)
        layout_header.addWidget(self.checkBoxMap)
        layout_header.addStretch()
        layout_header.addWidget(self.labelZoom)
        layout_header.addWidget(self.labelZoomInfo)
        layout_header.addWidget(self.labelMouseLeft)
        layout_header.addWidget(self.labelMouseLeftInfo)
        layout_header.addWidget(self.labelMouseTop)
        layout_header.addWidget(self.labelMouseTopInfo)

        layout_viewers = QHBoxLayout()
        layout_viewers.addWidget(self.viewerplus)
        layout_viewers.addWidget(self.viewerplus2)
        layout_viewers.setStretchFactor(self.viewerplus, 1)
        layout_viewers.setStretchFactor(self.viewerplus2, 1)

        layout_main_view = QVBoxLayout()
        layout_main_view.setSpacing(1)
        layout_main_view.addLayout(layout_header)
        layout_main_view.addLayout(layout_viewers)

        ##### LAYOUT - labels + blob info + navigation map

        # LAYERS PANEL

        self.layers_widget = QtLayersWidget()
        self.layers_widget.setProject(self.project)
        self.layers_widget.showImage.connect(self.showImage)
        self.layers_widget.toggleLayer.connect(self.toggleLayer)
        self.layers_widget.toggleAnnotations.connect(self.toggleAnnotations)
        self.layers_widget.deleteLayer.connect(self.deleteLayer)


        # LABELS PANEL
        self.labels_widget = QtTableLabel()
        try:
            default_dict = "dictionaries/scripps.json"
            self.default_dictionary = self.settings_widget.settings.value("default-dictionary",
                                                                          defaultValue=default_dict,
                                                                          type=str)
            # Check if previously stored dict actually exists
            if not os.path.exists(self.default_dictionary):
                QMessageBox.warning(self,
                                    "Warning",
                                    f"Previously loaded dictionary {self.default_dictionary} not found! "
                                    f"Attempting to load TagLab default {default_dict} instead.")

                # If not, check for the scripps dictionary
                self.default_dictionary = default_dict
                if not os.path.exists(self.default_dictionary):
                    raise Exception(f"TagLab default dictionary {self.default_dictionary} not found! "
                                    f"Please re-download it.")

            # Re-set the default dictionary
            self.settings_widget.settings.setValue("default-dictionary", self.default_dictionary)
            # Load the dictionary, load the project
            self.project.loadDictionary(self.default_dictionary)
            self.labels_widget.setLabels(self.project, None)

        except Exception as e:
            # If neither exist, then open TagLab w/o a dict, and user can reset within
            QMessageBox.critical(self, "Error", str(e))

        groupbox_style = "QGroupBox\
          {\
              border: 2px solid rgb(40,40,40);\
              border-radius: 0px;\
              margin-top: 10px;\
              margin-left: 0px;\
              margin-right: 0px;\
              padding-top: 5px;\
              padding-left: 5px;\
              padding-bottom: 5px;\
              padding-right: 5px;\
          }\
          \
          QGroupBox::title\
          {\
              subcontrol-origin: margin;\
              subcontrol-position: top center;\
              padding: 0 0px;\
          }"

        self.groupbox_labels = QGroupBox()
        self.groupbox_labels.setStyleSheet("border: 2px solid rgb(255,40,40); padding: 0px;")

        layout_groupbox = QVBoxLayout()
        layout_groupbox.addWidget(self.labels_widget)
        self.groupbox_labels.setLayout(layout_groupbox)

        # COMPARE PANEL
        self.compare_panel = QtComparePanel()
        self.compare_panel.filterChanged[str].connect(self.updateVisibleMatches)
        self.compare_panel.areaModeChanged[str].connect(self.updateAreaMode)
        self.compare_panel.data_table.clicked.connect(self.showConnectionCluster)

        # SINGLE-VIEW DATA PANEL
        self.data_panel = QtTablePanel()
        self.data_panel.selectionChanged.connect(self.showOnViewer)
        self.data_panel.selectionChanged.connect(self.updatePanelInfoSelected)


        self.groupbox_comparison = QGroupBox()

        layout_groupbox2 = QVBoxLayout()
        # in single view only show the table panel
        layout_groupbox2.addWidget(self.data_panel)
        self.compare_panel.hide()
        layout_groupbox2.addWidget(self.compare_panel)

        layout_groupbox2.setContentsMargins(QMargins(0, 0, 0, 0))
        self.groupbox_comparison.setLayout(layout_groupbox2)

        # # BLOB INFO
        self.scroll_area = QScrollArea()
        self.scroll_area.setWidgetResizable(True)
        
        self.groupbox_blobpanel = QtPanelInfo(self.project.region_attributes, self.project.labels)

        self.scroll_area.setWidget(self.groupbox_blobpanel)

        self.blob_with_info_displayed = None

        # MAP VIEWER
        self.mapviewer = QtMapViewer(350)
        self.mapviewer.setMinimumHeight(200)
        self.mapviewer.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.MinimumExpanding)

        self.viewerplus.viewUpdated[QRectF].connect(self.mapviewer.drawOverlayImage, type=Qt.UniqueConnection)
        self.mapviewer.leftMouseButtonPressed[float, float].connect(self.viewerplus.center)
        self.mapviewer.mouseMoveLeftPressed[float, float].connect(self.viewerplus.center)
        self.mapviewer.setStyleSheet("background-color: rgb(40,40,40); border:none")
        self.viewerplus2.viewUpdated[QRectF].connect(self.mapviewer.drawOverlayImage, type=Qt.UniqueConnection)


        # DOCK
        panels_size = int(screen_size.width() * 0.22)
        if panels_size > 900:
            panels_size = 900
        if panels_size < 500:
            panels_size = 500

        self.layersdock = QDockWidget("Layers", self)
        self.layersdock.setWidget(self.layers_widget)
        self.layers_widget.setMinimumWidth(panels_size)
        self.layers_widget.setStyleSheet("padding: 0px")
        self.layersdock.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Preferred)

        self.labelsdock = QDockWidget("Labels", self)
        self.groupbox_labels.setMinimumWidth(panels_size)
        self.labelsdock.setWidget(self.groupbox_labels)
        self.groupbox_labels.setStyleSheet("padding: 0px")

        self.datadock = QDockWidget("Data Table", self)
        self.groupbox_comparison.setMinimumWidth(panels_size)
        self.datadock.setWidget(self.groupbox_comparison)
        self.groupbox_comparison.setStyleSheet("padding: 0px")

        self.blobdock = QDockWidget("Info and Attributes", self)
        # self.groupbox_blobpanel.setMinimumWidth(panels_size)
        self.scroll_area.setMinimumWidth(panels_size)
        # self.blobdock.setWidget(self.groupbox_blobpanel)
        self.blobdock.setWidget(self.scroll_area)

        self.mapdock = QDockWidget("Map Preview", self)
        self.mapviewer.preferred = panels_size
        self.mapviewer.setMinimumWidth(panels_size)
        self.mapdock.setWidget(self.mapviewer)
        self.mapdock.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.MinimumExpanding)

        for dock in (self.labelsdock, self.layersdock, self.datadock, self.blobdock, self.mapdock):
            dock.setAllowedAreas(Qt.RightDockWidgetArea)
            self.addDockWidget(Qt.RightDockWidgetArea, dock)

        self.setDockOptions(self.AnimatedDocks)

        self.compare_panel.setMinimumHeight(200)

        ##### MAIN LAYOUT

        central_widget_layout = QHBoxLayout()
        central_widget_layout.addLayout(layout_tools)
        central_widget_layout.addLayout(layout_main_view)

        # Add message widget to the central layout
        self.central_widget = QWidget()
        self.central_widget.setLayout(central_widget_layout)
        self.setCentralWidget(self.central_widget)

        self.filemenu = None
        self.submenuWorkingArea = None
        self.submenuExport = None
        self.submenuImport = None
        self.selectmenu = None
        self.regionmenu = None
        self.comparemenu = None
        self.demmenu = None
        self.helpmenu = None

        self.setMenuBar(self.createMenuBar())

        # the actions of the keys that are not menu shortcuts (TagLab.runShortcut)
        self.shortcut_commands = {
            "confirm": self.confirmOperation, "cancel": self.cancelOperation, "switch_channel": self.switch,
            "toggle_fill": self.toggleFillShortcut, "toggle_borders": self.toggleBordersShortcut,
            "toggle_ids": self.toggleIdsShortcut, "toggle_grid": self.toggleGridShortcut,
            "grid_cell": self.updateGridCellShortcut, "tool_pan": self.move, "tool_fourclicks": self.fourClicks,
            "tool_ritm": self.ritm, "tool_freehand": self.freehandSegmentation, "tool_assign": self.assign,
            "tool_editborder": self.editBorder, "tool_cut": self.cut, "tool_crack": self.createCrack,
            "tool_ruler": self.ruler, "classifier": self.selectClassifier, "tool_moveregion": self.moveRegion,
            "tool_chainruler": self.chainRuler, "tool_transect": self.transectTool,
            "tool_point": self.placeAnnPoint, "tool_watershed": self.watershedSegmentation,
            "tool_saminteractive": self.saminteractive, "tool_sam": self.sam, "tool_match": self.matchTool}
        # the region actions are disabled when no region is selected (updateEditActions): their key then reaches
        # keyPressEvent, which runs these as before (e.g. Assign and Delete work on selected annotation points)
        self.shortcut_fallbacks = {
            "assign": self.assignOperation, "delete": self.deleteSelectedBlobs, "merge": self.union,
            "divide": self.divide, "subtract": self.subtract, "refine": self.refineBorder, "dilate": self.dilate,
            "erode": self.erode, "snap": self.attachBoundaries, "fill": self.fillLabel}
        self.applyShortcuts()

        self.setProjectTitle("NONE")

        ##### FURTHER INITIALIZAION #####
        #################################

        # CHECK SEGMENT_ANYTHING AVAILABILITY

        self.SAM_is_available = True
        if not self.viewerplus.tools.SAM_is_available:
            self.SAM_is_available = False
            self.btnSam.setVisible(False)
            self.btnSamInteractive.setVisible(False)

        # set default opacity
        self.sliderTransparency.setValue(50)
        self.transparency_value = 0.5

        # EVENTS-CONNECTIONS

        self.settings_widget.general_settings.researchFieldChanged[str].connect(self.researchFieldChanged)
        # self.settings_widget.general_settings.autosaveInfoChanged[int].connect(self.setAutosave)
        self.settings_widget.general_settings.autosaveInfoChanged[int].connect(self.setAutosave)

        self.settings_widget.drawing_settings.borderPenChanged[str, int].connect(self.viewerplus.setBorderPen)
        self.settings_widget.drawing_settings.selectionPenChanged[str, int].connect(self.viewerplus.setSelectionPen)
        self.settings_widget.drawing_settings.workingAreaPenChanged[str, int].connect(self.viewerplus.setWorkingAreaPen)
        self.settings_widget.drawing_settings.labelPenChanged[str].connect(self.viewerplus.setLabelPen)
        self.settings_widget.drawing_settings.borderPenChanged[str, int].connect(self.viewerplus2.setBorderPen)
        self.settings_widget.drawing_settings.selectionPenChanged[str, int].connect(self.viewerplus2.setSelectionPen)
        self.settings_widget.drawing_settings.workingAreaPenChanged[str, int].connect(self.viewerplus2.setWorkingAreaPen)
        self.settings_widget.drawing_settings.labelPenChanged[str].connect(self.viewerplus2.setLabelPen)

        self.connectLabelsPanelWithViewers()

        self.connectProject()

        self.viewerplus.viewHasChanged[float, float, float].connect(self.viewerplus2.setViewParameters, type=Qt.UniqueConnection)
        self.viewerplus2.viewHasChanged[float, float, float].connect(self.viewerplus.setViewParameters, type=Qt.UniqueConnection)

        self.viewerplus.customContextMenuRequested.connect(self.openContextMenu)
        self.viewerplus2.customContextMenuRequested.connect(self.openContextMenu)

        # mouse buttons set as shortcuts (File > Keyboard and Mouse Shortcuts)
        self.viewerplus.mouse_shortcut = self.mouseShortcut
        self.viewerplus2.mouse_shortcut = self.mouseShortcut

        self.settings_widget.loadSettings()

        # SWITCH IMAGES
        self.current_image_index = 0

        # current views parameters
        self.views_parameters = []

        # menu options
        self.mapActionList = []
        self.image2update = None

        # training results
        self.classifier_name = None
        self.network_name = None
        self.dataset_train = None

        # NETWORKS
        self.classifier = None

        # a dirty trick to adjust all the size..
        self.showMinimized()
        self.showMaximized()

        logfile.info("[INFO] Inizialization finished!")

        # autosave timer
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.autosave)
        # one retry when an autosave finds TagLab busy (see autosave)
        self.autosave_retry = QTimer(self)
        self.autosave_retry.setSingleShot(True)
        self.autosave_retry.timeout.connect(self.autosave)
        self.autosave_hashes = {}        # autosave file -> hash of the text last written there
        self.autosave_postponed = False  # the postponement is logged once
        self.autosave_warned = False     # a failure is shown once, until an autosave works again

        self.updateToolStatus()

        self.split_screen_flag = False
        self.update_panels_flag = True
        self.disableSplitScreen()

        self.viewerplus.setObjectName("viewer 1")
        self.viewerplus2.setObjectName("viewer 2")

        self.setPreferences()

        self.move()

    def toggleHeritageButtons(self, show=False):
        """
        Shows or hides segmentation buttons based on the 'show' parameter.
        :param show: If True, buttons will be shown; if False, buttons will be hidden
        """
        self.btnWatershed.setVisible(show)
        self.btnRows.setVisible(show)

        self.importViscorePointsAct.setVisible(not show)
        self.importCoralNetPointsAct.setVisible(not show)
        self.exportCoralNetPointsAct.setVisible(not show)
        self.exportCoralNetDataAct.setVisible(not show)
        self.openCoralNetToolboxAct.setVisible(not show)

    def setPreferences(self):

        settings = QSettings("VCLAB", "TagLab")

        # GOI preferences
        value = settings.value("gui-checkbox-fill", type=bool, defaultValue=True)
        self.checkBoxFill.setChecked(value)
        value = settings.value("gui-checkbox-borders", type=bool, defaultValue=True)
        self.checkBoxBorders.setChecked(value)
        value = settings.value("gui-checkbox-ids", type=bool, defaultValue=True)
        self.checkBoxIds.setChecked(value)
        value = settings.value("gui-checkbox-grid", type=bool, defaultValue=False)
        self.checkBoxGrid.setChecked(value)
        value = settings.value("gui-checkbox-image", type=bool, defaultValue=True)
        self.checkBoxMap.setChecked(value)

        # general preferences
        research_field = settings.value("research-field", defaultValue="Marine Ecology", type=str)
        self.researchFieldChanged(research_field)

        interval = settings.value(AUTOSAVE_KEY, type=int, defaultValue=0)
        self.setAutosave(interval)

        # drawing preferences

        workingarea_pen_color = settings.value("workingarea-pen-color", defaultValue="0-255-0", type=str)
        workingarea_pen_width = settings.value("workingarea-pen-width", defaultValue=3, type=int)
        border_pen_color = settings.value("border-pen-color", defaultValue="0-0-0", type=str)
        border_pen_width = settings.value("border-pen-width", defaultValue=2, type=int)
        selection_pen_color = settings.value("selection-pen-color", defaultValue="255-255-255", type=str)
        selection_pen_width = settings.value("selection-pen-width", defaultValue=2, type=int)
        self.viewerplus.setBorderPen(border_pen_color, border_pen_width)
        self.viewerplus.setSelectionPen(selection_pen_color, selection_pen_width)
        self.viewerplus.setWorkingAreaPen(workingarea_pen_color, workingarea_pen_width)
        self.viewerplus2.setBorderPen(border_pen_color, border_pen_width)
        self.viewerplus2.setSelectionPen(selection_pen_color, selection_pen_width)
        self.viewerplus2.setWorkingAreaPen(workingarea_pen_color, workingarea_pen_width)


    @pyqtSlot()
    def saveGuiPreferences(self):

        settings = QSettings("VCLAB", "TagLab")
        settings.setValue("gui-checkbox-fill", self.checkBoxFill.isChecked())
        settings.setValue("gui-checkbox-borders", self.checkBoxBorders.isChecked())
        settings.setValue("gui-checkbox-ids", self.checkBoxIds.isChecked())
        settings.setValue("gui-checkbox-grid", self.checkBoxGrid.isChecked())
        settings.setValue("gui-checkbox-image", self.checkBoxMap.isChecked())

    def checkNewVersion(self):
        """
        Check whether the GitHub repository of the lab version (see update.py) has a newer version than the
        one installed in this folder. Returns (installed TagLab version, True/False).
        """

        # read offline version
        taglab_version_file = os.path.join(os.path.dirname(__file__), "TAGLAB_VERSION")
        with open(taglab_version_file, "r") as f_off_version:
            taglab_offline_version = f_off_version.read()

        try:
            import update
            available, info = update.checkForUpdate(timeout=5)
        except Exception:
            return taglab_offline_version, False

        return taglab_offline_version, available is True

    def notifyLabUpdate(self):
        box = QMessageBox(self)
        box.setWindowTitle(self.TAGLAB_VERSION)
        box.setIcon(QMessageBox.Information)
        box.setText("A new version of TagLab (FIU lab version) is available on GitHub.\n\n"
                    "To install it, close TagLab and double-click update.bat in the TagLab folder.")
        box.exec()


    #just to make the code less verbose
    def newAction(self, text, shortcut, callback):
        action  = QAction(text, self)

        if shortcut != "":
            action.setShortcut(QKeySequence(shortcut))

        #compatibility with Qt < 5.10
        if hasattr(action, 'setShortcutVisibleInContextMenu'):
            action.setShortcutVisibleInContextMenu(True)
        action.triggered.connect(callback)
        return action


    def newButton(self, icon, tooltip, style, callback):
        #ICON_SIZE = 48
        ICON_SIZE = 35
        BUTTON_SIZE = 35

        button = QPushButton()
        button.setEnabled(True)
        button.setCheckable(True)
        button.setFlat(True)
        button.setStyleSheet(style)
        button.setMinimumWidth(ICON_SIZE)
        button.setMinimumHeight(ICON_SIZE)
        button.setIcon(QIcon(os.path.join(os.path.join(self.taglab_dir, "icons"), icon)))
        button.setIconSize(QSize(ICON_SIZE, ICON_SIZE))
        button.setMaximumWidth(BUTTON_SIZE)
        button.setToolTip(tooltip)
        button.clicked.connect(callback)
        return button

    @pyqtSlot()
    def updateEditActions(self):

        if self.btnGrid.isChecked():
            self.markEmpty.setVisible(True)
            self.markComplete.setVisible(True)
            self.markIncomplete.setVisible(True)
            self.addNote.setVisible(True)
        else:
            self.markEmpty.setVisible(False)
            self.markComplete.setVisible(False)
            self.markIncomplete.setVisible(False)
            self.addNote.setVisible(False)

        nSelected = len(self.viewerplus.selected_blobs) + len(self.viewerplus2.selected_blobs)
        self.assignAction.setEnabled(nSelected > 0)
        self.deleteAction.setEnabled(nSelected > 0)
        self.mergeAction.setEnabled(nSelected > 1)
        self.divideAction.setEnabled(nSelected > 1)
        self.subtractAction.setEnabled(nSelected > 1)
        self.refineAction.setEnabled(nSelected == 1)
        self.dilateAction.setEnabled(nSelected > 0)
        self.erodeAction.setEnabled(nSelected > 0)
        self.attachBoundariesAction.setEnabled(nSelected == 2)
        self.fillAction.setEnabled(nSelected > 0)


    @pyqtSlot()
    def markEmptyOperation(self):
        if self.contextMenuPosition is not None:
            self.activeviewer.updateCellState(self.contextMenuPosition.x(),self.contextMenuPosition.y(), 0)

    @pyqtSlot()
    def markIncompleteOperation(self):
        if self.contextMenuPosition is not None:
            self.activeviewer.updateCellState(self.contextMenuPosition.x(),self.contextMenuPosition.y(), 1)

    @pyqtSlot()
    def markCompleteOperation(self):
        if self.contextMenuPosition is not None:
            self.activeviewer.updateCellState(self.contextMenuPosition.x(), self.contextMenuPosition.y(), 2)


    @pyqtSlot()
    def addNoteOperation(self):

        if self.contextMenuPosition is not None and self.btnGrid.isChecked():
            self.activeviewer.addNote(self.contextMenuPosition.x(), self.contextMenuPosition.y())

    def setAutosave(self, interval):
        """
        Set autosave interval. Interval is in minutes. If interval is zero or negative the autosave is disabled.
        """

        if interval > 0:
            self.timer.start(interval * 60 * 1000)   # (re)starts the timer, in ms
        else:
            self.timer.stop()
            self.autosave_retry.stop()

    AUTOSAVE_RETRY_MS = 30 * 1000

    def autosaveBusy(self):
        """
        Why an autosave should wait now, or None: a modal window is open (the progress window of a background job,
        a message, a dialog), a mouse button is held, or a long operation shows the progress bar.
        """
        if QApplication.activeModalWidget() is not None:
            return "a window is open"
        if QApplication.mouseButtons() != Qt.NoButton:
            return "a mouse button is held"
        if self.progress_bar is not None and self.progress_bar.isVisible():
            return "an operation is running"
        if self.background_worker is not None or self.classifier_progress is not None:
            return "a background job is running"
        return None

    @pyqtSlot()
    def autosave(self):
        """
        Save a copy of the project to <project>_autosave.json; the project file itself is never touched.
        - Skipped while the project has no file; retried 30 s later while TagLab is busy (autosaveBusy).
        - The project is not changed (no table repair, Project.toJson(repair=False)), and the file is written only if
          the project changed since the last autosave.
        - Errors are logged and shown once (non-modal); TagLab carries on and the next autosave tries again.
        """
        if self.project is None or not self.project.filename:
            logfile.info("[AUTOSAVE] Skipped: the project has not been saved to a file yet.")
            return

        busy = self.autosaveBusy()
        if busy is not None:
            if not self.autosave_postponed:
                logfile.info("[AUTOSAVE] Postponed: " + busy + ".")
                self.autosave_postponed = True
            self.autosave_retry.start(self.AUTOSAVE_RETRY_MS)
            return
        self.autosave_postponed = False
        self.autosave_retry.stop()

        # an opened autosave file is autosaved onto itself (not to _autosave_autosave.json)
        base, _ = os.path.splitext(self.project.filename)
        if not base.endswith("_autosave"):
            base += "_autosave"
        filename = base + ".json"

        try:
            start = time.time()
            text = self.project.toJson(repair=False)
            digest = hashlib.md5(text.encode("utf-8")).hexdigest()
            if self.autosave_hashes.get(filename) == digest and os.path.exists(filename):
                return
            writeTextSafely(filename, text)
            self.autosave_hashes[filename] = digest
            self.autosave_warned = False
            logfile.info("[AUTOSAVE] Saved {:s} ({:.1f} s).".format(filename, time.time() - start))
        except Exception as e:
            logfile.exception("[AUTOSAVE] Failed to write " + filename)
            if not self.autosave_warned:
                self.autosave_warned = True
                box = QMessageBox(self)
                box.setWindowTitle(self.TAGLAB_VERSION)
                box.setIcon(QMessageBox.Warning)
                box.setText("Autosave could not write " + filename + ":\n" + str(e) + "\n\nTagLab will try again at "
                            "the next autosave. Your project file is not affected: use File > Save as usual.")
                box.setWindowModality(Qt.NonModal)
                box.setAttribute(Qt.WA_DeleteOnClose)
                box.show()

    # call by pressing right button
    def openContextMenu(self, position):

        if len(self.project.images) == 0:
            return

        # SHIFT + right click is a negative point of the Move Region tool (the menu comes after the press)
        viewer = self.sender()
        if isinstance(viewer, QtImageViewerPlus) and viewer.point_right_press:
            viewer.point_right_press = False
            return

        menu = QMenu(self)
        menu.setAutoFillBackground(True)

        str = "QMenu::item:selected{\
            background-color: rgb(110, 110, 120);\
            color: rgb(255, 255, 255);\
            } QMenu::item:disabled { color:rgb(150, 150, 150); }"

        menu.setStyleSheet(str)

        menu.addAction(self.markEmpty)
        menu.addAction(self.markIncomplete)
        menu.addAction(self.markComplete)
        menu.addAction(self.addNote)

        menu.addSeparator()

        menu.addAction(self.assignAction)
        menu.addAction(self.deleteAction)

        menu.addSeparator()

        menu.addAction(self.mergeAction)
        menu.addAction(self.divideAction)
        menu.addAction(self.subtractAction)
        menu.addAction(self.attachBoundariesAction)
        menu.addAction(self.fillAction)

        menu.addSeparator()
        menu.addAction(self.refineAction)
        menu.addAction(self.dilateAction)
        menu.addAction(self.erodeAction)

        viewer = self.sender()
        self.contextMenuPosition = viewer.mapToGlobal(position)
        action = menu.exec_(self.contextMenuPosition)

    def setProjectTitle(self, project_name):

        title = self.TAGLAB_VERSION + " [Project: " + project_name + "]"
        if self.parent() is not None:
            self.parent().setWindowTitle(title)
        else:
            self.setWindowTitle(title)

        if project_name != "NONE":

            settings = QSettings('VCLAB', 'TagLab')
            files = settings.value('recentFileList')

            if files:

                try:
                    files.remove(project_name)
                except ValueError:
                    pass

                files.insert(0, project_name)
                del files[self.maxRecentFiles:]

                settings.setValue('recentFileList', files)
            else:
                files = []
                files.append(project_name)
                settings.setValue('recentFileList', files)

            self.updateRecentFileActions()


    def createMenuBar(self):

        ##### PROJECTS

        newAct = QAction("New Project", self)
        newAct.setShortcut('Ctrl+N')
        newAct.setStatusTip("Create A New Project")
        newAct.triggered.connect(self.newProject)

        openAct = QAction("Open Project", self)
        openAct.setShortcut('Ctrl+O')
        openAct.setStatusTip("Open An Existing Project")
        openAct.triggered.connect(self.openProject)

        saveAct = QAction("Save Project", self)
        saveAct.setShortcut('Ctrl+S')
        saveAct.setStatusTip("Save Current Project")
        saveAct.triggered.connect(self.saveProject)

        saveAsAct = QAction("Save As", self)
        saveAsAct.setShortcut('Ctrl+Alt+S')
        saveAsAct.setStatusTip("Save Current Project")
        saveAsAct.triggered.connect(self.saveAsProject)

        for i in range(self.maxRecentFiles):
            self.recentFileActs.append(QAction(self, visible=False, triggered=self.openRecentProject))

        newMapAct = QAction("Add New Map...", self)
        newMapAct.setShortcut('Ctrl+L')
        newMapAct.setStatusTip("Add a new map to the project")
        newMapAct.triggered.connect(self.setMapToLoad)

        projectEditorAct = QAction("Maps Editor...", self)
        projectEditorAct.setShortcut('Ctrl+M')
        projectEditorAct.setStatusTip("Open project editor dialog")
        projectEditorAct.triggered.connect(self.openProjectEditor)

        ### PROJECT

        createDicAct = QAction("Labels Dictionary Editor...", self)
        createDicAct.triggered.connect(self.createDictionary)

        # replaces the upstream Georeferencing Tool (openGeoreferencingTool, kept but no longer in the menu)
        georeferencingToolAct = QAction("Georeference Map...", self)
        georeferencingToolAct.setStatusTip("Georeference the map from a file georeferenced in ArcGIS Pro or from "
                                           "coordinates, and share it with the maps aligned to it")
        georeferencingToolAct.triggered.connect(self.openGeoreferenceMap)

        alignToolAct = QAction("Alignment Tool", self)
        alignToolAct.triggered.connect(self.openAlignmentTool)

        regionAttributesAct = QAction("Region Attributes...", self)
        regionAttributesAct.triggered.connect(self.editRegionAttributes)

        setWorkingAreaAct = QAction("Set Working Area", self)
        setWorkingAreaAct.triggered.connect(self.selectWorkingArea)

        ### IMPORT

        appendAct = QAction("Add Another Project", self)
        appendAct.setStatusTip("Add to the current project the annotated images of another project")
        appendAct.triggered.connect(self.importAnnotations)

        importAct = QAction("Import Label Image", self)
        importAct.setStatusTip("Import a label image")
        importAct.triggered.connect(self.importLabelMap)

        importShap = QAction("Import Shapefile", self)
        importShap.setStatusTip("Import a georeferenced shapefile")
        importShap.triggered.connect(self.importShapefile)

        ### EXPORT

        exportDataTableAct = QAction("Export Annotations As Data Table", self)
        #exportDataTableAct.setShortcut('Ctrl+??')
        exportDataTableAct.setStatusTip("Export annotations as CSV table")
        exportDataTableAct.triggered.connect(self.exportAnnAsDataTable)

        exportMapAct = QAction("Export Regions As Labeled Image (PNG)", self)
        #exportMapAct.setShortcut('Ctrl+??')
        exportMapAct.setStatusTip("Export visibile regions as labeled image")
        exportMapAct.triggered.connect(self.exportAnnAsMap)

        exportHistogramAct = QAction("Export Histogram From Regions", self)
        # exportHistogramAct.setShortcut('Ctrl+??')
        exportHistogramAct.setStatusTip("Export histogram from regions")
        exportHistogramAct.triggered.connect(self.exportHistogramFromAnn)

        exportShapefilesAct = QAction("Export Regions As Shapefile", self)
        # exportShapefilesAct.setShortcut('Ctrl+??')
        exportShapefilesAct.setStatusTip("Export visible regions as shapefile")
        exportShapefilesAct.triggered.connect(self.exportAnnAsShapefiles)

        exportGeoPackageAct = QAction("Export Regions As GeoPackage (ArcGIS)...", self)
        exportGeoPackageAct.setStatusTip("Export the regions, points and comparison tables of the georeferenced "
                                         "maps as a GeoPackage for ArcGIS Pro or QGIS")
        exportGeoPackageAct.triggered.connect(self.exportGeoPackage)

        exportDXFfilesAct = QAction("Export Regions As DXF", self)
        exportDXFfilesAct.setStatusTip("Export visible regions as DXF")
        exportDXFfilesAct.triggered.connect(self.exportAnnAsDXF)

        exportSVGfilesAct = QAction("Export Regions As SVG", self)
        exportSVGfilesAct.setStatusTip("Export visible regions as SVG")
        exportSVGfilesAct.triggered.connect(self.exportAnnAsSVG)

        exportGeoRefLabelMapAct = QAction("Export Regions As A GeoTiff", self)
        exportGeoRefLabelMapAct.setStatusTip("Create a label image and export it as a GeoTiff")
        exportGeoRefLabelMapAct.triggered.connect(self.exportGeoRefLabelMap)

        exportGeoRefImgAct = QAction("Export Orthoimage As A GeoTiff", self)
        exportGeoRefImgAct.setStatusTip("Export visible ortho-image as a GeoTiff")
        exportGeoRefImgAct.triggered.connect(self.exportGeoRefImage)

        exportTrainingDatasetAct = QAction("Export New Training Dataset", self)
        exportTrainingDatasetAct.setStatusTip("Export A new training dataset based on the current annotations")
        exportTrainingDatasetAct.triggered.connect(self.exportAnnAsTrainingDataset)

        exportForReefArchive = QAction("Export data for Reef Archive Lab platform", self)
        exportForReefArchive.setStatusTip("Export the current map for the upload in the Reef Archive Lab platform")
        exportForReefArchive.triggered.connect(self.exportDataForReefArchive)

        filterDatasetAct = QAction("Dataset Manager", self)
        filterDatasetAct.setStatusTip("Filter the tiles of a training dataset")
        filterDatasetAct.triggered.connect(self.openDatasetManager)

        trainYourNetworkAct = QAction("Train Your Network", self)
        trainYourNetworkAct.setStatusTip("Export A new training dataset and, eventually, train your network on it")
        trainYourNetworkAct.triggered.connect(self.trainYourNetwork)

        settingsAct = QAction("Settings..", self)
        settingsAct.setStatusTip("")
        settingsAct.triggered.connect(self.settings)

        shortcutsAct = QAction("Keyboard and Mouse Shortcuts...", self)
        shortcutsAct.setStatusTip("Change the keys and the mouse buttons of the commands")
        shortcutsAct.triggered.connect(self.openShortcutsEditor)

        undoAct = QAction("Undo", self)
        undoAct.setShortcut('Ctrl+Z')
        undoAct.setStatusTip("Undo")
        undoAct.triggered.connect(self.undo)

        redoAct = QAction("Redo", self)
        redoAct.setShortcut('Ctrl+Shift+Z')
        redoAct.setStatusTip("Redo")
        redoAct.triggered.connect(self.redo)

        helpAct = QAction("Help", self)
        helpAct.setShortcut('Ctrl+H')
        helpAct.setStatusTip("Help")
        helpAct.triggered.connect(self.help)

        goToDocumentationAct = QAction("Learn TagLab", self)
        goToDocumentationAct.setStatusTip("Link to the documentation web page")
        goToDocumentationAct.triggered.connect(self.goToDocumentation)

        repAct = QAction("Report Issues", self)
        repAct.setStatusTip("Report Issues")
        repAct.triggered.connect(self.report)

        aboutAct = QAction("About TagLab", self)
        aboutAct.triggered.connect(self.about)

        menubar = QMenuBar(self)
        menubar.setAutoFillBackground(True)

        styleMenuBar = "QMenuBar::item:selected{\
            background-color: rgb(110, 110, 120);\
            color: rgb(255, 255, 255);\
            }"

        styleMenu = "QMenu::item:selected{\
            background-color: rgb(110, 110, 120);\
            color: rgb(255, 255, 255);\
            }"

        menubar.setStyleSheet(styleMenuBar)

        self.filemenu = menubar.addMenu("&File")
        self.filemenu.setStyleSheet(styleMenu)
        self.filemenu.addAction(newAct)
        self.filemenu.addAction(openAct)
        self.filemenu.addAction(saveAct)
        self.filemenu.addAction(saveAsAct)
        self.filemenu.addSeparator()

        for i in range(self.maxRecentFiles):
            self.filemenu.addAction(self.recentFileActs[i])
        self.separatorRecentFilesAct = self.filemenu.addSeparator()
        self.updateRecentFileActions()

        self.submenuImport = self.filemenu.addMenu("Import")
        self.submenuImport.addAction(importAct)
        self.submenuImport.addAction(importShap)
        self.submenuImport.addAction(appendAct)
        self.filemenu.addSeparator()
        self.submenuExport = self.filemenu.addMenu("Export")
        self.submenuExport.addAction(exportDataTableAct)
        self.submenuExport.addAction(exportMapAct)
        self.submenuExport.addAction(exportShapefilesAct)
        self.submenuExport.addAction(exportGeoPackageAct)
        self.submenuExport.addAction(exportDXFfilesAct)
        self.submenuExport.addAction(exportSVGfilesAct)
        self.submenuExport.addAction(exportGeoRefLabelMapAct)
        self.submenuExport.addAction(exportGeoRefImgAct)
        self.submenuExport.addAction(exportForReefArchive)
        self.submenuExport.addAction(exportHistogramAct)
        self.submenuExport.addAction(exportTrainingDatasetAct)
        self.filemenu.addSeparator()
        self.filemenu.addAction(settingsAct)
        self.filemenu.addAction(shortcutsAct)

        #### PROJECT MENU

        self.projectmenu = menubar.addMenu("&Project")
        self.projectmenu.setStyleSheet(styleMenu)
        self.projectmenu.addAction(newMapAct)
        self.projectmenu.addAction(projectEditorAct)
        self.projectmenu.addAction(georeferencingToolAct)
        self.projectmenu.addSeparator()
        self.projectmenu.addAction(setWorkingAreaAct)
        self.projectmenu.addSeparator()
        self.projectmenu.addAction(alignToolAct)
        self.projectmenu.addSeparator()
        self.projectmenu.addAction(createDicAct)
        self.projectmenu.addSeparator()
        self.projectmenu.addAction(regionAttributesAct)

        ###### SELECT MENU
        self.selectmenu = menubar.addMenu("&Select")
        self.selectmenu.setStyleSheet(styleMenu)
        self.selectmenu.addAction(self.selectAllAction)
        self.selectmenu.addAction(self.selectNoneAction)
        self.selectmenu.addAction(self.selectInvertAction)
        self.selectmenu.addSeparator()
        self.selectmenu.addAction(self.selectByClassAction)
        self.selectmenu.addAction(self.selectByWorkingAreaAction)
        self.selectmenu.addAction(self.selectByPropertiesAction)
        self.selectmenu.addSeparator()

        ###### REGIONS MENU

        self.regionmenu = menubar.addMenu("&Regions")
        self.regionmenu.setStyleSheet(styleMenu)
        self.regionmenu.addAction(undoAct)
        self.regionmenu.addAction(redoAct)
        self.regionmenu.addSeparator()
        self.regionmenu.addAction(self.assignAction)
        self.regionmenu.addAction(self.deleteAction)
        self.regionmenu.addSeparator()
        self.regionmenu.addAction(self.mergeAction)
        self.regionmenu.addAction(self.divideAction)
        self.regionmenu.addAction(self.subtractAction)
        self.regionmenu.addAction(self.attachBoundariesAction)
        self.regionmenu.addAction(self.fillAction)
        self.regionmenu.addSeparator()
        self.regionmenu.addAction(self.refineAction)
        self.regionmenu.addAction(self.refineAllAction)
        self.regionmenu.addAction(self.dilateAction)
        self.regionmenu.addAction(self.erodeAction)
        self.regionmenu.addSeparator()
        self.regionmenu.addAction(self.createNegative)
        self.regionmenu.addAction(self.computeGeometricInfo)
        self.regionmenu.addAction(self.rowAnalysis)

        ###### POINT ANNOTATIONS MENU

        samplePointsAct = QAction("Sample Points On This Map", self)
        samplePointsAct.setStatusTip("Sample Points This Map")
        samplePointsAct.triggered.connect(self.chooseSampling)

        labelPointsFromRegionsAct = QAction("Label Points from Regions...", self)
        labelPointsFromRegionsAct.setStatusTip("Give the points the class of the region under them, and add points inside the regions (e.g. CoralNet training data)")
        labelPointsFromRegionsAct.triggered.connect(self.openPointsFromRegions)

        self.importViscorePointsAct = QAction("Import Viscore Point Annotations", self)
        self.importViscorePointsAct.setStatusTip("Import Point Annotations From .CSV")
        self.importViscorePointsAct.triggered.connect(self.importViscorePointAnn)
        self.importViscorePointsAct.setVisible(True)

        self.importCoralNetPointsAct = QAction("Import CoralNet Point Annotations", self)
        self.importCoralNetPointsAct.setStatusTip("Import Point Annotations From .CSV")
        self.importCoralNetPointsAct.triggered.connect(self.importCoralNetPointAnn)
        self.importCoralNetPointsAct.setVisible(True)

        self.exportCoralNetPointsAct = QAction("Export CoralNet Point Annotations", self)
        self.exportCoralNetPointsAct.setStatusTip("Export Point Annotations As .CSV")
        self.exportCoralNetPointsAct.triggered.connect(self.exportCoralNetPointAnn)
        self.exportCoralNetPointsAct.setVisible(True)

        self.exportCoralNetDataAct = QAction("Export Tiled Data for CoralNet", self)
        self.exportCoralNetDataAct.setStatusTip("Export Data for CoralNet Model Training")
        self.exportCoralNetDataAct.triggered.connect(self.exportCoralNetPointData)
        self.exportCoralNetDataAct.setVisible(True)

        self.openCoralNetToolboxAct = QAction("Open CoralNet-Toolbox...", self)
        self.openCoralNetToolboxAct.triggered.connect(self.openCoralNetToolbox)
        self.openCoralNetToolboxAct.setVisible(True)

        self.pointmenu = menubar.addMenu("&Points")
        self.pointmenu.setStyleSheet(styleMenu)
        self.pointmenu.addAction(samplePointsAct)
        self.pointmenu.addAction(labelPointsFromRegionsAct)
        self.pointmenu.addSeparator()
        self.pointmenu.addAction(self.importViscorePointsAct)
        self.pointmenu.addAction(self.importCoralNetPointsAct)
        self.pointmenu.addAction(self.exportCoralNetPointsAct)
        self.pointmenu.addAction(self.exportCoralNetDataAct)
        self.pointmenu.addSeparator()
        self.pointmenu.addAction(self.openCoralNetToolboxAct)


        ##### DEM MENU

        calculateSurfaceAreaAct = QAction("Calculate Surface Area", self)
        calculateSurfaceAreaAct.setStatusTip("Estimate surface area using slope derived from the DEM")
        calculateSurfaceAreaAct.triggered.connect(self.calculateAreaUsingSlope)

        calculateDemMetricsAct = QAction("Calculate DEM Metrics", self)
        calculateDemMetricsAct.setStatusTip("Compute slope, elevation, relief, height, volume and rugosity of the selected regions (all the regions and the whole plot if none is selected)")
        calculateDemMetricsAct.triggered.connect(self.calculateDemMetrics)

        exportPlotMetricsAct = QAction("Export Plot Metrics (CSV)", self)
        exportPlotMetricsAct.setStatusTip("Export the plot rugosity, slope and relief computed by Calculate DEM Metrics, one row per map")
        exportPlotMetricsAct.triggered.connect(self.exportPlotMetrics)

        exportClippedRasterAct = QAction("Export Clipped Raster", self)
        exportClippedRasterAct.setStatusTip("Export a raster clipped using visible annotations")
        exportClippedRasterAct.triggered.connect(self.exportClippedRaster)

        switchAct = QAction("Switch RGB/DEM", self)
        switchAct.setStatusTip("Switch between the image and the DEM")
        switchAct.triggered.connect(self.switch)

        rugosityTransectsAct = QAction("Rugosity Transects...", self)
        rugosityTransectsAct.setStatusTip("Draw straight lines on the map and get their DEM profile, rugosity and x, y, z values")
        rugosityTransectsAct.triggered.connect(self.openRugosityTransects)

        exportTransectsAct = QAction("Export Rugosity Transects (CSV)", self)
        exportTransectsAct.setStatusTip("Export the rugosity transects of every map: one row per line and one row per point")
        exportTransectsAct.triggered.connect(self.exportRugosityTransects)

        self.demmenu = menubar.addMenu("&DEM")
        self.demmenu.setStyleSheet(styleMenu)
        self.demmenu.addAction(switchAct)
        self.demmenu.addAction(calculateSurfaceAreaAct)
        self.demmenu.addAction(calculateDemMetricsAct)
        self.demmenu.addAction(exportPlotMetricsAct)
        self.demmenu.addSeparator()
        self.demmenu.addAction(rugosityTransectsAct)
        self.demmenu.addAction(exportTransectsAct)
        self.demmenu.addSeparator()
        self.demmenu.addAction(exportClippedRasterAct)


        splitScreenAction = QAction("Enable Split Screen", self)
        splitScreenAction.setShortcut('Alt+S')
        splitScreenAction.setStatusTip("Split screen")
        splitScreenAction.triggered.connect(self.toggleComparison)

        self.shortcut_actions.update({"new_project": newAct, "open_project": openAct, "save_project": saveAct,
                                      "save_as": saveAsAct, "add_map": newMapAct, "maps_editor": projectEditorAct,
                                      "undo": undoAct, "redo": redoAct, "help": helpAct,
                                      "split_screen": splitScreenAction})

        autoMatchLabels = QAction("Compute Automatic Matches", self)
        autoMatchLabels.setStatusTip("Match labels between two maps automatically")
        autoMatchLabels.triggered.connect(self.autoCorrespondences)

        manualMatchLabels = QAction("Edit Manual Matches", self)
        manualMatchLabels.setStatusTip("Edit manual matches")
        manualMatchLabels.triggered.connect(self.matchTool)

        exportMatchLabels = QAction("Export Matches", self)
        exportMatchLabels.setStatusTip("Export the current matches")
        exportMatchLabels.triggered.connect(self.exportMatches)

        clearComparisonTable = QAction("Clear Comparison Table", self)
        clearComparisonTable.setStatusTip("EClear Comparison Table")
        clearComparisonTable.triggered.connect(self.clearComparisonTable)

        exportGenetSVG = QAction("Export Genet Data As Shapes", self)
        exportGenetSVG.setStatusTip("Export genets history of corals in SVG.")
        exportGenetSVG.triggered.connect(self.exportGenetSVG)

        exportGenetCSV = QAction("Export Genet Data as CSV", self)
        exportGenetCSV.setStatusTip("Export genets history of corals in CSV")
        exportGenetCSV.triggered.connect(self.exportGenetCSV)

        carryOverAct = QAction("Carry Regions Over...", self)
        carryOverAct.setStatusTip("Copy the regions of an annotated map onto the new map of the same plot, fit them "
                                  "to the new image and flag the colonies that may be gone")
        carryOverAct.triggered.connect(self.openCarryOverDialog)

        carryOverReviewAct = QAction("Review Carried-over Colonies", self)
        carryOverReviewAct.setStatusTip("List the carried-over colonies marked 'check' or 'possibly gone' and show "
                                        "them one by one")
        carryOverReviewAct.triggered.connect(self.openCarryOverReview)


        ##### TRAIN MENU

        self.trainmenu = menubar.addMenu("&Train")
        self.trainmenu.setStyleSheet(styleMenu)
        self.trainmenu.addAction(exportTrainingDatasetAct)
        self.trainmenu.addAction(filterDatasetAct)
        self.trainmenu.addAction(trainYourNetworkAct)


        ##### COMPARE MENU

        self.comparemenu = menubar.addMenu("&Compare")
        self.comparemenu.setStyleSheet(styleMenu)
        self.comparemenu.addAction(splitScreenAction)
        self.comparemenu.addAction(autoMatchLabels)
        self.comparemenu.addAction(manualMatchLabels)
        self.comparemenu.addAction(exportMatchLabels)
        self.comparemenu.addSeparator()
        self.comparemenu.addAction(exportGenetSVG)
        self.comparemenu.addAction(exportGenetCSV)
        self.comparemenu.addSeparator()
        self.comparemenu.addAction(carryOverAct)
        self.comparemenu.addAction(carryOverReviewAct)
        self.comparemenu.addSeparator()
        self.comparemenu.addAction(clearComparisonTable)


        ##### VIEW MENU

        self.viewmenu = menubar.addMenu("&View")
        self.viewmenu.setStyleSheet(styleMenu)
        self.viewmenu.addAction(self.labelsdock.toggleViewAction())
        self.viewmenu.addAction(self.layersdock.toggleViewAction())
        self.viewmenu.addAction(self.blobdock.toggleViewAction())
        self.viewmenu.addAction(self.mapdock.toggleViewAction())
        self.viewmenu.addAction(self.datadock.toggleViewAction())


        ##### HELP MENU

        self.helpmenu = menubar.addMenu("&Help")
        self.helpmenu.setStyleSheet(styleMenu)
        self.helpmenu.addAction(helpAct)
        self.helpmenu.addAction(goToDocumentationAct)
        self.helpmenu.addAction(repAct)
        self.helpmenu.addAction(aboutAct)

        return menubar

    def connectLabelsPanelWithViewers(self):

        self.labels_widget.activeLabelChanged[str].connect(self.viewerplus.setActiveLabel)
        self.labels_widget.activeLabelChanged[str].connect(self.viewerplus2.setActiveLabel)

        self.labels_widget.visibilityChanged.connect(self.viewerplus.updateVisibility)
        self.labels_widget.visibilityChanged.connect(self.viewerplus2.updateVisibility)

        self.labels_widget.doubleClickLabel[str].connect(self.viewerplus.assignClass)
        self.labels_widget.doubleClickLabel[str].connect(self.viewerplus2.assignClass)


    @pyqtSlot()
    def settings(self):

        self.settings_widget.setWindowModality(Qt.WindowModal)
        self.settings_widget.show()

    @pyqtSlot(str)
    def researchFieldChanged(self, index):

        if index == "Digital Heritage":
            self.toggleHeritageButtons(show=True)
        elif index == "Marine Ecology":
            self.toggleHeritageButtons(show=False)
        else:
            # if the research field is not properly defined, the 'Heritage' functionalities are disabled
            self.toggleHeritageButtons(show=False)

    @pyqtSlot(QAction)
    def editMapSettings(self, openMapAction):

        index = self.mapActionList.index(openMapAction)
        image = self.project.images[index]
        self.editMapSettingsImage(image)

    def editMapSettingsImage(self, image):

        if self.mapWidget is None:
            self.mapWidget = QtMapSettingsWidget(parent=self)
            self.mapWidget.setWindowModality(Qt.WindowModal)
            self.mapWidget.accepted.connect(self.updateMapProperties)

        self.mapWidget.fields["name"]["edit"].setText(image.name)

        rgb_channel = image.getRGBChannel()
        dem_channel = image.getDEMChannel()

        self.mapWidget.fields["rgb_filename"]["edit"].setText(rgb_channel.filename)
        if dem_channel is not None:
            self.mapWidget.fields["depth_filename"]["edit"].setText(dem_channel.filename)
        else:
            self.mapWidget.fields["depth_filename"]["edit"].setText("")

        self.mapWidget.fields["acquisition_date"]["edit"].setText(image.acquisition_date)
        self.mapWidget.fields["px_to_mm"]["edit"].setText(str(image.map_px_to_mm_factor))
        self.mapWidget.enableRGBloading()
        self.image2update = image
        self.mapWidget.accepted.disconnect()
        self.mapWidget.accepted.connect(self.updateMapProperties)
        self.mapWidget.show()

    def cropMapImage(self, img):

        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                if self.crop_widget is None:

                    self.disableSplitScreen()

                    self.crop_widget = QtCropWidget(self.edit_project_widget)
                    self.crop_widget.btnChooseArea.clicked.connect(self.enableAreaSelection)
                    self.crop_widget.closed.connect(self.disableAreaSelection)
                    self.crop_widget.closed.connect(self.deleteCropWidget)
                    self.crop_widget.btnApply.clicked.connect(lambda x, img = img:self.cropImage)
                    selection_tool = self.activeviewer.tools.tools["SELECTAREA"]
                    selection_tool.setAreaStyle("PREVIEW")
                    selection_tool.rectChanged[int, int, int, int].connect(self.crop_widget.updateArea)
                    self.crop_widget.areaChanged[int, int, int, int].connect(selection_tool.setSelectionRectangle)

        self.crop_widget.show()


    def cropImage(self,img):

        x, y, width, height = self.crop_widget.getCropArea()
        if width != 0 and height != 0:

            # Create copy of image
            tag = "_cropped"
            name = img.id + tag
            img_copy = Image(
                rect=img.rect,
                map_px_to_mm_factor=img.map_px_to_mm_factor,
                width=width,
                height=height,
                id=img.id,
                name=name,
                acquisition_date=img.acquisition_date,
                georef_filename=img.georef_filename,
                # the plot values (DEM metrics) refer to an area of the original map; the rugosity transects are
                # not moved by the crop (the regions are not either)
                metadata={k: v for k, v in img.metadata.items()
                          if k not in (DemMetrics.PLOT_METRICS_KEY, Transects.KEY)},
                layers=img.layers,
                grid=img.grid,
                export_dataset_area=img.export_dataset_area
            )

            # copy blobs
            for blob in img.blobs:
                img_copy.annotations.addBlob(blob)

            # copy channels
            for channel in img.channels:
                pass

            # update blobs coordinates
            pass

            # Add image
            self.project.addNewImage(img_copy)

            # delete original image from the project
            self.deleteImage(img)

            # save project with the same name
            self.project.save()

            self.crop_widget.close()
            self.deleteCropWidget()
        else:
            box = QMessageBox(self.crop_widget)
            box.setText("Please, select a valid cropping area")
            box.exec()
            return


        pass

    @pyqtSlot()
    def deleteCropWidget(self):

        del self.crop_widget
        self.crop_widget = None

    def deleteImage(self, img):

        # update project
        self.project.deleteImage(img)
        if len(self.project.images) == 0:
            self.resetAll()
            return

        # update views
        index = max(self.comboboxSourceImage.currentIndex()-1, 0)

        self.disableSplitScreen()
        
        if self.viewerplus.image == img:
            self.showImage(self.project.images[index])

        # update tool buttons according to the current number of images
        self.updateToolStatus()

    def deleteLayer(self, img, layer):
        box = QMessageBox()
        reply = box.question(self.working_area_widget, self.TAGLAB_VERSION, "Are you sure to delete layer: " + layer.name + " ?",
                             QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return
            
        if self.viewerplus.image == img:
            self.viewerplus.undrawLayer(layer)

        if self.viewerplus2.image == img:
            self.viewerplus2.undrawLayer(layer)

        img.deleteLayer(layer)
        self.layers_widget.setProject(self.project)

    def toggleRGBDEM(self, viewer):
        """
        Ask to the given viewer to switch between RGB channel and DEM channel.
        """
        if viewer.channel is not None:
            if viewer.channel.type != "DEM":
                channel = viewer.image.getDEMChannel()
                if channel is None:
                    box = QMessageBox()
                    box.setText("DEM not found!")
                    box.exec()
                    return

                viewer.setChannel(channel, switch=True)
            else:
                channel = viewer.image.getRGBChannel()
                if channel is None:
                    box = QMessageBox()
                    box.setText("RGB not found!")
                    box.exec()
                    return
                viewer.setChannel(channel, switch=True)

    @pyqtSlot()
    def switch(self):
        """
        Switch between the RGB and the DEM channel.
        """

        self.toggleRGBDEM(self.viewerplus)
        if self.split_screen_flag:
            self.toggleRGBDEM(self.viewerplus2)

    @pyqtSlot()
    def exportDataForReefArchive(self):
        """
        Export data for the Reef Archive Lab platform. The data exported for the current map are:
        the current map as a GeoTiff image, the Working Area as a shapefile, the annotations as a shapefile.
        """

        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                image = self.activeviewer.image
                if not Georeference.isGeoreferenced(image):
                    # Georeferencing information are not available.
                    QMessageBox.warning(self,
                                        "Warning",
                                        f"Georeferencing information are not available for this map, and they are necessary to upload data in Reef Archive Lab.\n"
                                        f"Use Project > Georeference Map to georeference the current map.")
                else:
                    # export data
                    pass

    @pyqtSlot()
    def exportGenetSVG(self):
        filters = "SVG (*.svg)"
        filename, _ = QFileDialog.getSaveFileName(self, "Save genet shapes in SVG", self.taglab_dir, filters)
        if not filename:
            return

        self.project.genet.updateGenets()
        self.project.genet.exportSVG(filename)

        msgBox = QMessageBox(self)
        msgBox.setWindowTitle(self.TAGLAB_VERSION)
        msgBox.setText("Shapes history exported successfully!")
        msgBox.exec()

    @pyqtSlot()
    def exportGenetCSV(self):
        filters = "CSV (*.csv)"
        filename, _ = QFileDialog.getSaveFileName(self, "Save genet data in CSV", self.taglab_dir, filters)
        if not filename:
            return

        self.project.genet.updateGenets()
        self.project.genet.exportCSV(filename)

        msgBox = QMessageBox(self)
        msgBox.setWindowTitle(self.TAGLAB_VERSION)
        msgBox.setText("Genet data table exported successfully!")
        msgBox.exec()


    @pyqtSlot()
    def autoCorrespondences(self):

        if len(self.project.images) < 2:
            return

        if self.split_screen_flag is False:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("Please, enable Split Screen and select the source and the target image (!)")
            msgBox.exec()
            return

        img_source_index = self.comboboxSourceImage.currentIndex()
        img_target_index = self.comboboxTargetImage.currentIndex()

        if img_source_index == img_target_index:
            return

        key = self.project.images[img_source_index].id + "-" + self.project.images[img_target_index].id
        corr = self.project.correspondences.get(key)

        if corr is not None and corr.data.empty is False:
            reply = QMessageBox.question(self, self.TAGLAB_VERSION,
                        "Would you like to clean up the table and replace all the existing matches?",
                        QMessageBox.Yes | QMessageBox.No)
            if reply != QMessageBox.Yes:
                return

        # the two maps are lined up as in Carry Regions Over: same grid, georeferencing, or offset from the images
        source_image = self.project.images[img_source_index]
        target_image = self.project.images[img_target_index]
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            placement = CarryOver.computePlacement(source_image, target_image, self.channelQImage(source_image),
                                                   self.channelQImage(target_image))
        finally:
            QApplication.restoreOverrideCursor()

        logfile.info("[MATCH] {:s} -> {:s}: {:s} ({:s})".format(source_image.id, target_image.id,
                                                                 placement.method, placement.message))
        M = placement.M
        if placement.method != "same grid" or placement.warning is not None:
            txt = placement.message
            if placement.warning is not None:
                txt += "\n\nWARNING: " + placement.warning
            if placement.method == "same grid":
                txt += "\n\nContinue?"
                reply = QMessageBox.question(self, self.TAGLAB_VERSION, txt, QMessageBox.Yes | QMessageBox.No)
                if reply != QMessageBox.Yes:
                    return
            else:
                txt += "\n\nYes: compare the regions placed this way.\n" \
                       "No: compare the maps as they are (same top-left corner).\nCancel: stop."
                reply = QMessageBox.question(self, self.TAGLAB_VERSION, txt,
                                             QMessageBox.Yes | QMessageBox.No | QMessageBox.Cancel)
                if reply != QMessageBox.Yes and reply != QMessageBox.No:
                    return
                if reply == QMessageBox.No:
                    M = None
                    logfile.info("[MATCH] Placement ignored: the maps are compared as they are.")

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.project.computeCorrespondences(img_source_index, img_target_index, M)
        finally:
            QApplication.restoreOverrideCursor()
        self.compare_panel.setTable(self.project, img_source_index, img_target_index)
        self.setTool("MATCH")

    @pyqtSlot()
    def clearComparisonTable(self):

        if len(self.project.images) < 2:
            return

        if self.split_screen_flag is False:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("Please, enable Split Screen and select the source and the target image(!)")
            msgBox.exec()
            return

        img_source_index = self.comboboxSourceImage.currentIndex()
        img_target_index = self.comboboxTargetImage.currentIndex()

        if img_source_index == img_target_index:
            return

        key = self.project.images[img_source_index].id + "-" + self.project.images[img_target_index].id
        self.project.clearComparisonTable(key)
        self.compare_panel.clear()



    @pyqtSlot()
    def exportMatches(self):

        filters = "CSV (*.csv)"
        filename, _ = QFileDialog.getSaveFileName(self, "Save the current matches", self.taglab_dir, filters)

        if not filename or not self.project.correspondences:
            return

        # one tidy file per pair of maps (see Correspondences.exportTidy)
        self.project.genet.updateGenets()
        colonies = self.project.genet.colonyNames()
        base = filename[:-4] if filename.lower().endswith('.csv') else filename
        for key, corr in self.project.correspondences.items():
            corr.exportTidy(base + '_' + key + '.csv', colonies)

        msgBox = QMessageBox(self)
        msgBox.setWindowTitle(self.TAGLAB_VERSION)
        msgBox.setText("Matches exported successfully (one file per pair of maps).")
        msgBox.exec()

    @pyqtSlot()
    def toggleGrid(self):

        if self.btnGrid.isChecked():
            self.activeviewer.showGrid()
            self.checkBoxGrid.setChecked(True)

        self.updateEditActions()

    @pyqtSlot()
    def createGrid(self):
        """
        Create a new grid. This special grid is used to better supervise the annotation work.
        """

        if len(self.project.images) < 1:
            self.btnCreateGrid.setChecked(False)
            return

        if self.activeviewer.image.grid is not None:

            reply = QMessageBox.question(self, self.TAGLAB_VERSION,
                                         "Would you like to remove the existing <em>grid</em> and create a new one?",
                                         QMessageBox.Yes | QMessageBox.No)
            if reply == QMessageBox.No:
                self.btnCreateGrid.setChecked(False)
                return
            else:
                self.activeviewer.image.grid.undrawGrid()
                self.activeviewer.hideGrid()
                self.btnGrid.setChecked(False)

        if self.gridWidget is None:
            self.gridWidget = QtGridWidget(self.activeviewer, self)
            self.gridWidget.show()
            self.gridWidget.accepted.connect(self.assignGrid)
            self.gridWidget.btnCancel.clicked.connect(self.cancelGrid)


    @pyqtSlot()
    def cancelGrid(self):
        self.gridWidget.grid.undrawGrid()
        self.gridWidget.close()
        self.gridWidget = None
        self.resetToolbar()


    @pyqtSlot()
    def assignGrid(self):
        """
        Assign the grid created to the corresponding image.
        """

        self.activeviewer.image.grid = self.gridWidget.grid
        self.resetToolbar()
        self.activeviewer.showGrid()
        self.checkBoxGrid.setChecked(True)
        self.gridWidget = None

    @pyqtSlot()
    def toggleComparison(self):
        if self.split_screen_flag is True:
            self.disableSplitScreen()
        else:
            self.enableSplitScreen()

    def updateRecentFileActions(self):

        settings = QSettings('VCLAB', 'TagLab')
        files = settings.value('recentFileList')

        if files:
            numRecentFiles = min(len(files), self.maxRecentFiles)

            for i in range(numRecentFiles):
                text = "&%d. %s" % (i + 1, QFileInfo(files[i]).fileName())
                self.recentFileActs[i].setText(text)
                self.recentFileActs[i].setData(files[i])
                self.recentFileActs[i].setVisible(True)

            for j in range(numRecentFiles, self.maxRecentFiles):
                self.recentFileActs[j].setVisible(False)

            self.separatorRecentFilesAct.setVisible((numRecentFiles > 0))


    def keyPressEvent(self, event):

        modifiers = QApplication.queryKeyboardModifiers()
        if self.activeviewer:
            active_annotations = self.activeviewer.annotations
        else:
            active_annotations = self.viewerplus.annotations

        if event.key() == Qt.Key_Escape:
            key_pressed = 'ESC'
        elif event.key() == Qt.Key_Enter or event.key() == Qt.Key_Return:
            key_pressed = 'ENTER'
        else:
            if event.key() < 0xfffff:
                key_pressed = chr(event.key())
            else:
                key_pressed = event.text()

        if modifiers == Qt.ControlModifier:
            msg = "[KEYPRESS] Key CTRL + '" + key_pressed + "' has been pressed."
        elif modifiers == Qt.ShiftModifier:
            msg = "[KEYPRESS] Key SHIFT + '" + key_pressed + "' has been pressed."
        elif modifiers == Qt.AltModifier:
            msg = "[KEYPRESS] Key ALT + '" + key_pressed + "' has been pressed."
        else:
            msg = "[KEYPRESS] Key '" + key_pressed + "' has been pressed."

        logfile.info(msg)

        # while the review panel of the carried-over colonies is open its keys come first (Delete Region: see
        # deleteSelectedBlobs)
        if self.carryover_review is not None and self.carryover_review.isVisible():
            name = Shortcuts.bindings.actionForKey(event.key(), event.modifiers(), [Shortcuts.REVIEW])
            if name is not None:
                self.carryover_review.run(name)
                return

        # the keys that are not menu shortcuts, and the menu keys whose QAction is disabled (see shortcut_fallbacks)
        command = Shortcuts.bindings.actionForKey(event.key(), event.modifiers(), [Shortcuts.COMMAND,
                                                                                    Shortcuts.QACTION])

        if event.key() == Qt.Key_Escape:
            self.cancelOperation()

        elif event.key() == Qt.Key_Space:
            self.confirmOperation()

        elif event.key() == Qt.Key_Home:
            # ASSIGN LABEL
            active_annotations.refine_depth_weight += 0.1;
            if active_annotations.refine_depth_weight > 1.0:
                active_annotations.refine_depth_weight = 1.0;
            print("Depth weight: " + str(active_annotations.refine_depth_weight))

        elif event.key() == Qt.Key_End:
            # ASSIGN LABEL
            active_annotations.refine_depth_weight -= 0.1;
            if active_annotations.refine_depth_weight < 0.0:
                active_annotations.refine_depth_weight = 0.0;
            print("Depth weight: " + str(active_annotations.refine_depth_weight))


        elif event.key() == Qt.Key_BracketLeft:
            active_annotations.refine_conservative *= 0.9
            print("Conservative: " + str(active_annotations.refine_conservative))

        elif event.key() == Qt.Key_BracketRight:
            active_annotations.refine_conservative *= 1.1
            print("Conservative: " + str(active_annotations.refine_conservative))

        elif command is not None:
            self.runShortcut(command)

        elif self.activeviewer is not None and self.activeviewer.moveRegionKey(event.key(), event.modifiers()):
            # the Move Region keys (arrows, turn) when the map does not have the focus
            pass

    def cancelOperation(self):
        """ESC: cancel the operation in progress in both maps."""
        for viewer in (self.viewerplus, self.viewerplus2):

            # RESET CURRENT OPERATION
            viewer.resetSelection()
            viewer.resetTools()

            message = "[TOOL][" + viewer.tools.tool + "] Current operation has been canceled."
            logfile.info(message)

    def confirmOperation(self):
        """SPACE: confirm the operation of the current tool."""
        if self.activeviewer.tools.tool == "MATCH":
            self.createMatch()
        elif self.activeviewer.tools.tool == "MOVEREGION":
            tool = self.activeviewer.tools.tools["MOVEREGION"]
            if tool.hasPoints():
                # the outline corrected with the positive/negative points
                tool.confirmPoints()
                if self.carryover_review is not None:
                    self.carryover_review.refresh()
            else:
                self.refitSelectedRegions()
        else:
            self.activeviewer.tools.applyTool()

    def toggleFillShortcut(self):
        # toggle fill
        if self.checkBoxFill.isChecked():
           self.viewerplus.toggleFill(1)
           self.viewerplus2.toggleFill(1)
           self.checkBoxFill.setChecked(False)
        else:
            self.viewerplus.toggleFill(0)
            self.viewerplus2.toggleFill(0)
            self.checkBoxFill.setChecked(True)

    def toggleBordersShortcut(self):
        # toggle boundaries
        if self.checkBoxBorders.isChecked():
           self.viewerplus.toggleBorders(1)
           self.viewerplus2.toggleBorders(1)
           self.checkBoxBorders.setChecked(False)
        else:
            self.viewerplus.toggleBorders(0)
            self.viewerplus2.toggleBorders(0)
            self.checkBoxBorders.setChecked(True)

    def toggleIdsShortcut(self):
        # toggle regions ids
        if self.checkBoxIds.isChecked():
            self.viewerplus.toggleIds(1)
            self.viewerplus2.toggleIds(1)
            self.checkBoxIds.setChecked(False)
        else:
            self.viewerplus.toggleIds(0)
            self.viewerplus2.toggleIds(0)
            self.checkBoxIds.setChecked(True)

    def toggleGridShortcut(self):
        # toggle grid
        if self.checkBoxGrid.isChecked():
           self.viewerplus.toggleGrid(1)
           self.viewerplus2.toggleGrid(1)
           self.checkBoxGrid.setChecked(False)
        else:
            self.viewerplus.toggleGrid(0)
            self.viewerplus2.toggleGrid(0)
            self.checkBoxGrid.setChecked(True)

    def updateGridCellShortcut(self):
        # update grid cell state
        if self.btnGrid.isChecked():
            pos = self.cursor().pos()
            self.activeviewer.updateCellState(pos.x(), pos.y(), None)

    def runShortcut(self, name):
        """
        Run the action of a key or mouse shortcut (source/Shortcuts.py). Returns False if it can't be used now.
        """
        kind = Shortcuts.KIND[name]
        if kind == Shortcuts.QACTION:
            action = self.shortcut_actions.get(name)
            if action is not None and action.isEnabled():
                action.trigger()
            elif name in self.shortcut_fallbacks:
                self.shortcut_fallbacks[name]()
            else:
                return False
        elif kind == Shortcuts.REVIEW:
            review = self.carryover_review
            if review is None or not review.isVisible():
                return False
            review.run(name)
        elif kind == Shortcuts.MOVE:
            viewer = self.activeviewer
            if viewer is None or not viewer.moveRegionStep(Shortcuts.Bindings.moveStep(name)):
                return False
        else:
            self.shortcut_commands[name]()
        return True

    def mouseShortcut(self, button):
        """
        A mouse button pressed without SHIFT / CTRL / ALT on a map or on the review panel: run the action it is set to
        (File > Keyboard and Mouse Shortcuts). The review actions come first (while the panel is open), then the Move
        Region ones (Move Region tool with selected regions), then the others. Returns False if the button has no action
        that can be used now: it then does what it does without a shortcut (the right button opens the region menu).
        """
        for kinds in ([Shortcuts.REVIEW], [Shortcuts.MOVE], Shortcuts.GLOBAL_KINDS):
            name = Shortcuts.bindings.actionForMouse(button, kinds)
            if name is not None and self.runShortcut(name):
                logfile.info("[SHORTCUT] " + Shortcuts.MOUSE_TEXT[Shortcuts.mouseName(button)] + ": " +
                             Shortcuts.LABEL[name])
                return True
        return False

    def applyShortcuts(self):
        """
        Use the shortcuts of source/Shortcuts.py: the keys of the menu actions and the texts that name the keys.
        """
        bindings = Shortcuts.bindings
        self.suspended_shortcuts = []
        for name, action in self.shortcut_actions.items():
            action.setShortcut(bindings.keySequence(name))
        if self.carryover_review is not None:
            self.suspendShortcutsForReview()
            self.carryover_review.updateShortcutTexts()
        self.btnMoveRegion.setToolTip("Move region (SHIFT + drag or " + bindings.moveKeysText() +
                                      "; SPACE re-fits the outline)")
        # the Move Region instructions name its keys
        if self.viewerplus.tools.tool == "MOVEREGION":
            self.viewerplus.tools.tools["MOVEREGION"].activate()
        if self.help_widget is not None:
            self.help_widget.close()
            self.help_widget = None

    def suspendShortcutsForReview(self):
        """
        While the review panel is open its keys come first: the menu shortcuts with the same key are switched off, except
        Delete Region (deleteSelectedBlobs sends it to the panel when the colony under review is selected).
        """
        self.restoreReviewShortcuts()
        bindings = Shortcuts.bindings
        review_keys = {bindings.keys[name] for name in Shortcuts.IDS if Shortcuts.KIND[name] == Shortcuts.REVIEW}
        review_keys.discard(0)
        for name, action in self.shortcut_actions.items():
            if name != "delete" and bindings.keys[name] in review_keys:
                action.setShortcut(QKeySequence())
                self.suspended_shortcuts.append(name)

    def restoreReviewShortcuts(self):
        for name in self.suspended_shortcuts:
            self.shortcut_actions[name].setShortcut(Shortcuts.bindings.keySequence(name))
        self.suspended_shortcuts = []

    @pyqtSlot()
    def openShortcutsEditor(self):
        """
        File > Keyboard and Mouse Shortcuts: edit, save and use the keys and mouse buttons.
        """
        dialog = QtShortcutsWidget(Shortcuts.bindings, parent=self)
        if dialog.exec_() != QDialog.Accepted:
            return
        Shortcuts.bindings.setFrom(dialog.bindings)
        try:
            Shortcuts.bindings.save()
        except Exception:
            logfile.exception("[SHORTCUTS] Could not save the shortcuts.")
        self.applyShortcuts()
        logfile.info("[SHORTCUTS] Shortcuts changed (" + ("defaults" if Shortcuts.bindings.isDefault() else
                                                          "customized") + ").")


    def setBlobVisualization(self):

        if self.activeviewer.image is not None:

            if self.checkBoxFill.isChecked():
                self.viewerplus.enableFill()
                self.viewerplus2.enableFill()
            else:
                self.viewerplus.disableFill()
                self.viewerplus2.disableFill()

            if self.checkBoxBorders.isChecked():
                self.viewerplus.enableBorders()
                self.viewerplus2.enableBorders()
            else:
                self.viewerplus.disableBorders()
                self.viewerplus2.disableBorders()

            if self.checkBoxGrid.isChecked():
                self.viewerplus.showGrid()
                self.viewerplus2.showGrid()
            else:
                self.viewerplus.hideGrid()
                self.viewerplus2.hideGrid()

    def disableSplitScreen(self):

        if self.activeviewer is not None:
            if self.activeviewer.tools.tool == "MATCH":
                self.setTool("MOVE")

        self.viewerplus2.hide()

        self.compare_panel.hide()
        self.data_panel.show()
        self.datadock.setWindowTitle("Data table")

        self.comboboxTargetImage.hide()
        self.blobdock.show()

        if self.comparemenu is not None:
            splitScreenAction = self.comparemenu.actions()[0]
            if splitScreenAction is not None:
                splitScreenAction.setText("Enable Split Screen")

        # just in case..
        try:
            self.viewerplus2.viewUpdated[QRectF].connect(self.mapviewer.drawOverlayImage, Qt.UniqueConnection)
        except:
            pass

        # disconnect viewer 2 slots
        self.viewerplus2.viewUpdated[QRectF].disconnect()

        self.btnSplitScreen.setChecked(False)
        self.split_screen_flag = False

        self.activeviewer = self.viewerplus
        self.updatePanels()

        if self.viewerplus.image is not None:
            # when the split screen is disabled the image should be re-set
            self.viewerplus.setImage(self.viewerplus.image)

    def enableSplitScreen(self):

        if self.working_area_widget is not None:
            self.btnSplitScreen.setChecked(False)
            return

        if len(self.project.images) > 1:

            QApplication.setOverrideCursor(Qt.WaitCursor)

            self.viewerplus.viewChanged()

            index = self.comboboxSourceImage.currentIndex()
            if index < 0:
                index = 0

            if index <= len(self.project.images) - 2:
                index_to_set = index
            else:
                index_to_set = index-1

            self.comboboxSourceImage.currentIndexChanged.disconnect()
            self.comboboxTargetImage.currentIndexChanged.disconnect()

            self.comboboxSourceImage.setCurrentIndex(index_to_set)
            self.comboboxTargetImage.setCurrentIndex(index_to_set + 1)

            self.doNotUpdatePanels()
            self.viewerplus.clear()
            self.viewerplus.setProject(self.project)
            self.viewerplus.setImage(self.project.images[index_to_set])
            self.viewerplus2.clear()
            self.viewerplus2.setProject(self.project)
            self.viewerplus2.setImage(self.project.images[index_to_set + 1])
            self.setBlobVisualization()

            self.doUpdatePanels()

            self.comboboxSourceImage.currentIndexChanged.connect(self.sourceImageChanged)
            self.comboboxTargetImage.currentIndexChanged.connect(self.targetImageChanged)

            QApplication.restoreOverrideCursor()

            self.viewerplus2.show()
            self.comboboxTargetImage.show()
            self.viewerplus.viewChanged()

            try:
                self.viewerplus2.viewUpdated[QRectF].connect(self.mapviewer.drawOverlayImage, type=Qt.UniqueConnection)
            except:
                pass

            if self.comparemenu is not None:
                splitScreenAction = self.comparemenu.actions()[0]
                if splitScreenAction is not None:
                    splitScreenAction.setText("Disable Split Screen")

            self.blobdock.hide()

            self.btnSplitScreen.setChecked(True)
            self.split_screen_flag = True

            self.activeviewer = self.viewerplus

            self.compare_panel.show()
            self.data_panel.hide()
            self.datadock.setWindowTitle("Comparison Table")
            self.updatePanels()

    def createMatch(self):
        """
        Create a new match and add it to the correspondences table.
        """

        if self.split_screen_flag is True:
            sel1 = self.viewerplus.selected_blobs
            sel2 = self.viewerplus2.selected_blobs

            # this should not happen at all
            #if len(sel1) > 1 and len(sel2) > 1:
            #    return

            if len(sel1) == 0 and len(sel2) == 0:
                return

            img_source_index = self.comboboxSourceImage.currentIndex()
            img_target_index = self.comboboxTargetImage.currentIndex()

            # if the correspondences table does not exist a new one is created
            corr = self.project.getImagePairCorrespondences(img_source_index, img_target_index)
            if corr is None:
                corr = self.project.createCorrespondencesTable(img_source_index, img_target_index)

            self.project.addCorrespondences(corr, sel1, sel2)

            if self.compare_panel.correspondences == corr:
                self.compare_panel.updateTable(corr)
            else:
                self.compare_panel.setTable(self.project, img_source_index, img_target_index)

            # highlight the correspondences just added and show it by scroll
            if len(sel1) > 0:
                self.showCluster(sel1[0].id, is_source=True, center=False)
            elif len(sel2) > 0:
                self.showCluster(sel2[0].id, is_source=False, center=False)


    @pyqtSlot()
    def showOnViewer(self):

        self.viewerplus.resetSelection()

        selected = self.data_panel.data_table.selectionModel().selectedRows()
        #convert proxyf sortfilter indexes to modelindexes which are the same of the .data_table
        indexes = [self.data_panel.sortfilter.mapToSource(self.data_panel.sortfilter.index(index.row(), 0)) for index in selected]

        for index in indexes:
            row = self.data_panel.data.iloc[index.row()]
            id = row['Id']
            type = row['Type']
            if id < 0:
                print("OOOPS!")
                continue

            if type == "R":

                blob = self.viewerplus.annotations.blobById(id)
                self.viewerplus.addToSelectedList(blob)

                box = blob.bbox
                x = box[1] + box[2] / 2
                y = box[0] + box[3] / 2
                self.viewerplus.centerOn(x, y)

            else:

                point = self.viewerplus.annotations.pointById(id)
                self.viewerplus.addToSelectedPointList(point)

                x = point.coordx
                y = point.coordy
                self.viewerplus.centerOn(x, y)

    @pyqtSlot()
    def showBlobOnTable(self):

        if self.activeviewer is None:
            return
        
        selected = self.activeviewer.selected_blobs

        rows = []
        for blob in selected:
            selected_row = self.data_panel.data.index[(self.data_panel.data["Id"] == blob.id)].to_list()
            if selected_row is not None:
                rows += selected_row

        self.data_panel.blockSignals(True)
        self.data_panel.selectRows(rows)
        self.data_panel.blockSignals(False)

    @pyqtSlot()
    def showPointOnTable(self):

        if self.activeviewer is None:
            return

        selected = self.activeviewer.selected_annpoints

        rows = []
        for point in selected:
            selected_row = self.data_panel.data.index[(self.data_panel.data["Id"] == point.id) & (self.data_panel.data["Type"] == 'P')].to_list()
            if selected_row is not None:
                rows += selected_row

        self.data_panel.blockSignals(True)
        self.data_panel.selectRows(rows)
        self.data_panel.blockSignals(False)

    @pyqtSlot()
    def showConnectionCluster(self):
        indexes = self.compare_panel.data_table.selectionModel().selectedRows()
        if len(indexes) == 0:
            return

        img_source_index = self.comboboxSourceImage.currentIndex()
        img_target_index = self.comboboxTargetImage.currentIndex()
        corr = self.project.getImagePairCorrespondences(img_source_index, img_target_index)
        if corr:
            index = self.compare_panel.sortfilter.mapToSource(indexes[0]);
            row = corr.data.iloc[index.row()]
            blob1id = row['Blob1']
            blob2id = row['Blob2']
            if blob1id >= 0:
                self.showCluster(blob1id, is_source=True, center=True)
            else:
                self.showCluster(blob2id, is_source=False, center=True)


    @pyqtSlot()
    def deleteMatch(self):

        if self.activeviewer is None or self.inactiveviewer is None:
            return

        selected = self.compare_panel.data_table.selectionModel().selectedRows()
        if len(selected) == 0:
            return

        indexes = [self.compare_panel.sortfilter.mapToSource(index).row() for index in selected]

        img_source_index = self.comboboxSourceImage.currentIndex()
        img_target_index = self.comboboxTargetImage.currentIndex()
        corr = self.project.getImagePairCorrespondences(img_source_index, img_target_index)
        if corr:
            corr.deleteCluster(indexes)
            self.project.updateGenets()

            self.viewerplus.resetSelection()
            self.viewerplus2.resetSelection()

            if self.compare_panel.correspondences is not None:
                self.compare_panel.setTable(self.project, img_source_index, img_target_index)
            else:
                self.compare_panel.updateTable(corr)


    @pyqtSlot()
    def showMatch(self):

        if self.activeviewer is None:
            return

        if self.activeviewer.tools.tool != "MATCH":
            return

        selected = self.activeviewer.selected_blobs
        if len(selected) == 0:
            self.inactiveviewer.resetSelection()
            return
        if len(selected) > 1:
            box = QMessageBox()
            box.setText("Huston we have a problem!")
            box.exec()
            return

        blob = selected[0]
        if self.activeviewer == self.viewerplus:
            self.showCluster(blob.id, is_source=True, center=False)   # this blob is a source
        else:
            self.showCluster(blob.id, is_source=False, center=False)  # this blob is a target


    def showCluster(self, blobid, is_source, center):

          corr = self.project.getImagePairCorrespondences(self.comboboxSourceImage.currentIndex(),
                                                        self.comboboxTargetImage.currentIndex())
          if corr:

            sourcecluster, targetcluster, rows = corr.findCluster(blobid, is_source)

            self.viewerplus.resetSelection()

            sourceboxes = []
            for id in sourcecluster:
                blob = self.viewerplus.annotations.blobById(id)
                if blob is None:  # a row naming a region that no longer exists
                    continue
                sourceboxes.append(blob.bbox)
                self.viewerplus.addToSelectedList(blob)

            scale = self.viewerplus.px_to_mm
            if center is True and len(sourceboxes) > 0:
                box = Mask.jointBox(sourceboxes)
                x = box[1] + box[2] / 2
                y = box[0] + box[3] / 2
                self.viewerplus.centerOn(x, y)

            self.viewerplus2.resetSelection()

            targetboxes = []
            for id in targetcluster:
                blob = self.viewerplus2.annotations.blobById(id)
                if blob is None:
                    continue
                targetboxes.append(blob.bbox)
                self.viewerplus2.addToSelectedList(blob)

            scale = self.viewerplus2.px_to_mm
            if center is True and len(targetboxes) > 0:
                box = Mask.jointBox(sourceboxes + targetboxes)
                x = box[1] + box[2] / 2
                y = box[0] + box[3] / 2
                self.viewerplus2.centerOn(x, y)


            self.compare_panel.selectRows(rows)



    @pyqtSlot(str)
    def updateVisibleMatches(self, type):

        if self.activeviewer.tools.tool == "MATCH":

            if type == 'all':
                for b in self.viewerplus.annotations.seg_blobs:
                    self.viewerplus.setBlobVisible(b, True)
                for b in self.viewerplus2.annotations.seg_blobs:
                    self.viewerplus2.setBlobVisible(b, True)
                return

            img_source_index = self.comboboxSourceImage.currentIndex()
            img_target_index = self.comboboxTargetImage.currentIndex()
            correspondences = self.project.getImagePairCorrespondences(img_source_index, img_target_index)
            if correspondences:
                data = correspondences.data
                if type == 'to check':
                    rows = self.compare_panel.rowsToCheck(correspondences)
                    selection = data.iloc[rows]
                else:
                    selection = data.loc[data["Action"] == type]
                sourceblobs = set(selection['Blob1'].tolist())
                targetblobs = set(selection['Blob2'].tolist())
                for b in self.viewerplus.annotations.seg_blobs:
                    self.viewerplus.setBlobVisible(b, b.id in sourceblobs)
                for b in self.viewerplus2.annotations.seg_blobs:
                    self.viewerplus2.setBlobVisible(b, b.id in targetblobs)

    @pyqtSlot(str)
    def updateAreaMode(self, type):
        """
        Update the area values of the current correspondence table.
        If area mode is 'surface area' the surface values are shown in the current correspondences table,
        otherwise the standard area values.
        """

        if self.activeviewer.tools.tool == "MATCH":
            img_source_index = self.comboboxSourceImage.currentIndex()
            img_target_index = self.comboboxTargetImage.currentIndex()
            correspondences = self.project.getImagePairCorrespondences(img_source_index, img_target_index)

            if correspondences:
                if type == "surface area":
                    correspondences.updateAreas(use_surface_area=True)
                else:
                    correspondences.updateAreas(use_surface_area=False)

                self.compare_panel.updateData()


    @pyqtSlot()
    def undo(self):
        if self.activeviewer:
            # checked before the viewer updates the tables
            expected = self.activeviewer.undo_data.peekUndo()
            valid = self.snapshotStillValid(expected, undo=True)
            operation = self.activeviewer.undo()
            self.restoreCorrespondences(operation, undo=True, valid=valid and operation is expected)

    @pyqtSlot()
    def redo(self):
        if self.activeviewer:
            expected = self.activeviewer.undo_data.peekRedo()
            valid = self.snapshotStillValid(expected, undo=False)
            operation = self.activeviewer.redo()
            self.restoreCorrespondences(operation, undo=False, valid=valid and operation is expected)

    def snapshotStillValid(self, operation, undo):
        """
        The tables stored in an undo operation (attachCorrespondencesUndo) are restored only if their matches are
        still the ones the operation left (undo) or found (redo): another step, e.g. in the other viewer, may have
        changed them since. Otherwise the tables as updated by the undo/redo itself are kept.
        """
        if operation is None or 'tables' not in operation:
            return False

        tables = self.project.correspondences or {}
        for key, (table, data_before, data_after) in operation['tables'].items():
            expected = data_after if undo else data_before
            current = tables.get(key)
            if expected is None:
                if current is not None:
                    return False
            elif current is not table:
                return False
            elif set(zip(current.data['Blob1'], current.data['Blob2'])) != \
                    set(zip(expected['Blob1'], expected['Blob2'])):
                return False
        return True

    def snapshotCorrespondences(self, image):
        """
        Copy of the comparison tables of the given map: {key: (table, data)}. See attachCorrespondencesUndo.
        """
        tables = self.project.correspondences or {}
        return {key: (table, table.data.copy()) for key, table in tables.items()
                if table.source is image or table.target is image}

    def attachCorrespondencesUndo(self, operation, before, image):
        """
        Store in an undo operation the comparison tables of the map before and after the operation, so that undo and
        redo restore them (the other operations do not).
        """
        tables = self.project.correspondences or {}
        after = {key: table for key, table in tables.items() if table.source is image or table.target is image}
        states = {}
        for key in set(before) | set(after):
            table = after[key] if key in after else before[key][0]
            data_before = before[key][1] if key in before else None
            data_after = after[key].data.copy() if key in after else None
            states[key] = (table, data_before, data_after)
        operation['tables'] = states

    def restoreCorrespondences(self, operation, undo, valid):

        if operation is None:
            return

        if 'tables' in operation and valid:
            if self.project.correspondences is None:
                self.project.correspondences = {}
            for key, (table, data_before, data_after) in operation['tables'].items():
                data = data_before if undo else data_after
                if data is None:
                    # the table did not exist before the operation
                    if self.project.correspondences.get(key) is table:
                        del self.project.correspondences[key]
                else:
                    table.data = data.copy()
                    self.project.correspondences[key] = table
                    table.checkTable()
                    table.refresh()
            self.project.updateGenets()
            if self.split_screen_flag and self.compare_panel.isVisible():
                self.compare_panel.setTable(self.project, self.comboboxSourceImage.currentIndex(),
                                            self.comboboxTargetImage.currentIndex())

        if self.carryover_review is not None:
            if undo and operation.get('carryover', False):
                # the carried-over regions are gone
                self.closeCarryOverReview()
            else:
                self.carryover_review.refresh()

    @pyqtSlot()
    def setActiveViewer(self):

        viewer = self.sender()

        if self.activeviewer != viewer:

            self.activeviewer = viewer

            if self.activeviewer is not self.viewerplus:
                self.inactiveviewer = self.viewerplus
            else:
                self.inactiveviewer = self.viewerplus2

            self.inactiveviewer.resetTools()

            # update panels accordingly
            #self.updatePanels()
            self.updateMapViewer()
            self.updateTransectWidget()

    def updateImageSelectionMenu(self):

        # disconnect so that only the combobox are updated
        self.comboboxSourceImage.currentIndexChanged.disconnect()
        self.comboboxTargetImage.currentIndexChanged.disconnect()

        index1 = self.comboboxSourceImage.currentIndex()
        index2 = self.comboboxTargetImage.currentIndex()

        if index1 < 1:
            index1 = 0

        n = len(self.project.images) - 1
        if index1 > n:
            index1 = n

        if index2 < 1:
            index2 = 0

        if index2 > n:
            index2 = n

        # update the image names
        self.comboboxSourceImage.clear()
        self.comboboxTargetImage.clear()
        for image in self.project.images:
            self.comboboxSourceImage.addItem(image.name)
            self.comboboxTargetImage.addItem(image.name)

        self.comboboxSourceImage.setCurrentIndex(index1)
        self.comboboxTargetImage.setCurrentIndex(index2)

        # re-connect
        self.comboboxSourceImage.currentIndexChanged.connect(self.sourceImageChanged)
        self.comboboxTargetImage.currentIndexChanged.connect(self.targetImageChanged)

    def updateComboboxSourceImage(self, index):
        """
        Update the combobox without changing the source image.
        """
        self.comboboxSourceImage.disconnect()
        self.comboboxSourceImage.setCurrentIndex(index)
        self.comboboxSourceImage.currentIndexChanged.connect(self.sourceImageChanged)

    def updateComboboxTargetImage(self, index):
        """
        Update the combobox without changing the target image.
        """
        self.comboboxTargetImage.disconnect()
        self.comboboxTargetImage.setCurrentIndex(index)
        self.comboboxTargetImage.currentIndexChanged.connect(self.targetImageChanged)

    def storeCurrentViewsParameters(self):
        """
        Store the current view parameters (both left and right views).
        """
        posx1 = self.viewerplus.horizontalScrollBar().value()
        posy1 = self.viewerplus.verticalScrollBar().value()
        zoom1 = self.viewerplus.zoom_factor / self.viewerplus.px_to_mm
        posx2 = self.viewerplus2.horizontalScrollBar().value()
        posy2 = self.viewerplus2.verticalScrollBar().value()
        zoom2 = self.viewerplus2.zoom_factor / self.viewerplus2.px_to_mm

        self.views_parameters = []
        self.views_parameters.append((posx1, posy1, zoom1))
        self.views_parameters.append((posx2, posy2, zoom2))

        print(self.views_parameters)

    def resetViewsParameters(self):
        """
        Re-assign the previously stored view parameters.
        """

        view1 = self.views_parameters[0]
        self.viewerplus.setViewParameters(view1[0], view1[1], view1[2])
        view2 = self.views_parameters[1]
        self.viewerplus2.setViewParameters(view2[0], view2[1], view2[2])

    @pyqtSlot(int)
    def sourceImageChanged(self, index1):

        N = len(self.project.images)
        if index1 == -1 or index1 >= N:
            return

        # store view parameters
        self.storeCurrentViewsParameters()

        self.viewerplus.viewHasChanged.disconnect(self.viewerplus2.setViewParameters)
        self.viewerplus2.viewHasChanged.disconnect(self.viewerplus.setViewParameters)

        image = self.project.images[index1]
        self.viewerplus.clear()

        # target and source image cannot be the same !!
        index2 = self.comboboxTargetImage.currentIndex()
        if index1 == index2:
            index2 = (index1 + 1) % N

            self.doNotUpdatePanels()
            self.viewerplus2.clear()
            self.viewerplus2.setProject(self.project)
            self.viewerplus2.setImage(self.project.images[index2])
            self.doUpdatePanels()

            self.updateComboboxTargetImage(index2)

        self.viewerplus.setProject(self.project)
        self.viewerplus.setImage(image)
        self.setBlobVisualization()
        self.updatePanels()
        if self.compare_panel.isVisible():
            self.compare_panel.setTable(self.project, index1, index2)

        # set the view parameters as the stored one before the image change
        self.resetViewsParameters()

        self.viewerplus.viewHasChanged[float, float, float].connect(self.viewerplus2.setViewParameters, type=Qt.UniqueConnection)
        self.viewerplus2.viewHasChanged[float, float, float].connect(self.viewerplus.setViewParameters, type=Qt.UniqueConnection)


    @pyqtSlot(int)
    def targetImageChanged(self, index2):

        N = len(self.project.images)
        if index2 == -1 or index2 >= N:
            return

        # store view parameters
        self.storeCurrentViewsParameters()

        self.viewerplus.viewHasChanged.disconnect(self.viewerplus2.setViewParameters)
        self.viewerplus2.viewHasChanged.disconnect(self.viewerplus.setViewParameters)

        self.viewerplus2.clear()
        self.btnGrid.setChecked(False)

        # target and source image cannot be the same !!
        index1 = self.comboboxSourceImage.currentIndex()
        if index1 == index2:
            index1 = (index2 - 1) % N

            self.doNotUpdatePanels()
            self.viewerplus.clear()
            self.viewerplus.setProject(self.project)
            self.viewerplus.setImage(self.project.images[index1])
            self.doUpdatePanels()

            self.updateComboboxSourceImage(index1)

        self.viewerplus2.setProject(self.project)
        self.viewerplus2.setImage(self.project.images[index2])
        self.setBlobVisualization()
        self.updatePanels()
        if self.compare_panel.isVisible():
            self.compare_panel.setTable(self.project, index1, index2)

        # set the view parameters as the stored one before the image change
        self.resetViewsParameters()

        self.viewerplus.viewHasChanged[float, float, float].connect(self.viewerplus2.setViewParameters, type=Qt.UniqueConnection)
        self.viewerplus2.viewHasChanged[float, float, float].connect(self.viewerplus.setViewParameters, type=Qt.UniqueConnection)

    @pyqtSlot()
    def sliderTransparencyChanged(self):
        #TODO should be (self, value) as the signal is supposed to send a value!
        value = self.sender().value()
        # update transparency value
        str1 = "Transparency {}%".format(value)
        self.lblSlider.setText(str1)
        self.viewerplus.applyTransparency(value)

        if self.viewerplus2.isVisible():
            self.viewerplus2.applyTransparency(value)


    @pyqtSlot()
    def updateViewInfo(self):


        topleft = self.viewerplus.mapToScene(QPoint(0, 0))
        bottomright = self.viewerplus.mapToScene(self.viewerplus.viewport().rect().bottomRight())
        (left, top) = self.viewerplus.clampCoords(topleft.x(), topleft.y())
        (right, bottom) = self.viewerplus.clampCoords(bottomright.x(), bottomright.y())
        zf = self.viewerplus.zoom_factor * 100.0
        zoom = "{:6.0f}%".format(zf)
        self.labelZoomInfo.setText(zoom)


        self.map_top = top
        self.map_left = left
        self.map_bottom = bottom
        self.map_right = right

    @pyqtSlot(float, float)
    def updateMousePos(self, x, y):
        zf = self.viewerplus.zoom_factor * 100.0
        zoom = "{:6.0f}%".format(zf)
        left = "{:5d}".format(int(round(x)))
        top = "{:5d}".format(int(round(y)))

        self.labelZoomInfo.setText(zoom)
        self.labelMouseLeftInfo.setText(left)
        self.labelMouseTopInfo.setText(top)


    def resetAll(self):

        if self.gridWidget is not None:
            self.gridWidget.close()
            self.gridWidget = None

        self.closeCarryOverReview()
        self.carryover_reasons = {}
        self.closeGeoreferenceMap()
        self.closeTransectWidget()

        self.viewerplus.clear()
        self.viewerplus2.clear()
        self.mapviewer.clear()
        self.viewerplus.resetTools()
        self.viewerplus2.resetTools()
        self.resetToolbar()

        self.viewerplus.hideScalebar()

        # RE-INITIALIZATION

        self.help_widget = None
        self.mapWidget = None
        self.working_area_widget = None
        self.region_attributes_widget = None
        self.classifierWidget = None
        self.newDatasetWidget = None
        self.trainYourNetworkWidget = None
        self.datasetManagerWidget = None
        self.trainResultsWidget = None
        self.progress_bar = None
        self.classifier_name = None
        self.network_name = None
        self.dataset_train_info = None
        self.project = Project()
        self.project.loadDictionary(os.path.join(self.taglab_dir, self.default_dictionary))
        self.last_image_loaded = None
        self.activeviewer = None
        self.contextMenuPosition = None
        self.data_panel.clear()
        self.compare_panel.clear()
        self.comboboxSourceImage.clear()
        self.comboboxTargetImage.clear()
        self.resetPanelInfo()
        self.disableSplitScreen()
        self.layers_widget.setProject(self.project)

        # connect project with the panels
        self.connectProject()

    def resetToolbar(self):

        self.btnMove.setChecked(False)
        self.btnPoint.setChecked(False)
        self.btnAssign.setChecked(False)
        self.btnEditBorder.setChecked(False)
        self.btnCut.setChecked(False)
        self.btnMoveRegion.setChecked(False)
        self.btnFreehand.setChecked(False)
        self.btnWatershed.setChecked(False)
        self.btnBricksSegmentation.setChecked(False)
        self.btnRows.setChecked(False)
        self.btnRuler.setChecked(False)
        self.btnChainRuler.setChecked(False)
        self.btnTransect.setChecked(False)
        self.btnCreateCrack.setChecked(False)
        self.btnFourClicks.setChecked(False)
        self.btnRitm.setChecked(False)
        self.btnSam.setChecked(False)
        self.btnSamInteractive.setChecked(False)
        self.btnCreateGrid.setChecked(False)
        self.btnGrid.setChecked(False)
        self.btnMatch.setChecked(False)
        self.btnAutoClassification.setChecked(False)
        if self.scale_widget is not None:
            self.scale_widget.close()
            self.scale_widget = None

    @pyqtSlot()
    def resetSam(self):
        self.setTool("MOVE")

    def setTool(self, tool):
        tools = {
            "MOVE"         : ["Pan"          , self.btnMove],
            "PLACEANNPOINT": ["Place Annotation Point", self.btnPoint],
            "CREATECRACK"  : ["Crack"        , self.btnCreateCrack],
            "ASSIGN"       : ["Assign"       , self.btnAssign],
            "EDITBORDER"   : ["Edit Border"  , self.btnEditBorder],
            "CUT"          : ["Cut"          , self.btnCut],
            "MOVEREGION"   : ["Move Region"  , self.btnMoveRegion],
            "FREEHAND"     : ["Freehand"     , self.btnFreehand],
            "WATERSHED"    : ["Watershed"    , self.btnWatershed],
            # "BRICKS"       : ["Bricks",        self.btnBricksSegmentation],
            "ROWS"         : ["Rows"         , self.btnRows],
            "RULER"        : ["Ruler"        , self.btnRuler],
            "CHAINRULER"   : ["Chain Ruler"  , self.btnChainRuler],
            "TRANSECT"     : ["Transect"     , self.btnTransect],
            "FOURCLICKS"   : ["4-click"      , self.btnFourClicks],
            "MATCH"        : ["Match"        , self.btnMatch],
            "RITM"         : ["Ritm"         , self.btnRitm],
            "SAM"            : ["Sam", self.btnSam],
            "SAMINTERACTIVE" : ["Saminteractive", self.btnSamInteractive]
            # "SAM_NEW"    : ["Sam New", self.btnSam_new],
        }
        newtool = tools[tool]
        if tool != "MOVEREGION":
            self.freeRitmRefit()
        self.resetToolbar()
        self.viewerplus.setTool(tool)
        self.viewerplus2.setTool(tool)
        newtool[1].setChecked(True)
        logfile.info("[TOOL][" + tool + "] Tool activated")
        self.comboboxSourceImage.setEnabled(True)
        self.comboboxTargetImage.setEnabled(True)

        if tool == "MATCH":

            if self.split_screen_flag == False:
                self.enableSplitScreen()

            self.labelsdock.hide()
            self.datadock.show()
        else:
            self.labelsdock.show()

    @pyqtSlot()
    def move(self):
        """
        Activate the tool "move".
        """
        self.setTool("MOVE")


    @pyqtSlot()
    def createCrack(self):
        """
        Activate the tool "Create Crack".
        """
        self.setTool("CREATECRACK")


    @pyqtSlot()
    def assign(self):
        """
        Activate the tool "Assign" to assign a class to an existing blob.
        """
        self.setTool("ASSIGN")

    @pyqtSlot()
    def editBorder(self):
        """
        Activate the tool "EDITBORDER" for pixel-level editing operations.
        NOTE: it works one blob at a time (!)
        """
        self.setTool("EDITBORDER")

    @pyqtSlot()
    def cut(self):
        """
        CUT
        """
        self.setTool("CUT")

    @pyqtSlot()
    def moveRegion(self):
        """
        Activate the "Move Region" tool: SHIFT + drag or the arrow keys move the selected regions, , and . turn them,
        SHIFT + click / SHIFT + right click add positive / negative points correcting the outline of the selected
        region; SPACE confirms the points or, without points, re-fits the outlines to the image.
        """
        self.setTool("MOVEREGION")

    @pyqtSlot()
    def freehandSegmentation(self):
        """
        Activate the tool "FREEHAND" for manual segmentation.
        """
        self.setTool("FREEHAND")

    @pyqtSlot()
    def watershedSegmentation(self):
        """
        Activate the tool "Brush" for large area segmentation.
        """
        self.setTool("WATERSHED")

    @pyqtSlot()
    def bricksSegmentation(self):
        """
        Activate the tool to segment single bricks element.
        """
        self.setTool("BRICKS")

    @pyqtSlot()
    def rows(self):
        """
        Activate the "rows" tool.
        """
        self.setTool("ROWS")

    @pyqtSlot()
    def ruler(self):
        """
        Activate the "ruler" tool. The tool allows to measure the distance between two points or between two blob centroids.
        """
        self.setTool("RULER")
        if self.scale_widget is None:
            self.scale_widget = QtScaleWidget(parent=self)
            self.scale_widget.setWindowModality(Qt.NonModal)
            self.scale_widget.setScale(self.activeviewer.image.pixelSize())
            self.scale_widget.show()

            ruler_tool = self.activeviewer.tools.tools["RULER"]
            genutils.disconnectSignal(ruler_tool, "measuretaken", ruler_tool.measuretaken)
            ruler_tool.measuretaken[float].connect(self.scale_widget.setMeasure)

            self.scale_widget.newscale[float].connect(self.updateMapScale)
            self.scale_widget.btnOk.clicked.connect(self.closeScaleWidget)
            self.scale_widget.closewidget.connect(self.closeScaleWidget)
        else:
            self.scale_widget.setScale(self.activeviewer.image.pixelSize())
            self.scale_widget.show()

    @pyqtSlot()
    def closeScaleWidget(self):
        self.scale_widget.close()
        self.scale_widget = None
        self.setTool("MOVE")

    @pyqtSlot()
    def chainRuler(self):
        """
        The Ruler (source/tools/ChainRuler.py): SHIFT + click adds a point, each segment shows its length and the last
        point the total; with a DEM also the distance over the surface and the height change.
        """
        self.setTool("CHAINRULER")

    @pyqtSlot()
    def transectTool(self):
        """
        The Rugosity transect tool (source/tools/Transect.py): SHIFT + click the start and the end of a line. The
        Rugosity Transects window opens with it.
        """
        self.setTool("TRANSECT")
        self.openTransectWidget()

    @pyqtSlot()
    def openRugosityTransects(self):
        """DEM > Rugosity Transects...: the window and the tool to draw the lines."""
        if len(self.project.images) == 0:
            box = QMessageBox()
            box.setText("Add a map to the project first (Project > Add New Map).")
            box.exec()
            return
        self.transectTool()

    def openTransectWidget(self):
        if self.transect_widget is not None:
            self.transect_widget.raise_()
            self.transect_widget.activateWindow()
            self.updateTransectWidget()
            return
        self.transect_widget = QtTransectWidget(self.project, self.taglab_dir, parent=self)
        self.transect_widget.closed.connect(self.transectWidgetClosed)
        self.transect_widget.selectionChanged[str].connect(self.transectSelected)
        self.transect_widget.transectsChanged.connect(self.transectsEdited)
        self.updateTransectWidget()
        self.transect_widget.show()

    @pyqtSlot()
    def transectWidgetClosed(self):
        self.transect_widget = None

    def closeTransectWidget(self):
        if self.transect_widget is not None:
            widget = self.transect_widget
            self.transect_widget = None
            widget.close()

    def updateTransectWidget(self):
        """The Rugosity Transects window shows the lines of the map in the active viewer."""
        if self.transect_widget is None:
            return
        image = self.activeviewer.image if self.activeviewer is not None else None
        self.transect_widget.setMap(image)

    @pyqtSlot(str)
    def transectAdded(self, name):
        """A line was drawn with the Rugosity transect tool: show it in the window."""
        if self.transect_widget is None:
            self.openTransectWidget()
        else:
            self.updateTransectWidget()
        self.transect_widget.refresh(select=name)

    @pyqtSlot(str)
    def transectSelected(self, name):
        if self.transect_widget is None:
            return
        for viewer in (self.viewerplus, self.viewerplus2):
            if viewer.image is not None and viewer.image is self.transect_widget.image:
                viewer.tools.tools["TRANSECT"].setSelected(name if name else None)

    @pyqtSlot()
    def transectsEdited(self):
        """A line was renamed, deleted or got another number of points: draw the lines again."""
        for viewer in (self.viewerplus, self.viewerplus2):
            viewer.tools.tools["TRANSECT"].redraw()

    @pyqtSlot()
    def exportRugosityTransects(self):
        """DEM > Export Rugosity Transects (CSV): the lines of every map, two files."""
        if self.project is None or len(self.project.images) == 0:
            return
        if not any(Transects.transectsOf(img) for img in self.project.images):
            box = QMessageBox(self)
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("No rugosity transects yet: draw them with DEM > Rugosity Transects...")
            box.exec()
            return
        folder = os.path.dirname(self.project.filename) if self.project.filename else self.taglab_dir
        filename, _ = QFileDialog.getSaveFileName(self, "Export Rugosity Transects",
                                                  os.path.join(folder, "rugosity_transects.csv"), "CSV (*.csv)")
        if not filename:
            return
        if not filename.lower().endswith(".csv"):
            filename += ".csv"
        exportTransects(self, filename, list(self.project.images), self.taglab_dir)

    @pyqtSlot()
    def fourClicks(self):
        """
        Activate the "Deep Extreme" tool. The segmentation is performed by selecting four points at the
        extreme of the corals and confirm the points by pressing SPACE.
        """
        self.setTool("FOURCLICKS")

    @pyqtSlot()
    def placeAnnPoint(self):

        self.setTool("PLACEANNPOINT")

    @pyqtSlot()
    def sam(self):
        """
        Activate the "Segmeent Everything" tool.
        """
        self.setTool("SAM")

    @pyqtSlot()
    def saminteractive(self):
        """
        Activate the "Segmeent Everything" tool.
        """
        self.setTool("SAMINTERACTIVE")

    @pyqtSlot()
    def ritm(self):
        """
        Activate the "Interactive click-based segmentation" tool.
        The segmentation is performed by adding positive or negative clicks.
        """
        self.setTool("RITM")

    @pyqtSlot()
    def matchTool(self):
        """
        Activate the "Match" tool
        """
        if len(self.project.images) < 2:
            box = QMessageBox()
            box.setText("This project has only a single map.")
            box.exec()
            self.move()
            return

        if self.split_screen_flag is False:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("Please, enable Split Screen and select the source and the target image (!)")
            msgBox.exec()
            self.move()
            return

        if self.btnMatch.isChecked() is False:
            self.setTool("MOVE")
        else:
            self.setTool("MATCH")
            img_source_index = self.comboboxSourceImage.currentIndex()
            img_target_index = self.comboboxTargetImage.currentIndex()
            self.compare_panel.setTable(self.project, img_source_index, img_target_index)

    @pyqtSlot()
    def noteChanged(self):

        if len(self.activeviewer.selected_blobs) > 0:
            for blob in self.activeviewer.selected_blobs:
                blob.note = self.editNote.toPlainText()
    #
    @pyqtSlot()
    def updatePanelInfoSelected(self):

        selected = self.data_panel.data_table.selectionModel().selectedRows()
        indexes = [self.data_panel.sortfilter.mapToSource(self.data_panel.sortfilter.index(index.row(), 0)) for index in selected]
        if len(indexes) == 0:
            self.resetPanelInfo()
            return

        index = indexes[0]
        row = self.data_panel.data.iloc[index.row()]
        id = row['Id']
        type = row['Type']
        if id < 0:
            print("OOOPS!")
            return

        if type == 'R':
            blob = self.viewerplus.annotations.blobById(id)
            self.updatePanelInfo(blob)
        else:
            point = self.viewerplus.annotations.pointById(id)
            self.updatePanelInfo(point)

    @pyqtSlot(Image)
    def setActiveImage(self, img):
        self.groupbox_blobpanel.setActiveImage(img, self.project)


    @pyqtSlot(Image, object, object)
    def updatePanelInfoAfterBlobChange(self, img, oldblob, newblob):
        if img == self.activeviewer.image:
            self.updatePanelInfo(newblob)
        else:
            self.resetPanelInfo()

    @pyqtSlot(Image, str, object)
    def updatePanelInfoAfterClassChange(self, img, class_name, blob_or_point):
        if img == self.activeviewer.image:
            self.updatePanelInfo(blob_or_point)
        else:
            self.resetPanelInfo()

    @pyqtSlot(Image, object)
    def updatePanelInfoAfterAddOperation(self, img, blob_or_point):
        if img == self.activeviewer.image:
            self.updatePanelInfo(blob_or_point)
        else:
            self.resetPanelInfo()

    def updatePanelInfo(self, blob_or_point):
        scale_factor = self.activeviewer.image.pixelSize()
        self.groupbox_blobpanel.update(blob_or_point, scale_factor)
        self.blob_with_info_displayed = blob_or_point

    @pyqtSlot()
    def resetPanelInfo(self):
        self.groupbox_blobpanel.clear()
        self.blob_with_info_displayed = None

    def deleteSelectedBlobs(self):
        # the colony under review in the carry-over review panel: removed through the panel (it moves to the next one
        # and Undo also restores the comparison table)
        review = self.carryover_review
        if review is not None and review.isVisible() and self.activeviewer is self.viewerplus2:
            blob = review.currentBlob()
            if blob is not None and self.viewerplus2.image is review.target_image and \
                    self.viewerplus2.selected_blobs == [blob]:
                review.removeCurrent()
                return

        if self.viewerplus.tools.tool == 'MATCH':
            self.deleteMatch()
        #disable delete blobs while creating new ones
        elif self.viewerplus.tools.tool == 'RITM' and self.viewerplus.tools.tools['RITM'].work_area_bbox[2] > 0:
            return False
        else:
            self.activeviewer.tools.edit_points.reset()
            self.activeviewer.deleteSelectedBlobs()
            logfile.info("[OP-DELETE] Selected blobs has been DELETED")

    #SELECTION
    def selectAll(self):
        """
        Select all blobs in the active viewer.
        """
        view = self.activeviewer
        if view is None:
            return
        view.selectAllBlobs()
        logfile.info("[OP-SELECT] All blobs have been selected.")

    def selectNone(self):
        """
        Deselect all blobs in the active viewer.
        """
        view = self.activeviewer
        if view is None:
            return
        view.selectNoneBlobs()
        logfile.info("[OP-SELECT] All blobs have been deselected.")

    def selectInvert(self):
        """
        Invert the selection of blobs in the active viewer.
        """
        view = self.activeviewer
        if view is None:
            return
        view.selectInverseBlobs()
        logfile.info("[OP-SELECT] Selection has been inverted.")

    def selectByClass(self):
        """
        Select blobs by class.
        """
        view = self.activeviewer
        if view is None:
            return
        label_name = self.labels_widget.getActiveLabelName()
        if label_name is None:
            return
        view.selectNoneBlobs() # first deselect all
        view.selectByClass(label_name)
        logfile.info("[OP-SELECT] Blobs of class '" + label_name + "' have been selected.")

    def selectByWorkingArea(self):
        """
        Select blobs by working area.
        """
        view = self.activeviewer
        if view is None:
            return
        wa = self.project.working_area
        if wa is None:
            return
        view.selectByWorkingArea(wa)
        logfile.info("[OP-SELECT] Blobs in the working area have been selected.")

    def selectByProperties(self):
        """
        Select blobs by properties.
        """
        view = self.activeviewer
        if view is None:
            return
        if self.project is None or len(self.project.images) == 0:
            return
        
        if not hasattr(self, "selectByProperties_widget"):  # in this way there is only one instance of the widget, that preserve the last values used
            self.selectByProperties_widget = QtSelectByPropertiesWidget(view, parent=self)
        self.selectByProperties_widget.setWindowModality(Qt.NonModal)
        self.selectByProperties_widget.show()
        logfile.info("[OP-SELECT] Blobs have been selected by properties.")

    #OPERATIONS

    def assignOperation(self):
        view = self.activeviewer
        if view is None:
            return
        for blob in view.selected_blobs:
            view.setBlobClass(blob, self.labels_widget.getActiveLabelName())
        for annpoint in view.selected_annpoints:
            view.setAnnPointClass(annpoint, self.labels_widget.getActiveLabelName())

        view.saveUndo()
        view.resetSelection()


    def union(self):
        """
        blob A = blob A U blob B
        """
        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) > 1:

            message = "[OP-MERGE] MERGE OVERLAPPED LABELS operation begins.. (number of selected blobs: " + str(len(view.selected_blobs)) + ")"
            logfile.info(message)

            ref_dict = view.selected_blobs[0].data.copy()
            flag_different_attributes = False
            for blob in view.selected_blobs:
                if blob.data != ref_dict:
                    flag_different_attributes = True

            if flag_different_attributes:
                msgBox = QMessageBox()
                msgBox.setWindowTitle(self.TAGLAB_VERSION)
                msgBox.setText("The regions you are merging have different custom attributes. The resulting region will have empty fields.")
                msgBox.exec()
                ref_dict = {}

            #union returns a NEW blob
            union_blob = view.annotations.union(view.selected_blobs)

            if union_blob is None:
                logfile.info("[OP-MERGE] INVALID MERGE OVERLAPPED LABELS -> blobs are separated.")
            else:

                merged = list(view.selected_blobs)
                for blob in merged:
                    view.removeBlob(blob)
                    self.logBlobInfo(blob, "[OP-MERGE][BLOB-REMOVED]")

                union_blob.data = ref_dict
                view.addBlob(union_blob, selected=True)

                # the merged region takes over the matches of the regions (after removeBlob, which keeps them for undo)
                view.project.updateCorrespondences("REPLACE", view.image, [union_blob], merged, "")
                view.saveUndo()

                self.logBlobInfo(union_blob, "[OP-MERGE][BLOB-CREATED]")

            logfile.info("[OP-MERGE] MERGE OVERLAPPED LABELS operation ends.")

        else:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("You need to select at least <em>two</em> blobs for MERGE OVERLAPPED LABELS operation.")
            msgBox.exec()


    def subtract(self):
        """
        blob A = blob A / blob B
        """
        view = self.activeviewer
        if view is None:
            return


        if len(view.selected_blobs) == 2:

            message = "[OP-SUBTRACT] SUBTRACT LABELS operation begins.. (number of selected blobs: " + str(len(view.selected_blobs)) + ")"
            logfile.info(message)

            selectedA = view.selected_blobs[0]
            selectedB = view.selected_blobs[1]

            #blobA and will be modified, make a copy!
            blobA = selectedA.copy()

            flag_intersection = view.annotations.subtract(blobA, selectedB)

            if flag_intersection:

                self.logBlobInfo(selectedA, "[OP-SUBTRACT][BLOB-SELECTED]")
                self.logBlobInfo(blobA, "[OP-SUBTRACT][BLOB-EDITED]")
                self.logBlobInfo(selectedB, "[OP-SUBTRACT][BLOB-REMOVED]")

                view.removeBlob(selectedA)
                view.removeBlob(selectedB)
                view.addBlob(blobA, selected=True)

                # A keeps its id and its matches (with the new area), B's matches are removed (removeBlob keeps them
                # for undo)
                view.project.updateCorrespondences("REMOVE", view.image, None, selectedB, "")
                view.project.updateCorrespondences("UPDATE", view.image, [blobA], selectedA, "")

                view.saveUndo()

            logfile.info("[OP-SUBTRACT] SUBTRACT LABELS operation ends.")

        else:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("You need to select <em>two</em> blobs for SUBTRACT operation.")
            msgBox.exec()

    def divide(self):
        """
        Separe intersecting blob
        """
        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) == 2:

            message = "[OP-DIVIDE] DIVIDE LABELS operation begins.. (number of selected blobs: " + str(len(view.selected_blobs)) + ")"
            logfile.info(message)

            selectedA = view.selected_blobs[0]
            selectedB = view.selected_blobs[1]

            #blobA and blobB and will be modified, make a copy!
            blobA = selectedA.copy()
            blobB = selectedB.copy()

            intersects = view.annotations.subtract(blobB, blobA)

            if not intersects: #this means one blob B is inside blob A
                intersects = view.annotations.subtract(blobA, blobB)

            if intersects:
                self.logBlobInfo(selectedA, "[OP-DIVIDE][BLOB-SELECTED]")
                self.logBlobInfo(blobA, "[OP-DIVIDE][BLOB-EDITED]")
                self.logBlobInfo(selectedB, "[OP-DIVIDE][BLOB-SELECTED]")
                self.logBlobInfo(blobB, "[OP-DIVIDE][BLOB-EDITED]")

                view.updateBlob(selectedA, blobA, selected=False)
                view.updateBlob(selectedB, blobB, selected=False)
                view.saveUndo()

            logfile.info("[OP-DIVIDE] DIVIDE LABELS operation ends.")

        else:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("You need to select <em>two</em> regions for DIVIDE operation.")
            msgBox.exec()

    def createNegative(self):
        """
        create a negative region form selected blobs
        """
        view = self.activeviewer
        wa = self.project.working_area

        if view is None:
            return
        if wa is None:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("You need to set up a working are before using this feature.")
            msgBox.exec()
            return

        message = "[OP-CREATE] CREATE NEGATIVE REGIONS BEGIN operation begins "
        logfile.info(message)

        created_blobs = view.annotations.createNegative(view.selected_blobs,wa)

        if created_blobs:
            view.resetSelection()
            for blob in created_blobs:
                self.logBlobInfo(blob, "[OP-CREATENEGATIVE][BLOB-ADDED]")
                view.addBlob(blob, selected=True)
            view.saveUndo()

    def computeGeometricInfo(self):
        """
        Compute geometric information of the selected blobs.
        """
        view = self.activeviewer
        #wa = self.project.working_area

        if view is None:
            return
        
        if len(view.selected_blobs) == 0:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("You need to select at least one region for this operation.")
            msgBox.exec()
            return

        geometricInfo_widget = QtGeometricInfoWidget(view, parent = self)
        geometricInfo_widget.setWindowModality(Qt.NonModal)
        geometricInfo_widget.show()

    def rowAnalysis(self):
        """
        Open the Course Analysis widget.
        """
        view = self.activeviewer

        if view is None:
            return
        
        if len(view.selected_blobs) == 0:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("You need to select at least one region for this operation.")
            msgBox.exec()
            return

        rowAnalysis_widget = QtCourseAnalysis(view, parent = self)
        rowAnalysis_widget.setWindowModality(Qt.NonModal)
        rowAnalysis_widget.show()

    def dilate(self):
        """
        Dilate the selected blobs.
        """
        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) > 0:

            blobs = view.selected_blobs
            for blob in blobs:
                blob_dilated = blob.copy()
                blob_dilated.dilate(size=3)
                view.updateBlob(blob, blob_dilated, selected=True)

            view.saveUndo()

    def erode(self):
        """
        Erode the selected blobs.
        """
        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) > 0:

            blobs = view.selected_blobs
            for blob in blobs:
                blob_eroded = blob.copy()
                blob_eroded.erode(size=3)
                view.updateBlob(blob, blob_eroded, selected=True)

            view.saveUndo()

    def attachBoundaries(self):
        """
        Two adjacent blobs are dilated and then divided.
        """
        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) == 2:

            selectedA = view.selected_blobs[0]
            selectedB = view.selected_blobs[1]

            #blobA and blobB and will be modified, make a copy!
            blobA = selectedA.copy()
            blobB = selectedB.copy()

            blobA.dilate(size=4)
            blobB.dilate(size=4)

            intersects = view.annotations.subtract(blobA, blobB)

            self.logBlobInfo(selectedA, "[OP-DIVIDE][BLOB-SELECTED]")
            self.logBlobInfo(blobA, "[OP-DIVIDE][BLOB-EDITED]")
            self.logBlobInfo(selectedB, "[OP-DIVIDE][BLOB-SELECTED]")
            self.logBlobInfo(blobB, "[OP-DIVIDE][BLOB-EDITED]")

            view.updateBlob(selectedA, blobA, selected=False)
            view.updateBlob(selectedB, blobB, selected=False)
            view.saveUndo()

        else:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("You need to select <em>two</em> regions for this operation.")
            msgBox.exec()


    def attachBoundaries2(self):
        """
        Two adjacent blobs are dilated and then divided. Note that only the close part is dilated.
        """
        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) == 2:

            selectedA = view.selected_blobs[0]
            selectedB = view.selected_blobs[1]

            #blobA and blobB and will be modified, make a copy!
            blobA = selectedA.copy()
            blobB = selectedB.copy()
            blobAs = selectedA.copy()
            blobAb = selectedA.copy()
            blobBs = selectedB.copy()
            blobBb = selectedB.copy()

            blobAb.dilate(size=9)
            blobBb.dilate(size=9)
            blobAs.dilate(size=5)
            blobBs.dilate(size=5)

            # A = A U (B intersect C)
            view.annotations.addingIntersection(blobA, blobAs, blobBb)
            view.annotations.addingIntersection(blobB, blobBs, blobAb)

            intersects = view.annotations.subtract(blobB, blobA)
            if not intersects: #this means one blob B is inside blob A
                intersects = view.annotations.subtract(blobA, blobB)

            self.logBlobInfo(selectedA, "[OP-DIVIDE][BLOB-SELECTED]")
            self.logBlobInfo(blobAs, "[OP-DIVIDE][BLOB-EDITED]")
            self.logBlobInfo(selectedB, "[OP-DIVIDE][BLOB-SELECTED]")
            self.logBlobInfo(blobBs, "[OP-DIVIDE][BLOB-EDITED]")

            view.updateBlob(selectedA, blobA, selected=False)
            view.updateBlob(selectedB, blobB, selected=False)
            view.saveUndo()

        else:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("You need to select <em>two</em> regions for this operation.")
            msgBox.exec()


    def refineBorderDilate(self):

        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) == 1:
            selected = view.selected_blobs[0]
            if view.refine_original_blob is None or view.refine_original_blob.id != selected.id:
                view.refine_grow = 0
                view.refine_original_mask = None

        logfile.info("[OP-REFINE-BORDER-DILATE] DILATE-BORDER operation begins..")

        view.refine_grow += 2
        self.refineBorder()

        logfile.info("[OP-REFINE-BORDER-DILATE] DILATE-BORDER operation ends.")


    def refineBorderErode(self):

        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) == 1:
            selected = view.selected_blobs[0]
            if view.refine_original_blob is None or view.refine_original_blob.id != selected.id:
                view.refine_grow = 0
                view.refine_original_mask = None

        logfile.info("[OP-REFINE-BORDER-ERODE] ERODE-BORDER operation begins..")

        view.refine_grow -= 2
        self.refineBorder()

        logfile.info("[OP-REFINE-BORDER-ERODE] ERODE-BORDER operation ends.")

    def refineBorderAll(self):

        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                self.activeviewer.resetSelection()

                if len(self.activeviewer.image.annotations.seg_blobs) > 0:

                    self.activeviewer.selectAllBlobs()
                    self.refineBorder()


    def refineBorderOperation(self):

        view = self.activeviewer
        if view is None:
            return

        if len(view.selected_blobs) == 1:
            selected = view.selected_blobs[0]
            if view.refine_original_blob is None or view.refine_original_blob.id != selected.id:
                view.refine_grow = 0
                view.refine_original_mask = None

        logfile.info("[OP-REFINE-BORDER] REFINE-BORDER operation begins..")

        view.refine_grow = 0
        self.refineBorder()

        logfile.info("[OP-REFINE-BORDER] REFINE-BORDER operation ends.")

    def refineBorder(self):
        """
        Refine blob border - all the selected blobs are refined
        """

        view = self.activeviewer
        if view is None:
            return

        # padding mask to allow moving boundary
        padding = 35

        blobs = view.selected_blobs.copy()

        counter = 0
        for blob in blobs:

            if view.refine_original_mask is None:
                view.refine_grow = 0

            if view.refine_grow == 0:
                mask = blob.getMask()
                mask = np.pad(mask, (padding, padding), mode='constant', constant_values=(0, 0)).astype(np.ubyte)
                view.refine_original_blob = blob
                view.refine_original_mask = mask.copy()
                view.refine_original_bbox = blob.bbox.copy()
                bbox = blob.bbox.copy()
            else:
                mask = view.refine_original_mask.copy()
                bbox = view.refine_original_bbox.copy()

            bbox[0] -= padding    # top
            bbox[1] -= padding    # left
            bbox[2] += 2*padding  # width
            bbox[3] += 2*padding  # height

            img = genutils.cropQImage(view.img_map, bbox)
            img = genutils.qimageToNumpyArray(img)

            # USE DEPTH INFORMATION IF AVAILABLE
            # if view.depth_map is not None:
            #     depth = view.depth_map[bbox[0] : bbox[0]+bbox[3], bbox[1] : bbox[1] + bbox[2]]
            #     imgg = genutils.floatmapToQImage((depth - 4)*255)
            #     imgg.save("test.png")
            #
            #     genutils.cropQImage(self.depth_map, bbox)
            #     depth = genutils.qimageToNumpyArray(depth)
            # else:
            #     depth = None

            depth = None

            #try:
            #    from coraline.Coraline import segment
            #    segment(genutils.qimageToNumpyArray(img), mask, 0.0, conservative=0.07, grow=self.refine_grow, radius=30)

            #except Exception as e:
            #    msgBox = QMessageBox()
            #    msgBox.setText(str(e))
            #    msgBox.exec()
            #    return

            if view.tools.tool != 'EDITBORDER':
                view.tools.edit_points.last_editborder_points = None

            try:
                if view.tools.edit_points.last_blob != blob:
                    view.tools.edit_points.last_editborder_points = None

                created_blobs = view.annotations.refineBorder(bbox, blob, img, depth, mask, view.refine_grow, view.tools.edit_points.last_editborder_points)

                # copy attributes
                for created_blob in created_blobs:
                    created_blob.data = blob.data.copy()

                if len(created_blobs) == 0:
                    pass
                elif len(created_blobs) == 1:
                    # updateBlob also updates the comparison tables
                    view.updateBlob(blob, created_blobs[0], True, redraw=False)
                else:
                    view.removeBlob(blob, redraw=False)
                    for created_blob in created_blobs:
                        view.addBlob(created_blob, selected=True, redraw=False)

                    # the pieces take over the matches of the region (after addBlob, which gives the final ids)
                    view.project.updateCorrespondences("REPLACE", view.image, created_blobs, [blob], "")

                view.saveUndo()

                counter += 1
                # print(counter, "of", len(blobs), "refined")

            except Exception as e:
                print("FAILED!", e)
                pass

        view.scene.invalidate()


    def fillLabel(self):

        view = self.activeviewer
        if view is None:
            return

        logfile.info("[OP-FILL] FILL operation starts..")

        if len(view.selected_blobs) == 0:
            return
        count = 0
        for blob in view.selected_blobs:
            if len(blob.inner_contours) == 0:
                continue
            count += 1
            filled = blob.copy()

            self.logBlobInfo(filled, "[OP-FILL][BLOB-SELECTED]")

            filled.inner_contours.clear()
            filled.createFromClosedCurve([filled.contour])
            view.updateBlob(blob, filled, True)

            self.logBlobInfo(filled, "[OP-FILL][BLOB-EDITED]")

        if count:
            view.saveUndo()

        logfile.info("[OP-FILL] FILL operation ends.")

    def logBlobInfo(self, blob, tag):

        message1 = tag + " BLOBID=" + str(blob.id) + " VERSION=" + str(blob.version) + " CLASS=" + blob.class_name
        message2 = tag + " top={:.1f} left={:.1f} width={:.1f} height={:.1f}".format(blob.bbox[0], blob.bbox[1], blob.bbox[2], blob.bbox[3])
        message3 = tag + " cx={:.1f} cy={:.1f}".format(blob.centroid[0], blob.centroid[1])
        message4 = tag + " A={:.1f} P={:.1f} ".format(blob.area, blob.perimeter)

        logfile.info(message1)
        logfile.info(message2)
        logfile.info(message3)
        logfile.info(message4)


    def connectProject(self):

        # TODO: in the future the Project must be decoupled from the QImageViewerPlus through signals-slots

        ##### connect the project with panels (establishing UNIQUE connections)

        # label panel
        if self.labels_widget is not None:
            try:
                self.project.blobUpdated[Image, Blob, Blob].connect(self.labels_widget.updateBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.blobAdded[Image, Blob].connect(self.labels_widget.addBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.blobRemoved[Image, Blob].connect(self.labels_widget.removeBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.blobClassChanged[Image, str, Blob].connect(self.labels_widget.updateAnnClass, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.pointAdded[Image, Point].connect(self.labels_widget.addBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.pointRemoved[Image, Point].connect(self.labels_widget.removeBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.pointClassChanged[Image, str, Point].connect(self.labels_widget.updateAnnClass, type=Qt.UniqueConnection)
            except:
                pass

        # data panel
        if self.data_panel is not None:
            try:
                self.project.blobUpdated[Image, Blob, Blob].connect(self.data_panel.updateBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.blobAdded[Image, Blob].connect(self.data_panel.addBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.blobRemoved[Image, Blob].connect(self.data_panel.removeBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.blobClassChanged[Image, str, Blob].connect(self.data_panel.updateBlobClass, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.pointAdded[Image, Point].connect(self.data_panel.addBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.pointRemoved[Image, Point].connect(self.data_panel.removeBlob, type=Qt.UniqueConnection)
            except:
                pass

            try:
                self.project.pointClassChanged[Image, str, Point].connect(self.data_panel.updatePointClass, type=Qt.UniqueConnection)
            except:
                pass

        # compare panel
        if self.compare_panel is not None:
            try:
                self.project.correspTableChanged.connect(self.compare_panel.updateData)
            except:
                pass

        # information panel
        try:
            self.project.blobUpdated[Image, Blob, Blob].connect(self.updatePanelInfoAfterBlobChange, type=Qt.UniqueConnection)
        except:
            pass

        try:
            self.project.blobAdded[Image, Blob].connect(self.updatePanelInfoAfterAddOperation, type=Qt.UniqueConnection)
        except:
            pass

        try:
            self.project.blobRemoved[Image, Blob].connect(self.resetPanelInfo, type=Qt.UniqueConnection)
        except:
            pass

        try:
            self.project.blobClassChanged[Image, str, Blob].connect(self.updatePanelInfoAfterClassChange, type=Qt.UniqueConnection)
        except:
            pass

        try:
            self.project.pointAdded[Image, Point].connect(self.updatePanelInfoAfterAddOperation, type=Qt.UniqueConnection)
        except:
            pass

        try:
            self.project.pointRemoved[Image, Point].connect(self.resetPanelInfo, type=Qt.UniqueConnection)
        except:
            pass

        try:
            self.project.pointClassChanged[Image, str, Point].connect(self.updatePanelInfoAfterClassChange, type=Qt.UniqueConnection)
        except:
            pass


        # viewerplus
        # NOTE: THIS IS DIRT but the only solution viable at the moment.
        for viewer in [self.viewerplus, self.viewerplus2]:
            try:
                self.project.blobClassChangedByGenet.connect(viewer.updateBlobClass, type=Qt.UniqueConnection)
            except TypeError:
                # PyQt can take it for a connection of a deleted project that had the same address (the loading
                # then failed with "connection is not unique"); a new project has no connections yet
                self.project.blobClassChangedByGenet.connect(viewer.updateBlobClass)


    def updateAfterImport(self):
        """
        Update the viewer and the panels after an import operation.
        """

        # TODO: IMPORT/EXPORT OPERATION MUST BE MOVED FROM Annotation TO Project class. THEN,
        #       THIS METHOD WILL BE NOT NEEDED ANYMORE

        self.data_panel.setTable(self.activeviewer.image)
        self.labels_widget.setLabels(self.project, self.activeviewer.image)
        self.activeviewer.drawAllBlobs()
        self.activeviewer.drawAllPoints()
        self.activeviewer.updateVisibility()

    @pyqtSlot()
    def newProject(self):

        if self.project.filename is not None:

            box = QMessageBox()
            reply = box.question(self, self.TAGLAB_VERSION, "Do you want to save current project to " + self.project.filename,
                                 QMessageBox.Cancel | QMessageBox.Yes | QMessageBox.No)

            if reply == QMessageBox.Yes:
                self.saveProject()

            if reply == QMessageBox.Cancel:
                return

        self.resetAll()
        self.setTool("MOVE")
        self.updateToolStatus()
        self.setProjectTitle("NONE")
        logfile.info("[PROJECT] A new project has been setup.")
        self.groupbox_blobpanel.region_attributes = self.project.region_attributes

    @pyqtSlot()
    def openGeoreferencingTool(self):
        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                if self.georeferencing_tool_widget is None:
                    self.disableSplitScreen()
                    self.georeferencing_tool_widget = QtGeoreferencingWidget(self.project, parent=self)
                    self.georeferencing_tool_widget.setWindowModality(Qt.NonModal)
                    self.georeferencing_tool_widget.show()
                    self.georeferencing_tool_widget.validchoices.connect(self.applyGeoreferencing)
                    self.georeferencing_tool_widget.closewidget.connect(self.closeGeoreferencingTool)

                    self.georeferencing_tool_widget.btn_pick_point_1.clicked.connect(self.enablePointsSelection)
                    self.georeferencing_tool_widget.btn_pick_point_2.clicked.connect(self.enablePointsSelection)
                    select_points_tool = self.activeviewer.tools.tools["SELECTPOINTS"]
                    select_points_tool.setNumberOfPointsToSelect(1)

                    genutils.disconnectSignal(self.georeferencing_tool_widget, "pointsToPickChanged", self.georeferencing_tool_widget.pointsToPickChanged)
                    self.georeferencing_tool_widget.pointsToPickChanged[int].connect(self.numberOfPointsToSelectChanged)

                    genutils.disconnectSignal(select_points_tool, "lastSelectedPoint", select_points_tool.lastSelectedPoint)
                    select_points_tool.lastSelectedPoint[float, float].connect(self.georeferencing_tool_widget.updatePointsPicked)

                else:
                    self.georeferencing_tool_widget.show()

    @pyqtSlot(int)
    def numberOfPointsToSelectChanged(self, number_of_points):
        if number_of_points == 0:
            self.disablePointsSelection()
        else:
            self.activeviewer.tools.tools["SELECTPOINTS"].setNumberOfPointsToSelect(number_of_points)

    @pyqtSlot()
    def openGeoreferenceMap(self):
        """
        Project > Georeference Map (source/QtSetGeoreferenceWidget.py).
        """
        if len(self.project.images) == 0:
            box = QMessageBox()
            box.setText("Add a map to the project first (Project > Add New Map).")
            box.exec()
            return
        if self.georeference_widget is not None:
            self.georeference_widget.raise_()
            self.georeference_widget.activateWindow()
            return
        image = self.activeviewer.image if self.activeviewer is not None else None
        self.georeference_widget = QtSetGeoreferenceWidget(self.project, self, image, parent=self)
        self.georeference_widget.applied.connect(self.georeferenceApplied)
        self.georeference_widget.closed.connect(self.georeferenceMapClosed)
        self.georeference_widget.show()

    @pyqtSlot(list)
    def georeferenceApplied(self, images):
        if self.projectEditor is not None and self.projectEditor.isVisible():
            self.projectEditor.fillMaps()

    @pyqtSlot()
    def georeferenceMapClosed(self):
        self.georeference_widget = None

    def closeGeoreferenceMap(self):
        if self.georeference_widget is not None:
            widget = self.georeference_widget
            self.georeference_widget = None
            widget.close()

    @pyqtSlot()
    def closeGeoreferencingTool(self):
        self.georeferencing_tool_widget.close()
        self.georeferencing_tool_widget = None
        self.setTool("MOVE")

    @pyqtSlot()
    def applyGeoreferencing(self):
        """
        Assign georeferencing information to the current map.
        """

        active_image = self.activeviewer.image
        qimg = self.activeviewer.channel.qimage
        active_channel = self.activeviewer.channel
        filename = active_channel.filename
        output_filename = os.path.splitext(filename)[0] + ".tif"
        img = genutils.qimageToNumpyArray(qimg)

        box = QMessageBox()

        if self.georeferencing_tool_widget.radio_maps.isChecked():
            # georeferencing transfer
            name = self.georeferencing_tool_widget.combobox_input_map.currentText()
            for image in self.project.images:
                if image.name == name:
                    self.image.georef_filename = name

            message = "Now, the current image has been georeferenced.\nRemember to save your project to finalize the georeferencing information assignment."
            box.setText(message)
            box.exec()

        elif self.georeferencing_tool_widget.radio_one_gcp.isChecked():
            # georeferencing using one known point
            print("one GCP")
            x = float(self.georeferencing_tool_widget.edit_coord_pixel_x_1.text())
            y = float(self.georeferencing_tool_widget.edit_coord_pixel_y_1.text())
            latitude = float(self.georeferencing_tool_widget.edit_coord_wgs84_lat_1.text())
            longitude = float(self.georeferencing_tool_widget.edit_coord_wgs84_lon_1.text())
            rasterops.georeferencingImage(img, active_image.pixelSize(), x, y, latitude, longitude, output_filename)

            message = "The georeferenced image has been saved as " + output_filename + ".\nDo you want to replace your current ortho with this image?"
            box = box.question(self, "Georeferencing Tool", message, QMessageBox.Yes | QMessageBox.No)
            reply = box.exec()
            if (reply == QMessageBox.Yes):
                active_channel.filename = output_filename
                active_image.georef_filename = output_filename
                active_channel.qimage = None
                self.activeviewer.setChannel(active_channel)

        elif self.georeferencing_tool_widget.radio_two_gcp.isChecked():
            # georeferencing using two known point
            print("Two GCP")
            x1 = float(self.georeferencing_tool_widget.edit_coord_pixel_x_1.text())
            y1 = float(self.georeferencing_tool_widget.edit_coord_pixel_y_1.text())
            latitude1 = float(self.georeferencing_tool_widget.edit_coord_wgs84_lat_1.text())
            longitude1 = float(self.georeferencing_tool_widget.edit_coord_wgs84_lon_1.text())
            x2 = float(self.georeferencing_tool_widget.edit_coord_pixel_x_2.text())
            y2 = float(self.georeferencing_tool_widget.edit_coord_pixel_y_2.text())
            latitude2 = float(self.georeferencing_tool_widget.edit_coord_wgs84_lat_2.text())
            longitude2 = float(self.georeferencing_tool_widget.edit_coord_wgs84_lon_2.text())

            pixel_coordinates = [y1,x1,y2,x2]
            geo_coordinates = [longitude1, latitude1, longitude2, latitude2]

            rasterops.georeferencingImageUsingGCPs(img, active_image.pixelSize(), pixel_coordinates, geo_coordinates, output_filename)

            message = "The georeferenced image has been saved as " + output_filename + ".\nDo you want to replace your current ortho with this image?"
            box = box.question(self, "Georeferencing Tool", message, QMessageBox.Yes | QMessageBox.No)
            reply = box.exec()
            if (reply == QMessageBox.Yes):
                active_channel.filename = output_filename
                active_image.georef_filename = output_filename
                active_channel.qimage = None
                self.activeviewer.setChannel(active_channel)

        elif self.georeferencing_tool_widget.radio_choose.isChecked():
            # georeferencing using the GPS coordinates of a location
            gps_coord_txt = self.georeferencing_tool_widget.edit_gps_coordinates.text()
            lat_txt = gps_coord_txt.split(",")[0]
            lon_txt = gps_coord_txt.split(",")[1]
            lat_txt = lat_txt.strip()
            lon_txt = lon_txt.strip()
            latitude = float(lat_txt)
            longitude = float(lon_txt)
            rasterops.georeferencingImage(img, 0, 0, latitude, longitude, output_filename)

            message = "The georeferenced image has been saved as " + output_filename + ".\nDo you want to replace your current ortho with this image?"
            box = box.question(self, "Georeferencing Tool", message, QMessageBox.Yes | QMessageBox.No)
            reply = box.exec()
            if (reply == QMessageBox.Yes):
                active_channel.filename = output_filename
                active_image.georef_filename = output_filename
                active_channel.qimage = None
                self.activeviewer.setChannel(active_channel)

        else:
            print("Georeferencing tool - Unknown option")

        self.closeGeoreferencingTool()

    @pyqtSlot()
    def chooseSampling(self):
        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                if self.sample_point_widget is None:
                    self.disableSplitScreen()
                    self.sample_point_widget = QtSampleWidget(active_image=self.activeviewer.image,
                                                              working_area=self.project.working_area,
                                                              parent=self)
                    self.sample_point_widget.setWindowModality(Qt.NonModal)
                    self.sample_point_widget.show()
                    self.sample_point_widget.validchoices.connect(self.samplePointAnn)
                    self.sample_point_widget.closewidget.connect(self.closeSamplingWidget)

                    # NOTE: the disabling of area selection is obtain setting the MOVe tool, so it works also
                    #       if the ruler tool is active.

                    self.sample_point_widget.btn_select_area_SA.clicked.connect(self.enableAreaSelection)
                    self.sample_point_widget.btnCancel.clicked.connect(self.disableAreaSelection)
                    select_area_tool = self.activeviewer.tools.tools["SELECTAREA"]
                    select_area_tool.setAreaStyle("SAMPLING_AREA")

                    genutils.disconnectSignal(select_area_tool, "released", select_area_tool.released)
                    # when the mouse is released the area selection should not be disabled otherwise the selected area is reset.

                    genutils.disconnectSignal(select_area_tool, "rectChanged", select_area_tool.rectChanged)
                    select_area_tool.rectChanged[int, int, int, int].connect(self.sample_point_widget.updateSamplingArea)

                    self.sample_point_widget.btn_select_transect_T.clicked.connect(self.enableLineSelection)
                    ruler_tool = self.activeviewer.tools.tools["RULER"]
                    genutils.disconnectSignal(ruler_tool, "measuretakencoords", ruler_tool.measuretakencoords)
                    ruler_tool.measuretakencoords[float, float, float, float].connect(self.sample_point_widget.setTransect)
                else:
                    self.sample_point_widget.show()

    @pyqtSlot()
    def closeSamplingWidget(self):

        self.sample_point_widget.close()
        self.sample_point_widget = None
        self.setTool("MOVE")

    @pyqtSlot()
    def samplePointAnn(self):

        choosed_method = self.sample_point_widget.combo_method.currentText()
        choosed_point_number = int(self.sample_point_widget.edit_number.text())
        offset = int(float(self.sample_point_widget.edit_offset_px.text()))
        width = int(float(self.sample_point_widget.edit_width_px.text()))
        height = int(float(self.sample_point_widget.edit_height_px.text()))

        if self.project.working_area is not None:
           working_area = self.project.working_area
        else:
           working_area = [0, 0, self.activeviewer.image.width, self.activeviewer.image.height]

        active_image = self.activeviewer.image
        sampler = Sampler(choosed_method, choosed_point_number, offset, width, height)

        if self.sample_point_widget.radio_SA.isChecked():
            top = int(self.sample_point_widget.edit_top_SA.text())
            left = int(self.sample_point_widget.edit_left_SA.text())
            sampler.reset()
            sampler.generate(top, left)

        if self.sample_point_widget.radio_WA.isChecked():
            number_of_areas = int(self.sample_point_widget.edit_number_areas_WA.text())
            sampler.generateInsideWA(working_area, number_of_areas)

        if self.sample_point_widget.radio_T.isChecked():
            number_of_areas = int(self.sample_point_widget.edit_number_areas_T.text())
            transect = self.sample_point_widget.getTransect()
            method = self.sample_point_widget.combo_method_T.currentText()
            if method == "Equi-spaced":
                equi_spaced = True
            else:
                equi_spaced = False

            sampler.generateAlongTransect(transect, number_of_areas, equi_spaced)

        # add to the project the generated points
        for point in sampler.points:
            id = self.activeviewer.annotations.getFreePointId()
            newpoint = Point(int(point[0]), int(point[1]), 'Empty', id)
            self.project.addPoint(active_image, newpoint)

        # add to the project the sampling areas for visualization purposes
        self.project.addSamplingAreas(active_image, sampler.sampling_areas)

        self.activeviewer.drawAllPointsAnn()
        self.activeviewer.drawSamplingAreas()
        self.closeSamplingWidget()

    @pyqtSlot()
    def openPointsFromRegions(self):
        """
        Opens the window of Points > Label Points from Regions (see labelPointsFromRegions).
        """

        if self.activeviewer is None or self.activeviewer.image is None:
            return

        if self.points_from_regions_widget is None:
            self.points_from_regions_widget = QtPointsFromRegionsWidget(self.project, self.project.working_area, parent=self)
            self.points_from_regions_widget.setWindowModality(Qt.NonModal)
            self.points_from_regions_widget.btnApply.clicked.connect(self.labelPointsFromRegions)
            self.points_from_regions_widget.closewidget.connect(self.closePointsFromRegions)
        self.points_from_regions_widget.show()
        self.points_from_regions_widget.raise_()

    @pyqtSlot()
    def closePointsFromRegions(self):

        widget = self.points_from_regions_widget
        self.points_from_regions_widget = None
        if widget is not None:
            widget.close()

    @pyqtSlot()
    def labelPointsFromRegions(self):
        """
        The points of the active map (inside the working area, if one is set) get the class of the region under
        them, and points are added inside the regions (source/PointsFromRegions.py). What will change is shown
        first. Like the other point operations, it cannot be undone.
        """

        widget = self.points_from_regions_widget
        if widget is None or self.activeviewer is None or self.activeviewer.image is None:
            return

        options = widget.options()
        if not options["label"] and not options["add"]:
            box = QMessageBox(self)
            box.setWindowTitle("Label Points from Regions")
            box.setText("Nothing to do: tick at least one of the two options.")
            box.exec()
            return

        image = self.activeviewer.image
        annotations = self.activeviewer.annotations
        area = None
        area_txt = "the whole map"
        if self.project.working_area is not None:
            area, _ = DemMetrics.plotArea(self.project.working_area, image.width, image.height)
            area_txt = "the working area"
        edge_px = PointsFromRegions.edgePixels(options["edge_mm"], image.pixelSize())

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            lookup = PointsFromRegions.RegionLookup(annotations.seg_blobs, edge_px, options["outside_class"],
                                                    (image.width, image.height))
            points = [p for p in annotations.annpoints if PointsFromRegions.insideArea(p.coordx, p.coordy, area)]

            changes, final, counts = [], {}, Counter()
            if options["label"]:
                changes, final, counts = PointsFromRegions.labelPoints(points, lookup, options["only_empty"])

            added = []
            if options["add"]:
                existing = [(p.coordx, p.coordy, final.get(p, p.class_name)) for p in points]
                added = PointsFromRegions.addRegionPoints(lookup, existing, options["per_class"], area)
        finally:
            QApplication.restoreOverrideCursor()

        # what will change
        after = Counter(final.get(p, p.class_name) for p in points)
        after.update(name for (_, _, name) in added)
        empty_after = after.pop(PointsFromRegions.EMPTY, 0)

        txt = "Map '{:s}', {:s}. Edge distance: {:.1f} mm ({:d} px).\n\n".format(image.name, area_txt,
                                                                             options["edge_mm"], edge_px)
        if options["label"]:
            considered = len(final)
            txt += "Points on the map{:s}: {:d}.\n".format(" still Empty" if options["only_empty"] else "", considered)
            txt += "  - {:d} get a class ({:d} change class).\n".format(
                considered - counts["near edge"] - counts["no region"], len(changes))
            txt += "  - {:d} stay Empty: closer than the edge distance to another class or to an area without " \
                   "regions.\n".format(counts["near edge"])
            if lookup.outside_class is None:
                txt += "  - {:d} stay Empty: on no region.\n".format(counts["no region"])
        if options["add"]:
            txt += "Points added inside the regions: {:d}.\n".format(len(added))
        txt += "\nPoints with a class after this (exported for CoralNet):\n"
        if len(after) == 0:
            txt += "  none\n"
        for name in sorted(after):
            txt += "  {:s}: {:d}\n".format(name, after[name])
        txt += "Points left Empty (not exported): {:d}.\n".format(empty_after)

        if len(changes) == 0 and len(added) == 0:
            box = QMessageBox(self)
            box.setWindowTitle("Label Points from Regions")
            box.setText(txt + "\nNothing changes.")
            box.exec()
            return

        txt += "\nThis cannot be undone with Ctrl+Z. Apply?"
        reply = QMessageBox.question(self, "Label Points from Regions", txt, QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return

        # apply: the panels are rebuilt once at the end instead of point by point, and the new points (with unique
        # ids) are appended directly, since Annotation.addPoint compares each id with all the points
        for point, class_name in changes:
            self.project.setPointClass(image, point, class_name, notify=False)
        next_id = max([p.id for p in annotations.annpoints], default=-1) + 1
        for (x, y, class_name) in added:
            annotations.annpoints.append(Point(int(x), int(y), class_name, next_id))
            next_id += 1

        self.activeviewer.drawAllPointsAnn()
        annotations.table_needs_update = True
        self.data_panel.active_image = None
        self.data_panel.setTable(image)
        self.labels_widget.active_image = None
        self.labels_widget.setLabels(self.project, image)

        logfile.info("[POINTS] Label Points from Regions on '{:s}': {:d} points labelled, {:d} added, options {:s}".format(
            image.name, len(changes), len(added), str(options)))

        self.closePointsFromRegions()

        box = QMessageBox(self)
        box.setWindowTitle("Label Points from Regions")
        box.setText("{:d} points labelled and {:d} points added. Save the project to keep them.\n\n"
                    "Points > Export Tiled Data for CoralNet exports them as CoralNet training data.".format(
                        len(changes), len(added)))
        box.exec()

    @pyqtSlot()
    def editProject(self):
        if self.edit_project_widget is None:

            self.edit_project_widget = QtProjectWidget(self.project, parent=self)
            self.edit_project_widget.setWindowModality(Qt.NonModal)
            self.edit_project_widget.show()

        else:
            # show it again
            self.edit_project_widget.project = self.project
            self.edit_project_widget.populateMapList()
            if self.edit_project_widget.isHidden():
                self.edit_project_widget.show()

    # REFACTOR load project properties
    @pyqtSlot()
    def setMapToLoad(self):

        if self.mapWidget is None:

            self.mapWidget = QtMapSettingsWidget(parent=self)
            self.mapWidget.setWindowModality(Qt.WindowModal)
            self.mapWidget.accepted.connect(self.setMapProperties)
            self.mapWidget.show()

        else:

            # show it again
            self.mapWidget.enableRGBloading()
            self.mapWidget.accepted.disconnect()
            self.mapWidget.accepted.connect(self.setMapProperties)
            if self.mapWidget.isHidden():
                self.mapWidget.show()

    @pyqtSlot()
    def closeProjectEditor(self):
        self.projectEditor = None

    @pyqtSlot()
    def openProjectEditor(self):
        if self.projectEditor is None:
            self.projectEditor = QtProjectEditor(self.project, parent=self)

        self.projectEditor.fillMaps()
        self.projectEditor.setWindowModality(Qt.WindowModal)
        self.projectEditor.show()
        self.projectEditor.closed.connect(self.closeProjectEditor)

    @pyqtSlot()
    def closeAlignmentTool(self):
        widget = self.align_tool_widget
        self.align_tool_widget = None
        if widget is not None and len(widget.replacements) > 0:
            # the aligned map (and the extended reference) take the place of the original maps
            self.replaceImages(widget.replacements, widget.workingAreaShift)
            logfile.info("[ALIGNMENT] " + widget.resultLog)
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText(widget.resultMessage)
            msgBox.exec()
        self.updateToolStatus()
        self.updateImageSelectionMenu()
        self.updatePanels()

    def replaceImages(self, replacements, working_area_shift=None):
        """
        Put the transformed copies made by the Alignment Tool in place of the original maps:
        replacements is a list of (original map, copy, M), M mapping the pixels of the original to those of the copy.
        The copies take the name and the id of the originals; the original files stay on disk. The working area is
        shifted by working_area_shift (dx, dy) if given (the reference map was extended to the left/top).
        """
        olds = [old for (old, new, M) in replacements]

        review = self.carryover_review
        if review is not None and (review.source_image in olds or review.target_image in olds):
            self.closeCarryOverReview()

        shown1 = self.viewerplus.image in olds
        shown2 = self.viewerplus2.image in olds
        index1 = self.comboboxSourceImage.currentIndex()
        index2 = self.comboboxTargetImage.currentIndex()

        for (old, new, M) in replacements:
            self.project.replaceImage(old, new, M)
            if self.last_image_loaded is old:
                self.last_image_loaded = new
            logfile.info("[PROJECT] Map '" + new.id + "' replaced: it now uses " +
                         ", ".join(ch.filename for ch in new.channels) + ".")

        if working_area_shift is not None and self.project.working_area is not None:
            dx, dy = working_area_shift
            top, left, w, h = self.project.working_area
            self.project.working_area = [top + dy, left + dx, w, h]

        # the viewers that showed an original map show its copy (with a new undo history, as when a map is loaded)
        self.updateImageSelectionMenu()
        n = len(self.project.images)
        if self.split_screen_flag and (shown1 or shown2) and 0 <= index1 < n and 0 <= index2 < n:
            self.doNotUpdatePanels()
            for (viewer, shown, index) in [(self.viewerplus, shown1, index1), (self.viewerplus2, shown2, index2)]:
                if shown:
                    viewer.clear()
                    viewer.setProject(self.project)
                    viewer.setImage(self.project.images[index])
            self.setBlobVisualization()
            self.doUpdatePanels()
        elif shown1 and 0 <= index1 < n:
            self.showImage(self.project.images[index1])

        for viewer in (self.viewerplus, self.viewerplus2):
            if viewer.image is not None:
                viewer.setProject(self.project)
                viewer.drawWorkingArea()

        self.updateToolStatus()
        self.updatePanels()

    @pyqtSlot()
    def openAlignmentTool(self):
        if len(self.project.images) < 2:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("At least two map are required to open the alignment tool")
            msgBox.exec()
            return

        if self.align_tool_widget is None:
            self.align_tool_widget = QtAlignmentToolWidget(self.taglab_dir, self.project, parent=self)
            self.align_tool_widget.setWindowModality(Qt.WindowModal)
            self.align_tool_widget.closed.connect(self.closeAlignmentTool)
            self.align_tool_widget.showMaximized()

    @pyqtSlot()
    def createDictionary(self):

        if self.dictionary_widget is None:
            self.dictionary_widget = QtDictionaryWidget(self.taglab_dir, self.project, parent = self)
            self.dictionary_widget.addlabel.connect(self.addLabelDictionary)
            self.dictionary_widget.updatelabel[str,list,str,list].connect(self.updateLabelDictionary)
            self.dictionary_widget.deletelabel[str].connect(self.deleteLabelfromDictionary)
            self.dictionary_widget.closewidget.connect(self.closeDictionaryWidget)
            self.dictionary_widget.show()

    @pyqtSlot()
    def closeDictionaryWidget(self):

        if self.dictionary_widget is not None:
            del self.dictionary_widget
            self.dictionary_widget = None

    @pyqtSlot()
    def editRegionAttributes(self):

        if self.region_attributes_widget is None:
            self.region_attributes_widget = QtRegionAttributesWidget(self.taglab_dir, self.project, parent = self)

        self.region_attributes_widget.show()
        self.region_attributes_widget.setWindowModality(Qt.WindowModal)
        self.region_attributes_widget.closed.connect(self.updateRegionAttributes)

    @pyqtSlot()
    def updateRegionAttributes(self):
        self.groupbox_blobpanel.updateRegionAttributes(self.project.region_attributes)

    @pyqtSlot()
    def addLabelDictionary(self):

        # NOTES:
        #
        #  - at the moment, two different labels can have the same color

        labels_list = self.dictionary_widget.labels

        # set the dictionary in the project
        self.project.setDictionaryFromListOfLabels(labels_list)

        # update labels widget
        self.updatePanels()

        # redraw all blobs
        if self.viewerplus is not None:
            if self.viewerplus.image is not None:
                self.viewerplus.drawAllBlobs()
        if self.viewerplus2 is not None:
            if self.viewerplus2.image is not None:
                self.viewerplus2.drawAllBlobs()

    @pyqtSlot(str,list,str,list)
    def updateLabelDictionary(self,oldname,oldcolor,newname,newcolor):

        labels_list = self.dictionary_widget.labels

        for label in labels_list:
            if label.fill == oldcolor:
                label.fill = newcolor

        # set the dictionary in the project
        self.project.setDictionaryFromListOfLabels(labels_list)

        if oldname == newname:
            # only the color of the label changed
            self.labels_widget.updateColor(newname, newcolor)
        else:
            # all the blobs need to be re-assigned in all the orthoimages
            for orthoimage in self.project.images:
                for blob in orthoimage.annotations.seg_blobs:
                    if blob.class_name == oldname:
                        blob.class_name = newname

                for point in orthoimage.annotations.annpoints:
                    if point.class_name == oldname:
                        point.class_name = newname

            self.activeviewer.drawAllBlobs()
            self.activeviewer.drawAllPoints()
            self.activeviewer.updateVisibility()

        # update labels widget
        self.updatePanels()

        # redraw all blobs
        if self.viewerplus is not None:
            if self.viewerplus.image is not None:
                self.viewerplus.drawAllBlobs()
        if self.viewerplus2 is not None:
            if self.viewerplus2.image is not None:
                self.viewerplus2.drawAllBlobs()

        self.groupbox_blobpanel.updateDictionary(self.project.labels)

    @pyqtSlot(str)
    def deleteLabelfromDictionary(self, labelname):

        labels_list = self.dictionary_widget.labels

        if self.activeviewer.image is not None:
            for blob in self.activeviewer.image.annotations.seg_blobs:
                if blob.class_name == labelname:
                    self.activeviewer.setBlobClass(blob, "Empty")

        # set the dictionary in the project
        self.project.setDictionaryFromListOfLabels(labels_list)

        # update labels widget
        self.updatePanels()

        # redraw all blobs
        if self.viewerplus is not None:
            if self.viewerplus.image is not None:
                self.viewerplus.drawAllBlobs()
        if self.viewerplus2 is not None:
            if self.viewerplus2.image is not None:
                self.viewerplus2.drawAllBlobs()

    def doNotUpdatePanels(self):

        self.update_panels_flag = False

    def doUpdatePanels(self):

        self.update_panels_flag = True

    def updateMapViewer(self):
        if self.mapviewer.isVisible():
            w = self.mapviewer.width()
            if self.activeviewer.thumb is None:
                self.activeviewer.thumb = self.activeviewer.pixmap.scaled(w, w, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            self.mapviewer.setPixmap(self.activeviewer.thumb)
            self.mapviewer.setOpacity(0.5)

    def updatePanels(self):
        """
        Update panels (labels, layers, data panel, compare panel and map viewer)
        """

        if self.update_panels_flag is False:
            return

        # update labels
        image = None
        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                image = self.activeviewer.image

        self.labels_widget.setLabels(self.project, image)

        # the Rugosity Transects window follows the map of the active viewer
        self.updateTransectWidget()

        # update layers
        if self.split_screen_flag is False:
            self.layers_widget.setProject(self.project)
            self.layers_widget.setImage(image)
        else:
            self.layers_widget.setProject(self.project)
            self.layers_widget.setImage(self.viewerplus.image, self.viewerplus2.image)

        if self.split_screen_flag is True:
            # update compare panel (only if it is visible)
            index1 = self.comboboxSourceImage.currentIndex()
            index2 = self.comboboxTargetImage.currentIndex()
            if self.compare_panel.isVisible():
                self.compare_panel.setTable(self.project, index1, index2)

        # update map viewer
        self.updateMapViewer()

        # update data panel
        self.updateDataPanel()

        self.updateImageSelectionMenu()

    # def moveMessageWindowEvent(self, event):
    #     super(TagLab, self).moveMessageWindowEvent(event)
    #     # Update the position of the message widget
    #     self.message_widget.move(self.x() + 200, self.y() + 200)

        #REFACTOR
    @pyqtSlot()
    def setMapProperties(self):

        dir = QDir(self.taglab_dir)

        try:

            image = Image(
                map_px_to_mm_factor = self.mapWidget.data["px_to_mm"],
                id = self.mapWidget.data['name'],
                name = self.mapWidget.data['name'],
                acquisition_date=self.mapWidget.data['acquisition_date']
            )

            # set RGB map
            rgb_filename = dir.relativeFilePath(self.mapWidget.data['rgb_filename'])
            depth_filename = dir.relativeFilePath(self.mapWidget.data['depth_filename'])

            image.addChannel(rgb_filename, "RGB")

            if len(depth_filename) > 3:
                image.addChannel(depth_filename, "DEM")

        except Exception as e:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("Error creating map:" + str(e))
            msgBox.exec()
            return

        # add an image and its annotation to the project
        self.project.addNewImage(image)
        self.updateToolStatus()
        self.updateImageSelectionMenu()
        self.layers_widget.setProject(self.project)
        self.mapWidget.close()
        self.showImage(image)

    @pyqtSlot()
    def updateToolStatus(self):

        for button in [self.btnMove, self.btnPoint, self.btnAssign, self.btnEditBorder, self.btnCut, self.btnMoveRegion, self.btnFreehand,
                       self.btnCreateCrack, self.btnWatershed, self.btnBricksSegmentation, self.btnRows, self.btnRuler,
                       self.btnChainRuler, self.btnTransect, self.btnFourClicks,
                       self.btnRitm,self.btnSam, self.btnAutoClassification, self.btnCreateGrid, self.btnGrid]:
            button.setEnabled(len(self.project.images) > 0)

        for button in [self.btnSplitScreen, self.btnAutoMatch, self.btnMatch]:
            button.setEnabled(len(self.project.images) > 1)

        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                self.activeviewer.showScalebar()
            else:
                self.activeviewer.hideScalebar()

    @pyqtSlot(float)
    def updateMapScale(self, value):
        # this should only operate on the active image
        self.activeviewer.image.map_px_to_mm_factor = round(value, 3)
        self.activeviewer.px_to_mm = round(value, 3)

    @pyqtSlot()
    def updateMapProperties(self):

        dir = QDir(self.taglab_dir)

        flag_pixel_size_changed = False
        flag_image_name_changed = False

        try:
            image = self.image2update

            if image.map_px_to_mm_factor != self.mapWidget.data["px_to_mm"]:
                image.map_px_to_mm_factor = self.mapWidget.data["px_to_mm"]
                flag_pixel_size_changed = True

            if image.name != self.mapWidget.data['name']:
                flag_image_name_changed = True
                image_old_name = image.name

            image.name = self.mapWidget.data['name']
            image.id = self.mapWidget.data['name']
            image.acquisition_date = self.mapWidget.data['acquisition_date']
            rgb_filename = dir.relativeFilePath(self.mapWidget.data['rgb_filename'])
            dem_filename = dir.relativeFilePath(self.mapWidget.data['depth_filename'])

            rgb_channel = image.getChannel("RGB")
            dem_channel = image.getChannel("DEM")
            rgb_changed = rgb_channel.filename != rgb_filename

            if dem_channel is not None:
                dem_changed = dem_channel.filename != dem_filename
            else:
                if len(dem_filename) > 3:
                    dem_changed = True

            if len(rgb_filename) <= 3:
                raise ValueError("You need to specify an RGB map")
            elif rgb_changed:
                image.updateChannel(rgb_filename, "RGB")

            if len(dem_filename) > 3 and dem_changed:
                if dem_channel is None:
                    image.addChannel(dem_filename, "DEM")
                else:
                    image.updateChannel(dem_filename, "DEM")

        except Exception as e:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("Error creating map:" + str(e))
            msgBox.exec()
            return

        # update the image order in case the acquisition date has been changed
        self.project.orderImagesByAcquisitionDate()

        # check if the updated image is shown in the left viewer
        if self.viewerplus.image == image:
            type = self.viewerplus.channel.type
            if rgb_changed:
                channel = image.getChannel(type) or image.getChannel("RGB")
                self.viewerplus.setChannel(channel)
            self.viewerplus.updateImageProperties()
            self.viewerplus.viewChanged()

        # check if the updated image is shown in the right viewer
        if self.viewerplus2.image == image:
            type = self.viewerplus2.channel.type
            if rgb_changed:
                channel = image.getChannel(type) or image.getChannel("RGB")
                self.viewerplus2.setChannel(channel)
            self.viewerplus2.updateImageProperties()
            self.viewerplus2.viewChanged()

        if flag_pixel_size_changed:

            # update area information in the data panel
            image.annotations.table_needs_update = True
            self.data_panel.updateTable(image.create_data_table())

            # update area information in the comparison panel
            area_mode = self.compare_panel.getAreaMode()

            if area_mode == "surface area":
                self.project.updatePixelSizeInCorrespondences(image, True)
            else:
                self.project.updatePixelSizeInCorrespondences(image, False)

            self.compare_panel.updateData()

            # update panel info
            self.updatePanelInfo(self.blob_with_info_displayed)

        if flag_image_name_changed:
            self.layers_widget.updateLayerName(image.name)
            self.project.updateTableKey(image_old_name, image.name)

        # update the comboboxes to select the images
        self.updateImageSelectionMenu()
        self.mapWidget.close()

    @pyqtSlot(Image)
    def showImage(self, image):
        """
        Show the image into the main view and update the map viewer accordingly.
        """

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)

            self.doNotUpdatePanels()
            self.viewerplus.clear()
            self.viewerplus.setProject(self.project)
            self.viewerplus.setImage(image)
            self.doUpdatePanels()

            self.last_image_loaded = image

            index = self.project.images.index(image)
            self.updateComboboxSourceImage(index)
            self.updateComboboxSourceImage(index)
            self.disableSplitScreen()
            self.setBlobVisualization()

            QApplication.restoreOverrideCursor()

        except Exception as e:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("Error loading map:" + str(e))
            msgBox.exec()

    def updateDataPanel(self):

        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                self.data_panel.setTable(self.activeviewer.image)
    
    @pyqtSlot(Layer, bool)
    def toggleLayer(self, layer, enable):
        if enable:
            layer.enable()
            self.viewerplus.drawLayer(layer)
        else:
            layer.disable()
            self.viewerplus.undrawLayer(layer)

    @pyqtSlot(str, Image, bool)
    def toggleAnnotations(self, annotation_type, image, enable):

        if self.viewerplus.image == image:
            self.viewerplus.toggleAnnotations(annotation_type, enable)

        if self.viewerplus2.image == image:
            self.viewerplus2.toggleAnnotations(annotation_type, enable)


    @pyqtSlot()
    def openProject(self):

        filters = "ANNOTATION PROJECT (*.json)"
        filename, _ = QFileDialog.getOpenFileName(self, "Open a project", self.taglab_dir, filters)

        if filename:
            self.load(filename)

    @pyqtSlot()
    def openRecentProject(self):

        action = self.sender()
        if action:
            self.load(action.data())

    # REFACTOR use project methods
    @pyqtSlot()
    def saveProject(self):
        if self.project.filename is None:
            self.saveAsProject()
        else:
            self.save()

    # REFACTOR use project methods
    @pyqtSlot()
    def saveAsProject(self):

        filters = "ANNOTATION PROJECT (*.json)"
        filename, _ = QFileDialog.getSaveFileName(self, "Save project", self.taglab_dir, filters)

        if filename:
            if not filename.endswith('.json'):
                filename += '.json'
            dir = QDir(self.taglab_dir)
            self.project.filename = dir.relativeFilePath(filename)
            self.setProjectTitle(self.project.filename)
            self.save()

    @pyqtSlot()
    def importAnnotations(self):
        """
        Opens a previously saved project and append the annotated images to the current ones.
        """

        filters = "ANNOTATION PROJECT (*.json)"
        filename, _ = QFileDialog.getOpenFileName(self, "Open a project", self.taglab_dir, filters)
        if filename:
            self.disableSplitScreen()
            self.appendProject(filename)

        self.updateImageSelectionMenu()
        self.layers_widget.setProject(self.project)
        self.showImage(self.project.images[-1])


    @pyqtSlot()
    def help(self):

        if self.help_widget is None:
            self.help_widget = QtHelpWidget()

        self.help_widget.setWindowModality(Qt.WindowModal)
        self.help_widget.show()
        self.help_widget.setWindowOpacity(0.7)

    @pyqtSlot()
    def goToDocumentation(self):

        try:
            import webbrowser
            webbrowser.open_new('https://taglab.isti.cnr.it/docs')
        except:
            print("Fail to launch your web browser. Go to the following link: 'https://taglab.isti.cnr.it/docs'")

    @pyqtSlot()
    def selectWorkingArea(self):

        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                if self.working_area_widget is None:

                    self.disableSplitScreen()

                    # Add scaling from active image for conversions
                    if self.activeviewer.image.map_px_to_mm_factor:
                        scale = float(self.activeviewer.image.map_px_to_mm_factor)
                    else:
                        scale = None

                    self.working_area_widget = QtWorkingAreaWidget(self, scale=scale)
                    self.working_area_widget.btnChooseArea.clicked.connect(self.enableAreaSelection)
                    self.working_area_widget.closed.connect(self.disableAreaSelection)
                    self.working_area_widget.closed.connect(self.deleteWorkingAreaWidget)
                    self.working_area_widget.btnDelete.clicked.connect(self.deleteWorkingArea)
                    self.working_area_widget.btnApply.clicked.connect(self.setWorkingArea)
                    select_area_tool = self.activeviewer.tools.tools["SELECTAREA"]
                    select_area_tool.setAreaStyle("WORKING")

                    genutils.disconnectSignal(select_area_tool, "rectChanged", select_area_tool.rectChanged)
                    select_area_tool.rectChanged[int, int, int, int].connect(self.working_area_widget.updateArea)

                    self.working_area_widget.areaChanged[int, int, int, int].connect(select_area_tool.setSelectionRectangle)

                    if self.project.working_area is not None:
                        if len(self.project.working_area) == 4:
                            wa = self.project.working_area
                            self.working_area_widget.updateArea(wa[1], wa[0], wa[2], wa[3])

                self.working_area_widget.show()

    @pyqtSlot()
    def deleteWorkingAreaWidget(self):

        del self.working_area_widget
        self.working_area_widget = None

    @pyqtSlot()
    def setWorkingArea(self):
        # assign the working area to the project
        x, y, width, height = self.working_area_widget.getWorkingArea()
        if width != 0 and height != 0:
            # NOTE: working area format in Project is [top, left, width, height]
            self.project.working_area = [y, x, width, height]
            self.viewerplus.setProject(self.project)
            self.viewerplus2.setProject(self.project)

            self.viewerplus.drawWorkingArea()
            self.viewerplus2.drawWorkingArea()

            self.working_area_widget.close()
            self.deleteWorkingAreaWidget()
        else:
            box = QMessageBox(self.working_area_widget)
            box.setText("Please, select a valid working area")
            box.exec()
            return


    @pyqtSlot()
    def deleteWorkingArea(self):
        box = QMessageBox()
        reply = box.question(self.working_area_widget, self.TAGLAB_VERSION, "Are you sure to delete the Working Area?",
                             QMessageBox.Yes | QMessageBox.No)
        if reply == QMessageBox.Yes:
            self.activeviewer.undrawWorkingArea()
            self.project.working_area = None
            self.working_area_widget.deleteWorkingAreaValues()
            self.setTool("MOVE")

    @pyqtSlot()
    def enablePointsSelection(self):
        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                self.activeviewer.setTool("SELECTPOINTS")
                image = self.activeviewer.image
                self.activeviewer.tools.tools["SELECTPOINTS"].setImageSize(image.width, image.height)

    @pyqtSlot()
    def disablePointsSelection(self):
        self.setTool("MOVE")

    @pyqtSlot()
    def enableAreaSelection(self):
        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                self.activeviewer.setTool("SELECTAREA")
                image = self.activeviewer.image
                self.activeviewer.tools.tools["SELECTAREA"].setImageSize(image.width, image.height)

    @pyqtSlot()
    def disableAreaSelection(self):
        self.setTool("MOVE")

    @pyqtSlot()
    def enableLineSelection(self):

        # Line selection is not available, the Ruler tool is used.
        self.setTool("RULER")

    def setupProgressBar(self):

        self.progress_bar = QtProgressBarCustom(parent=self)
        self.progress_bar.setWindowFlags(Qt.ToolTip | Qt.CustomizeWindowHint)
        self.progress_bar.setWindowModality(Qt.NonModal)
        pos = self.viewerplus.pos()
        self.progress_bar.move(pos.x() + 15, pos.y() + 30)
        self.progress_bar.show()

    def deleteProgressBar(self):

        if self.progress_bar:
            self.progress_bar.close()
            del self.progress_bar
            self.progress_bar = None

    def deleteNewDatasetWidget(self):

        if self.newDatasetWidget:
            self.newDatasetWidget.close()
            del self.newDatasetWidget
            self.newDatasetWidget = None

    def deleteTrainYourNetworkWidget(self):

        if self.trainYourNetworkWidget:
            self.trainYourNetworkWidget.close()
            del self.trainYourNetworkWidget
            self.trainYourNetworkWidget = None

    def deleteDatasetManagerWidget(self):

        if self.datasetManagerWidget:
            self.datasetManagerWidget.close()
            del self.datasetManagerWidget
            self.datasetManagerWidget = None

    @pyqtSlot()
    def report(self):

        content = QLabel()
        content.setTextFormat(Qt.RichText)

        txt = "<b>{:s}</b> <p> If TagLab closes unexpectedly and you can reproduce the incriminated sequence of actions,"\
              " please, send us a report from" \
              "<a href='https://github.com/cnr-isti-vclab/TagLab/issues' style='color: white; font-weight: bold; text-decoration: none'>" \
              " Github</a>.</p>".format(self.TAGLAB_VERSION)

        content.setWordWrap(True)
        content.setMinimumWidth(500)
        content.setText(txt)
        content.setTextInteractionFlags(Qt.TextBrowserInteraction)
        content.setStyleSheet("QLabel {padding: 10px; }");
        content.setOpenExternalLinks(True)

        layout = QHBoxLayout()
        layout.addWidget(content)

        widget = QWidget(self)
        widget.setAutoFillBackground(True)
        widget.setStyleSheet("background-color: rgba(40,40,40,100); color: white")
        widget.setLayout(layout)
        widget.setWindowTitle("Report Issues")
        widget.setWindowFlags(Qt.Window | Qt.CustomizeWindowHint | Qt.WindowCloseButtonHint | Qt.WindowTitleHint)
        widget.show()

    @pyqtSlot()
    def about(self):

        icon = QLabel()

        # BIG taglab icon
        pxmap = QPixmap(os.path.join(os.path.join(self.taglab_dir, "icons"), "taglab240px.png"))
        pxmap = pxmap.scaledToWidth(160)
        icon.setPixmap(pxmap)
        icon.setStyleSheet("QLabel {padding: 5px; }");

        content = QLabel()
        content.setTextFormat(Qt.RichText)

        txt = "<b>{:s}</b> <p><a href='http://taglab.isti.cnr.it' style='color: white; font-weight: bold; text-decoration: none'>" \
              "TagLab</a> is an AI-empowered interactive annotation tool for rapidly labeling and analyzing time-series sets of orthoimages." \
              "TagLab is an ongoing project of " \
              "<a href='http://vcg.isti.cnr.it' style='color: white; font-weight: bold; text-decoration: none'>" \
              "Visual Computing Lab</a>.</p>".format(self.TAGLAB_VERSION)

        content.setWordWrap(True)
        content.setMinimumWidth(500)
        content.setText(txt)
        content.setTextInteractionFlags(Qt.TextBrowserInteraction)
        content.setStyleSheet("QLabel {padding: 10px; }");
        content.setOpenExternalLinks(True)

        layout = QHBoxLayout()
        layout.addWidget(icon)
        layout.addWidget(content)

        widget = QWidget(self)
        widget.setAutoFillBackground(True)
        widget.setStyleSheet("background-color: rgba(40,40,40,100); color: white")
        widget.setLayout(layout)
        widget.setWindowTitle("About")
        widget.setWindowFlags(Qt.Window | Qt.CustomizeWindowHint | Qt.WindowCloseButtonHint | Qt.WindowTitleHint)
        widget.show()


    @pyqtSlot()
    def importLabelMap(self):
        """
        Import a label map
        """
        if self.last_image_loaded is None:
            box = QMessageBox()
            box.setText("A map is needed to import labels. Load a map or a project.")
            box.exec()
            return

        filters = "Image (*.png *.jpg *.jpeg)"
        filename, _ = QFileDialog.getOpenFileName(self, "Input Label Map File", "", filters)
        if not filename:
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)
        created_blobs = self.activeviewer.annotations.import_label_map(filename, self.project.labels, offset=[0,0],
                                                                       scale=[1.0, 1.0])
        for blob in created_blobs:
            self.activeviewer.addBlob(blob, selected=False)
        self.activeviewer.saveUndo()

        QApplication.restoreOverrideCursor()

    @pyqtSlot()
    def importShapefile(self):
        """
        Import a ortho
        """
        if self.activeviewer is None:
            box = QMessageBox()
            box.setText("Load a georeferenced orthoimage.")
            box.exec()
            return

        if self.activeviewer.image is not None:
            if not Georeference.isGeoreferenced(self.activeviewer.image):
                box = QMessageBox()
                box.setText("This map is not georeferenced. Load a georeferenced ortho image, or georeference the "
                            "map with Project > Georeference Map.")
                box.exec()
                return
        else:
            box = QMessageBox()
            box.setText("Load a georeferenced orthoimage.")
            box.exec()
            return

        filters = "Shapefile (*.shp)"
        self.shapefile_filename, _ = QFileDialog.getOpenFileName(self, "Import Shapefile", "", filters)
        QApplication.setOverrideCursor(Qt.WaitCursor)

        if not self.shapefile_filename:
            QApplication.restoreOverrideCursor()
            return
        #read only attributes
        data = rasterops.read_attributes(self.shapefile_filename)
        QApplication.restoreOverrideCursor()

        self.attribute_widget = QtAttributeWidget(data)
        self.attribute_widget.show()
        self.attribute_widget.shapefilechoices[str, list, list].connect(self.readShapes)


    @pyqtSlot(str,list,list)
    def readShapes(self, shapetype, attributelist, classes_list):

        gf = Georeference.get(self.activeviewer.image)

        if shapetype == 'Labeled regions':

            for attribute in attributelist:
                if self.project.region_attributes.has(attribute['name']):
                    continue
                self.project.region_attributes.data.append(attribute)

            blob_list = rasterops.read_regions_geometry(self.shapefile_filename, gf)
            data = rasterops.read_attributes(self.shapefile_filename)
            genutils.setAttributes(self.project, data, blob_list)

            self.groupbox_blobpanel.updateRegionAttributes(self.project.region_attributes)

            for i in range(0, len(blob_list)):
                blob = blob_list[i]
                blob.class_name = classes_list[i]
                self.activeviewer.addBlob(blob, selected=False)
            self.activeviewer.saveUndo()

        elif shapetype == 'Sampling':
            shape_list = rasterops.read_geometry(self.shapefile_filename, gf)
            data = rasterops.read_attributes(self.shapefile_filename)

            layer = Layer("Sampling")
            basename = os.path.basename(self.shapefile_filename)
            layer.name = os.path.splitext(basename)[0]

            layer.shapes = shape_list
            self.activeviewer.image.layers.append(layer)

            #genutils.setAttributes(self.project, data, layer.shapes)

            self.activeviewer.drawAllLayers()

        elif shapetype == 'Other':
            shape_list = rasterops.read_geometry(self.shapefile_filename, gf)
            data = rasterops.read_attributes(self.shapefile_filename)

            layer = Layer("Other")
            basename = os.path.basename(self.shapefile_filename)
            layer.name = os.path.splitext(basename)[0]

            layer.shapes = shape_list
            self.activeviewer.image.layers.append(layer)

            #genutils.setAttributes(self.project, data, layer.shapes)

            self.activeviewer.drawAllLayers()

        self.layers_widget.setProject(self.project)
        self.layers_widget.setImage(self.activeviewer.image)
        self.shapefile_filename = ""


    @pyqtSlot()
    def exportAnnAsDataTable(self):

        if self.activeviewer.image is None:
            box = QMessageBox()
            box.setText("A map is needed to export labels. Load a map or a project.")
            box.exec()
            return

        self.export_widget = QtExportAnnAsTable(self)
        self.export_widget.setWindowModality(Qt.NonModal)
        self.export_widget.show()
        self.export_widget.mode[str].connect(self.exportTableMode)
        self.export_widget.btnOk.clicked.connect(self.closeExportWidget)
        self.export_widget.closewidget.connect(self.closeExportWidget)

    @pyqtSlot(str)
    def exportTableMode(self, choice):

        filters = "CSV (*.csv) ;; All Files (*)"
        filename, _ = QFileDialog.getSaveFileName(self, "Output file", self.activeviewer.image.name + ".csv", filters)
        imagename = os.path.basename(self.activeviewer.channel.filename)
        if filename:
            self.activeviewer.annotations.export_data_table(self.project, self.activeviewer.image, imagename, filename, choice)

            if self.export_widget is not None:
                msgBox = QMessageBox(self.export_widget)
            else:
                msgBox = QMessageBox(self)
            
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("Data table exported successfully!")
            msgBox.exec()
            return


    @pyqtSlot()
    def closeExportWidget(self):

        self.export_widget = None
        self.setTool("MOVE")

    def importAnnPointsFromCoralNet(self):
        """
        Import points annotations from Coralnet.
        """

        if self.activeviewer:
            if not self.activeviewer.image:
                box = QMessageBox()
                box.setText("A loaded project is needed to import annotated points.")
                box.exec()
                return

        filters = "CSV (*.csv)"
        filename, _ = QFileDialog.getOpenFileName(self, "Open .CSV file", self.taglab_dir, filters)
        if filename:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.disableSplitScreen()
            self.activeviewer.annotations.openCoralNetCSV(filename, self.activeviewer.image.name)

            self.updateAfterImport()  # update viewer and panels

            QApplication.restoreOverrideCursor()

    def exportAnnPointsForCoralNet(self):
        """
        Export point annotations such that can be uploaded on CoralNet.
        """

        if self.activeviewer:
            if not self.activeviewer.image:
                box = QMessageBox()
                box.setText("A loaded project is needed to export annotated points.")
                box.exec()
                return

            folder_name = QFileDialog.getExistingDirectory(self, "Choose a Folder for the export", "")
            if folder_name:

                working_area = self.project.working_area

                # expand the working area to consider points inside it
                pad = 10

                top = working_area[0] - pad
                left = working_area[1] - pad
                right = left + working_area[2] + pad
                bottom = top + working_area[3] + pad

                orthoimage = self.viewerplus.image.getRGBChannel().qimage

                if top < 0:
                    top = 0

                if left < 0:
                    left = 0

                if right > orthoimage.width():
                    right = orthoimage.width()

                if bottom > orthoimage.height():
                    bottom = orthoimage.height()

                w = right - left
                h = bottom - top

                BASE_SIZE = 1000

                w_step = int(w / BASE_SIZE)
                h_step = int(h / BASE_SIZE)

                w_size = int(w / w_step) + 1
                h_size = int(h / h_step) + 1

                # dataframe containing all the annotated points
                df = None

                # save the tiles
                for j in range(h_step):
                    for i in range(w_step):
                        x1 = left + w_size * i
                        y1 = top + h_size * j
                        bbox = [y1, x1, w_size, h_size]

                        img_tile = genutils.cropQImage(orthoimage, bbox)

                        idx = i + j * w_step
                        filename = os.path.join(folder_name, self.viewerplus.image.name) + "_tile{:04d}_offx={:05d}_offy={:05d}.png".format(idx, x1, y1)
                        img_tile.save(filename)

                        df2 = self.viewerplus.image.annotations.export_annotation_points_inside_an_area(idx, filename, bbox)

                        if df is None:
                            df = df2
                        else:
                            df = pd.concat([df, df2], ignore_index=True)

                # save the metadata (annotated) points)
                filename = os.path.join(folder_name, self.viewerplus.image.name) + ".csv"
                df.to_csv(filename, sep=',', index=False)


    @pyqtSlot()
    def exportAnnAsMap(self):

        if self.activeviewer:
            if not self.activeviewer.image:
                box = QMessageBox()
                box.setText("A map is needed to export labels. Load a map or a project.")
                box.exec()
                return

            filters = "PNG (*.png) ;; All Files (*)"
            filename, _ = QFileDialog.getSaveFileName(self, "Output file", "", filters)

            if filename:
                if not filename.endswith('.png'):
                    filename += '.png'

                QApplication.setOverrideCursor(Qt.WaitCursor)

                size = QSize(self.activeviewer.image.width, self.activeviewer.image.height)
                self.activeviewer.annotations.export_image_data_for_Scripps(size, filename, self.project)

                QApplication.restoreOverrideCursor()

                msgBox = QMessageBox(self)
                msgBox.setWindowTitle(self.TAGLAB_VERSION)
                msgBox.setText("Map exported successfully!")
                msgBox.exec()


    @pyqtSlot()
    def exportHistogramFromAnn(self):

        if self.activeviewer is not None:

            histo_widget = QtHistogramWidget(self.activeviewer.annotations, self.project.labels,
                                             self.activeviewer.image.pixelSize(),
                                             self.activeviewer.image.acquisition_date, self.project.working_area, self)
            histo_widget.setWindowModality(Qt.WindowModal)
            histo_widget.show()

    @pyqtSlot()
    def exportAnnAsShapefiles(self):

        if self.activeviewer is None:
            return

        if self.activeviewer.image is not None:
            if not Georeference.isGeoreferenced(self.activeviewer.image):
                box = QMessageBox()
                box.setText("This map is not georeferenced. Georeference it with Project > Georeference Map.")
                box.exec()
                return

        filters = "SHP (*.shp)"
        output_filename, _ = QFileDialog.getSaveFileName(self, "Save Shapefile as", self.taglab_dir, filters)

        if output_filename:
            blobs = self.activeviewer.annotations.seg_blobs
            gf = Georeference.get(self.activeviewer.image)
            rasterops.write_shapefile(self.project, self.activeviewer.image, blobs, gf, output_filename)

            msgBox = QMessageBox(self)
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("Shapefile exported successfully!")
            msgBox.exec()
            return

    @pyqtSlot()
    def exportGeoPackage(self):
        """
        File > Export > Export Regions As GeoPackage (ArcGIS): source/GeoExport.py, in the background.
        """
        if len(self.project.images) == 0:
            box = QMessageBox()
            box.setText("Add a map to the project first (Project > Add New Map).")
            box.exec()
            return
        if not any(Georeference.isGeoreferenced(image) for image in self.project.images):
            box = QMessageBox()
            box.setText("No map of the project is georeferenced. Georeference one with Project > Georeference "
                        "Map (from a file georeferenced in ArcGIS Pro, or from coordinates), then export again.")
            box.exec()
            return

        active = self.activeviewer.image if self.activeviewer is not None else None
        dialog = QtGeoPackageExportWidget(self.project, self.taglab_dir, active, parent=self)
        if dialog.exec() != QDialog.Accepted:
            return
        images, filename, options = dialog.selectedImages(), dialog.filename(), dialog.options()

        def job(progress, stop):
            return GeoExport.exportGeoPackage(self.project, images, filename, options,
                                              progress=lambda p, text="": progress(p), stop=stop)

        try:
            report, stopped = self.runInBackground("Exporting to GeoPackage..", job)
        except GeoExport.GeoExportError as e:
            box = QMessageBox(self)
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText(str(e))
            box.exec()
            return

        if stopped or report is None:
            box = QMessageBox(self)
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("Export stopped: the GeoPackage was not written.")
            box.exec()
            return

        logfile.info("[GEOPACKAGE] {}: {}".format(report["file"], ", ".join(
            "{} {}".format(layer["name"], layer["count"]) for layer in report["layers"])))
        box = QMessageBox(self)
        box.setWindowTitle(self.TAGLAB_VERSION)
        box.setText(GeoExport.reportText(report))
        box.exec()

    @pyqtSlot()
    def exportAnnAsDXF(self):
        # Check if activeviewer is set and contains necessary data
        if self.activeviewer is None:
            return
        if self.activeviewer.image is None:
            return
        # Show the DXF export dialog
        optionsDialog = QtDXFExport(self)
        optionsDialog.setWindowModality(Qt.WindowModal)
        optionsDialog.show()

    @pyqtSlot()
    def exportAnnAsSVG(self):
        # Check if activeviewer is set and contains necessary data
        if self.activeviewer is None:
            return
        if self.activeviewer.image is None:
            return
        # Show the SVG export dialog
        optionsDialog = QtSVGExport(self)
        optionsDialog.setWindowModality(Qt.WindowModal)
        optionsDialog.show()


    @pyqtSlot()
    def exportGeoRefLabelMap(self):

        if self.activeviewer is None:
            return

        if self.activeviewer.image is None:
            box = QMessageBox()
            box.setText("A map is needed to import labels. Load a map or a project.")
            box.exec()
            return

        if not Georeference.isGeoreferenced(self.activeviewer.image):
            box = QMessageBox()
            box.setText("This map is not georeferenced. Georeference it with Project > Georeference Map.")
            box.exec()
            return

        filters = "Tiff (*.tif *.tiff) ;; All Files (*)"
        output_filename, _ = QFileDialog.getSaveFileName(self, "Output GeoTiff", "", filters)

        if output_filename:

            QApplication.setOverrideCursor(Qt.WaitCursor)

            size = QSize(self.activeviewer.image.width, self.activeviewer.image.height)
            label_map_img = self.activeviewer.annotations.create_label_map(size, self.project.labels, None)
            label_map_np = genutils.qimageToNumpyArray(label_map_img)
            georef_filename = Georeference.get(self.activeviewer.image)
            outfilename = os.path.splitext(output_filename)[0]
            rasterops.saveGeorefLabelMap(label_map_np, georef_filename, self.project.working_area, outfilename)

            QApplication.restoreOverrideCursor()

            msgBox = QMessageBox(self)
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("GeoTiff exported successfully!")
            msgBox.exec()

    pyqtSlot()
    def exportGeoRefImage(self):

        if self.activeviewer is None:
            return

        if self.activeviewer.image is None:
            box = QMessageBox()
            box.setText("A map is needed to import labels. Load a map or a project.")
            box.exec()
            return

        if not Georeference.isGeoreferenced(self.activeviewer.image):
            box = QMessageBox()
            box.setText("This map is not georeferenced. Georeference it with Project > Georeference Map.")
            box.exec()
            return

        filters = "Tiff (*.tif *.tiff) ;; All Files (*)"
        output_filename, _ = QFileDialog.getSaveFileName(self, "Output GeoTiff", "", filters)

        if output_filename:
            QApplication.setOverrideCursor(Qt.WaitCursor)

            myimage_np = genutils.qimageToNumpyArray(self.activeviewer.image.getRGBChannel().qimage)
            georef_filename = Georeference.get(self.activeviewer.image)
            outfilename = os.path.splitext(output_filename)[0]
            rasterops.saveGeorefLabelMap(myimage_np, georef_filename, self.project.working_area, outfilename)

            QApplication.restoreOverrideCursor()

            msgBox = QMessageBox(self)
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("GeoTiff exported successfully!")
            msgBox.exec()


    @pyqtSlot()
    def exportAnnAsTrainingDataset(self):

        if self.activeviewer is not None:
            if self.activeviewer.image is not None:
                if self.newDatasetWidget is None:

                    if not self.activeviewer.image.export_dataset_area:
                        self.activeviewer.image.export_dataset_area = [0, 0 , self.activeviewer.img_map.width(), self.activeviewer.img_map.height()]

                    annotations = self.activeviewer.annotations
                    self.newDatasetWidget = QtNewDatasetWidget(self.activeviewer.image.export_dataset_area, parent=self)
                    # Set default tile prefix to current image name (without extension)
                    default_prefix = os.path.splitext(self.activeviewer.image.name)[0]
                    self.newDatasetWidget.setTilePrefix(default_prefix)
                    self.newDatasetWidget.setWindowModality(Qt.NonModal)
                    self.newDatasetWidget.btnChooseExportArea.clicked.connect(self.enableAreaSelection)
                    self.newDatasetWidget.btnExport.clicked.connect(self.exportNewDataset)
                    self.newDatasetWidget.btnMergeClasses.clicked.connect(self.openClassMerge)
                    self.newDatasetWidget.btnCancel.clicked.connect(self.disableAreaSelection)
                    self.newDatasetWidget.closed.connect(self.disableAreaSelection)
                    select_area_tool = self.activeviewer.tools.tools["SELECTAREA"]
                    select_area_tool.setAreaStyle("EXPORT_DATASET")
                    genutils.disconnectSignal(select_area_tool, "rectChanged", select_area_tool.rectChanged)
                    select_area_tool.rectChanged[int, int, int, int].connect(self.updateExportDatasetArea)

                self.updateMergeSummary()
                self.newDatasetWidget.show()

    # project.metadata key of the classes merged in the exported datasets: {"map": {class: exported name},
    # "colors": {new name: [r, g, b]}}
    DATASET_MERGES_KEY = "dataset_class_merges"

    def datasetClasses(self):
        """
        {class: regions} of the visible, non-Empty regions of the active map (the classes a dataset export paints).
        """
        counts = {}
        for blob in self.activeviewer.annotations.seg_blobs:
            if blob.class_name != "Empty" and blob.qpath_gitem is not None and blob.qpath_gitem.isVisible():
                counts[blob.class_name] = counts.get(blob.class_name, 0) + 1
        return counts

    def storedClassMerges(self):

        merges = self.project.metadata.get(self.DATASET_MERGES_KEY)
        if not isinstance(merges, dict):
            return {"map": {}, "colors": {}}
        return {"map": dict(merges.get("map", {})),
                "colors": {name: list(color) for name, color in merges.get("colors", {}).items()}}

    def classMergesForMap(self, counts):
        """
        The stored merges limited to the given classes (those of the map to export).
        """
        merges = self.storedClassMerges()
        class_map = {name: target for name, target in merges["map"].items() if name in counts}
        targets = set(class_map.values())
        colors = {name: color for name, color in merges["colors"].items() if name in targets}
        return {"map": class_map, "colors": colors}

    def updateMergeSummary(self):

        if self.newDatasetWidget is not None and self.activeviewer is not None and self.activeviewer.image is not None:
            counts = self.datasetClasses()
            merges = self.classMergesForMap(counts)
            names = sorted(counts.keys())
            self.newDatasetWidget.setMergeSummary(mergeSummary(names, merges["map"], short=True),
                                                  mergeSummary(names, merges["map"]))

    @pyqtSlot()
    def openClassMerge(self):
        """
        Export New Training Dataset > Merge classes...: chooses the name each class is exported with (stored in the
        project, used by exportNewDataset).
        """
        if self.activeviewer is None or self.activeviewer.image is None:
            return

        counts = self.datasetClasses()
        if len(counts) == 0:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText("There are no classified regions on this map.")
            msgBox.exec()
            return

        dialog = QtClassMergeWidget(self.project.labels, counts, self.classMergesForMap(counts),
                                    parent=self.newDatasetWidget)
        dialog.setWindowModality(Qt.ApplicationModal)
        if dialog.exec_() != QDialog.Accepted:
            return

        chosen = dialog.merges()
        # the merges of classes that are not on this map are kept
        stored = self.storedClassMerges()
        class_map = {name: target for name, target in stored["map"].items() if name not in counts}
        class_map.update(chosen["map"])
        targets = set(class_map.values())
        colors = {name: color for name, color in stored["colors"].items() if name in targets}
        colors.update(chosen["colors"])
        if len(class_map) > 0:
            self.project.metadata[self.DATASET_MERGES_KEY] = {"map": class_map, "colors": colors}
        else:
            self.project.metadata.pop(self.DATASET_MERGES_KEY, None)

        summary = mergeSummary(sorted(counts.keys()), chosen["map"])
        logfile.info("[DATASET] Class merges for '{:s}': {:s}".format(self.activeviewer.image.name,
                                                                     summary.replace("\u2192", "->")))
        self.updateMergeSummary()

    @pyqtSlot(int, int, int, int)
    def updateExportDatasetArea(self, x, y, width, height):

        # NOTE: area is in the form of [top, left, width, height]
        self.newDatasetWidget.setAreaToExport(y, x, width, height)


    @pyqtSlot()
    def exportNewDataset(self):

        if self.activeviewer is not None and self.newDatasetWidget is not None:

            if self.newDatasetWidget.getDatasetFolder() == "":
                msgBox = QMessageBox()
                msgBox.setWindowTitle(self.TAGLAB_VERSION)
                msgBox.setText("Please, choose a folder to export the dataset.")
                msgBox.exec()
                return

            target_classes = training.createTargetClasses(self.activeviewer.annotations)

            # classes merged (or left out) in the tiles: the stored merges of the classes on this map, with labels
            # for the new names (added to the project after the export)
            class_counts = self.datasetClasses()
            merges = self.classMergesForMap(class_counts)
            class_map = merges["map"]
            errors = mergeErrors(self.project.labels, class_map, merges["colors"])
            if len(errors) > 0:
                msgBox = QMessageBox()
                msgBox.setWindowTitle(self.TAGLAB_VERSION)
                msgBox.setIcon(QMessageBox.Warning)
                msgBox.setText("The class merges can't be used:\n\n" + "\n".join(errors) +
                               "\n\nFix them with Merge classes...")
                msgBox.exec()
                return
            export_labels = exportLabels(self.project.labels, class_map, merges["colors"])
            target_classes = mergedTargetClasses(target_classes, class_map)

            # black is the color of the unlabeled background in the label images
            black_classes = NewDataset.classesWithBackgroundColor(target_classes, export_labels)
            if len(black_classes) > 0:
                msgBox = QMessageBox()
                msgBox.setWindowTitle(self.TAGLAB_VERSION)
                msgBox.setIcon(QMessageBox.Warning)
                msgBox.setText("These classes are filled with black: " + ", ".join(black_classes) + ".\n\n"
                               "Black is also the color of the unlabeled background in the exported labels, so in the "
                               "trained network they would absorb all the background. Change their color in the "
                               "Dictionary Editor before exporting.")
                btnExport = msgBox.addButton("Export anyway", QMessageBox.AcceptRole)
                msgBox.addButton(QMessageBox.Cancel)
                msgBox.setDefaultButton(QMessageBox.Cancel)
                msgBox.exec()
                if msgBox.clickedButton() != btnExport:
                    return

            QApplication.setOverrideCursor(Qt.WaitCursor)
            self.setupProgressBar()

            self.progress_bar.hidePerc()
            self.progress_bar.setMessage("Export new dataset (setup)..")
            QApplication.processEvents()

            self.activeviewer.image.export_dataset_area = self.newDatasetWidget.getAreaToExport()

            # the image shown in the active viewer is the one exported
            current_image = self.activeviewer.image

            new_dataset = NewDataset(self.activeviewer.img_map, export_labels, current_image,
                                     tile_size=1024, step=512, data_format=self.newDatasetWidget.comboDataFormat.currentText(),
                                     class_map=class_map)

            new_dataset.createLabelImage(export_labels)
            new_dataset.computeFrequencies(target_classes)
            target_pixel_size = self.newDatasetWidget.getTargetScale()

            area_to_export = self.activeviewer.image.export_dataset_area.copy()

            check_size = new_dataset.exportAreaCropAndRescale(self.activeviewer.image.pixelSize(), target_pixel_size,
                                                              area_to_export)

            if check_size is False:
                msgBox = QMessageBox()
                msgBox.setWindowTitle(self.TAGLAB_VERSION)
                msgBox.setText("The image to export is too big. Check the target pixel size.")
                msgBox.exec()
                self.deleteProgressBar()
                self.deleteNewDatasetWidget()
                self.disableAreaSelection()
                QApplication.restoreOverrideCursor()
                return

            # create training, validation and test areas

            self.progress_bar.setMessage("Select area and cut tiles (it could take long)..")
            self.progress_bar.setProgress(25.0)
            QApplication.processEvents()

            mode = self.newDatasetWidget.getSplitMode()
            new_dataset.setupAreas(mode.upper(), target_classes)

            # cut the tiles
            #flag_oversampling = self.newDatasetWidget.checkOversampling.isChecked()
            flag_oversampling = False  # disable for now

            self.progress_bar.setProgress(50.0)
            QApplication.processEvents()
            #
            # if flag_oversampling is True:
            #     # FIXME: oversampling requires to be rewritten taking into account that target_classes is a dictionary now.
            #     class_to_sample, radii = new_dataset.computeRadii(target_classes)
            #     new_dataset.cut_tiles(regular=False, oversampling=True, classes_to_sample=class_to_sample, radii=radii)
            # else:
            new_dataset.cut_tiles(regular=True, oversampling=False, classes_to_sample=None, radii=None)

            flag_save = self.newDatasetWidget.checkShowTiles.isChecked()
            if flag_save:
                new_dataset.save_samples("tiles_cut.png", show_tiles=True, show_areas=True, radii=None)

            # export the tiles
            self.progress_bar.setMessage("Export tiles (it could take long)..")
            self.progress_bar.setProgress(75.0)
            QApplication.processEvents()

            basename = self.newDatasetWidget.getDatasetFolder()
            tilename = self.newDatasetWidget.getTilePrefix()
            new_dataset.export_tiles(basename=basename, tilename=tilename)

            # save the target pixel size
            target_pixel_size_file = os.path.join(basename, "target-pixel-size.txt")
            fl = open(target_pixel_size_file, "w")
            fl.write(str(target_pixel_size))
            fl.close()

            added, exported_classes = self.saveDatasetClasses(basename, class_counts, class_map, export_labels)

            self.deleteProgressBar()
            self.deleteNewDatasetWidget()

            self.disableAreaSelection()

            QApplication.restoreOverrideCursor()

            text = "Dataset exported to {:s}: {:d} classes (listed in its classes.json).".format(basename, exported_classes)
            if len(added) > 0:
                text += ("\n\nLabels added to the project: " + ", ".join(added) + ". Save the project to keep them "
                         "(Train Your Network reads the classes from the dataset itself).")
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText(text)
            msgBox.exec()

    def saveDatasetClasses(self, folder, class_counts, class_map, export_labels):
        """
        After a dataset export: the new names of merged classes become labels of the project (they show the merged
        classes on the maps), and classes.json in the dataset folder lists each exported class, its colour and the
        classes it was made of (Train Your Network reads the classes from it). It returns the labels added and the
        number of exported classes.
        """
        added = []
        for name in sorted(set(class_map.values())):
            if name != BACKGROUND and name not in self.project.labels and name in export_labels:
                self.project.labels[name] = export_labels[name]
                added.append(name)
        if len(added) > 0:
            self.labels_widget.active_image = None
            self.labels_widget.setLabels(self.project, self.activeviewer.image)

        groups = {}
        for name in sorted(class_counts.keys()):
            groups.setdefault(class_map.get(name, name), []).append(name)
        left_out = groups.pop(BACKGROUND, [])
        classes = []
        for name in sorted(groups.keys()):
            label = export_labels.get(name)
            classes.append({"name": name, "color": list(label.fill) if label is not None else None,
                            "from": groups[name]})
        data = {"map": self.activeviewer.image.name, "classes": classes, "background": left_out}
        with open(os.path.join(folder, "classes.json"), "w") as f:
            json.dump(data, f, indent=2)

        summary = mergeSummary(sorted(class_counts.keys()), class_map)
        logfile.info("[DATASET] Exported '{:s}' to {:s}: {:s}; labels added to the project: {:s}".format(
            self.activeviewer.image.name, folder, summary.replace("\u2192", "->"), ", ".join(added) if added else "none"))

        return added, len(classes)

    @pyqtSlot()
    def trainNewNetwork(self):

        dataset_folder = self.trainYourNetworkWidget.getDatasetFolder()

        self.setupProgressBar()
        self.progress_bar.hidePerc()
        self.progress_bar.setMessage("Dataset setup..")
        QApplication.processEvents()

        # CLASSES TO RECOGNIZE (label name - label code)
        labels_folder = os.path.join(dataset_folder, "training")
        labels_folder = os.path.join(labels_folder, "labels")

        target_classes = self.trainYourNetworkWidget.getTargetClasses()
        num_classes = len(target_classes)

        # the colours of the classes in the label images: the dataset's own classes (classes.json), else the labels
        # of the open project
        training_labels = self.trainYourNetworkWidget.trainingLabels()
        self.training_labels = training_labels

        # GO TRAINING GO...
        nepochs = self.trainYourNetworkWidget.getEpochs()
        nepochs_stage1, nepochs_stage2, nepochs_stage3 = self.trainYourNetworkWidget.getEpochsPerStage()
        training_mode = self.trainYourNetworkWidget.getTrainingMode()
        optimizer_name = self.trainYourNetworkWidget.getOptimizer().upper()
        lr = self.trainYourNetworkWidget.getLR()
        L2 = self.trainYourNetworkWidget.getWeightDecay()
        batch_size = self.trainYourNetworkWidget.getBatchSize()

        if training_mode == "Preset 1":
            freeze_strategy = False
        else:
            freeze_strategy = True

        classifier_name = self.trainYourNetworkWidget.editNetworkName.text()
        network_name = self.trainYourNetworkWidget.editNetworkName.text() + ".net"
        network_filename = os.path.join(os.path.join(self.taglab_dir, "models"), network_name)

        # training folders
        train_folder = os.path.join(dataset_folder, "training")
        images_dir_train = os.path.join(train_folder, "images")
        labels_dir_train = os.path.join(train_folder, "labels")

        val_folder = os.path.join(dataset_folder, "validation")
        images_dir_val = os.path.join(val_folder, "images")
        labels_dir_val = os.path.join(val_folder, "labels")

        try:
            dataset_train_info, train_loss_values, val_loss_values = training.trainingNetwork(images_dir_train, labels_dir_train,
                                                                                              images_dir_val, labels_dir_val,
                                                                                              training_labels, target_classes, num_classes,
                                                                                              save_network_as=network_filename, classifier_name=classifier_name,
                                                                                              epochs=nepochs, epochs_stage1=nepochs_stage1, epochs_stage2=nepochs_stage2, batch_sz=batch_size, batch_mult=4, validation_frequency=2,
                                                                                              loss_to_use="FOCAL_TVERSKY", epochs_switch=0, epochs_transition=0,
                                                                                              learning_rate=lr, L2_penalty=L2, tversky_alpha=0.6, tversky_gamma=0.75,
                                                                                              optimiz=optimizer_name, freeze_strategy=freeze_strategy, flag_shuffle=True, flag_training_accuracy=False,
                                                                                              progress=self.progress_bar,
                                                                                              ignore_unannotated=self.trainYourNetworkWidget.getIgnoreUnannotated())

            ##### TEST

            test_folder = os.path.join(dataset_folder, "test")
            images_dir_test = os.path.join(test_folder, "images")
            labels_dir_test = os.path.join(test_folder, "labels")

            output_folder = os.path.join(dataset_folder, "predictions")
            if os.path.exists(output_folder):
                shutil.rmtree(output_folder, ignore_errors=True)

            os.mkdir(output_folder)

            self.progress_bar.hidePerc()
            self.progress_bar.setMessage("Test network..")
            QApplication.processEvents()

            metrics = training.testNetwork(images_dir_test, labels_dir_test, labels_dictionary=training_labels,
                                           target_classes=dataset_train_info.dict_target, dataset_train=dataset_train_info,
                                           network_filename=network_filename, output_folder=output_folder,
                                           progress=self.progress_bar)
        except Exception:
            # the error is shown to the user by the global exception hook
            self.deleteProgressBar()
            raise

        # info about the classifier created
        self.classifier_name = classifier_name
        self.network_name = network_name
        self.dataset_train_info = dataset_train_info

        self.deleteProgressBar()
        self.deleteTrainYourNetworkWidget()

        self.trainResultsWidget = QtTrainingResultsWidget(dataset_train_info.dict_target,
                                                          metrics, train_loss_values, val_loss_values,
                                                          images_dir_test, labels_dir_test, output_folder,
                                                          parent=self)
        self.trainResultsWidget.btnConfirm.clicked.connect(self.confirmTraining)
        self.trainResultsWidget.setAttribute(Qt.WA_DeleteOnClose)
        self.trainResultsWidget.setWindowModality(Qt.WindowModal)
        self.trainResultsWidget.show()

    @pyqtSlot()
    def confirmTraining(self):
        """
        It saves the classifier created with the Train-Your-Network feature.
        """

        new_classifier = dict()
        new_classifier["Classifier Name"] = self.classifier_name
        new_classifier["Weights"] = self.network_name
        new_classifier["Num. Classes"] = self.dataset_train_info.num_classes
        new_classifier["Classes"] = self.dataset_train_info.dict_target
        # the colours of its classes, so that it can be applied to a project that has no labels for them
        labels = getattr(self, "training_labels", None) or self.project.labels
        new_classifier["Colors"] = {name: [int(c) for c in labels[name].fill]
                                    for name in self.dataset_train_info.dict_target
                                    if name != "Background" and name in labels}

        # scale
        target_pixel_size_file = os.path.join(self.trainResultsWidget.dataset_folder, "target-pixel-size.txt")
        fl = open(target_pixel_size_file, "r")
        line = fl.readline()
        fl.close()
        target_pixel_size = float(line)
        new_classifier["Scale"] = target_pixel_size

        new_classifier["Average Norm."] = list(self.dataset_train_info.dataset_average)

        # update config file
        self.available_classifiers.append(new_classifier)
        newconfig = dict()
        newconfig["Available Classifiers"] = self.available_classifiers
        str = json.dumps(newconfig)
        newconfig_filename = os.path.join(self.taglab_dir, "config.json")
        f = open(newconfig_filename, "w")
        f.write(str)
        f.close()

        self.trainResultsWidget.close()
        self.trainResultsWidget = None


    @pyqtSlot()
    def trainYourNetwork(self):

        if self.trainYourNetworkWidget is None:
            self.trainYourNetworkWidget = QtTYNWidget(self.project.labels, self.TAGLAB_VERSION, parent=self)
            self.trainYourNetworkWidget.setWindowModality(Qt.WindowModal)
            self.trainYourNetworkWidget.launchTraining.connect(self.trainNewNetwork)
        # a dictionary loaded since the dialog was created replaces the labels: find the classes again
        self.trainYourNetworkWidget.setProjectLabels(self.project.labels)
        self.trainYourNetworkWidget.show()


    @pyqtSlot()
    def openDatasetManager(self):

        if self.datasetManagerWidget is None:
            self.datasetManagerWidget = QtDatasetManagerWidget(self.project.labels, self.TAGLAB_VERSION, parent=self)
            self.datasetManagerWidget.setWindowModality(Qt.WindowModal)
            # self.trainYourNetworkWidget.launchTraining.connect(self.trainNewNetwork)
        self.datasetManagerWidget.show()

    @pyqtSlot()
    def exportClippedRaster(self):

        if self.activeviewer is None:
            return

        # the depth is clipped - get the file name of the GeoTiff which stores it
        input_tiff = ""
        if self.activeviewer.image is not None:
            for channel in self.activeviewer.image.channels:
                if channel.type == "DEM":
                    input_tiff = channel.filename

        if input_tiff == "":
            box = QMessageBox()
            box.setText("DEM not found! You need to load a DEM to export a clipped version of it.")
            box.exec()
            return

        filters = " TIFF (*.tif *.tiff)"
        output_filename, _ = QFileDialog.getSaveFileName(self, "Save raster as", self.taglab_dir, filters)

        if output_filename:

            QApplication.setOverrideCursor(Qt.WaitCursor)

            if self.project.working_area is None:
                blobs = self.activeviewer.annotations.seg_blobs
            else:
                blobs = self.activeviewer.annotations.calculate_inner_blobs(self.project.working_area)

            # the map's georeference (TagLab's or the files'); without one, the DEM file's own grid
            gf = Georeference.get(self.activeviewer.image) or input_tiff
            rasterops.saveClippedTiff(input_tiff, blobs, gf, output_filename)

            QApplication.restoreOverrideCursor()

    @pyqtSlot()
    def importViscorePointAnn(self):
        """
        Imports all point annotations to current map from a CSV file in from Viscore format.
        Asks the user for the scale, which should be the same as the orthomosaic...?
        """
        try:
            self.importViscorePoints = QtImportViscoreWidget(self)
            self.importViscorePoints.show()
        except Exception as e:
            print(f"{e}")

    @pyqtSlot()
    def importCoralNetPointAnn(self):
        """
        Imports all point annotations to current map from a CSV file in CoralNet format.
        This will automatically check the Name column and import only point annotations for it
        (either in the original orthomosaic or tile coordinate space). Excess information not
        important to CoralNet or TagLab are not imported (see Annotations.py)
        """
        box = QMessageBox()

        filters = "CSV (*.csv)"
        file_name, _ = QFileDialog.getOpenFileName(self, "Open A .CSV File", self.taglab_dir, filters)

        if os.path.exists(file_name):
            # Turn off split screen
            self.disableSplitScreen()
            try:
                QApplication.setOverrideCursor(Qt.WaitCursor)

                # Open the file, and draw all the points on viewer
                imported_points = self.activeviewer.annotations.importCoralNetCSVAnn(file_name,
                                                                                     self.project.labels,
                                                                                     self.activeviewer.image)

                self.labels_widget.setLabels(self.project, self.activeviewer.image)
                self.groupbox_blobpanel.blockSignals(True)

                for point in imported_points:
                    self.project.addPoint(self.activeviewer.image, point, notify=True)

                self.groupbox_blobpanel.blockSignals(False)
                self.activeviewer.drawAllPointsAnn()

                box.setText(f"Point annotations imported successfully!")
                box.exec()

            except Exception as e:
                box.setText(f"File provided not in CoralNet format! {e}")
                box.exec()
        else:
            box.setText("File path provided is not valid!")
            box.exec()

        QApplication.restoreOverrideCursor()

    @pyqtSlot()
    def exportCoralNetPointAnn(self):
        """
        Exports just a CSV in CoralNet format for all the point annotations in the
        user specified work area (or orthomosaic). The CSV will contain all information
        within the point's data attribute.
        """
        box = QMessageBox()

        # Default output folder
        output_dir = os.path.dirname(os.path.realpath(__file__))
        output_dir = f"{output_dir}\\temp"
        os.makedirs(output_dir, exist_ok=True)

        # User specifies output folder
        folder_name = QFileDialog.getExistingDirectory(self, "Choose a Folder for the export", output_dir)

        if not folder_name:
            return

        # Force split screen off
        self.disableSplitScreen()

        # Get the current image, and the points for it
        channel = self.activeviewer.image.getRGBChannel()
        annotations = self.activeviewer.annotations
        # TODO change how the working / sample area is passed
        #  to the export function (maybe via loop?) The export
        #   function expects a bbox, and will tile if larger
        #   than 8000.
        # Get the working area (if none, whole ortho is used)
        working_area = self.project.working_area

        try:
            QApplication.setOverrideCursor(Qt.WaitCursor)

            # Save all the annotations to a CSV file in the directory chosen
            csv_file = self.activeviewer.annotations.exportCoralNetCSVAnn(folder_name,
                                                                          channel,
                                                                          annotations,
                                                                          working_area)

            box.setText(f"Exported data to {os.path.basename(csv_file)}")
            box.exec()

        except Exception as e:
            box.setText(f"Failed to export data to CoralNet format! {e}")
            box.exec()

        QApplication.restoreOverrideCursor()

    @pyqtSlot()
    def exportCoralNetPointData(self):
        """
        Opens the ExportCoralNetDataWidget in a new window.
        """
        try:
            self.exportCoralNetData = QtExportCoralNetDataWidget(self)
            self.exportCoralNetData.show()
        except Exception as e:
            print(f"{e}")

    @pyqtSlot()
    def openCoralNetToolbox(self):
        """
        Opens the CoralNetToolbox Widget in a new window.
        """
        try:
            self.coralNetToolbox = QtCoralNetToolboxWidget(self)
            self.coralNetToolbox.show()
        except Exception as e:
            print(f"{e}")

    @pyqtSlot()
    def calculateAreaUsingSlope(self):

        if self.activeviewer is None:
            return

        # get the file name of the Tiff which stores the depth
        input_tiff = ""
        if self.activeviewer.image is not None:
            for channel in self.activeviewer.image.channels:
                if channel.type == "DEM":
                    input_tiff = channel.filename

        if input_tiff == "":
            box = QMessageBox()
            box.setText("DEM not found! You need a DEM to compute the surface area.")
            box.exec()
            return

        QApplication.setOverrideCursor(Qt.WaitCursor)

        georef_filename = self.activeviewer.image.georef_filename
        blobs = self.activeviewer.annotations.seg_blobs
        rasterops.calculateAreaUsingSlope(input_tiff, blobs, self.activeviewer.image.pixelSize())

        QApplication.restoreOverrideCursor()

        current_area_mode = self.compare_panel.comboboxAreaMode.currentText()
        self.updateAreaMode(current_area_mode.lower())

    def calculateDemMetrics(self):
        """
        Compute the DEM metrics (stored as region attributes) of the selected regions, or of all the regions
        of the active map if no region is selected. In the latter case the values of the whole plot (the working
        area, or the whole map) are computed too, and stored with the map (DemMetrics.computePlotMetrics).
        """

        if self.activeviewer is None or self.activeviewer.image is None:
            return

        image = self.activeviewer.image
        dem_channel = image.getDEMChannel()
        if dem_channel is None:
            box = QMessageBox()
            box.setText("DEM not found! You need a DEM to compute the DEM metrics.")
            box.exec()
            return

        whole_plot = len(self.activeviewer.selected_blobs) == 0
        if whole_plot:
            blobs = list(self.activeviewer.annotations.seg_blobs)
        else:
            blobs = list(self.activeviewer.selected_blobs)

        QApplication.setOverrideCursor(Qt.WaitCursor)
        self.setupProgressBar()
        self.progress_bar.showPerc()
        self.progress_bar.setMessage("Computing DEM metrics.. ")
        QApplication.processEvents()

        def progress(perc):
            self.progress_bar.setProgress(perc)
            QApplication.processEvents()

        summary = None
        plot = None
        try:
            dem_filename = os.path.join(self.taglab_dir, dem_channel.filename)
            if len(blobs) > 0:
                summary = DemMetrics.computeDemMetrics(dem_filename, blobs, image.pixelSize(), progress)
                warning = summary["warning"]
            else:
                reader = DemMetrics.DemReader(dem_filename, image.pixelSize())
                warning = DemMetrics.pixelSizeWarning(reader, image.pixelSize())
                reader.close()

            if whole_plot:
                self.progress_bar.setMessage("Computing plot rugosity.. ")
                self.progress_bar.setProgress(0.0)
                QApplication.processEvents()
                area, area_source = DemMetrics.plotArea(self.project.working_area, image.width, image.height)
                plot = DemMetrics.computePlotMetrics(dem_filename, area, image.pixelSize(), progress)
                plot["area_source"] = area_source
                image.metadata[DemMetrics.PLOT_METRICS_KEY] = plot
        finally:
            self.deleteProgressBar()
            QApplication.restoreOverrideCursor()

        txt = ""
        if summary is not None:
            DemMetrics.registerAttributes(self.project)
            self.groupbox_blobpanel.updateRegionAttributes(self.project.region_attributes)
            if self.blob_with_info_displayed is not None:
                self.updatePanelInfo(self.blob_with_info_displayed)

            current_area_mode = self.compare_panel.comboboxAreaMode.currentText()
            self.updateAreaMode(current_area_mode.lower())

            logfile.info("[DEM] DEM metrics computed for {:d} regions ({:d} skipped).".format(summary["processed"], summary["skipped"]))

            txt = "DEM metrics computed for {:d} regions.".format(summary["processed"])
            if summary["skipped"] > 0:
                txt += "\n{:d} regions were skipped: the DEM does not cover enough of them.".format(summary["skipped"])
            txt += "\nThe values are stored as region attributes (slope_deg, elev_*, relief_cm, height_cm, volume_cm3, " \
                   "rugosity) and they are exported in the data table and in the shapefile.\n\n"

        if plot is not None:
            logfile.info("[DEM] Plot metrics of the map '{:s}' ({:s}): {:s}".format(image.name, plot["area_source"],
                         str({k: v for k, v in plot.items() if k != "area_source"})))
            txt += self.plotMetricsText(plot)
        else:
            txt += "Only the selected regions were updated: the values of the whole plot are computed when no " \
                   "region is selected."

        if warning is not None:
            txt += "\n\nWARNING: " + warning
        box = QMessageBox()
        box.setWindowTitle(self.TAGLAB_VERSION)
        box.setText(txt)
        box.exec()

    def plotMetricsText(self, plot):
        """
        Description of the plot values computed by DemMetrics.computePlotMetrics, for the message.
        """

        if plot["rugosity"] is None:
            return "Plot ({:s}): the DEM does not cover it, so its values could not be computed.".format(plot["area_source"])

        def value(v, fmt):
            return "n/a" if v is None else fmt.format(v)

        txt = "Plot ({:s}): {:.2f} m² covered by the DEM ({:.1f}% of it).\n".format(
            plot["area_source"], plot["planar_m2"], 100.0 * plot["dem_coverage"])
        txt += "Rugosity: {:s} at the DEM resolution ({:.3f} mm), {:s} on {:.1f} mm cells.\n".format(
            value(plot["rugosity"], "{:.4f}"), plot["dem_mm"], value(plot["rugosity_1cm"], "{:.4f}"), plot["cell_mm"])
        txt += "Mean slope: {:s}° at the DEM resolution, {:s}° on {:.1f} mm cells.\n".format(
            value(plot["slope_deg"], "{:.1f}"), value(plot["slope_1cm"], "{:.1f}"), plot["cell_mm"])
        txt += "Relief: {:s} cm (above the overall tilt of the plot, without single spikes).\n\n".format(
            value(plot["relief_cm"], "{:.1f}"))
        txt += "The plot values are saved with the map (save the project). DEM > Export Plot Metrics (CSV) exports " \
               "them for all the maps."
        return txt

    @pyqtSlot()
    def exportPlotMetrics(self):
        """
        Export the plot values computed by Calculate DEM Metrics as CSV, one row per map.
        """

        if self.project is None or len(self.project.images) == 0:
            return

        computed = [img for img in self.project.images if DemMetrics.PLOT_METRICS_KEY in img.metadata]
        missing = [img.name for img in self.project.images if DemMetrics.PLOT_METRICS_KEY not in img.metadata]

        box = QMessageBox(self)
        box.setWindowTitle(self.TAGLAB_VERSION)
        if len(computed) == 0:
            box.setText("No plot values yet: run DEM > Calculate DEM Metrics, with no region selected, on each map.")
            box.exec()
            return

        filters = "CSV (*.csv)"
        filename, _ = QFileDialog.getSaveFileName(self, "Export plot metrics",
                                                  os.path.join(self.taglab_dir, "plot_metrics.csv"), filters)
        if not filename:
            return

        DemMetrics.exportPlotMetrics(filename, computed)

        # values computed on another area than the current plot (e.g. the working area changed since)
        changed = []
        for img in computed:
            area, _ = DemMetrics.plotArea(self.project.working_area, img.width, img.height)
            if list(img.metadata[DemMetrics.PLOT_METRICS_KEY]["area"]) != area:
                changed.append(img.name)

        txt = "Plot metrics of {:d} maps exported.".format(len(computed))
        if len(missing) > 0:
            txt += "\n\nMaps without plot values: " + ", ".join(missing) + \
                   ".\nRun DEM > Calculate DEM Metrics on them, with no region selected."
        if len(changed) > 0:
            txt += "\n\nThese maps were computed on another area than the current working area: " + \
                   ", ".join(changed) + ".\nRun DEM > Calculate DEM Metrics on them again."
        box.setText(txt)
        box.exec()

    #### CARRY-OVER OF THE REGIONS TO A NEW TIMEPOINT (source/CarryOver.py)

    def showImagePair(self, source_index, target_index):
        """
        Show the two maps in split screen (source on the left). Returns False if split screen cannot be enabled.
        """
        if self.split_screen_flag is False:
            self.enableSplitScreen()
            if self.split_screen_flag is False:
                return False

        if self.comboboxSourceImage.currentIndex() == source_index and \
                self.comboboxTargetImage.currentIndex() == target_index:
            return True

        # the two comboboxes never show the same map: change first the one that does not clash
        if self.comboboxSourceImage.currentIndex() == target_index:
            self.comboboxSourceImage.setCurrentIndex(source_index)
            self.comboboxTargetImage.setCurrentIndex(target_index)
        else:
            self.comboboxTargetImage.setCurrentIndex(target_index)
            self.comboboxSourceImage.setCurrentIndex(source_index)
        return True

    def channelQImage(self, image):
        channel = image.getRGBChannel()
        if channel.qimage is None:
            channel.loadData(self.taglab_dir)
        return channel.qimage

    def runInBackground(self, title, function):
        """
        Run function(progress, stop) in a worker thread, with a progress window and a Cancel button (see
        BackgroundWorker). The window stays responsive while this method waits. It returns (result, stopped); an
        error of the function is raised here.
        """
        progress = QProgressDialog(title, "Cancel", 0, 100, self)
        progress.setWindowTitle(self.TAGLAB_VERSION)
        progress.setWindowModality(Qt.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumWidth(400)
        # Cancel button and Esc key
        progress.canceled.connect(self.stopBackgroundWork)
        progress.rejected.connect(self.stopBackgroundWork)
        progress.setValue(0)

        worker = BackgroundWorker(function)
        self.background_worker = worker
        self.background_progress = progress
        worker.progressChanged.connect(self.setBackgroundProgress)

        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)

        loop = QEventLoop()
        thread.finished.connect(loop.quit)
        progress.show()
        thread.start()
        loop.exec_()
        thread.wait()

        worker.progressChanged.disconnect(self.setBackgroundProgress)
        # closing a QProgressDialog emits canceled: with background_progress None it does not stop anything
        self.background_progress = None
        self.background_worker = None
        progress.close()

        if worker.error is not None:
            raise worker.error

        return worker.result, worker.stop_requested

    @pyqtSlot()
    def stopBackgroundWork(self):
        if self.background_worker is not None and self.background_progress is not None:
            self.background_worker.stop_requested = True
            self.background_progress.setLabelText("Stopping..")

    @pyqtSlot(float)
    def setBackgroundProgress(self, value):
        if self.background_progress is not None:
            if self.background_progress.wasCanceled():
                self.stopBackgroundWork()
            else:
                self.background_progress.setValue(int(value))

    @pyqtSlot()
    def openCarryOverDialog(self):

        if len(self.project.images) < 2:
            box = QMessageBox()
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("Carry Regions Over needs two maps of the same plot in the project: the annotated one and "
                        "the new one (aligned to it, for example with the Alignment Tool).")
            box.exec()
            return

        if self.split_screen_flag:
            source_index = self.comboboxSourceImage.currentIndex()
            target_index = self.comboboxTargetImage.currentIndex()
        else:
            source_index, target_index = 0, 1

        dialog = QtCarryOverWidget(self.project, source_index, target_index, parent=self)
        if dialog.exec_() != QDialog.Accepted:
            return

        self.runCarryOver(dialog.sourceIndex(), dialog.targetIndex(), dialog.selectedBlobs(), dialog.refit(),
                          dialog.useDem(), dialog.searchMm())

    def runCarryOver(self, source_index, target_index, blobs, refit=True, use_dem=False, search_mm=0.0):
        """
        Carry the given regions of the source map over to the target map (see source/CarryOver.py), then add them to
        the target map, match them in the comparison table and open the review panel. With search_mm > 0, colonies
        that were moved or turned by up to that distance (mm) are looked for.
        """
        if source_index == target_index or len(blobs) == 0:
            return

        if not self.showImagePair(source_index, target_index):
            box = QMessageBox()
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("Split screen cannot be enabled now (close the working area tool first).")
            box.exec()
            return

        self.closeCarryOverReview()
        source_image = self.project.images[source_index]
        target_image = self.project.images[target_index]

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            source_qimage = self.channelQImage(source_image)
            target_qimage = self.channelQImage(target_image)
            placement = CarryOver.computePlacement(source_image, target_image, source_qimage, target_qimage)
        finally:
            QApplication.restoreOverrideCursor()

        logfile.info("[CARRYOVER] {:s} -> {:s}: {:s} ({:s})".format(source_image.id, target_image.id,
                                                                     placement.method, placement.message))
        if placement.method != "same grid" or placement.warning is not None:
            txt = placement.message
            if placement.warning is not None:
                txt += "\n\nWARNING: " + placement.warning
            txt += "\n\nContinue?"
            reply = QMessageBox.question(self, self.TAGLAB_VERSION, txt, QMessageBox.Yes | QMessageBox.No)
            if reply != QMessageBox.Yes:
                return

        ctx = CarryOver.CarryOverContext(source_image, target_image, source_qimage, target_qimage, placement,
                                         self.taglab_dir, refit=refit, use_dem=use_dem, search_mm=search_mm,
                                         existing_blobs=target_image.annotations.seg_blobs)
        start = datetime.datetime.now()
        try:
            results, stopped = self.runInBackground(
                "Carrying {:d} regions over to {:s}..".format(len(blobs), target_image.name),
                lambda progress, stop: CarryOver.carryOver(blobs, ctx, progress, stop))
        finally:
            ctx.close()
        seconds = (datetime.datetime.now() - start).total_seconds()

        if stopped:
            logfile.info("[CARRYOVER] Stopped by the user.")
            box = QMessageBox()
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("Carry-over stopped: nothing has been added to the map.")
            box.exec()
            return

        logfile.info("[CARRYOVER] {:d} regions processed in {:.0f} s ({:d} found moved or turned).".format(
            len(results), seconds, sum(1 for r in results if r.relocation is not None)))
        self.addCarriedColonies(source_image, target_image, results, placement)

    def addCarriedColonies(self, source_image, target_image, results, placement):
        """
        Add the carried-over regions to the target map (shown in viewerplus2) as a single undo step, and match them
        in the comparison table.
        """
        viewer = self.viewerplus2
        carried = [r for r in results if r.blob is not None]
        matched = [r for r in results if r.existing_id is not None]
        not_covered = [r for r in results if r.blob is None and r.existing_id is None]

        CarryOver.registerAttributes(self.project)

        before = self.snapshotCorrespondences(target_image)
        source_index = self.project.images.index(source_image)
        target_index = self.project.images.index(target_image)
        table = self.project.getImagePairCorrespondences(source_index, target_index)
        new_table = table is None
        if new_table:
            table = self.project.createCorrespondencesTable(source_index, target_index)

        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            # ids assigned in one pass, never reusing the id of a deleted region (see Annotation.getFreeId)
            next_id = max(max([b.id for b in target_image.annotations.seg_blobs], default=-1) + 1,
                          target_image.annotations.next_id)
            reasons = self.carryover_reasons.setdefault(target_image.id, {})
            new_blobs = []
            for r in carried:
                r.blob.setId(next_id)
                next_id += 1
                viewer.addBlob(r.blob, selected=False, redraw=False)
                reasons[r.blob.id] = r.reasons
                new_blobs.append(r.blob)
            viewer.scene.invalidate()

            # the new regions are born in the other tables of the map; in this pair, each one is matched to its
            # region of the source map
            if len(new_blobs) > 0:
                self.project.updateCorrespondences("ADD", target_image, new_blobs, None)
            source_blobs = {b.id: b for b in source_image.annotations.seg_blobs}
            target_blobs = {b.id: b for b in target_image.annotations.seg_blobs}
            for r in carried:
                table.set([source_blobs[r.source_id]], [r.blob])
                # the doubtful colonies are highlighted in the comparison table
                r.blob.correspondence_to_check = r.status != CarryOver.STATUS_OK

            # a region already outlined on the new map is matched only if neither of the two is matched yet
            for r in matched:
                src = source_blobs[r.source_id]
                tgt = target_blobs[r.existing_id]
                rows1 = table.data[table.data['Blob1'] == src.id]
                rows2 = table.data[table.data['Blob2'] == tgt.id]
                if (rows1['Blob2'] < 0).all() and (rows2['Blob1'] < 0).all():
                    table.set([src], [tgt])

            if new_table:
                # the other regions are dead or born, as in Compute Automatic Matches
                in_table1 = set(table.data['Blob1'])
                in_table2 = set(table.data['Blob2'])
                for blob in source_image.annotations.seg_blobs:
                    if blob.id not in in_table1 and blob.class_name != "Empty":
                        table.set([blob], [])
                for blob in target_image.annotations.seg_blobs:
                    if blob.id not in in_table2 and blob.class_name != "Empty":
                        table.set([], [blob])

            self.project.updateGenets()

            # one undo step, which also restores the comparison tables (attached after saveUndo, which updates them)
            operation = viewer.undo_data.operation
            operation['carryover'] = True
            viewer.saveUndo()
            if viewer.undo_data.peekUndo() is operation:
                self.attachCorrespondencesUndo(operation, before, target_image)
        finally:
            QApplication.restoreOverrideCursor()

        # undo applies to the map with the new regions
        self.activeviewer = viewer
        self.inactiveviewer = self.viewerplus
        self.updatePanels()
        self.groupbox_blobpanel.updateRegionAttributes(self.project.region_attributes)
        if self.blob_with_info_displayed is not None:
            self.updatePanelInfo(self.blob_with_info_displayed)

        counts = {}
        for r in carried:
            counts[r.status] = counts.get(r.status, 0) + 1
        logfile.info("[CARRYOVER] {:d} carried {}, {:d} already on the map, {:d} not covered.".format(
            len(carried), counts, len(matched), len(not_covered)))

        txt = "{:d} regions carried over from {:s} to {:s}:\n".format(len(carried), source_image.name,
                                                                         target_image.name)
        txt += "    ok: {:d}\n    check: {:d}\n    possibly gone: {:d}".format(
            counts.get(CarryOver.STATUS_OK, 0), counts.get(CarryOver.STATUS_CHECK, 0),
            counts.get(CarryOver.STATUS_GONE, 0))
        if len(matched) > 0:
            txt += "\n\n{:d} colonies were already outlined on the new map: they are matched, not copied.".format(
                len(matched))
        if len(not_covered) > 0:
            txt += "\n\n{:d} regions are outside the new map or over its empty area: they are not copied.".format(
                len(not_covered))
        txt += "\n\n" + placement.message
        txt += "\n\nThe status is stored in the region attribute \"carryover\" (score in \"carry_conf\", old id in " \
               "\"carry_from\"). One Undo removes all the carried regions. Remember to save the project."
        box = QMessageBox()
        box.setWindowTitle(self.TAGLAB_VERSION)
        box.setText(txt)
        box.exec()

        if counts.get(CarryOver.STATUS_CHECK, 0) + counts.get(CarryOver.STATUS_GONE, 0) > 0:
            self.showCarryOverReview(source_image, target_image)

    @pyqtSlot()
    def openCarryOverReview(self):

        if self.split_screen_flag is False:
            box = QMessageBox()
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("Please, enable Split Screen and select the map the regions were carried over from (left) "
                        "and the new map (right).")
            box.exec()
            return

        source_image = self.viewerplus.image
        target_image = self.viewerplus2.image
        flagged = [b for b in target_image.annotations.seg_blobs
                   if b.data.get(CarryOver.ATTR_STATUS) in QtCarryOverReview.STATUS_ORDER]
        if len(flagged) == 0:
            box = QMessageBox()
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("No carried-over colonies to review on " + target_image.name + " (none is marked 'check', "
                        "'possibly gone' or 'kept').")
            box.exec()
            return

        self.showCarryOverReview(source_image, target_image)

    def showCarryOverReview(self, source_image, target_image):

        self.closeCarryOverReview()
        review = QtCarryOverReview(source_image, target_image, self.carryover_reasons.get(target_image.id, {}),
                                   parent=self)
        review.showColony[int, int].connect(self.showCarriedColony)
        review.keepColony[int].connect(self.keepCarriedColony)
        review.removeColony[int].connect(self.removeCarriedColony)
        review.moveColony[int].connect(self.moveCarriedColony)
        review.refitColony[int].connect(self.refitCarriedColony)
        review.closed.connect(self.carryOverReviewClosed)
        review.mouse_shortcut = self.mouseShortcut
        self.carryover_review = review
        # e.g. N is the shortcut of Regions > Create a Background Region: while reviewing it means "next colony"
        self.suspendShortcutsForReview()
        review.show()
        review.next()

    def closeCarryOverReview(self):
        if self.carryover_review is not None:
            review = self.carryover_review
            self.carryover_review = None
            review.close()
        self.restoreReviewShortcuts()

    @pyqtSlot()
    def carryOverReviewClosed(self):
        if self.sender() is self.carryover_review:
            self.carryover_review = None
            self.restoreReviewShortcuts()

    def carryOverReviewPair(self):
        """
        Show the two maps of the review panel; returns False (and closes the panel) if one of them is gone.
        """
        review = self.carryover_review
        if review is None:
            return False
        if review.source_image not in self.project.images or review.target_image not in self.project.images:
            self.closeCarryOverReview()
            return False
        return self.showImagePair(self.project.images.index(review.source_image),
                                  self.project.images.index(review.target_image))

    @pyqtSlot(int, int)
    def showCarriedColony(self, source_id, target_id):
        """
        Select the colony in both maps and zoom on it (the left map follows the right one).
        """
        if not self.carryOverReviewPair():
            return

        self.cancelRegionPoints()
        blob = self.viewerplus2.annotations.blobById(target_id)
        if blob is None:
            return

        self.viewerplus.resetSelection()
        self.viewerplus2.resetSelection()
        source_blob = self.viewerplus.annotations.blobById(source_id)
        if source_blob is not None:
            self.viewerplus.addToSelectedList(source_blob)
        self.viewerplus2.addToSelectedList(blob)

        # the colony takes about a third of the view
        viewer = self.viewerplus2
        top, left, w, h = [float(v) for v in blob.bbox]
        side = 3.0 * max(w, h, 20.0)
        zoom = min(viewer.viewport().width(), viewer.viewport().height()) / side
        viewer.zoom_factor = max(viewer.ZOOM_FACTOR_MIN, min(viewer.ZOOM_FACTOR_MAX, zoom))
        viewer.updateViewer()
        viewer.centerOn(left + w / 2.0, top + h / 2.0)
        viewer.viewChanged()

        self.activeviewer = viewer
        self.inactiveviewer = self.viewerplus
        self.updatePanelInfo(blob)

        corr = self.project.getImagePairCorrespondences(self.comboboxSourceImage.currentIndex(),
                                                        self.comboboxTargetImage.currentIndex())
        if corr is not None and self.compare_panel.model is not None:
            sourcecluster, targetcluster, rows = corr.findCluster(blob.id, is_source=False)
            self.compare_panel.selectRows(rows)

    @pyqtSlot(int)
    def keepCarriedColony(self, target_id):
        review = self.carryover_review
        if review is None:
            return
        blob = review.target_image.annotations.blobById(target_id)
        if blob is not None:
            blob.data[CarryOver.ATTR_STATUS] = CarryOver.STATUS_KEPT
            logfile.info("[CARRYOVER] Region {:d} kept.".format(blob.id))
            if self.blob_with_info_displayed is blob:
                self.updatePanelInfo(blob)

    @pyqtSlot(int)
    def removeCarriedColony(self, target_id):
        """
        Delete the colony from the new map (it becomes dead in the comparison table); Undo brings it back.
        """
        if not self.carryOverReviewPair():
            return

        self.cancelRegionPoints()
        viewer = self.viewerplus2
        blob = viewer.annotations.blobById(target_id)
        if blob is None:
            return

        viewer.tools.edit_points.reset()
        viewer.resetSelection()
        viewer.addToSelectedList(blob)
        # Undo of the deletion restores its match (deleteSelectedBlobs stores the rows)
        viewer.deleteSelectedBlobs()
        logfile.info("[CARRYOVER] Region {:d} removed.".format(target_id))

        self.activeviewer = viewer
        self.inactiveviewer = self.viewerplus
        if self.compare_panel.isVisible():
            self.compare_panel.setTable(self.project, self.comboboxSourceImage.currentIndex(),
                                        self.comboboxTargetImage.currentIndex())

    @pyqtSlot(int)
    def moveCarriedColony(self, target_id):
        """
        Select the colony in the new map and activate the Move Region tool (SHIFT + drag or the arrow keys, , and .
        to turn it, SHIFT + click / SHIFT + right click to correct its outline with positive / negative points).
        """
        if not self.carryOverReviewPair():
            return

        self.cancelRegionPoints()
        viewer = self.viewerplus2
        blob = viewer.annotations.blobById(target_id)
        if blob is None:
            return

        self.setTool("MOVEREGION")
        viewer.resetSelection()
        viewer.addToSelectedList(blob)
        self.activeviewer = viewer
        self.inactiveviewer = self.viewerplus
        viewer.setFocus()

    @pyqtSlot(int)
    def refitCarriedColony(self, target_id):
        """
        Re-fit the outline of the colony in the new map (refitSelectedRegions; its carry-over status does not change).
        """
        if not self.carryOverReviewPair():
            return

        self.cancelRegionPoints()
        viewer = self.viewerplus2
        blob = viewer.annotations.blobById(target_id)
        if blob is None:
            return

        self.activeviewer = viewer
        self.inactiveviewer = self.viewerplus
        self.refitSelectedRegions(viewer, [blob])
        if self.carryover_review is not None:
            self.carryover_review.refresh()

    def cancelRegionPoints(self):
        """
        Cancel the positive/negative points of the Move Region tool not confirmed yet (the region gets back its
        outline), e.g. when the review goes to another colony.
        """
        for viewer in (self.viewerplus, self.viewerplus2):
            tool = viewer.tools.tools.get("MOVEREGION")
            if tool is not None and tool.hasPoints():
                tool.reset()

    def freeRitmRefit(self):
        if self.ritm_refit is not None:
            self.ritm_refit.close()
            self.ritm_refit = None

    def refitSelectedRegions(self, viewer=None, blobs=None):
        """
        Re-fit the outlines of the regions (by default the selected regions of the active map) to the image as the
        carry-over does (CarryOver.RitmRefit.refit: RITM and GrabCut candidates around the outline, the one agreeing
        best is kept, so it can shrink or grow). A new outline is used only if it overlaps the old one enough and its
        area does not change too much (CarryOver.acceptRefit); a region whose old outline was kept is left unchanged.
        The regions keep their ids (so their matches), class and attributes; the DEM metrics are dropped. All the
        re-fits are one undo step. It returns the number of regions re-fitted.
        """
        viewer = self.activeviewer if viewer is None else viewer
        if viewer is None or viewer.image is None:
            return 0

        blobs = list(viewer.selected_blobs) if blobs is None else list(blobs)
        if len(blobs) == 0:
            box = QMessageBox()
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("Select the regions to re-fit first, then press SPACE.")
            box.exec()
            return 0

        # the image windows are read here (the map belongs to the GUI thread); RITM runs in the background
        qimage = self.channelQImage(viewer.image)
        jobs = []
        for blob in blobs:
            top, left, w, h = CarryOver.refitBox(blob, viewer.image.width, viewer.image.height)
            if w <= 0 or h <= 0:
                continue
            img = genutils.qimageToNumpyArray(genutils.cropQImage(qimage, [top, left, w, h]))
            mask = np.zeros((h, w), dtype=np.uint8)
            blob_mask = blob.getMask()
            bt, bl = int(blob.bbox[0]) - top, int(blob.bbox[1]) - left
            y0, x0 = max(0, bt), max(0, bl)
            y1, x1 = min(h, bt + blob_mask.shape[0]), min(w, bl + blob_mask.shape[1])
            if y1 > y0 and x1 > x0:
                mask[y0:y1, x0:x1] = blob_mask[y0 - bt:y1 - bt, x0 - bl:x1 - bl]
            jobs.append((blob, top, left, img, mask))

        if self.ritm_refit is None:
            self.ritm_refit = CarryOver.RitmRefit(self.taglab_dir)
        ritm = self.ritm_refit

        def work(progress, stop):
            results = []
            for i, (blob, top, left, img, mask) in enumerate(jobs):
                if stop():
                    break
                refitted = ritm.refit(img, mask)
                accepted, iou, ratio = CarryOver.acceptRefit(mask, refitted)
                if ritm.choice == "old outline":
                    accepted = False
                results.append((blob, top, left, refitted if accepted else None))
                progress(100.0 * (i + 1) / len(jobs))
            return results

        try:
            results, stopped = self.runInBackground("Re-fitting {:d} outline(s)..".format(len(jobs)), work)
        except Exception as e:
            logfile.error("[TOOL][MOVEREGION] Re-fit failed: " + str(e))
            box = QMessageBox()
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("The outlines could not be re-fitted:\n" + str(e))
            box.exec()
            return 0

        refitted_ids = []
        for blob, top, left, new_mask in results:
            if new_mask is None or viewer.annotations.blobById(blob.id) is not blob:
                continue
            new_blob = CarryOver.blobFromMask(new_mask, left, top)
            if new_blob is None:
                continue
            new_blob.inheritInfo(blob)
            viewer.updateBlob(blob, new_blob, selected=True, redraw=False)
            refitted_ids.append(blob.id)

        if len(refitted_ids) > 0:
            viewer.saveUndo()
            viewer.scene.invalidate()

        logfile.info("[TOOL][MOVEREGION] Re-fit: {:d} of {:d} region(s) re-fitted {}.".format(
            len(refitted_ids), len(blobs), refitted_ids))

        if len(refitted_ids) < len(blobs):
            txt = "{:d} of {:d} outline(s) re-fitted.".format(len(refitted_ids), len(blobs))
            if stopped:
                txt += "\n\nThe re-fit was stopped."
            else:
                txt += "\n\nThe others keep their outline: RITM found no outline that overlaps it enough " \
                       "(at least {:.0f}%) with a similar area (x{:.1f} to x{:.1f}).".format(
                           100 * CarryOver.MIN_REFIT_IOU, CarryOver.REFIT_AREA_RANGE[0], CarryOver.REFIT_AREA_RANGE[1])
            box = QMessageBox()
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText(txt)
            box.exec()

        return len(refitted_ids)

    def load(self, filename):
        """
        Load a previously saved projects.
        """

        self.resetAll()

        QApplication.setOverrideCursor(Qt.WaitCursor)
        # TODO check if loadProject actually works!
        try:
            self.project = loadProject(self.taglab_dir, filename, self.default_dictionary)
            self.connectProject()
        except Exception as e:
            QApplication.restoreOverrideCursor()
            box = QMessageBox()
            box.setWindowTitle('Failed loading the project')
            box.setText("Could not load the file " + filename + "\n" + str(e))
            box.exec()
            return

        QApplication.restoreOverrideCursor()

        self.setProjectTitle(self.project.filename)

        self.layers_widget.setProject(self.project)
        self.groupbox_blobpanel.updateRegionAttributes(self.project.region_attributes)

        # show the first map present in project
        if len(self.project.images) > 0:
            image = self.project.images[0]
            self.showImage(image)
            self.move()

        self.updateImageSelectionMenu()

        message = "[PROJECT] The project " + self.project.filename + " has been loaded."
        logfile.info(message)
        self.updateToolStatus()
        self.groupbox_blobpanel.updateDictionary(self.project.labels)

        # comparison tables left inconsistent by older versions are repaired at load (Correspondences.checkTable)
        repaired = sum(table.repaired for table in (self.project.correspondences or {}).values())
        if repaired > 0:
            logfile.info("[PROJECT] {:d} rows of the comparison tables repaired at load.".format(repaired))
            box = QMessageBox(self)
            box.setWindowTitle(self.TAGLAB_VERSION)
            box.setText("{:d} rows of the comparison tables did not match the regions of the maps and were "
                        "repaired.\nThe colonies concerned are shown in dark red in the comparison table "
                        "(filter \"To check\"). Save the project to keep the repair.".format(repaired))
            box.exec()


    def appendProject(self, filename):
        """
        Append the annotated images of a previously saved project to the current one.
        """

        QApplication.setOverrideCursor(Qt.WaitCursor)

        try:
            project_to_append = loadProject(self.taglab_dir, filename, self.project.labels)

        except Exception as e:
            msgBox = QMessageBox()
            msgBox.setText("The json project contains an error:\n {0}\n\nPlease contact us.".format(str(e)))
            msgBox.exec()
            return

        # append the annotated images to the current ones
        for annotated_image in project_to_append.images:
            self.project.addNewImage(annotated_image)

        QApplication.restoreOverrideCursor()

        msgBox = QMessageBox()
        msgBox.setWindowTitle(self.TAGLAB_VERSION)
        msgBox.setText("The annotations of the given project has been successfully loaded.")
        msgBox.exec()

# REFACTOR move to a project method
    def save(self):
        """
        Save the current project.
        """
        QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.project.save()
        finally:
            QApplication.restoreOverrideCursor()

        msgBox = QMessageBox()
        msgBox.setWindowTitle(self.TAGLAB_VERSION)
        msgBox.setText("Current project has been successfully saved.")
        msgBox.exec()

        message = "[PROJECT] The project " + self.project.filename + " has been saved."
        logfile.info(message)


    #REFACTOR networks should be moved to a new class
    def resetNetworks(self):

        torch.cuda.empty_cache()

        if self.classifier is not None:
            del self.classifier
            self.classifier = None

    @pyqtSlot()
    def selectClassifier(self):
        """
        Select the classifier to use between the available classifiers.
        """

        if self.activeviewer is None:
            self.move()
            return

        if self.activeviewer.image is None:
            self.move()
            return

        if self.available_classifiers == "None":
            self.btnAutoClassification.setChecked(False)
        else:
            self.resetToolbar()
            self.btnAutoClassification.setChecked(True)

            if self.classifierWidget is None:
                self.classifierWidget = QtClassifierWidget(self.available_classifiers, parent=self)
                self.classifierWidget.setAttribute(Qt.WA_DeleteOnClose)
                self.classifierWidget.btnApply.clicked.connect(self.applyClassifier)
                self.classifierWidget.setWindowModality(Qt.NonModal)
                self.classifierWidget.show()
                self.classifierWidget.btnChooseArea.clicked.connect(self.enableAreaSelection)
                self.classifierWidget.btnCancel.clicked.connect(self.disableAreaSelection)
                self.classifierWidget.btnCancel.clicked.connect(self.deleteClassifierWidget)
                self.classifierWidget.closed.connect(self.disableAreaSelection)
                self.classifierWidget.closed.connect(self.deleteClassifierWidget)
                self.classifierWidget.btnPrev.clicked.connect(self.applyPreview)
                self.classifierWidget.sliderScores.valueChanged.connect(self.showScores)

                select_area_tool = self.activeviewer.tools.tools["SELECTAREA"]
                select_area_tool.setAreaStyle("PREVIEW")

                genutils.disconnectSignal(select_area_tool, "released", select_area_tool.released)
                select_area_tool.released.connect(self.cropPreview)

                genutils.disconnectSignal(select_area_tool, "rectChanged", select_area_tool.rectChanged)
                select_area_tool.rectChanged[int, int, int, int].connect(self.classifierWidget.updatePreviewArea)

            self.classifierWidget.show()
            self.classifierWidget.disableSliders()

    @pyqtSlot()
    def deleteClassifierWidget(self):
        del self.classifierWidget
        self.classifierWidget = None

    @pyqtSlot()
    def cropPreview(self):

        if self.classifierWidget is not None:

            classifier_selected = self.classifierWidget.selected()
            target_pixel_size = classifier_selected['Scale']
            scale_factor = self.activeviewer.image.pixelSize() / target_pixel_size

            x, y, w, h = self.classifierWidget.getPreviewArea()
            width = max(513 * scale_factor, w)
            height = max(513 * scale_factor, h)
            crop_image = self.activeviewer.img_map.copy(int(x), int(y), int(width), int(height))

            self.classifierWidget.setRGBPreview(crop_image)
            self.classifierWidget.chkAutocolor.setChecked(False)
            self.classifierWidget.chkAutolevel.setChecked(False)
            self.disableAreaSelection()

    def applyPreview(self):
        """
        crop selected area and apply preview.
        """

        x, y, w, h = self.classifierWidget.getPreviewArea()

        if w > 0 and h > 0:
            classifier_selected = self.classifierWidget.selected()
            checkColor = self.classifierWidget.chkAutocolor.isChecked()
            checkLevel = self.classifierWidget.chkAutolevel.isChecked()
            pred_thresh = self.classifierWidget.sliderScores.value() / 100.0

            # classes of the classifier that are not labels of the project are shown with their training colours
            labels = self.labelsForClassifier(classifier_selected, add=False)
            if labels is None:
                return

            mode = "quality" if self.classifierWidget.chkQuality.isChecked() else "fast"

            # free GPU memory
            self.resetNetworks()
            self.setupProgressBar()
            QApplication.processEvents()

            self.classifier = MapClassifier(classifier_selected, labels)

            self.progress_bar.hidePerc()
            self.progress_bar.setMessage("Initialization..")

            orthoimage = self.activeviewer.img_map
            target_pixel_size = classifier_selected['Scale']
            self.classifier.setup(orthoimage, self.activeviewer.image.pixelSize(), target_pixel_size,
                                  working_area=[y, x, w, h], padding=256)

            self.deleteProgressBar()

            # the sliders need the scores of this preview
            self.classifierWidget.disableSliders()
            self.runClassifierInBackground("Classifying the preview area..", prediction_threshold=pred_thresh,
                                           save_scores=True, autocolor=checkColor, autolevel=checkLevel, mode=mode)

            if self.classifier.flagStopProcessing is False:
                self.classifier.loadScores()
                self.showScores()
            else:
                self.resetAutomaticClassification()

    def showScores(self):

        # no scores after a cancelled or failed preview
        if self.classifier is None or getattr(self.classifier, "scores", None) is None:
            return

        self.classifierWidget.enableSliders()

        pred_thresh = self.classifierWidget.sliderScores.value() / 100.0
        outimg = self.classifier.classify(pred_thresh)
        self.classifierWidget.setLabelPreview(outimg)

    def resetAutomaticClassification(self):
        """
        Reset the automatic classification.
        """

        # free GPU memory
        self.resetNetworks()

        # delete classifier
        if self.classifier:
            del self.classifier
            self.classifier = None

        # delete progress bar
        self.deleteProgressBar()

    def runClassifierInBackground(self, title, **run_args):
        """
        Run self.classifier in a worker thread, with a progress window and a Cancel button. The window stays
        responsive while this method waits; it returns when the classification ends or is stopped. An error of the
        classification is raised here.
        """

        progress = QProgressDialog(title, "Cancel", 0, 100, self)
        progress.setWindowTitle(self.TAGLAB_VERSION)
        # application modal: the other windows (e.g. the classifier window) cannot start a second classification
        progress.setWindowModality(Qt.ApplicationModal)
        progress.setMinimumDuration(0)
        progress.setAutoClose(False)
        progress.setAutoReset(False)
        progress.setMinimumWidth(400)
        # Cancel button and Esc key
        progress.canceled.connect(self.stopClassification)
        progress.rejected.connect(self.stopClassification)
        self.classifier_progress = progress
        self.classifier.updateProgress.connect(self.setClassifierProgress)
        progress.setValue(0)

        worker = ClassifierWorker(self.classifier, run_args)
        thread = QThread()
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.finished.connect(thread.quit)

        loop = QEventLoop()
        thread.finished.connect(loop.quit)
        progress.show()
        thread.start()
        loop.exec_()
        thread.wait()

        self.classifier.updateProgress.disconnect(self.setClassifierProgress)
        # closing a QProgressDialog emits canceled: with classifier_progress None it does not stop anything
        self.classifier_progress = None
        progress.close()

        if worker.error is not None:
            self.resetAutomaticClassification()
            raise worker.error

    @pyqtSlot()
    def stopClassification(self):

        if self.classifier is not None and self.classifier_progress is not None:
            self.classifier.stopProcessing()
            self.classifier_progress.setLabelText("Stopping after the current tile..")

    @pyqtSlot(float)
    def setClassifierProgress(self, value):

        if self.classifier_progress is not None:
            if self.classifier_progress.wasCanceled():
                self.stopClassification()
            else:
                self.classifier_progress.setValue(int(value))

    def labelsForClassifier(self, classifier, add):
        """
        The labels to apply a classifier with, or None to stop. Its classes that are not labels of the project get
        the colours stored with the classifier: with add=True they are added to the project after a question (the
        regions created get those classes), otherwise they are used without changing the project (preview).
        """
        labels, added, unknown = classifierLabels(classifier, self.project.labels)

        if len(unknown) > 0:
            msgBox = QMessageBox()
            msgBox.setWindowTitle(self.TAGLAB_VERSION)
            msgBox.setText('The label ' + unknown[0] + ' is missing. Please check your dictionary and try again.')
            msgBox.exec()
            return None

        if not add or len(added) == 0:
            return labels

        parent = self.classifierWidget if self.classifierWidget is not None else self
        reply = QMessageBox.question(parent, self.TAGLAB_VERSION,
                                     "These classes of the classifier are not labels of this project: " +
                                     ", ".join(added) + ".\n\nAdd them to the labels of the project and classify?",
                                     QMessageBox.Yes | QMessageBox.No)
        if reply != QMessageBox.Yes:
            return None

        for name in added:
            self.project.labels[name] = labels[name]
        if self.activeviewer is not None and self.activeviewer.image is not None:
            self.labels_widget.active_image = None
            self.labels_widget.setLabels(self.project, self.activeviewer.image)
        logfile.info("[AUTOCLASS] Labels added to the project for the classifier '{:s}': {:s}".format(
            classifier['Classifier Name'], ", ".join(added)))
        return self.project.labels

    @pyqtSlot()
    def applyClassifier(self):
        """
        Apply the chosen classifier to the active image.
        """

        if self.classifierWidget:

            classifier_selected = self.classifierWidget.selected()
            checkcolor = self.classifierWidget.chkAutocolor.isChecked()
            checklevel = self.classifierWidget.chkAutolevel.isChecked()
            pred_thresh = self.classifierWidget.sliderScores.value() / 100.0
            mode = "quality" if self.classifierWidget.chkQuality.isChecked() else "fast"

            # the regions created get the classes of the classifier: they must be labels of the project
            if self.labelsForClassifier(classifier_selected, add=True) is None:
                return

            # free GPU memory
            self.resetNetworks()

            self.classifierWidget.close()
            self.deleteClassifierWidget()

            self.setupProgressBar()

            # setup the desired classifier

            self.progress_bar.hidePerc()
            self.progress_bar.setMessage("Setup automatic classification..")

            QApplication.processEvents()

            message = "[AUTOCLASS] Automatic classification STARTS.. (classifier: )" + classifier_selected['Classifier Name']
            logfile.info(message)

            self.classifier = MapClassifier(classifier_selected, self.project.labels)

            if self.activeviewer is None:
                self.resetAutomaticClassification()
            else:
                # rescaling the map to fit the target scale of the network

                self.progress_bar.setMessage("Map rescaling..")
                QApplication.processEvents()

                orthoimage = self.activeviewer.img_map
                target_pixel_size = classifier_selected['Scale']
                self.classifier.setup(orthoimage, self.activeviewer.image.pixelSize(), target_pixel_size,
                                      working_area=self.project.working_area, padding=256)

                # runs the classifier (the progress window replaces the progress bar meanwhile)
                self.progress_bar.hide()
                self.runClassifierInBackground("Automatic classification..", prediction_threshold=pred_thresh,
                                               save_scores=False, autocolor=checkcolor, autolevel=checklevel,
                                               mode=mode)

                if self.classifier.flagStopProcessing is False:

                    # import generated label map
                    self.progress_bar.show()
                    self.progress_bar.hidePerc()
                    self.progress_bar.setMessage("Finalizing classification results..")
                    QApplication.processEvents()

                    filename = os.path.join("temp", "labelmap.png")

                    offset = self.classifier.offset
                    scale = [self.classifier.scale_factor, self.classifier.scale_factor]
                    created_blobs = self.activeviewer.annotations.import_label_map(filename, self.project.labels,
                                                                                   offset, scale)
                    # the classified image is the one shown in the active viewer
                    for blob in created_blobs:
                        self.activeviewer.addBlob(blob, selected=False)
                    self.activeviewer.saveUndo()

                    logfile.info("[AUTOCLASS] Automatic classification ENDS.")

                    self.resetAutomaticClassification()

                    msgBox = QMessageBox()
                    msgBox.setWindowTitle(self.TAGLAB_VERSION)
                    msgBox.setText("Automatic classification is finished: {:d} regions have been created.\n"
                                   "Remember to save the project.".format(len(created_blobs)))
                    msgBox.exec()

                else:

                    logfile.info("[AUTOCLASS] Automatic classification STOP by the users.")

                    self.resetAutomaticClassification()

                    import gc
                    gc.collect()

                    self.move()


def showUnhandledException(exc_type, exc_value, exc_traceback):
    """
    PyQt5 aborts the application when an exception escapes a slot. The error is written to the log
    and shown to the user instead, so the session (and the unsaved work) is not lost.
    """

    if issubclass(exc_type, KeyboardInterrupt):
        sys.__excepthook__(exc_type, exc_value, exc_traceback)
        return

    import traceback
    details = "".join(traceback.format_exception(exc_type, exc_value, exc_traceback))
    logfile.error("[UNHANDLED EXCEPTION]\n" + details)
    sys.__excepthook__(exc_type, exc_value, exc_traceback)

    try:
        while QApplication.overrideCursor() is not None:
            QApplication.restoreOverrideCursor()

        box = QMessageBox()
        box.setIcon(QMessageBox.Critical)
        box.setWindowTitle("TagLab - unexpected error")
        box.setText("An error occurred: " + str(exc_value) + "\n\nThe details have been written to TagLab.log.\n"
                    "Save your work under a new name before continuing.")
        box.setDetailedText(details)
        box.exec()
    except Exception:
        pass


if __name__ == '__main__':

    # Create the QApplication.
    app = QApplication(sys.argv)

    sys.excepthook = showUnhandledException

    TAGLAB_PATH = os.path.dirname(__file__)
    PATH_ICONS = os.path.join(TAGLAB_PATH, "icons")
    PATH_FONTS = os.path.join(TAGLAB_PATH, "fonts")

    # set application icon
    app.setWindowIcon(QIcon(os.path.join(PATH_ICONS, "taglab50px.png")))

    slider_style1 = "\
     QSlider::groove::horizontal\
     {\
         border: 1px solid;\
         height: 8px;\
         color: rgb(100,100,100);\
     }"

    slider_style2 = "QSlider::handle::horizontal\
     {\
         background: white;\
         border: 1;\
         width: 18px;\
     }"

    app.setStyleSheet("QLabel {color: white}")
    app.setStyleSheet("QPushButton {background-color: rgb(49,51,53); color: white}")
    app.setStyleSheet(slider_style1)
    app.setStyleSheet(slider_style2)

    app.setStyleSheet("QToolTip {color: white; background-color: rgb(49,51,53); border: none; }")

    app.setStyleSheet("QMainWindow::separator { width:5px; height:5px; color: red; }" +
                      "QMainWindow::separator:hover { background: #888; }" +
                      "QDockWidget::close-button, QDockWidget::float-button { background:#fff; }")

    # set the application font
    if platform.system() != "Darwin":

        QFD = QFontDatabase()
        font_id1 = QFD.addApplicationFont(os.path.join(PATH_FONTS, "opensans/OpenSans-Regular.ttf"))
        if font_id1 == -1:
            print("Failed to load OpenSans-Regular font..")

        font_id2 = QFD.addApplicationFont(os.path.join(PATH_FONTS, "roboto/Roboto-Light.ttf"))
        if font_id2 == -1:
            print("Failed to load Roboto-Light font..")

        font_id3 = QFD.addApplicationFont(os.path.join(PATH_FONTS, "roboto/Roboto-Regular.ttf"))
        if font_id3 == -1:
            print("Failed to load Roboto-Regular font..")

        font = QFont('Roboto')
        app.setFont(font)

    # get the scren size
    screen_size = app.primaryScreen().size()

    # Create the inspection tool
    tool = TagLab(screen_size)
    # create the main window - TagLab widget is the central widget
    mw = MainWindow()
    title = tool.TAGLAB_VERSION
    mw.setWindowTitle(title)
    mw.setCentralWidget(tool)
    mw.setStyleSheet("background-color: rgb(55,55,55); color: white")
    mw.showMaximized()

    # Show the viewer and run the application.
    mw.show()

    # notice about a new lab version on GitHub (shown once the main window is visible)
    if tool.lab_update_available:
        QTimer.singleShot(1500, tool.notifyLabUpdate)

    sys.exit(app.exec_())