"""
Rugosity transects and the DEM values of the Ruler (Round 17). Pure: no Qt.

Conventions
- Points are scene coordinates of the map viewer, as the tools get them: map pixels, where whole numbers are pixel
  corners. A DEM value at (x, y) is interpolated at the array position (column x - 0.5, row y - 0.5).
- Horizontal distances use the pixel size of the map (mm/px), as every other TagLab measurement; heights are the DEM
  values, in metres (as Agisoft writes them).
- The transects of a map are stored in image.metadata[KEY] as [{name, p0, p1, n}]: only the end points and the number
  of points. Their values are always computed again from the DEM.
"""

import csv
import math
import os
from collections import namedtuple

import numpy as np
from scipy.ndimage import map_coordinates

from source.DemMetrics import DemReader, pixelSizeWarning

KEY = "transects"

DEFAULT_POINTS = 100
MIN_POINTS = 2
MAX_POINTS = 5000

WINDOW_MARGIN = 2       # pixels read around the points
CHUNK_PX = 1024         # a long line is read in windows of about this size

SUMMARY_COLUMNS = ["map", "date", "transect", "points", "x0_cm", "y0_cm", "x1_cm", "y1_cm", "length_cm", "surface_cm",
                   "rugosity", "rugosity_full", "z_min_m", "z_max_m", "relief_cm", "dz_cm", "valid_pct", "crs"]
POINT_COLUMNS = ["map", "date", "transect", "point", "distance_cm", "x_cm", "y_cm", "x_px", "y_px", "world_x",
                 "world_y", "z_m", "valid"]

# d_m: distance from the start (m); x, y: map pixels; z: DEM height (m, NaN where there is no value)
Profile = namedtuple("Profile", ["d_m", "x", "y", "z", "valid"])


# ---------------------------------------------------------------------------------------------------------------------
# DEM values
# ---------------------------------------------------------------------------------------------------------------------

def openReader(image, taglab_dir):
    """A DemReader of the DEM of the map, or None if the map has no DEM."""
    channel = image.getDEMChannel()
    if channel is None:
        return None
    return DemReader(os.path.join(taglab_dir, channel.filename), image.pixelSize())


def demWarning(reader, image):
    """The warning of DemMetrics when the DEM and the map have different pixel sizes, else None."""
    if reader is None:
        return None
    return pixelSizeWarning(reader, image.pixelSize())


def sampleDem(reader, x, y):
    """
    Heights of the DEM at the points (x, y) (arrays, map pixels), by bilinear interpolation. A value is valid only if
    every DEM pixel with a non-zero weight has a value (as Alignment.warpDem). Points on the map border use the border
    pixels. Returns (z, valid); z is NaN where it is not valid.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    z = np.full(x.shape, np.nan)
    valid = np.zeros(x.shape, dtype=bool)
    if x.size == 0:
        return z, valid

    W = reader.dataset.width
    H = reader.dataset.height
    cols = np.clip(x - 0.5, 0.0, W - 1.0)
    rows = np.clip(y - 0.5, 0.0, H - 1.0)

    # the points are in order along a line: read it in windows of about CHUNK_PX
    extent = max(cols.max() - cols.min(), rows.max() - rows.min())
    chunks = max(1, int(math.ceil(extent / CHUNK_PX)))
    for idx in np.array_split(np.arange(x.size), chunks):
        if idx.size == 0:
            continue
        c = cols[idx]
        r = rows[idx]
        left = int(math.floor(c.min())) - WINDOW_MARGIN
        top = int(math.floor(r.min())) - WINDOW_MARGIN
        width = int(math.ceil(c.max())) + WINDOW_MARGIN + 1 - left
        height = int(math.ceil(r.max())) + WINDOW_MARGIN + 1 - top
        window = reader.readWindow(top, left, height, width)
        has_value = np.isfinite(window)
        filled = np.where(has_value, window, 0.0)
        coords = np.vstack([r - top, c - left])
        values = map_coordinates(filled, coords, order=1, mode="nearest")
        weights = map_coordinates(has_value.astype(np.float64), coords, order=1, mode="nearest")
        ok = weights > 1.0 - 1e-9
        z[idx] = np.where(ok, values, np.nan)
        valid[idx] = ok

    return z, valid


def linePoints(p0, p1, n):
    """n points evenly spaced from p0 to p1, both included: (t, x, y), t from 0 to 1."""
    n = max(int(n), MIN_POINTS)
    t = np.linspace(0.0, 1.0, n)
    x = p0[0] + t * (p1[0] - p0[0])
    y = p0[1] + t * (p1[1] - p0[1])
    return t, x, y


def lengthPx(p0, p1):
    return math.hypot(p1[0] - p0[0], p1[1] - p0[1])


def fullResolutionPoints(p0, p1):
    """The number of points that samples the line once per pixel."""
    return max(MIN_POINTS, int(math.ceil(lengthPx(p0, p1))) + 1)


def sampleLine(reader, p0, p1, n, px_mm):
    """The profile of the DEM along the straight line p0 -> p1, at n evenly spaced points."""
    t, x, y = linePoints(p0, p1, n)
    d_m = t * lengthPx(p0, p1) * px_mm / 1000.0
    z, valid = sampleDem(reader, x, y)
    return Profile(d_m, x, y, z, valid)


def profileStats(profile):
    """
    The values of a profile. The surface length sums the 3D length of the steps between consecutive valid points;
    the rugosity divides it by the straight length of the same steps (the chain-and-tape ratio).
    """
    d = profile.d_m
    z = profile.z
    v = profile.valid
    n = len(d)

    pair = v[:-1] & v[1:]
    dd = np.diff(d)[pair]
    dz = np.diff(z)[pair]
    flat = float(dd.sum())
    surface = float(np.sqrt(dd * dd + dz * dz).sum())

    stats = {
        "points": n,
        "valid": int(v.sum()),
        "valid_pct": 100.0 * float(v.sum()) / n if n else 0.0,
        "length_cm": float(d[-1]) * 100.0 if n else 0.0,
        "measured_cm": flat * 100.0,
        "surface_cm": surface * 100.0,
        "rugosity": surface / flat if flat > 0.0 else None,
        "z_min_m": None, "z_max_m": None, "relief_cm": None,
        "dz_cm": None,
    }
    if v.any():
        zv = z[v]
        stats["z_min_m"] = float(zv.min())
        stats["z_max_m"] = float(zv.max())
        stats["relief_cm"] = (stats["z_max_m"] - stats["z_min_m"]) * 100.0
    if n and v[0] and v[-1]:
        stats["dz_cm"] = float(z[-1] - z[0]) * 100.0
    return stats


def segmentMeasure(reader, p0, p1, px_mm):
    """
    The Ruler's values of the segment p0 -> p1: {flat_cm, surface_cm, dz_cm, valid_pct}. Without a DEM only flat_cm
    is set. The surface length follows the DEM at its resolution; steps without DEM values count as flat.
    """
    flat_cm = lengthPx(p0, p1) * px_mm / 10.0
    result = {"flat_cm": flat_cm, "surface_cm": None, "dz_cm": None, "valid_pct": None}
    if reader is None or flat_cm <= 0.0:
        return result
    profile = sampleLine(reader, p0, p1, fullResolutionPoints(p0, p1), px_mm)
    stats = profileStats(profile)
    result["surface_cm"] = stats["surface_cm"] + (flat_cm - stats["measured_cm"])
    result["dz_cm"] = stats["dz_cm"]
    result["valid_pct"] = stats["valid_pct"]
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Storage in the map
# ---------------------------------------------------------------------------------------------------------------------

def transectsOf(image):
    """Copies of the transects of the map (list of dicts)."""
    entries = (image.metadata or {}).get(KEY) or []
    return [dict(entry) for entry in entries]


def _store(image, transects):
    # metadata dicts are copied shallowly when maps are created: always assign a new dict
    metadata = dict(image.metadata or {})
    if transects:
        metadata[KEY] = transects
    else:
        metadata.pop(KEY, None)
    image.metadata = metadata


def find(transects, name):
    for entry in transects:
        if entry["name"] == name:
            return entry
    return None


def nextName(transects):
    used = {entry["name"] for entry in transects}
    k = len(transects) + 1
    while "T{:d}".format(k) in used:
        k += 1
    return "T{:d}".format(k)


def clampPoints(n):
    return int(min(max(int(n), MIN_POINTS), MAX_POINTS))


def addTransect(image, p0, p1, n, name=None):
    """Add a transect to the map and return it."""
    transects = transectsOf(image)
    entry = {"name": name or nextName(transects),
             "p0": [float(p0[0]), float(p0[1])],
             "p1": [float(p1[0]), float(p1[1])],
             "n": clampPoints(n)}
    transects.append(entry)
    _store(image, transects)
    return dict(entry)


def removeTransect(image, name):
    transects = [entry for entry in transectsOf(image) if entry["name"] != name]
    _store(image, transects)


def renameTransect(image, name, new_name):
    """Rename a transect; raises ValueError if the new name is empty or already used."""
    new_name = (new_name or "").strip()
    transects = transectsOf(image)
    if not new_name:
        raise ValueError("The name can't be empty.")
    if new_name != name and find(transects, new_name) is not None:
        raise ValueError("There is already a transect called {:s} on this map.".format(new_name))
    entry = find(transects, name)
    if entry is None:
        return
    entry["name"] = new_name
    _store(image, transects)


def setPoints(image, name, n):
    transects = transectsOf(image)
    entry = find(transects, name)
    if entry is None:
        return
    entry["n"] = clampPoints(n)
    _store(image, transects)


def transformed(transects, M):
    """
    The transects moved by the 2x3 matrix M (pixels -> pixels, pixel centres at whole numbers, as in Alignment):
    the end points are corner-based, so they are shifted by half a pixel around the transformation.
    """
    M = np.asarray(M, dtype=np.float64)
    result = []
    for entry in transects:
        pts = np.array([entry["p0"], entry["p1"]], dtype=np.float64) - 0.5
        moved = pts @ M[:, :2].T + M[:, 2] + 0.5
        new_entry = dict(entry)
        new_entry["p0"] = [float(moved[0, 0]), float(moved[0, 1])]
        new_entry["p1"] = [float(moved[1, 0]), float(moved[1, 1])]
        result.append(new_entry)
    return result


# ---------------------------------------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------------------------------------

def _fmt(value, digits):
    if value is None:
        return ""
    if isinstance(value, float) and not math.isfinite(value):
        return ""
    return round(float(value), digits)


def pointsFilename(summary_filename):
    base, _ = os.path.splitext(summary_filename)
    return base + "_points.csv"


def exportCSV(summary_filename, images, taglab_dir, progress=None):
    """
    Write the transects of the maps: the summary (one row per transect) in summary_filename and the points in
    <base>_points.csv. Maps without transects are skipped; maps with transects but without a DEM are reported.
    Returns (points_filename, number of transects, names of the maps without a DEM).
    """
    from source import Georeference

    points_filename = pointsFilename(summary_filename)
    work = [(image, transectsOf(image)) for image in images]
    work = [(image, transects) for (image, transects) in work if transects]
    total = sum(len(transects) for (_, transects) in work)

    count = 0
    no_dem = []
    with open(summary_filename, "w", newline="") as fs, open(points_filename, "w", newline="") as fp:
        summary = csv.writer(fs)
        points = csv.writer(fp)
        summary.writerow(SUMMARY_COLUMNS)
        points.writerow(POINT_COLUMNS)

        for (image, transects) in work:
            reader = openReader(image, taglab_dir)
            if reader is None:
                no_dem.append(image.name)
                continue
            try:
                px = image.pixelSize()
                georef = Georeference.get(image)
                crs = Georeference.crsName(georef.crs) if georef is not None else ""
                date = image.acquisition_date or ""
                for entry in transects:
                    p0, p1, n = entry["p0"], entry["p1"], entry["n"]
                    profile = sampleLine(reader, p0, p1, n, px)
                    stats = profileStats(profile)
                    full = profileStats(sampleLine(reader, p0, p1, fullResolutionPoints(p0, p1), px))

                    summary.writerow([image.name, date, entry["name"], n,
                                      _fmt(p0[0] * px / 10.0, 3), _fmt(p0[1] * px / 10.0, 3),
                                      _fmt(p1[0] * px / 10.0, 3), _fmt(p1[1] * px / 10.0, 3),
                                      _fmt(stats["length_cm"], 3), _fmt(stats["surface_cm"], 3),
                                      _fmt(stats["rugosity"], 5), _fmt(full["rugosity"], 5),
                                      _fmt(stats["z_min_m"], 5), _fmt(stats["z_max_m"], 5),
                                      _fmt(stats["relief_cm"], 3), _fmt(stats["dz_cm"], 3),
                                      _fmt(stats["valid_pct"], 2), crs])

                    for k in range(len(profile.d_m)):
                        x = float(profile.x[k])
                        y = float(profile.y[k])
                        if georef is not None:
                            wx, wy = georef.transform * (x, y)
                            wx, wy = _fmt(wx, 4), _fmt(wy, 4)
                        else:
                            wx, wy = "", ""
                        ok = bool(profile.valid[k])
                        points.writerow([image.name, date, entry["name"], k + 1,
                                         _fmt(profile.d_m[k] * 100.0, 4),
                                         _fmt(x * px / 10.0, 4), _fmt(y * px / 10.0, 4),
                                         _fmt(x, 3), _fmt(y, 3), wx, wy,
                                         _fmt(profile.z[k], 5) if ok else "", 1 if ok else 0])
                    count += 1
                    if progress is not None and total:
                        progress(100.0 * count / total)
            finally:
                reader.close()

    return points_filename, count, no_dem
