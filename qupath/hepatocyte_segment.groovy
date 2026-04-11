/**
 * hepatocyte_segment.groovy
 *
 * QuPath script: run the hepatocyte segmentation model on user-selected
 * annotation regions and import the predicted polygons back as classified
 * QuPath annotations.
 *
 * USAGE
 *   1. Open a slide in QuPath.
 *   2. Draw one or more Rectangle/Polygon annotations around the regions
 *      you want the model to analyze.
 *   3. Select the annotation(s).
 *   4. Automate > Script editor, open this file, click Run.
 *
 *   The script writes a request JSON to the system temp directory, calls
 *   the Python entry point via ProcessBuilder, parses the resulting GeoJSON
 *   with QuPath's PathIO, and adds the polygons to the current image's
 *   hierarchy. Per-class counts are stored as measurements on each parent
 *   ROI annotation. Temp files are cleaned up unless KEEP_TEMP_FILES = true.
 *
 * CONFIGURATION
 *   Edit the constants in the CONFIG block below if your venv or repo lives
 *   somewhere other than K:\hepatocyte-app\.
 *
 * REFERENCE
 *   Pattern adapted from PinkKidney/scripts/classify_annotation.groovy and
 *   GrandQC-QuPath/scripts/import_GeoJSON_annotations_from_GrandQC_analysis.groovy.
 */

import qupath.lib.gui.scripting.QPEx
import qupath.lib.io.GsonTools
import qupath.lib.io.PathIO
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.scripting.QP

import com.google.gson.JsonObject
import com.google.gson.JsonParser

import org.locationtech.jts.io.WKTWriter

import java.awt.Color
import java.io.File
import java.net.URI
import java.net.URLDecoder
import java.nio.file.Files
import java.nio.file.Path
import java.util.UUID

// =====================================================================
// CONFIG — edit if your install is in a non-default location.
// IMPORTANT: use plain String concatenation (REPO + "...") rather than
// "${REPO}/..." Groovy template literals. Template literals produce GString
// instances, NOT java.lang.String, and they break in two places:
//   1) ProcessBuilder, which can't cast Object[] containing GStrings to String[]
//   2) Gson serialization (used to write the request JSON), which serializes
//      GStrings as objects with internal fields instead of as JSON strings —
//      Python then sees `{"strings": [...]}` where it expected a path.
// =====================================================================
def REPO         = "K:/hepatocyte-app"
def PYTHON_EXE   = REPO + "/venv/Scripts/python.exe"
def PY_SCRIPT    = REPO + "/qupath/hepatocyte_qupath_inference.py"
def MODEL_PATH   = REPO + "/weights/baseline-1-jit.pth"
def PATCH_SIZE   = 512
def MIN_AREA_PX  = 15           // drop polygons smaller than this many slide pixels²
def MIN_ROI_SIZE = PATCH_SIZE   // skip annotations whose bbox is smaller than this in either dim
def DEVICE       = "auto"       // "auto" | "cuda" | "cpu"
def KEEP_TEMP_FILES = false     // set true to inspect request.json / result.geojson after run
// =====================================================================

// ----- Sanity checks ------------------------------------------------------

def imageData = QP.getCurrentImageData()
if (imageData == null) {
    println "ERROR: no image is open."
    return
}

def selected = QP.getSelectedObjects().findAll { it.isAnnotation() && it.getROI() != null }
if (selected.isEmpty()) {
    println "ERROR: select one or more annotation regions first."
    println "  Hint: draw a Rectangle or Polygon, click on it (it should be highlighted),"
    println "        then run this script."
    return
}

if (!new File(PYTHON_EXE).exists()) {
    println "ERROR: python executable not found at ${PYTHON_EXE}"
    println "       Edit the CONFIG block at the top of this script."
    return
}
if (!new File(PY_SCRIPT).exists()) {
    println "ERROR: inference script not found at ${PY_SCRIPT}"
    return
}
if (!new File(MODEL_PATH).exists()) {
    println "ERROR: model checkpoint not found at ${MODEL_PATH}"
    return
}

// ----- Resolve the slide path from the QuPath image server ----------------

def slidePath = resolveSlidePath(imageData)
if (slidePath == null) {
    println "ERROR: could not resolve slide path from QuPath image server."
    println "       The image server URI did not look like a local file URI."
    return
}
println "Slide:  ${slidePath}"
println "Model:  ${MODEL_PATH}"
println "ROIs:   ${selected.size()}"

// ----- Build the request JSON ---------------------------------------------
//
// For each selected annotation we send TWO things:
//   - bbox (x, y, w, h) — the rectangular region Python reads from the slide
//     and runs the model on
//   - shape_wkt — the actual annotation geometry as Well-Known Text. Python
//     uses this to mask the model output so polygons only appear inside the
//     annotation shape, not in the rest of the bounding box.
//
// WKT is the standard JTS / OGC geometry serialization. Python's `shapely`
// reads it natively (the Python script uses `shapely.wkt.loads`). This works
// for Rectangle, Polygon, Ellipse, AreaROI (wand tool), and any other QuPath
// ROI type that exposes a JTS Geometry.

def wktWriter = new WKTWriter()

// Build raw ROI list, then filter out annotations whose bbox is smaller than
// the minimum that fits one model patch. Logged so the user knows why a
// small annotation was ignored. The Python entry point performs the same
// check as a safety net (in case anything bypasses this filter).
def rawRois = selected.collect { ann ->
    def roi = ann.getROI()
    def shapeWkt = null
    try {
        def geometry = roi.getGeometry()
        if (geometry != null) {
            shapeWkt = wktWriter.write(geometry).toString()
        }
    } catch (Throwable t) {
        println "  WARNING: could not extract WKT geometry for annotation ${ann.getID()}: ${t.message}"
    }
    [
        id:        ann.getID().toString(),
        x:         (int) Math.floor(roi.getBoundsX()),
        y:         (int) Math.floor(roi.getBoundsY()),
        w:         (int) Math.ceil(roi.getBoundsWidth()),
        h:         (int) Math.ceil(roi.getBoundsHeight()),
        shape_wkt: shapeWkt,
    ]
}

def rois = []
def skippedSmall = 0
rawRois.each { r ->
    if (r.w < MIN_ROI_SIZE || r.h < MIN_ROI_SIZE) {
        println "  SKIP small annotation: ${r.w}x${r.h} (minimum is " +
                "${MIN_ROI_SIZE}x${MIN_ROI_SIZE} = one model patch)"
        skippedSmall++
        return
    }
    rois << r
}

if (skippedSmall > 0) {
    println "  ${skippedSmall} small annotation(s) skipped (too small for the model)"
}

if (rois.isEmpty()) {
    println ""
    println "ERROR: all selected annotations are smaller than ${MIN_ROI_SIZE}x${MIN_ROI_SIZE} px"
    println "       and were skipped. Draw a larger annotation (at least one model patch:"
    println "       ${PATCH_SIZE} px on each side) and re-run."
    return
}

rois.eachWithIndex { r, i ->
    def shapeNote = r.shape_wkt != null ? "shape" : "bbox-only"
    println "  roi ${i + 1}: (${r.x},${r.y}) ${r.w}x${r.h} (${shapeNote})"
}

def request = [
    slide_path:   slidePath,
    model_path:   MODEL_PATH,
    rois:         rois,
    patch_size:   PATCH_SIZE,
    min_area:     MIN_AREA_PX,
    min_roi_size: MIN_ROI_SIZE,
    device:       DEVICE,
]

// Temp file location: prefer a `tmp/` folder inside the open QuPath project
// folder so the request/result JSONs sit next to the project (easy to inspect
// when KEEP_TEMP_FILES = true) and don't depend on Windows %TEMP%.
// Falls back to System temp if the project doesn't expose a path.
def projectPath = null
try {
    projectPath = QP.getProject()?.getPath()
} catch (Throwable t) {
    // older QuPath versions: no getPath() — fall through to system temp
}
def tempDir
if (projectPath != null) {
    def projectDir = new File(projectPath.toString()).parentFile
    tempDir = new File(projectDir, "tmp")
} else {
    tempDir = new File(System.getProperty("java.io.tmpdir"))
}
tempDir.mkdirs()

def runId = UUID.randomUUID().toString().take(8)
def requestFile = new File(tempDir, "hepatocyte_request_${runId}.json")
def outputFile  = new File(tempDir, "hepatocyte_result_${runId}.geojson")

// Persistent Excel analysis report — same format as the batch pipeline's
// morphometry_report.xlsx but with extra Per ROI and Metadata sheets. Lives
// inside the QuPath project at reports/<slide_name>/<timestamp>_<runId>.xlsx
// so the user can find it after the run.
def reportFile = null
def reportRel = null
if (projectPath != null) {
    def projectDir = new File(projectPath.toString()).parentFile
    def slideStem = imageData.getServer().getMetadata().getName()
    if (slideStem != null) {
        def dot = slideStem.lastIndexOf('.')
        if (dot > 0) slideStem = slideStem.substring(0, dot)
    } else {
        slideStem = "unknown_slide"
    }
    // Sanitize slide name for filesystem use.
    slideStem = slideStem.replaceAll("[\\\\/:*?\"<>|]", "_")
    def stamp = new java.text.SimpleDateFormat("yyyyMMdd_HHmmss").format(new Date())
    def reportsDir = new File(new File(projectDir, "reports"), slideStem)
    reportsDir.mkdirs()
    reportFile = new File(reportsDir, "${stamp}_${runId}.xlsx")
    reportRel = "reports/${slideStem}/${stamp}_${runId}.xlsx"
    request.output_xlsx_path = reportFile.absolutePath
    println "Excel report will be written to: ${reportRel}"
}

// Use QuPath's bundled Gson rather than groovy.json.* — the latter isn't on
// the QuPath script editor's classpath.
def gson = GsonTools.getInstance(true)  // pretty-printing
requestFile.text = gson.toJson(request)
println "Wrote request: ${requestFile.absolutePath}"

// ----- Run Python ---------------------------------------------------------

// Force every element to a real java.lang.String — PYTHON_EXE / PY_SCRIPT are
// GString instances (Groovy template literals), and ProcessBuilder's varargs
// constructor can't cast Object[] containing GStrings to String[].
def cmd = [PYTHON_EXE, PY_SCRIPT, requestFile.absolutePath, outputFile.absolutePath]
        *.toString()
println "Running: ${cmd.join(' ')}"

def t0 = System.currentTimeMillis()
def proc = new ProcessBuilder(cmd)
    .redirectErrorStream(true)
    .start()

// Stream Python's stdout to QuPath's log so the user sees progress.
proc.inputStream.eachLine { line -> println "  [py] ${line}" }
def exit = proc.waitFor()
def elapsed = (System.currentTimeMillis() - t0) / 1000.0
println "Python exited with code ${exit} after ${elapsed}s"

if (exit != 0) {
    println "ERROR: inference failed. See [py] lines above for details."
    if (!KEEP_TEMP_FILES) requestFile.delete()
    return
}
if (!outputFile.exists()) {
    println "ERROR: Python reported success but ${outputFile} does not exist."
    return
}

// ----- Parse GeoJSON and import into the QuPath hierarchy -----------------

def importedObjects = []
outputFile.withInputStream { is ->
    importedObjects = PathIO.readObjectsFromGeoJSON(is)
}
println "Parsed ${importedObjects.size()} feature(s) from GeoJSON"

if (importedObjects.isEmpty()) {
    println "Note: no polygons were created. The model may have predicted only background"
    println "      in this region, or all polygons were below MIN_AREA_PX = ${MIN_AREA_PX}."
} else {
    imageData.getHierarchy().addObjects(importedObjects)
    QP.fireHierarchyUpdate()
}

// ----- Per-class measurements on each parent ROI annotation ---------------

// Read the metadata block from the GeoJSON for per-ROI counts.
// Use the bundled com.google.gson.JsonParser (PinkKidney pattern) — Groovy's
// JsonSlurper isn't on QuPath's script-editor classpath.
def root = JsonParser.parseString(outputFile.text).getAsJsonObject()
def countsPerRoi = [:]
if (root.has("metadata") && root.getAsJsonObject("metadata").has("counts_per_roi")) {
    def cpr = root.getAsJsonObject("metadata").getAsJsonObject("counts_per_roi")
    cpr.entrySet().each { entry ->
        def perClass = [:]
        entry.value.getAsJsonObject().entrySet().each { sub ->
            perClass[sub.key] = sub.value.getAsInt()
        }
        countsPerRoi[entry.key] = perClass
    }
}

selected.each { ann ->
    def rid = ann.getID().toString()
    def counts = countsPerRoi[rid] ?: [:]
    int total = 0
    counts.each { className, n ->
        // MeasurementsMap.put requires a real java.lang.String key, not a
        // GString — explicit .toString() avoids the cast crash.
        def key = ("Hepatocyte: " + className).toString()
        ann.measurements.put(key, (double) n)
        total += (n as int)
    }
    ann.measurements.put("Hepatocyte: total", (double) total)
}

// ----- Cleanup ------------------------------------------------------------

if (!KEEP_TEMP_FILES) {
    requestFile.delete()
    outputFile.delete()
}

println "\nDONE. ${importedObjects.size()} polygon(s) added to the hierarchy."
println "Per-class counts are now visible in the Annotations table for each parent ROI."
if (reportFile != null && reportFile.exists()) {
    println "Excel report: ${reportFile.absolutePath}"
}


// =========================================================================
// Helper: resolve a filesystem path from the QuPath image server
// =========================================================================

def resolveSlidePath(imageData) {
    def server = imageData.getServer()

    // Try the modern getURIs() API first.
    def uris = []
    try {
        uris = server.getURIs() ?: []
    } catch (Throwable t) {
        // older QuPath versions: fall back to getPath() / metadata path
    }

    for (def uri : uris) {
        def path = uriToFilesystemPath(uri)
        if (path != null) return path
    }

    // Fallback: parse server.getPath() which often looks like
    //   "BioFormatsImageServer: file:/K:/path/to.svs"
    //   "OpenslideImageServer: file:///K:/path/to.svs"
    //
    // NOTE: regexes are written as plain Java strings (compiled via ~"...")
    // rather than Groovy slashy-strings, because slashy-strings can't contain
    // unescaped forward slashes — and we need to match literal slashes here.
    def serverPath = server.getPath()
    if (serverPath != null) {
        def pat = ~"file:/+(.+?\\.svs|.+?\\.tiff?|.+?\\.png)\$"
        def m = pat.matcher(serverPath)
        if (m.find()) {
            return URLDecoder.decode(m.group(1), "UTF-8").replace('/', File.separator)
        }
    }

    return null
}

def uriToFilesystemPath(uri) {
    if (uri == null) return null
    try {
        // java.io.File handles file: URIs cleanly on all platforms.
        def f = new File(uri)
        if (f.exists()) return f.absolutePath
    } catch (Throwable t) {
        // not a file: URI, fall through
    }
    // Last resort: strip "file:" prefix and decode
    def s = uri.toString()
    if (s.startsWith("file:")) {
        s = s.replaceFirst("^file:/+", "")
        try {
            s = URLDecoder.decode(s, "UTF-8")
        } catch (Throwable t) {}
        // If the path now starts with a Windows-style drive letter, normalise
        // separators and return.
        def drivePat = ~"^[A-Za-z]:.*"
        if (drivePat.matcher(s).matches()) {
            return s.replace('/', File.separator)
        }
    }
    return null
}
