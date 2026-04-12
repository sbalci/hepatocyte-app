/**
 * hepatocyte_menu.groovy
 *
 * Step-by-step QuPath menu for the hepatocyte-app workflow.
 *
 * Run this script ONCE per QuPath session (Automate > Script editor > File >
 * Open > pick this script > Run). It installs a "Hepatocyte" submenu under
 * the Extensions menu with the following items:
 *
 *   1. Import slides from folder...
 *           Pick a folder. Recursively find every .svs, add to the project,
 *           set image type to brightfield H&E. Idempotent.
 *
 *   2. Run inference on selected annotations
 *           Run the segmentation model on every selected annotation. Same
 *           round-trip as the standalone hepatocyte_segment.groovy script:
 *           wand/polygon shapes are clipped, polygons are imported back as
 *           classified QuPath annotations, per-class counts are added to the
 *           parent annotation, and an Excel report is written under
 *           <qupath_project>/reports/<slide_name>/.
 *
 *   ───
 *
 *   Settings:️  Settings...                  (advanced mode: paths + parameters)
 *   🔄  Reset settings to defaults
 *   About / Help
 *
 * Settings are persisted to <qupath_project>/config/hepatocyte_config.json
 * via QuPath's bundled GsonTools, so they survive QuPath restarts (you only
 * have to re-run THIS script to reinstall the menu after a restart).
 *
 * Reference: pattern adapted from
 *   D:\DigitalPathologyDrafts\spider-qupath\scripts\spider_plugin_menu.groovy
 *   D:\DigitalPathologyDrafts\kaiko-qupath\scripts\clinical_midnight_menu.groovy
 *   D:\DigitalPathologyDrafts\GrandQC-QuPath\scripts\GrandQC_Menu.groovy
 *
 * The inference logic is intentionally inlined here rather than imported
 * from hepatocyte_segment.groovy — Groovy's script-evaluation story in
 * QuPath's script editor is fragile, and a self-contained menu file is
 * easier to debug. If you fix a bug in the inference path here, mirror it
 * in hepatocyte_segment.groovy (the standalone "no-menu" alternative).
 */

import qupath.lib.gui.QuPathGUI
import qupath.lib.gui.scripting.QPEx
import qupath.lib.images.servers.ImageServerProvider
import qupath.lib.images.ImageData
import qupath.lib.io.GsonTools
import qupath.lib.io.PathIO
import qupath.lib.scripting.QP

import qupath.fx.dialogs.Dialogs

import com.google.gson.JsonObject
import com.google.gson.JsonParser

import org.locationtech.jts.io.WKTWriter

import javafx.application.Platform
import javafx.geometry.Insets
import javafx.scene.control.Alert
import javafx.scene.control.Alert.AlertType
import javafx.scene.control.Button
import javafx.scene.control.ButtonType
import javafx.scene.control.ChoiceBox
import javafx.scene.control.Dialog
import javafx.scene.control.Label
import javafx.scene.control.MenuItem
import javafx.scene.control.SeparatorMenuItem
import javafx.scene.control.TextField
import javafx.scene.layout.GridPane
import javafx.scene.layout.HBox
import javafx.scene.layout.VBox
import javafx.stage.DirectoryChooser
import javafx.stage.FileChooser

import java.awt.image.BufferedImage
import java.io.File
import java.net.URLDecoder
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.Paths
import java.util.UUID
import java.util.stream.Collectors

// =====================================================================
// Class names the model emits as predictions. Annotations with one of
// these PathClasses are MODEL OUTPUT, not user-drawn ROIs, and should
// never be fed back into inference. Anything else (including null,
// "Tissue", or any user-defined class) is a candidate for inference.
// =====================================================================
final HEPATOCYTE_PREDICTION_CLASSES = [
    "Balloon dystrophy",
    "Mesenchymal",
    "Non-nuclear",
    "Normal",
    "Steatosis",
] as Set

// =====================================================================
// Default config — used on first run, persisted into the project's
// config/hepatocyte_config.json after the first Settings save.
// =====================================================================
class HepatocyteConfig {
    // Paths
    static String repo         = "K:/hepatocyte-app"
    static String pythonExe    = "K:/hepatocyte-app/venv/Scripts/python.exe"
    static String pyScript     = "K:/hepatocyte-app/qupath/hepatocyte_qupath_inference.py"
    static String modelPath    = "K:/hepatocyte-app/weights/baseline-1-jit.pth"
    static String slidesRoot   = "K:/liver-tru-cut-medical/extractedData"

    // Inference parameters
    static int    patchSize    = 512
    static int    minAreaPx    = 15
    static int    minRoiSize   = 512
    static String device       = "auto"   // "auto" | "cuda" | "cpu"
    static double targetMpp    = 0.25     // model training MPP (40× ≈ 0.25, 20× ≈ 0.50)
    static boolean keepTempFiles = false

    // Tissue detection (built-in QuPath SimpleTissueDetection2 plugin)
    static int    tissueThreshold        = 220       // 0-255; higher = more aggressive
    static double tissuePixelSizeMicrons = 20.0      // analysis pixel size; bigger = faster
    static double tissueMinAreaMicrons   = 10000.0   // drop tissue islands smaller than this
    static double tissueMaxHoleMicrons   = 1000000.0 // fill holes smaller than this

    // -------- Persistence ----------------------------------------------------
    // Config lives at <qupath_project>/config/hepatocyte_config.json so it
    // follows the project across machines (assuming the project folder is
    // shared/synced).

    static File configFile() {
        def project = QP.getProject()
        if (project == null || project.getPath() == null) return null
        def projectDir = new File(project.getPath().toString()).parentFile
        def cfgDir = new File(projectDir, "config")
        cfgDir.mkdirs()
        return new File(cfgDir, "hepatocyte_config.json")
    }

    static Map toMap() {
        return [
            repo:                   repo,
            pythonExe:              pythonExe,
            pyScript:               pyScript,
            modelPath:              modelPath,
            slidesRoot:             slidesRoot,
            patchSize:              patchSize,
            minAreaPx:              minAreaPx,
            minRoiSize:             minRoiSize,
            device:                 device,
            targetMpp:              targetMpp,
            keepTempFiles:          keepTempFiles,
            tissueThreshold:        tissueThreshold,
            tissuePixelSizeMicrons: tissuePixelSizeMicrons,
            tissueMinAreaMicrons:   tissueMinAreaMicrons,
            tissueMaxHoleMicrons:   tissueMaxHoleMicrons,
        ]
    }

    static void load() {
        def f = configFile()
        if (f == null || !f.exists()) return
        try {
            def root = JsonParser.parseString(f.text).getAsJsonObject()
            if (root.has("repo"))         repo         = root.get("repo").getAsString()
            if (root.has("pythonExe"))    pythonExe    = root.get("pythonExe").getAsString()
            if (root.has("pyScript"))     pyScript     = root.get("pyScript").getAsString()
            if (root.has("modelPath"))    modelPath    = root.get("modelPath").getAsString()
            if (root.has("slidesRoot"))   slidesRoot   = root.get("slidesRoot").getAsString()
            if (root.has("patchSize"))    patchSize    = root.get("patchSize").getAsInt()
            if (root.has("minAreaPx"))    minAreaPx    = root.get("minAreaPx").getAsInt()
            if (root.has("minRoiSize"))   minRoiSize   = root.get("minRoiSize").getAsInt()
            if (root.has("device"))       device       = root.get("device").getAsString()
            if (root.has("targetMpp"))    targetMpp    = root.get("targetMpp").getAsDouble()
            if (root.has("keepTempFiles")) keepTempFiles = root.get("keepTempFiles").getAsBoolean()
            if (root.has("tissueThreshold"))        tissueThreshold        = root.get("tissueThreshold").getAsInt()
            if (root.has("tissuePixelSizeMicrons")) tissuePixelSizeMicrons = root.get("tissuePixelSizeMicrons").getAsDouble()
            if (root.has("tissueMinAreaMicrons"))   tissueMinAreaMicrons   = root.get("tissueMinAreaMicrons").getAsDouble()
            if (root.has("tissueMaxHoleMicrons"))   tissueMaxHoleMicrons   = root.get("tissueMaxHoleMicrons").getAsDouble()
            println "Loaded settings from ${f.absolutePath}"
        } catch (Throwable t) {
            println "WARNING: failed to read ${f.absolutePath}: ${t.message}"
        }
    }

    static void save() {
        def f = configFile()
        if (f == null) {
            println "WARNING: cannot save settings — no project is open."
            return
        }
        try {
            def gson = GsonTools.getInstance(true)
            f.text = gson.toJson(toMap())
            println "Saved settings to ${f.absolutePath}"
        } catch (Throwable t) {
            println "WARNING: failed to save ${f.absolutePath}: ${t.message}"
        }
    }

    static void resetToDefaults() {
        repo         = "K:/hepatocyte-app"
        pythonExe    = "K:/hepatocyte-app/venv/Scripts/python.exe"
        pyScript     = "K:/hepatocyte-app/qupath/hepatocyte_qupath_inference.py"
        modelPath    = "K:/hepatocyte-app/weights/baseline-1-jit.pth"
        slidesRoot   = "K:/liver-tru-cut-medical/extractedData"
        patchSize    = 512
        minAreaPx    = 15
        minRoiSize   = 512
        device       = "auto"
        targetMpp    = 0.25
        keepTempFiles = false
        tissueThreshold        = 220
        tissuePixelSizeMicrons = 20.0
        tissueMinAreaMicrons   = 10000.0
        tissueMaxHoleMicrons   = 1000000.0
    }
}

HepatocyteConfig.load()


// =====================================================================
// Step 1 — Import slides from folder
// =====================================================================

def importSlidesFromFolder() {
    def project = QP.getProject()
    if (project == null) {
        showError("No project is open",
            "Open or create a QuPath project first via File > Project > Open project...")
        return
    }

    // Folder picker. Default to the configured slides root if it exists.
    def chooser = new DirectoryChooser()
    chooser.setTitle("Select folder containing .svs slides (recursively)")
    def initial = new File(HepatocyteConfig.slidesRoot)
    if (initial.exists()) chooser.setInitialDirectory(initial)
    def chosen = chooser.showDialog(QuPathGUI.getInstance().getStage())
    if (chosen == null) {
        println "Import cancelled."
        return
    }

    // Persist the chosen folder for next time.
    HepatocyteConfig.slidesRoot = chosen.absolutePath.replace('\\', '/')
    HepatocyteConfig.save()

    println "=== Importing slides from ${chosen.absolutePath} ==="

    // Recursively find SVS files.
    def files = []
    try {
        files = Files.walk(Paths.get(chosen.toURI()))
            .filter { Files.isRegularFile(it) }
            .filter { it.toString().toLowerCase().endsWith(".svs") }
            .collect(Collectors.toList())
    } catch (Throwable t) {
        showError("Error scanning folder", "Could not walk ${chosen.absolutePath}: ${t.message}")
        return
    }
    println "Found ${files.size()} .svs file(s)"

    if (files.isEmpty()) {
        showInfo("No slides found",
            "No .svs files were found under:\n\n${chosen.absolutePath}\n\n" +
            "Make sure your slides are extracted into per-case subfolders before re-running.")
        return
    }

    // Add to project, skipping duplicates.
    def existingNames = project.getImageList().collect { it.getImageName() } as Set
    int added = 0, skipped = 0, errors = 0

    for (Path path : files) {
        def file = path.toFile()
        def imageName = file.getName()
        if (existingNames.contains(imageName)) {
            println "  SKIP (already in project): ${imageName}"
            skipped++
            continue
        }
        try {
            def uri = file.toURI()
            def support = ImageServerProvider.getPreferredUriImageSupport(BufferedImage.class, uri.toString())
            if (support == null || support.getBuilders().isEmpty()) {
                println "  ERROR (no image support): ${imageName}"
                errors++
                continue
            }
            def entry = project.addImage(support.getBuilders().get(0))
            entry.setImageName(imageName)
            println "  ADDED: ${imageName}"
            added++
        } catch (Throwable t) {
            println "  ERROR (${imageName}): ${t.message}"
            errors++
        }
    }

    project.syncChanges()

    // Set image type to BRIGHTFIELD_H_E for any image that isn't already H&E.
    println ""
    println "Setting image type to BRIGHTFIELD_H_E for new images..."
    int heUpdated = 0, heAlready = 0, heErrors = 0
    for (def entry : project.getImageList()) {
        try {
            def imgData = entry.readImageData()
            if (imgData.getImageType() != ImageData.ImageType.BRIGHTFIELD_H_E) {
                imgData.setImageType(ImageData.ImageType.BRIGHTFIELD_H_E)
                entry.saveImageData(imgData)
                heUpdated++
            } else {
                heAlready++
            }
        } catch (Throwable t) {
            println "  H&E ERROR (${entry.getImageName()}): ${t.message}"
            heErrors++
        }
    }
    project.syncChanges()

    // Force the GUI's project browser (the Image list panel on the left) to
    // re-read the project file, otherwise newly added slides only appear
    // after the user closes and reopens the project. Wrapped in
    // Platform.runLater because UI updates must run on the JavaFX thread.
    Platform.runLater {
        try {
            QuPathGUI.getInstance().refreshProject()
        } catch (Throwable t) {
            println "WARNING: refreshProject() failed: ${t.message}"
            println "         Close and reopen the project to see the new slides."
        }
    }

    println ""
    println "=== Import summary ==="
    println "  .svs found:          ${files.size()}"
    println "  added to project:    ${added}"
    println "  skipped (existing):  ${skipped}"
    println "  add errors:          ${errors}"
    println "  set to H&E:          ${heUpdated}"
    println "  already H&E:         ${heAlready}"
    println "  H&E errors:          ${heErrors}"

    showInfo("Import complete",
        "Found ${files.size()} .svs file(s)\n" +
        "Added to project: ${added}\n" +
        "Skipped (already in project): ${skipped}\n" +
        (errors > 0 ? "Errors: ${errors}\n" : "") +
        "\n" +
        "Set to H&E: ${heUpdated}\n" +
        "Already H&E: ${heAlready}\n" +
        (heErrors > 0 ? "H&E errors: ${heErrors}\n" : "") +
        "\nNew slides are now visible in the Image list panel on the left.\n" +
        "Next: open a slide, draw an annotation, then run\n" +
        "\"2. Run inference on selected annotations\".")
}


// =====================================================================
// Step 2 — Run inference on selected annotations (single slide, GUI)
// =====================================================================

def runInferenceFromMenu() {
    def imageData = QP.getCurrentImageData()
    if (imageData == null) {
        showError("No image is open",
            "Open a slide from the Image list panel before running inference.")
        return
    }

    def selected = QP.getSelectedObjects().findAll { it.isAnnotation() && it.getROI() != null }
    if (selected.isEmpty()) {
        showError("No annotation selected",
            "Draw a Rectangle / Polygon / Wand annotation around the region you\n" +
            "want analyzed, click on it so it's highlighted, then run this step.")
        return
    }

    if (!validateConfiguredPaths()) return

    def slidePath = resolveSlidePath(imageData)
    if (slidePath == null) {
        showError("Could not resolve slide path",
            "QuPath's image server URI did not look like a local file URI.\n" +
            "Re-add the slide as a local file and try again.")
        return
    }

    println ""
    println "=== Running inference ==="
    println "Slide:  ${slidePath}"
    println "Model:  ${HepatocyteConfig.modelPath}"
    println "ROIs:   ${selected.size()} selected"

    def result = processSlideAnnotations(imageData, selected, slidePath)

    if (result.error) {
        showError("Inference failed", result.error)
        return
    }
    if (result.skippedSmall == selected.size()) {
        showError("All annotations too small",
            "All ${selected.size()} selected annotation(s) are smaller than\n" +
            "${HepatocyteConfig.minRoiSize}x${HepatocyteConfig.minRoiSize} px (one model patch).\n" +
            "Draw a larger annotation and re-run.")
        return
    }

    // Live image: refresh the hierarchy in the GUI.
    QP.fireHierarchyUpdate()

    showInfo("Inference complete",
        "${result.imported} polygon(s) added to the hierarchy.\n" +
        "Per-class counts visible in the Annotations table.\n" +
        (result.reportRel ? "\nExcel report:\n${result.reportRel}\n(under your QuPath project folder)" : ""))
}


// =====================================================================
// Step 3 — Run inference on the whole project (unlabelled annotations)
// =====================================================================

def runInferenceWholeProject() {
    def project = QP.getProject()
    if (project == null) {
        showError("No project is open",
            "Open the QuPath project first via File > Project > Open project...")
        return
    }
    if (!validateConfiguredPaths()) return

    def imageList = project.getImageList()
    if (imageList.isEmpty()) {
        showInfo("Empty project", "This project has no images. Use 1. Import slides... first.")
        return
    }

    println ""
    println "=== Scanning project for unlabelled annotations ==="

    // Phase 1: scan every entry for unlabelled, unprocessed, large-enough annotations.
    // We hold on to the (entry, imgData, annotations) tuples so we don't have to
    // re-readImageData() in phase 2.
    def workItems = []   // each: [entry, imgData, annotations]
    int totalAnnotations = 0
    int alreadyProcessed = 0
    int tooSmall = 0

    for (def entry : imageList) {
        def imgData
        try {
            imgData = entry.readImageData()
        } catch (Throwable t) {
            println "  ${entry.getImageName()}: failed to read image data — ${t.message}"
            continue
        }
        def hierarchy = imgData.getHierarchy()
        def candidates = []
        for (def ann : hierarchy.getAnnotationObjects()) {
            if (!isInferenceCandidate(ann)) continue
            // Skip already-processed annotations (idempotent re-runs).
            if (ann.measurements.containsKey("Hepatocyte: total")) {
                alreadyProcessed++
                continue
            }
            // Skip too-small annotations up front.
            def roi = ann.getROI()
            if ((int) Math.ceil(roi.getBoundsWidth()) < HepatocyteConfig.minRoiSize ||
                (int) Math.ceil(roi.getBoundsHeight()) < HepatocyteConfig.minRoiSize) {
                tooSmall++
                continue
            }
            candidates << ann
        }
        if (!candidates.isEmpty()) {
            workItems << [entry: entry, imgData: imgData, annotations: candidates]
            totalAnnotations += candidates.size()
        }
    }

    if (workItems.isEmpty()) {
        showInfo("Nothing to do",
            "Scanned ${imageList.size()} image(s).\n\n" +
            "Found 0 unlabelled, unprocessed annotation(s) above the minimum size.\n\n" +
            "Already-processed annotations: ${alreadyProcessed}\n" +
            "Too-small annotations: ${tooSmall}\n\n" +
            "To process new slides, draw an annotation (any tool) and re-run this menu item.")
        return
    }

    def msg = new StringBuilder()
    msg << "Scanned ${imageList.size()} image(s).\n\n"
    msg << "Will process ${totalAnnotations} unlabelled annotation(s) across ${workItems.size()} slide(s).\n\n"
    if (alreadyProcessed > 0) msg << "Skipping ${alreadyProcessed} already-processed annotation(s).\n"
    if (tooSmall > 0)         msg << "Skipping ${tooSmall} too-small annotation(s).\n"
    msg << "\nPython will be invoked once per slide.\n"
    msg << "Estimated runtime: ~10-30 sec per slide (GPU).\n\n"
    msg << "Continue?"
    if (!Dialogs.showConfirmDialog("Whole-project inference", msg.toString())) {
        println "Cancelled."
        return
    }

    println ""
    println "=== Processing ${workItems.size()} slide(s) ==="
    long batchStart = System.currentTimeMillis()
    int processedSlides = 0
    int processedAnnotations = 0
    int totalPolygons = 0
    int errorSlides = 0
    def successfulEntries = [] as Set

    for (int i = 0; i < workItems.size(); i++) {
        def item = workItems[i]
        def entry = item.entry
        def imgData = item.imgData
        def annotations = item.annotations

        println ""
        println "[${i + 1}/${workItems.size()}] ${entry.getImageName()}: ${annotations.size()} annotation(s)"

        try {
            def slidePath = resolveSlidePath(imgData)
            if (slidePath == null) {
                println "  ERROR: could not resolve slide path"
                errorSlides++
                continue
            }
            def result = processSlideAnnotations(imgData, annotations, slidePath)
            if (result.error) {
                println "  ERROR: ${result.error}"
                errorSlides++
                continue
            }
            // Persist the modified imageData back to the project entry.
            entry.saveImageData(imgData)
            successfulEntries << entry
            processedSlides++
            processedAnnotations += annotations.size()
            totalPolygons += result.imported
            println "  → ${result.imported} polygon(s)"
        } catch (Throwable t) {
            println "  ERROR: ${t.message}"
            errorSlides++
        }
    }

    project.syncChanges()
    refreshGuiAfterBatch(successfulEntries)

    double elapsed = (System.currentTimeMillis() - batchStart) / 1000.0
    println ""
    println "=== Batch summary ==="
    println "Slides processed:    ${processedSlides}/${workItems.size()}"
    println "Annotations:         ${processedAnnotations}"
    println "Polygons generated:  ${totalPolygons}"
    println "Errors:              ${errorSlides}"
    println "Elapsed:             ${(int) elapsed}s"

    showInfo("Whole-project inference complete",
        "Processed ${processedSlides} slide(s), ${processedAnnotations} annotation(s).\n\n" +
        "Generated ${totalPolygons} polygon(s) total.\n" +
        (errorSlides > 0 ? "Errors: ${errorSlides}\n" : "") +
        "Elapsed: ${(int) elapsed}s\n\n" +
        "Per-slide Excel reports under <project>/reports/<slide>/.\n" +
        "Open any image to see its new annotations.")
}


// =====================================================================
// Step 4 / 5 — Auto-detect tissue (built-in QuPath plugin)
// =====================================================================
//
// Uses qupath.imagej.detect.tissue.SimpleTissueDetection2 — the canonical
// QuPath tissue detector. Parameters are exposed via the Settings dialog.
// Detected tissue annotations get the PathClass "Tissue", which means they
// are picked up by `3. Run inference on whole project` automatically.
//
// Workflow:
//   4. Auto-detect tissue (current slide)        — runs on the displayed image
//   5. Auto-detect tissue (whole project)        — runs on every image in the project

/**
 * Compute the effective minimum tissue area for SimpleTissueDetection2.
 *
 * The user-configured `tissueMinAreaMicrons` is treated as a *floor*; we
 * raise it (per-slide) so the detector never produces tissue islands smaller
 * than one model patch. This prevents the auto-detected tissue list from
 * containing regions that the inference step would just skip anyway.
 *
 * Per-slide minimum:
 *   minRoiSidePx (e.g. 512) * slideMpp (e.g. 0.25 μm/px on 40×) = 128 μm
 *   minArea = 128² = 16384 μm²    (40×)
 *   minArea = 256² = 65536 μm²    (20×)
 *
 * If the slide has no MPP metadata we fall back to the configured value.
 */
def effectiveTissueMinAreaMicrons(imgData) {
    double configured = HepatocyteConfig.tissueMinAreaMicrons
    try {
        def cal = imgData.getServer().getPixelCalibration()
        double mpp = cal.getAveragedPixelSizeMicrons()
        if (mpp > 0) {
            double sideMicrons = HepatocyteConfig.minRoiSize * mpp
            double computed = sideMicrons * sideMicrons
            return Math.max(configured, computed)
        }
    } catch (Throwable t) {
        // fall through
    }
    return configured
}

def tissueDetectionParamsJson(imgData) {
    // SimpleTissueDetection2 expects a JSON string with these keys.
    double minArea = effectiveTissueMinAreaMicrons(imgData)
    return "{\"threshold\": ${HepatocyteConfig.tissueThreshold}, " +
           "\"requestedPixelSizeMicrons\": ${HepatocyteConfig.tissuePixelSizeMicrons}, " +
           "\"minAreaMicrons\": ${minArea}, " +
           "\"maxHoleAreaMicrons\": ${HepatocyteConfig.tissueMaxHoleMicrons}, " +
           "\"darkBackground\": false, " +
           "\"smoothImage\": true, " +
           "\"medianCleanup\": true, " +
           "\"dilateBoundaries\": false, " +
           "\"smoothCoordinates\": true, " +
           "\"excludeOnBoundary\": false, " +
           "\"singleAnnotation\": false}"
}

def classifyTissueAnnotations(annotations) {
    // Assign the "Tissue" PathClass to the given annotations so the inference
    // filter picks them up. Caller is responsible for passing only the
    // newly-created annotations (NOT pre-existing user-drawn ones).
    def tissueClass
    try {
        // QuPath 0.5+ canonical API
        tissueClass = qupath.lib.objects.classes.PathClass.fromString("Tissue")
    } catch (Throwable t) {
        // Older QuPath (<0.5) — fall back to PathClassFactory if present.
        tissueClass = qupath.lib.objects.classes.PathClassFactory.getPathClass("Tissue")
    }
    int n = 0
    for (def ann : annotations) {
        if (ann.getROI() == null)
            continue
        if (ann.getPathClass() == null) {
            ann.setPathClass(tissueClass)
            n++
        }
    }
    return n
}

def detectTissueCurrentSlide() {
    def imageData = QP.getCurrentImageData()
    if (imageData == null) {
        showError("No image is open",
            "Open a slide from the Image list panel before running tissue detection.")
        return
    }
    double effectiveMinArea = effectiveTissueMinAreaMicrons(imageData)
    println ""
    println "=== Detecting tissue (current slide) ==="
    println "Image: ${imageData.getServer().getMetadata().getName()}"
    println "Params: threshold=${HepatocyteConfig.tissueThreshold}, " +
            "pixelSize=${HepatocyteConfig.tissuePixelSizeMicrons}um, " +
            "minArea=${effectiveMinArea}um^2 (>= one ${HepatocyteConfig.minRoiSize}px patch)"

    // Snapshot existing annotations BEFORE the plugin runs. SimpleTissueDetection2
    // calls clearAllObjects() on its parent, so anything the user already drew
    // (or any prior tissue run) gets wiped. We restore them after.
    def hierarchy = imageData.getHierarchy()
    def existingAnnotations = new ArrayList(hierarchy.getAnnotationObjects())
    def existingSet = existingAnnotations as Set

    try {
        QPEx.runPlugin('qupath.imagej.detect.tissue.SimpleTissueDetection2',
                       imageData, tissueDetectionParamsJson(imageData))
    } catch (Throwable t) {
        showError("Tissue detection failed", t.message)
        return
    }

    def afterAnnotations = new ArrayList(hierarchy.getAnnotationObjects())
    def afterSet = afterAnnotations as Set
    def newAnnotations = afterAnnotations.findAll { !existingSet.contains(it) }
    def deletedAnnotations = existingAnnotations.findAll { !afterSet.contains(it) }

    int restored = 0
    if (!deletedAnnotations.isEmpty()) {
        hierarchy.addObjects(deletedAnnotations)
        restored = deletedAnnotations.size()
    }

    int newCount = newAnnotations.size()
    int classified = classifyTissueAnnotations(newAnnotations)
    QP.fireHierarchyUpdate()

    println "Created ${newCount} new tissue annotation(s), classified ${classified} as 'Tissue'" +
            (restored > 0 ? ", restored ${restored} pre-existing annotation(s)" : "")
    showInfo("Tissue detection complete",
        "Created ${newCount} tissue annotation(s) >= one model patch.\n" +
        "Classified ${classified} as 'Tissue'.\n" +
        (restored > 0 ? "Restored ${restored} pre-existing annotation(s).\n" : "") +
        "\nNext step: run\n" +
        "Extensions > Hepatocyte > 3. Run inference on whole project\n" +
        "to feed these regions through the segmentation model.")
}

def detectTissueWholeProject() {
    def project = QP.getProject()
    if (project == null) {
        showError("No project is open",
            "Open the QuPath project first via File > Project > Open project...")
        return
    }
    def imageList = project.getImageList()
    if (imageList.isEmpty()) {
        showInfo("Empty project", "This project has no images. Use 1. Import slides... first.")
        return
    }

    if (!Dialogs.showConfirmDialog("Auto-detect tissue (whole project)",
            "Run tissue detection on all ${imageList.size()} image(s) in this project?\n\n" +
            "Each image is processed by SimpleTissueDetection2 and the resulting\n" +
            "annotations get the 'Tissue' PathClass.\n\n" +
            "This is idempotent at the per-image level: re-running will create\n" +
            "additional 'Tissue' annotations if you've already run it. Use the\n" +
            "Annotations panel to delete duplicates if needed.\n\n" +
            "Continue?")) {
        println "Cancelled."
        return
    }

    println ""
    println "=== Detecting tissue (whole project) ==="
    println "Params: threshold=${HepatocyteConfig.tissueThreshold}, " +
            "pixelSize=${HepatocyteConfig.tissuePixelSizeMicrons}um, " +
            "minArea floor=${HepatocyteConfig.tissueMinAreaMicrons}um^2 " +
            "(per-slide minimum >= one ${HepatocyteConfig.minRoiSize}px patch)"

    long t0 = System.currentTimeMillis()
    int processed = 0
    int totalNew = 0
    int totalRestored = 0
    int errorCount = 0
    def successfulEntries = [] as Set

    for (int i = 0; i < imageList.size(); i++) {
        def entry = imageList[i]
        println ""
        println "[${i + 1}/${imageList.size()}] ${entry.getImageName()}"
        try {
            def imgData = entry.readImageData()
            // SimpleTissueDetection2 needs the QP "current" context to be set.
            QPEx.setBatchProjectAndImage(project, imgData)
            // Recompute the param JSON per slide so the minArea floor uses
            // this slide's MPP (40x and 20x slides need different floors).
            def paramJson = tissueDetectionParamsJson(imgData)
            double effMin = effectiveTissueMinAreaMicrons(imgData)

            // Snapshot existing annotations BEFORE the plugin runs — it calls
            // clearAllObjects() and would otherwise destroy user-drawn ROIs
            // and any prior 'Tissue' annotations.
            def hierarchy = imgData.getHierarchy()
            def existingAnnotations = new ArrayList(hierarchy.getAnnotationObjects())
            def existingSet = existingAnnotations as Set

            QPEx.runPlugin('qupath.imagej.detect.tissue.SimpleTissueDetection2',
                           imgData, paramJson)

            def afterAnnotations = new ArrayList(hierarchy.getAnnotationObjects())
            def afterSet = afterAnnotations as Set
            def newAnnotations = afterAnnotations.findAll { !existingSet.contains(it) }
            def deletedAnnotations = existingAnnotations.findAll { !afterSet.contains(it) }

            int restored = 0
            if (!deletedAnnotations.isEmpty()) {
                hierarchy.addObjects(deletedAnnotations)
                restored = deletedAnnotations.size()
            }

            int newCount = newAnnotations.size()
            int classified = classifyTissueAnnotations(newAnnotations)
            entry.saveImageData(imgData)
            successfulEntries << entry
            processed++
            totalNew += newCount
            totalRestored += restored
            println "  -> ${newCount} new tissue annotation(s) (minArea=${effMin}um^2), " +
                    "${classified} classified" +
                    (restored > 0 ? ", ${restored} pre-existing restored" : "")
        } catch (Throwable t) {
            println "  ERROR: ${t.message}"
            errorCount++
        }
    }
    project.syncChanges()
    refreshGuiAfterBatch(successfulEntries)

    double elapsed = (System.currentTimeMillis() - t0) / 1000.0
    println ""
    println "=== Tissue-detection batch summary ==="
    println "Slides processed:     ${processed}/${imageList.size()}"
    println "New tissue regions:   ${totalNew}"
    if (totalRestored > 0)
        println "Restored annotations: ${totalRestored}"
    println "Errors:               ${errorCount}"
    println "Elapsed:              ${(int) elapsed}s"

    showInfo("Tissue detection complete",
        "Processed ${processed} slide(s).\n" +
        "Created ${totalNew} new tissue annotation(s) total.\n" +
        (totalRestored > 0 ? "Restored ${totalRestored} pre-existing annotation(s).\n" : "") +
        (errorCount > 0 ? "Errors: ${errorCount}\n" : "") +
        "Elapsed: ${(int) elapsed}s\n\n" +
        "Next step: run\n" +
        "Extensions > Hepatocyte > 3. Run inference on whole project\n" +
        "to feed every tissue region through the segmentation model.")
}


// =====================================================================
// Shared inference helper — used by both per-slide and whole-project items.
// Pure logic, no GUI calls. Returns a result map:
//   [imported: <int>, error: <String|null>, skippedSmall: <int>, reportRel: <String|null>]
// =====================================================================

def processSlideAnnotations(imageData, annotations, String slidePath) {
    def result = [imported: 0, error: null, skippedSmall: 0, reportRel: null]

    // Filter small annotations defensively. The whole-project caller already
    // pre-filtered, but the per-slide caller passes the user's selection raw.
    def wktWriter = new WKTWriter()
    def rawRois = annotations.collect { ann ->
        def roi = ann.getROI()
        def shapeWkt = null
        try {
            def geometry = roi.getGeometry()
            if (geometry != null) shapeWkt = wktWriter.write(geometry).toString()
        } catch (Throwable t) {
            println "  WARNING: could not extract WKT geometry for ${ann.getID()}: ${t.message}"
        }
        [
            id:        ann.getID().toString(),
            x:         (int) Math.floor(roi.getBoundsX()),
            y:         (int) Math.floor(roi.getBoundsY()),
            w:         (int) Math.ceil(roi.getBoundsWidth()),
            h:         (int) Math.ceil(roi.getBoundsHeight()),
            shape_wkt: shapeWkt,
            ann:       ann,
        ]
    }
    def rois = []
    rawRois.each { r ->
        if (r.w < HepatocyteConfig.minRoiSize || r.h < HepatocyteConfig.minRoiSize) {
            println "  SKIP small annotation: ${r.w}x${r.h} (minimum is " +
                    "${HepatocyteConfig.minRoiSize}x${HepatocyteConfig.minRoiSize})"
            result.skippedSmall++
            return
        }
        rois << r
    }
    if (rois.isEmpty()) {
        return result  // nothing to send to Python; caller decides whether to error
    }
    rois.eachWithIndex { r, i ->
        def shapeNote = r.shape_wkt != null ? "shape" : "bbox-only"
        println "  roi ${i + 1}: (${r.x},${r.y}) ${r.w}x${r.h} (${shapeNote})"
    }

    // Build request — strip the local-only `ann` field before serialization.
    def requestRois = rois.collect { r ->
        [id: r.id, x: r.x, y: r.y, w: r.w, h: r.h, shape_wkt: r.shape_wkt]
    }
    def request = [
        slide_path:   slidePath,
        model_path:   HepatocyteConfig.modelPath,
        rois:         requestRois,
        patch_size:   HepatocyteConfig.patchSize,
        min_area:     HepatocyteConfig.minAreaPx,
        min_roi_size: HepatocyteConfig.minRoiSize,
        device:       HepatocyteConfig.device,
        target_mpp:   HepatocyteConfig.targetMpp,
    ]

    // Temp + report file locations under the open project.
    def projectPath = QP.getProject()?.getPath()
    def projectDir = projectPath != null ? new File(projectPath.toString()).parentFile : null
    def tempDir
    if (projectDir != null) {
        tempDir = new File(projectDir, "tmp")
    } else {
        tempDir = new File(System.getProperty("java.io.tmpdir"))
    }
    tempDir.mkdirs()

    def runId = UUID.randomUUID().toString().take(8)
    def requestFile = new File(tempDir, "hepatocyte_request_${runId}.json")
    def outputFile  = new File(tempDir, "hepatocyte_result_${runId}.geojson")

    def reportFile = null
    if (projectDir != null) {
        def slideStem = imageData.getServer().getMetadata().getName() ?: "unknown_slide"
        def dot = slideStem.lastIndexOf('.')
        if (dot > 0) slideStem = slideStem.substring(0, dot)
        slideStem = slideStem.replaceAll("[\\\\/:*?\"<>|]", "_")
        def stamp = new java.text.SimpleDateFormat("yyyyMMdd_HHmmss").format(new Date())
        def reportsDir = new File(new File(projectDir, "reports"), slideStem)
        reportsDir.mkdirs()
        reportFile = new File(reportsDir, "${stamp}_${runId}.xlsx")
        result.reportRel = "reports/${slideStem}/${stamp}_${runId}.xlsx"
        request.output_xlsx_path = reportFile.absolutePath
    }

    def gson = GsonTools.getInstance(true)
    requestFile.text = gson.toJson(request)
    println "  Wrote request: ${requestFile.absolutePath}"

    // Run Python.
    def cmd = [
        HepatocyteConfig.pythonExe,
        HepatocyteConfig.pyScript,
        requestFile.absolutePath,
        outputFile.absolutePath,
    ]*.toString()

    long t0 = System.currentTimeMillis()
    def proc
    try {
        proc = new ProcessBuilder(cmd).redirectErrorStream(true).start()
    } catch (Throwable t) {
        result.error = "Failed to start Python: ${t.message}"
        return result
    }
    proc.inputStream.eachLine { line -> println "    [py] ${line}" }
    int exit = proc.waitFor()
    double elapsed = (System.currentTimeMillis() - t0) / 1000.0
    println "  Python exited with code ${exit} after ${elapsed}s"

    if (exit != 0) {
        result.error = "Python exited with code ${exit}. See [py] lines above."
        if (!HepatocyteConfig.keepTempFiles) requestFile.delete()
        return result
    }
    if (!outputFile.exists()) {
        result.error = "Python reported success but ${outputFile.absolutePath} does not exist."
        return result
    }

    // Parse and import into the hierarchy of the passed-in imageData.
    def importedObjects = []
    outputFile.withInputStream { is ->
        importedObjects = PathIO.readObjectsFromGeoJSON(is)
    }
    println "  Parsed ${importedObjects.size()} feature(s) from GeoJSON"
    if (!importedObjects.isEmpty()) {
        imageData.getHierarchy().addObjects(importedObjects)
    }

    // Per-class measurements on each parent ROI.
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
    rois.each { r ->
        def counts = countsPerRoi[r.id] ?: [:]
        int total = 0
        counts.each { className, n ->
            def key = ("Hepatocyte: " + className).toString()
            r.ann.measurements.put(key, (double) n)
            total += (n as int)
        }
        r.ann.measurements.put("Hepatocyte: total", (double) total)
    }

    if (!HepatocyteConfig.keepTempFiles) {
        requestFile.delete()
        outputFile.delete()
    }

    result.imported = importedObjects.size()
    return result
}

/**
 * An annotation is a candidate for inference if it is NOT a model prediction
 * and has a non-empty ROI. Model predictions are annotations whose PathClass
 * is one of the hepatocyte class names emitted by the inference script.
 *
 * Returns true for:
 *   - User-drawn unlabelled annotations (PathClass == null)
 *   - Auto-detected tissue annotations (PathClass == "Tissue")
 *   - Any other class the user might have manually applied
 *
 * Returns false for:
 *   - Model prediction polygons (PathClass in HEPATOCYTE_PREDICTION_CLASSES)
 *   - Annotations without an ROI
 */
def isInferenceCandidate(ann) {
    if (ann == null) return false
    if (ann.getROI() == null) return false
    def cls = ann.getPathClass()
    if (cls == null) return true
    return !HEPATOCYTE_PREDICTION_CLASSES.contains(cls.toString())
}

/**
 * Refresh the GUI after a batch operation that modified one or more project
 * entries.
 *
 * Two things happen:
 *   1. `QuPathGUI.refreshProject()` re-reads the project file so the Image
 *      list panel reflects any new images / metadata.
 *   2. If the currently-displayed image is one of the entries we modified
 *      (`processedEntries`), re-open it via `openImageEntry` so the viewer
 *      reloads from disk and shows the new annotations. Without this, the
 *      displayed image keeps its stale in-memory hierarchy until the user
 *      manually clicks another image and back.
 *
 * Wrapped in Platform.runLater because UI updates must run on the JavaFX
 * thread (the batch loop typically runs on the script-executor thread).
 */
def refreshGuiAfterBatch(processedEntries) {
    Platform.runLater {
        try {
            def gui = QuPathGUI.getInstance()
            gui.refreshProject()

            def displayed = gui.getImageData()
            if (displayed != null && processedEntries != null && !processedEntries.isEmpty()) {
                def project = gui.getProject()
                if (project != null) {
                    def displayedEntry = project.getEntry(displayed)
                    if (displayedEntry != null && processedEntries.contains(displayedEntry)) {
                        try {
                            gui.openImageEntry(displayedEntry)
                        } catch (Throwable t) {
                            println "WARNING: failed to reload displayed image: ${t.message}"
                        }
                    }
                }
            }
        } catch (Throwable t) {
            println "WARNING: refreshProject() failed: ${t.message}"
            println "         Click any image in the Image list panel to refresh."
        }
    }
}

def validateConfiguredPaths() {
    def missing = []
    if (!new File(HepatocyteConfig.pythonExe).exists()) missing << "Python executable: ${HepatocyteConfig.pythonExe}"
    if (!new File(HepatocyteConfig.pyScript).exists())  missing << "Inference script: ${HepatocyteConfig.pyScript}"
    if (!new File(HepatocyteConfig.modelPath).exists()) missing << "Model checkpoint: ${HepatocyteConfig.modelPath}"
    if (!missing.isEmpty()) {
        showError("Configured paths missing",
            "The following configured paths do not exist on disk:\n\n" +
            missing.join("\n") +
            "\n\nUpdate them via Extensions > Hepatocyte > Settings...")
        return false
    }
    return true
}


// =====================================================================
// Settings dialog (advanced mode)
// =====================================================================

def showSettingsDialog() {
    Platform.runLater {
        def dialog = new Dialog<ButtonType>()
        dialog.setTitle("Hepatocyte settings")
        dialog.setHeaderText("Paths and inference parameters\n" +
                             "(saved to <project>/config/hepatocyte_config.json)")

        def grid = new GridPane()
        grid.setHgap(10)
        grid.setVgap(8)
        grid.setPadding(new Insets(15))

        int row = 0

        // Helper closure to add a labeled text field with a Browse button.
        def addPathRow = { String label, String initialValue, boolean dirOnly ->
            grid.add(new Label(label), 0, row)
            def field = new TextField(initialValue)
            field.setPrefWidth(420)
            grid.add(field, 1, row)
            def browse = new Button("Browse...")
            browse.setOnAction({
                if (dirOnly) {
                    def dc = new DirectoryChooser()
                    dc.setTitle(label)
                    def f = new File(field.getText())
                    if (f.exists() && f.isDirectory()) dc.setInitialDirectory(f)
                    else if (f.exists()) dc.setInitialDirectory(f.parentFile)
                    def chosen = dc.showDialog(dialog.getDialogPane().getScene().getWindow())
                    if (chosen != null) field.setText(chosen.absolutePath.replace('\\', '/'))
                } else {
                    def fc = new FileChooser()
                    fc.setTitle(label)
                    def f = new File(field.getText())
                    if (f.exists() && f.parentFile != null) fc.setInitialDirectory(f.parentFile)
                    def chosen = fc.showOpenDialog(dialog.getDialogPane().getScene().getWindow())
                    if (chosen != null) field.setText(chosen.absolutePath.replace('\\', '/'))
                }
            } as javafx.event.EventHandler)
            grid.add(browse, 2, row)
            row++
            return field
        }

        def repoField       = addPathRow.call("Repo folder",        HepatocyteConfig.repo,       true)
        def pythonField     = addPathRow.call("Python executable",  HepatocyteConfig.pythonExe,  false)
        def scriptField     = addPathRow.call("Inference script",   HepatocyteConfig.pyScript,   false)
        def modelField      = addPathRow.call("Model checkpoint",   HepatocyteConfig.modelPath,  false)
        def slidesField     = addPathRow.call("Slides root folder", HepatocyteConfig.slidesRoot, true)

        // Numeric / choice parameters.
        grid.add(new Label("Patch size (px)"), 0, row)
        def patchField = new TextField(HepatocyteConfig.patchSize.toString())
        grid.add(patchField, 1, row); row++

        grid.add(new Label("Min component area (px²)"), 0, row)
        def minAreaField = new TextField(HepatocyteConfig.minAreaPx.toString())
        grid.add(minAreaField, 1, row); row++

        grid.add(new Label("Min ROI size (px, smaller skipped)"), 0, row)
        def minRoiField = new TextField(HepatocyteConfig.minRoiSize.toString())
        grid.add(minRoiField, 1, row); row++

        grid.add(new Label("Device"), 0, row)
        def deviceChoice = new ChoiceBox<String>()
        deviceChoice.getItems().addAll("auto", "cuda", "cpu")
        deviceChoice.setValue(HepatocyteConfig.device)
        grid.add(deviceChoice, 1, row); row++

        grid.add(new Label("Target MPP (μm/px) — for the 20× / 40× barrier"), 0, row)
        def targetMppField = new TextField(HepatocyteConfig.targetMpp.toString())
        grid.add(targetMppField, 1, row); row++

        grid.add(new Label("Keep temp files"), 0, row)
        def keepTempChoice = new ChoiceBox<String>()
        keepTempChoice.getItems().addAll("no", "yes")
        keepTempChoice.setValue(HepatocyteConfig.keepTempFiles ? "yes" : "no")
        grid.add(keepTempChoice, 1, row); row++

        // ----- Tissue detection parameters -----
        grid.add(new Label("─── Tissue auto-detection (4. / 5.) ───"), 0, row, 2, 1); row++

        grid.add(new Label("Tissue threshold (0-255)"), 0, row)
        def tissueThresholdField = new TextField(HepatocyteConfig.tissueThreshold.toString())
        grid.add(tissueThresholdField, 1, row); row++

        grid.add(new Label("Tissue analysis pixel size (μm)"), 0, row)
        def tissuePixelSizeField = new TextField(HepatocyteConfig.tissuePixelSizeMicrons.toString())
        grid.add(tissuePixelSizeField, 1, row); row++

        grid.add(new Label("Tissue min area (μm²)"), 0, row)
        def tissueMinAreaField = new TextField(HepatocyteConfig.tissueMinAreaMicrons.toString())
        grid.add(tissueMinAreaField, 1, row); row++

        grid.add(new Label("Tissue max hole area (μm²)"), 0, row)
        def tissueMaxHoleField = new TextField(HepatocyteConfig.tissueMaxHoleMicrons.toString())
        grid.add(tissueMaxHoleField, 1, row); row++

        dialog.getDialogPane().setContent(grid)
        dialog.getDialogPane().getButtonTypes().addAll(ButtonType.OK, ButtonType.CANCEL)

        def result = dialog.showAndWait()
        if (result.isPresent() && result.get() == ButtonType.OK) {
            try {
                HepatocyteConfig.repo       = repoField.getText().trim()
                HepatocyteConfig.pythonExe  = pythonField.getText().trim()
                HepatocyteConfig.pyScript   = scriptField.getText().trim()
                HepatocyteConfig.modelPath  = modelField.getText().trim()
                HepatocyteConfig.slidesRoot = slidesField.getText().trim()
                HepatocyteConfig.patchSize  = Integer.parseInt(patchField.getText().trim())
                HepatocyteConfig.minAreaPx  = Integer.parseInt(minAreaField.getText().trim())
                HepatocyteConfig.minRoiSize = Integer.parseInt(minRoiField.getText().trim())
                HepatocyteConfig.device     = deviceChoice.getValue()
                HepatocyteConfig.targetMpp  = Double.parseDouble(targetMppField.getText().trim())
                HepatocyteConfig.keepTempFiles = (keepTempChoice.getValue() == "yes")
                HepatocyteConfig.tissueThreshold        = Integer.parseInt(tissueThresholdField.getText().trim())
                HepatocyteConfig.tissuePixelSizeMicrons = Double.parseDouble(tissuePixelSizeField.getText().trim())
                HepatocyteConfig.tissueMinAreaMicrons   = Double.parseDouble(tissueMinAreaField.getText().trim())
                HepatocyteConfig.tissueMaxHoleMicrons   = Double.parseDouble(tissueMaxHoleField.getText().trim())
                HepatocyteConfig.save()
                println "Settings updated."
            } catch (Throwable t) {
                showError("Invalid settings", "Could not save settings:\n${t.message}")
            }
        }
    }
}

def resetSettings() {
    def confirm = Dialogs.showConfirmDialog("Reset settings",
        "Reset all hepatocyte settings to their default values?\n" +
        "(This overwrites <project>/config/hepatocyte_config.json)")
    if (!confirm) return
    HepatocyteConfig.resetToDefaults()
    HepatocyteConfig.save()
    println "Settings reset to defaults."
}

def showAbout() {
    showInfo("Hepatocyte menu — about",
        "Step-by-step QuPath workflow for the hepatocyte-app project.\n\n" +
        "Workflow:\n" +
        "  1. Import slides from folder...\n" +
        "        Recursively find .svs files, add to project, set H&E.\n" +
        "  2. Run inference on selected annotations\n" +
        "        Per-region inference with the segmentation model.\n" +
        "        Predictions appear as classified polygons inside your\n" +
        "        annotation. Per-class counts in the Annotations table.\n" +
        "        Excel report under <project>/reports/<slide>/.\n\n" +
        "Settings (advanced): paths to Python, inference script, model\n" +
        "checkpoint, slides root folder, and inference parameters.\n" +
        "Settings persist in <project>/config/hepatocyte_config.json.\n\n" +
        "RESEARCH USE ONLY — NOT FOR CLINICAL DIAGNOSIS.")
}


// =====================================================================
// Helpers (slide-path resolver, dialogs)
// =====================================================================

def resolveSlidePath(imageData) {
    def server = imageData.getServer()
    def uris = []
    try { uris = server.getURIs() ?: [] } catch (Throwable t) {}

    for (def uri : uris) {
        def path = uriToFilesystemPath(uri)
        if (path != null) return path
    }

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
        def f = new File(uri)
        if (f.exists()) return f.absolutePath
    } catch (Throwable t) {}
    def s = uri.toString()
    if (s.startsWith("file:")) {
        s = s.replaceFirst("^file:/+", "")
        try { s = URLDecoder.decode(s, "UTF-8") } catch (Throwable t) {}
        def drivePat = ~"^[A-Za-z]:.*"
        if (drivePat.matcher(s).matches()) {
            return s.replace('/', File.separator)
        }
    }
    return null
}

def showError(String title, String message) {
    Platform.runLater {
        def alert = new Alert(AlertType.ERROR)
        alert.setTitle(title)
        alert.setHeaderText(null)
        alert.setContentText(message)
        alert.showAndWait()
    }
    println "ERROR: ${title} — ${message}"
}

def showInfo(String title, String message) {
    Platform.runLater {
        def alert = new Alert(AlertType.INFORMATION)
        alert.setTitle(title)
        alert.setHeaderText(null)
        alert.setContentText(message)
        alert.showAndWait()
    }
}


// =====================================================================
// Install the menu
// =====================================================================

def installMenu() {
    def gui = QuPathGUI.getInstance()
    if (gui == null) {
        println "ERROR: QuPath GUI not available — run this script from inside QuPath's script editor."
        return
    }
    def menu = gui.getMenu("Extensions>Hepatocyte", true)
    menu.getItems().clear()

    def importItem = new MenuItem("1. Import slides from folder...")
    importItem.setOnAction({ Platform.runLater { importSlidesFromFolder() } } as javafx.event.EventHandler)
    menu.getItems().add(importItem)

    def runItem = new MenuItem("2. Run inference on selected annotations")
    runItem.setOnAction({ Platform.runLater { runInferenceFromMenu() } } as javafx.event.EventHandler)
    menu.getItems().add(runItem)

    def runProjectItem = new MenuItem("3. Run inference on whole project (unlabelled / tissue)")
    runProjectItem.setOnAction({ Platform.runLater { runInferenceWholeProject() } } as javafx.event.EventHandler)
    menu.getItems().add(runProjectItem)

    menu.getItems().add(new SeparatorMenuItem())

    def detectTissueItem = new MenuItem("4. Auto-detect tissue (current slide)")
    detectTissueItem.setOnAction({ Platform.runLater { detectTissueCurrentSlide() } } as javafx.event.EventHandler)
    menu.getItems().add(detectTissueItem)

    def detectTissueProjectItem = new MenuItem("5. Auto-detect tissue (whole project)")
    detectTissueProjectItem.setOnAction({ Platform.runLater { detectTissueWholeProject() } } as javafx.event.EventHandler)
    menu.getItems().add(detectTissueProjectItem)

    menu.getItems().add(new SeparatorMenuItem())

    def settingsItem = new MenuItem("Settings...")
    settingsItem.setOnAction({ showSettingsDialog() } as javafx.event.EventHandler)
    menu.getItems().add(settingsItem)

    def resetItem = new MenuItem("Reset settings to defaults")
    resetItem.setOnAction({ Platform.runLater { resetSettings() } } as javafx.event.EventHandler)
    menu.getItems().add(resetItem)

    menu.getItems().add(new SeparatorMenuItem())

    def aboutItem = new MenuItem("About / Help")
    aboutItem.setOnAction({ Platform.runLater { showAbout() } } as javafx.event.EventHandler)
    menu.getItems().add(aboutItem)
}

installMenu()
println "Hepatocyte menu installed under Extensions > Hepatocyte"
println "Re-run this script after each QuPath restart to reinstall the menu."
