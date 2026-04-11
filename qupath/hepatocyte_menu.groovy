/**
 * hepatocyte_menu.groovy
 *
 * Step-by-step QuPath menu for the hepatocyte-app workflow.
 *
 * Run this script ONCE per QuPath session (Automate > Script editor > File >
 * Open > pick this script > Run). It installs a "Hepatocyte" submenu under
 * the Extensions menu with the following items:
 *
 *   1️⃣  Import slides from folder...
 *           Pick a folder. Recursively find every .svs, add to the project,
 *           set image type to brightfield H&E. Idempotent.
 *
 *   2️⃣  Run inference on selected annotations
 *           Run the segmentation model on every selected annotation. Same
 *           round-trip as the standalone hepatocyte_segment.groovy script:
 *           wand/polygon shapes are clipped, polygons are imported back as
 *           classified QuPath annotations, per-class counts are added to the
 *           parent annotation, and an Excel report is written under
 *           <qupath_project>/reports/<slide_name>/.
 *
 *   ───
 *
 *   ⚙️  Settings...                  (advanced mode: paths + parameters)
 *   🔄  Reset settings to defaults
 *   ❓  About / Help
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
    static boolean keepTempFiles = false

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
            repo:         repo,
            pythonExe:    pythonExe,
            pyScript:     pyScript,
            modelPath:    modelPath,
            slidesRoot:   slidesRoot,
            patchSize:    patchSize,
            minAreaPx:    minAreaPx,
            minRoiSize:   minRoiSize,
            device:       device,
            keepTempFiles: keepTempFiles,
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
            if (root.has("keepTempFiles")) keepTempFiles = root.get("keepTempFiles").getAsBoolean()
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
        keepTempFiles = false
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
        "\"2️⃣ Run inference on selected annotations\".")
}


// =====================================================================
// Step 2 — Run inference on selected annotations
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

    // Validate paths from config.
    def missing = []
    if (!new File(HepatocyteConfig.pythonExe).exists()) missing << "Python executable: ${HepatocyteConfig.pythonExe}"
    if (!new File(HepatocyteConfig.pyScript).exists())  missing << "Inference script: ${HepatocyteConfig.pyScript}"
    if (!new File(HepatocyteConfig.modelPath).exists()) missing << "Model checkpoint: ${HepatocyteConfig.modelPath}"
    if (!missing.isEmpty()) {
        showError("Configured paths missing",
            "The following configured paths do not exist on disk:\n\n" +
            missing.join("\n") +
            "\n\nUpdate them via Extensions > Hepatocyte > Settings...")
        return
    }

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

    // Build the request map. Filter small annotations up front.
    def wktWriter = new WKTWriter()
    def rawRois = selected.collect { ann ->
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
        ]
    }

    def rois = []
    int skippedSmall = 0
    rawRois.each { r ->
        if (r.w < HepatocyteConfig.minRoiSize || r.h < HepatocyteConfig.minRoiSize) {
            println "  SKIP small annotation: ${r.w}x${r.h} (minimum is " +
                    "${HepatocyteConfig.minRoiSize}x${HepatocyteConfig.minRoiSize})"
            skippedSmall++
            return
        }
        rois << r
    }
    if (rois.isEmpty()) {
        showError("All annotations too small",
            "All ${rawRois.size()} selected annotation(s) are smaller than\n" +
            "${HepatocyteConfig.minRoiSize}x${HepatocyteConfig.minRoiSize} px (one model patch).\n" +
            "Draw a larger annotation and re-run.")
        return
    }
    rois.eachWithIndex { r, i ->
        def shapeNote = r.shape_wkt != null ? "shape" : "bbox-only"
        println "  roi ${i + 1}: (${r.x},${r.y}) ${r.w}x${r.h} (${shapeNote})"
    }

    def request = [
        slide_path:   slidePath,
        model_path:   HepatocyteConfig.modelPath,
        rois:         rois,
        patch_size:   HepatocyteConfig.patchSize,
        min_area:     HepatocyteConfig.minAreaPx,
        min_roi_size: HepatocyteConfig.minRoiSize,
        device:       HepatocyteConfig.device,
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

    // Excel report at <project>/reports/<slide>/<timestamp>_<runId>.xlsx
    def reportFile = null
    def reportRel = null
    if (projectDir != null) {
        def slideStem = imageData.getServer().getMetadata().getName() ?: "unknown_slide"
        def dot = slideStem.lastIndexOf('.')
        if (dot > 0) slideStem = slideStem.substring(0, dot)
        slideStem = slideStem.replaceAll("[\\\\/:*?\"<>|]", "_")
        def stamp = new java.text.SimpleDateFormat("yyyyMMdd_HHmmss").format(new Date())
        def reportsDir = new File(new File(projectDir, "reports"), slideStem)
        reportsDir.mkdirs()
        reportFile = new File(reportsDir, "${stamp}_${runId}.xlsx")
        reportRel = "reports/${slideStem}/${stamp}_${runId}.xlsx"
        request.output_xlsx_path = reportFile.absolutePath
        println "Excel report will be written to: ${reportRel}"
    }

    def gson = GsonTools.getInstance(true)
    requestFile.text = gson.toJson(request)
    println "Wrote request: ${requestFile.absolutePath}"

    // Run Python.
    def cmd = [
        HepatocyteConfig.pythonExe,
        HepatocyteConfig.pyScript,
        requestFile.absolutePath,
        outputFile.absolutePath,
    ]*.toString()
    println "Running: ${cmd.join(' ')}"

    long t0 = System.currentTimeMillis()
    def proc
    try {
        proc = new ProcessBuilder(cmd).redirectErrorStream(true).start()
    } catch (Throwable t) {
        showError("Failed to start Python", t.message)
        return
    }
    proc.inputStream.eachLine { line -> println "  [py] ${line}" }
    int exit = proc.waitFor()
    double elapsed = (System.currentTimeMillis() - t0) / 1000.0
    println "Python exited with code ${exit} after ${elapsed}s"

    if (exit != 0) {
        showError("Inference failed",
            "Python exited with code ${exit}. See the script editor log for details.")
        if (!HepatocyteConfig.keepTempFiles) requestFile.delete()
        return
    }
    if (!outputFile.exists()) {
        showError("No GeoJSON produced",
            "Python reported success but ${outputFile.absolutePath} does not exist.")
        return
    }

    // Parse and import.
    def importedObjects = []
    outputFile.withInputStream { is ->
        importedObjects = PathIO.readObjectsFromGeoJSON(is)
    }
    println "Parsed ${importedObjects.size()} feature(s) from GeoJSON"
    if (!importedObjects.isEmpty()) {
        imageData.getHierarchy().addObjects(importedObjects)
        QP.fireHierarchyUpdate()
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
    selected.each { ann ->
        def rid = ann.getID().toString()
        def counts = countsPerRoi[rid] ?: [:]
        int total = 0
        counts.each { className, n ->
            def key = ("Hepatocyte: " + className).toString()
            ann.measurements.put(key, (double) n)
            total += (n as int)
        }
        ann.measurements.put("Hepatocyte: total", (double) total)
    }

    // Cleanup temp files (preserve the Excel report — it's persistent).
    if (!HepatocyteConfig.keepTempFiles) {
        requestFile.delete()
        outputFile.delete()
    }

    println "\nDONE. ${importedObjects.size()} polygon(s) added to the hierarchy."
    println "Per-class counts in the Annotations table for each parent ROI."
    if (reportFile != null && reportFile.exists()) {
        println "Excel report: ${reportFile.absolutePath}"
    }

    showInfo("Inference complete",
        "${importedObjects.size()} polygon(s) added to the hierarchy.\n" +
        "Per-class counts visible in the Annotations table.\n" +
        (reportFile != null && reportFile.exists()
            ? "\nExcel report:\n${reportRel}\n(under your QuPath project folder)"
            : ""))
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

        grid.add(new Label("Keep temp files"), 0, row)
        def keepTempChoice = new ChoiceBox<String>()
        keepTempChoice.getItems().addAll("no", "yes")
        keepTempChoice.setValue(HepatocyteConfig.keepTempFiles ? "yes" : "no")
        grid.add(keepTempChoice, 1, row); row++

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
                HepatocyteConfig.keepTempFiles = (keepTempChoice.getValue() == "yes")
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
        "  1️⃣  Import slides from folder...\n" +
        "        Recursively find .svs files, add to project, set H&E.\n" +
        "  2️⃣  Run inference on selected annotations\n" +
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

    def importItem = new MenuItem("1\u20E3  Import slides from folder...")
    importItem.setOnAction({ Platform.runLater { importSlidesFromFolder() } } as javafx.event.EventHandler)
    menu.getItems().add(importItem)

    def runItem = new MenuItem("2\u20E3  Run inference on selected annotations")
    runItem.setOnAction({ Platform.runLater { runInferenceFromMenu() } } as javafx.event.EventHandler)
    menu.getItems().add(runItem)

    menu.getItems().add(new SeparatorMenuItem())

    def settingsItem = new MenuItem("\u2699  Settings...")
    settingsItem.setOnAction({ showSettingsDialog() } as javafx.event.EventHandler)
    menu.getItems().add(settingsItem)

    def resetItem = new MenuItem("\u21BB  Reset settings to defaults")
    resetItem.setOnAction({ Platform.runLater { resetSettings() } } as javafx.event.EventHandler)
    menu.getItems().add(resetItem)

    menu.getItems().add(new SeparatorMenuItem())

    def aboutItem = new MenuItem("\u2753  About / Help")
    aboutItem.setOnAction({ Platform.runLater { showAbout() } } as javafx.event.EventHandler)
    menu.getItems().add(aboutItem)
}

installMenu()
println "Hepatocyte menu installed under Extensions > Hepatocyte"
println "Re-run this script after each QuPath restart to reinstall the menu."
