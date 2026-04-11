/**
 * set_all_images_as_HE.groovy
 *
 * Sets every image in the currently-open QuPath project to brightfield H&E
 * (Hematoxylin & Eosin). QuPath uses this to pick the right color
 * deconvolution stains, which matters for any downstream pipeline that
 * relies on stain separation.
 *
 * Idempotent — already-H&E images are skipped.
 *
 * Adapted from PinkKidney/scripts/set_all_images_as_HE.groovy.
 *
 * USAGE
 *   1. Open the QuPath project (File > Project > Open project...).
 *   2. Run this script EITHER via Run > Run for project (recommended for batch),
 *      OR via the script editor's regular Run button (which loops in-process).
 *      Both work — the second is what's wired up below so the script doesn't
 *      need any special "Run for project" semantics.
 *   3. Confirm the dialog. Watch the log for per-image progress and the final
 *      SUMMARY block.
 *
 * Run this once after adding images to the project (e.g. after running
 * add_images_to_project.groovy). Re-running is safe.
 */

import qupath.fx.dialogs.Dialogs
import qupath.lib.gui.QuPathGUI
import qupath.lib.images.ImageData

def gui = QuPathGUI.getInstance()
if (gui == null) {
    println "ERROR: cannot find QuPath GUI instance. Please run from within QuPath."
    return
}

def project = gui.getProject()
if (project == null) {
    Dialogs.showErrorMessage("Error", "No project is open. Please open the project first via File > Project > Open project...")
    return
}

def imageList = project.getImageList()
def totalImages = imageList.size()
println "Found ${totalImages} image(s) in project."

if (totalImages == 0) {
    Dialogs.showErrorMessage("Error", "No images found in project. Run add_images_to_project.groovy first.")
    return
}

if (!Dialogs.showConfirmDialog("Set Image Type",
        "Set all ${totalImages} image(s) to Brightfield (H&E)?\n\n" +
        "This updates the image type metadata only — pixel data is not modified.")) {
    println "User cancelled."
    return
}

int successCount = 0
int skipCount = 0
int errorCount = 0

for (int i = 0; i < imageList.size(); i++) {
    def entry = imageList.get(i)
    def imageName = entry.getImageName()

    println ""
    println "[${i + 1}/${totalImages}] ${imageName}"

    try {
        def imageData = entry.readImageData()
        def currentType = imageData.getImageType()

        if (currentType != ImageData.ImageType.BRIGHTFIELD_H_E) {
            imageData.setImageType(ImageData.ImageType.BRIGHTFIELD_H_E)
            entry.saveImageData(imageData)
            println "  Set to BRIGHTFIELD_H_E (was: ${currentType})"
            successCount++
        } else {
            println "  Already BRIGHTFIELD_H_E, skipping"
            skipCount++
        }
    } catch (Exception e) {
        println "  ERROR: ${e.getMessage()}"
        errorCount++
    }
}

println ""
println "=== SUMMARY ==="
println "Total images:           ${totalImages}"
println "Updated to H&E:         ${successCount}"
println "Already H&E (skipped):  ${skipCount}"
println "Errors:                 ${errorCount}"

Dialogs.showPlainMessage("Complete",
        "Processed ${totalImages} image(s)\n\n" +
        "Updated to H&E: ${successCount}\n" +
        "Already H&E:    ${skipCount}\n" +
        "Errors:         ${errorCount}")

println ""
println "--- DONE ---"
