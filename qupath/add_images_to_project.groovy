/**
 * add_images_to_project.groovy
 *
 * Recursively finds every .svs file under K:\liver-tru-cut-medical\extractedData
 * and adds it to the currently-open QuPath project. Skips images that are
 * already in the project (matched by image name) so the script is idempotent —
 * re-running after extracting a new zip only adds the new slides.
 *
 * Adapted from PinkKidney/scripts/add_images_to_project.groovy.
 *
 * USAGE
 *   1. Open the QuPath project (default: K:\hepatocyte-app-qupath\project.qpproj)
 *      via File > Project > Open project... If you don't have a project yet, see
 *      qupath/PROJECT_SETUP.md.
 *   2. Automate > Script editor.
 *   3. File > Open > select this script.
 *   4. Click Run (the green triangle).
 *   5. Watch the log panel at the bottom for "Added <name>" / "Skipping <name>"
 *      and the final "Finished. Added N images." line.
 *   6. The new images appear in the Image list panel on the left side of QuPath.
 *
 * After this script finishes, run set_all_images_as_HE.groovy once so QuPath
 * uses H&E color deconvolution for every image. Both scripts are safe to re-run.
 */

import qupath.lib.images.servers.ImageServerProvider
import qupath.lib.gui.QuPathGUI
import javafx.application.Platform
import java.awt.image.BufferedImage
import java.nio.file.Files
import java.nio.file.Paths
import java.nio.file.Path
import java.util.stream.Collectors

// =====================================================================
// CONFIG — edit if your data lives somewhere other than the default
// =====================================================================
def IMAGE_DIR = new File("K:/liver-tru-cut-medical/extractedData")
// =====================================================================

if (!IMAGE_DIR.exists()) {
    print "ERROR: image directory not found at " + IMAGE_DIR.getAbsolutePath()
    print "       Edit the IMAGE_DIR constant at the top of this script."
    return
}

def project = getProject()
if (project == null) {
    print "ERROR: no project is open. Open the QuPath project first via"
    print "       File > Project > Open project... (default location:"
    print "       K:/hepatocyte-app-qupath/project.qpproj)."
    return
}

// Build a set of existing image names so we can skip duplicates and run idempotently.
def existingNames = project.getImageList().collect { it.getImageName() } as Set

// Recursively find every .svs under IMAGE_DIR.
def files = Files.walk(Paths.get(IMAGE_DIR.toURI()))
    .filter { Files.isRegularFile(it) }
    .filter { it.toString().toLowerCase().endsWith(".svs") }
    .collect(Collectors.toList())

print "Source directory: " + IMAGE_DIR.getAbsolutePath()
print "Found " + files.size() + " .svs files."
print "Project already contains " + existingNames.size() + " image(s)."
print ""

int addedCount = 0
int skippedCount = 0
int errorCount = 0

for (Path path : files) {
    File file = path.toFile()
    String imageName = file.getName()

    if (existingNames.contains(imageName)) {
        print "  SKIP (already in project): " + imageName
        skippedCount++
        continue
    }

    try {
        def uri = file.toURI()

        // Build the server (this validates the image can actually be read).
        def support = ImageServerProvider.getPreferredUriImageSupport(BufferedImage.class, uri.toString())
        if (support == null) {
            print "  ERROR (no image support): " + imageName
            errorCount++
            continue
        }

        def builders = support.getBuilders()
        if (builders.isEmpty()) {
            print "  ERROR (no builders): " + imageName
            errorCount++
            continue
        }

        // Add to project using the first (preferred) builder.
        def entry = project.addImage(builders.get(0))
        entry.setImageName(imageName)

        print "  ADDED: " + imageName
        addedCount++
    } catch (Exception e) {
        print "  ERROR (" + imageName + "): " + e.getMessage()
        errorCount++
    }
}

// Persist project changes to disk.
project.syncChanges()

// Force the GUI's project browser (the Image list panel on the left) to
// re-read the project file. Without this, newly added slides only appear
// after the user closes and reopens the project. Wrapped in Platform.runLater
// because UI updates must run on the JavaFX thread.
Platform.runLater {
    try {
        QuPathGUI.getInstance().refreshProject()
    } catch (Throwable t) {
        print "WARNING: refreshProject() failed: " + t.message
        print "         Close and reopen the project to see the new slides."
    }
}

print ""
print "=== SUMMARY ==="
print "Total .svs found:    " + files.size()
print "Added to project:    " + addedCount
print "Skipped (existing):  " + skippedCount
print "Errors:              " + errorCount
print ""
print "Project saved. New images are now visible in the Image list panel on the left."
print ""
print "Next step: run set_all_images_as_HE.groovy so QuPath uses H&E color deconvolution"
print "for the new images."
