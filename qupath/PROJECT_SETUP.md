# QuPath project setup

How to create the QuPath project that the hepatocyte-app workflow uses.
You only need to do this **once**, the first time you set up the project on a
new machine. After that, the import scripts (`add_images_to_project.groovy`
and `set_all_images_as_HE.groovy`) handle adding new slides idempotently.

## Convention

The project lives in its own folder, separate from the data and from the
hepatocyte-app source code:

| Path | Contents |
|---|---|
| `K:\liver-tru-cut-medical\extractedData\<case>\<slide>.svs` | Slides (data) |
| `K:\hepatocyte-app-qupath\` | QuPath project folder |
| `K:\hepatocyte-app-qupath\project.qpproj` | QuPath project file |
| `K:\hepatocyte-app-qupath\data\<image_id>\` | Per-image QuPath data (annotations, thumbnails, etc.) |
| `K:\hepatocyte-app\qupath\` | hepatocyte-app's QuPath scripts (this folder) |

The project folder is **outside** the source repository so it can grow without
polluting the repo, and so QuPath's per-image data files don't end up in git.

## One-time setup

Skip steps 1–4 if `K:\hepatocyte-app-qupath\project.qpproj` already exists.

1. **Launch QuPath** (download from <https://qupath.github.io/> if not installed; version 0.5+).
2. **File → Project → Create project**.
3. In the directory chooser, navigate to `K:\` and create a new folder named
   `hepatocyte-app-qupath` (or pick the existing empty one). Click **Select Folder**.
4. QuPath creates `project.qpproj` inside that folder. The project starts empty.
5. **Open the script editor** with `Automate → Script editor` (or press `` Ctrl + ` ``).
6. **Open `add_images_to_project.groovy`**: in the script editor, `File → Open`
   → navigate to `K:\hepatocyte-app\qupath\add_images_to_project.groovy`.
7. **Click Run** (the green triangle ▶️ at the top of the script editor).
8. Watch the log panel at the bottom. You should see one `ADDED: <name>.svs`
   line per slide and a final `=== SUMMARY ===` block.
9. **Open `set_all_images_as_HE.groovy`** in the same script editor and click
   Run. Confirm the dialog. Watch the log for one `Set to BRIGHTFIELD_H_E` line
   per image.
10. **Done.** All slides are now in the project, classified as H&E, ready for
    annotation and for the per-region inference workflow described in
    `qupath/README.md` (the `hepatocyte_segment.groovy` script).

## Day-to-day: adding a new slide

After the one-time setup, the workflow for processing a new slide is:

1. Drop the new zip into `K:\liver-tru-cut-medical\rawData\` (or have it delivered there).
2. Extract it into `K:\liver-tru-cut-medical\extractedData\<case>\` (one folder
   per case). The simplest one-liner:
   ```{.powershell}
   Expand-Archive K:\liver-tru-cut-medical\rawData\<CASE>.zip -DestinationPath K:\liver-tru-cut-medical\extractedData\<CASE>
   ```
3. **In QuPath**: open the project, run `add_images_to_project.groovy`. It
   skips slides already in the project, so only the new one(s) get added.
4. **In QuPath**: run `set_all_images_as_HE.groovy`. It skips slides already
   marked H&E, so only the new one(s) get updated.
5. **In a terminal**: run `venv\Scripts\python.exe main.py` to process the
   new slide(s) through the segmentation pipeline (it auto-discovers and
   skips already-processed slides).
6. **Optionally**: open the cohort viewer at <http://127.0.0.1:8000/> and
   `viewer/server.py` will pick up the new case automatically (no restart).

The whole add-a-new-slide loop is ~5 clicks plus the pipeline run.

## Troubleshooting

**"No project is open"** in the script log — you didn't open the project
first. Use `File → Project → Open project...` and pick
`K:\hepatocyte-app-qupath\project.qpproj`.

**"image directory not found at K:/liver-tru-cut-medical/extractedData"** —
either the data hasn't been extracted yet, or you're on a machine where the
data lives elsewhere. Edit the `IMAGE_DIR` constant at the top of
`add_images_to_project.groovy` to point at your extraction folder.

**Some slides are missing after running `add_images_to_project.groovy`** —
check the log for `ERROR (...)` lines. The most common cause is a non-SVS
file with a `.svs` extension, or a corrupt SVS that openslide can't read.
Re-extract the zip if the SVS file looks truncated.

**`set_all_images_as_HE.groovy` reports `ERROR: cannot find QuPath GUI
instance`** — you ran it from a non-GUI context. Always run from within
QuPath's script editor, never from a `QuPath script` command-line invocation.
