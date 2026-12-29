// Hepatocyte viewer
// Loads two DZIs as overlapping OpenSeadragon layers:
//   index 0 = source (always visible, base layer)
//   index 1 = visual (transparent PNG overlay; toggled via opacity)
// Both are placed at the same world position (x=0, y=0, width=1) so they
// align pixel-for-pixel. Sidebar is populated from manifest.json.

(async function () {
  const manifest = await fetch('manifest.json').then(r => {
    if (!r.ok) throw new Error('manifest.json not found');
    return r.json();
  });

  // ---------------------------------------------------------------------
  // Header
  // ---------------------------------------------------------------------
  document.title = `${manifest.slide_id} — Hepatocyte Viewer`;
  document.getElementById('slide-id').textContent = manifest.slide_id;
  const metaParts = [
    `${manifest.width.toLocaleString()} × ${manifest.height.toLocaleString()} px`,
  ];
  if (manifest.mpp_x) metaParts.push(`MPP ${manifest.mpp_x.toFixed(3)}`);
  if (manifest.magnification) metaParts.push(`${manifest.magnification}×`);
  document.getElementById('slide-meta').textContent = metaParts.join(' · ');

  // ---------------------------------------------------------------------
  // Sidebar — counts table
  // ---------------------------------------------------------------------
  const counts = manifest.counts || {};
  const classes = manifest.classes || [];
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  const max = Math.max(1, ...Object.values(counts));

  const tbody = document.querySelector('#counts-table tbody');
  tbody.innerHTML = '';
  const sortedClasses = [...classes].sort(
    (a, b) => (counts[b.name] || 0) - (counts[a.name] || 0),
  );
  for (const cls of sortedClasses) {
    const n = counts[cls.name] || 0;
    const tr = document.createElement('tr');
    const widthPct = (n / max) * 100;
    const rgb = `rgb(${cls.color.join(',')})`;
    tr.innerHTML = `
      <th>${cls.label}</th>
      <td>${n.toLocaleString()}</td>
      <td class="bar-cell"><div class="bar" style="width:${widthPct.toFixed(1)}%; color:${rgb}"></div></td>
    `;
    tbody.appendChild(tr);
  }
  document.getElementById('total-count').textContent = total.toLocaleString();

  const hepatoTotal =
    (counts['relatively_normal'] || 0) +
    (counts['steatosis'] || 0) +
    (counts['balloon_dystrophy'] || 0);
  const ratio = (n) =>
    hepatoTotal > 0 ? `${((n / hepatoTotal) * 100).toFixed(1)} %` : '—';
  document.getElementById('ratio-steatosis').textContent = ratio(counts['steatosis'] || 0);
  document.getElementById('ratio-balloon').textContent = ratio(counts['balloon_dystrophy'] || 0);

  const legend = document.getElementById('legend-list');
  legend.innerHTML = '';
  for (const cls of classes) {
    const li = document.createElement('li');
    li.innerHTML = `
      <span class="swatch" style="background: rgb(${cls.color.join(',')})"></span>
      <span>${cls.label}</span>
    `;
    legend.appendChild(li);
  }

  // ---------------------------------------------------------------------
  // Back link (only shown when manifest has a back_url, i.e. served by the
  // Flask cohort backend; static snapshots have no back link).
  // ---------------------------------------------------------------------
  if (manifest.back_url) {
    const back = document.getElementById('back-link');
    if (back) {
      back.href = manifest.back_url;
      back.style.display = 'inline';
    }
  }

  // ---------------------------------------------------------------------
  // Notes — server-side via notes.json POST when available, otherwise
  // localStorage as a fallback for static snapshot mode.
  // ---------------------------------------------------------------------
  const notesKey = `hepatocyte-notes:${manifest.slide_id}`;
  const notesEl = document.getElementById('notes');
  const notesStatus = document.getElementById('notes-status');
  let notesUseServer = false;

  // Try the server-side notes endpoint first.
  try {
    const r = await fetch('notes.json', { method: 'GET' });
    if (r.ok) {
      const data = await r.json();
      notesEl.value = data.text || '';
      notesUseServer = true;
      if (data.updated_at) {
        notesStatus.textContent = `loaded ${data.updated_at}`;
      }
    } else {
      notesEl.value = localStorage.getItem(notesKey) || '';
    }
  } catch (e) {
    notesEl.value = localStorage.getItem(notesKey) || '';
  }

  let saveTimer = null;
  notesEl.addEventListener('input', () => {
    notesStatus.textContent = 'saving…';
    clearTimeout(saveTimer);
    saveTimer = setTimeout(async () => {
      if (notesUseServer) {
        try {
          const r = await fetch('notes.json', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ text: notesEl.value }),
          });
          if (r.ok) {
            const data = await r.json();
            notesStatus.textContent = `saved ${data.updated_at}`;
          } else {
            notesStatus.textContent = 'server save failed; falling back to local';
            localStorage.setItem(notesKey, notesEl.value);
          }
        } catch (e) {
          notesStatus.textContent = 'offline; saved locally';
          localStorage.setItem(notesKey, notesEl.value);
        }
      } else {
        localStorage.setItem(notesKey, notesEl.value);
        notesStatus.textContent = `saved ${new Date().toLocaleTimeString()}`;
      }
    }, 400);
  });

  document.getElementById('export-notes').addEventListener('click', () => {
    const payload = {
      slide_id: manifest.slide_id,
      svs_path: manifest.svs_path,
      exported_at: new Date().toISOString(),
      counts,
      notes: notesEl.value,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${manifest.slide_id}_notes.json`;
    a.click();
    URL.revokeObjectURL(url);
  });

  // ---------------------------------------------------------------------
  // Multi-run support.
  // manifest.runs is an array of {name, label, dzi}. Each run gets its
  // own OSD tiled image (all overlapping at the same world coords) AND
  // its own toggle button in the header.
  // Index 0 is always the source layer. Indices 1..N are the visual
  // runs. Only the active run has opacity > 0.
  // ---------------------------------------------------------------------
  const runs = manifest.runs || [{ name: 'default', label: 'Default', dzi: 'visual.dzi' }];
  const hasMultipleRuns = runs.length > 1;

  // Build tileSources: source first, then one visual per run.
  const tileSources = [
    { tileSource: manifest.sources.source, x: 0, y: 0, width: 1, opacity: 1 },
  ];
  for (const run of runs) {
    tileSources.push({ tileSource: run.dzi, x: 0, y: 0, width: 1, opacity: 0 });
  }

  // Replace the static "With predictions" button with one button per run.
  // When only one run exists, the button says "With predictions" (original UX).
  // When multiple runs exist, each button is labeled with the run name.
  const togglesDiv = document.querySelector('.toggles');
  // Remove all buttons except Source.
  togglesDiv.querySelectorAll('button:not([data-mode="source"])').forEach(b => b.remove());
  for (const run of runs) {
    const btn = document.createElement('button');
    btn.dataset.mode = 'visual';
    btn.dataset.run = run.name;
    if (hasMultipleRuns) {
      btn.textContent = run.label;
      btn.title = `Show ${run.label} overlay (key: ${runs.indexOf(run) + 2})`;
    } else {
      btn.textContent = 'With predictions';
      btn.title = 'Source + colored prediction overlay (key: 2)';
    }
    togglesDiv.appendChild(btn);
  }

  // Map from run name to OSD world item index (1-based; 0 is source).
  const runItemIndex = {};
  runs.forEach((r, i) => { runItemIndex[r.name] = i + 1; });
  let activeRunName = runs[0].name;

  const viewer = OpenSeadragon({
    id: 'osd',
    prefixUrl: 'https://cdn.jsdelivr.net/npm/openseadragon@5.0.1/build/openseadragon/images/',
    showNavigator: true,
    navigatorPosition: 'BOTTOM_RIGHT',
    showRotationControl: false,
    showFullPageControl: true,
    showHomeControl: true,
    showZoomControl: true,
    gestureSettingsMouse: { clickToZoom: false },
    minZoomImageRatio: 0.5,
    maxZoomPixelRatio: 4,
    animationTime: 0.4,
    blendTime: 0.1,
    crossOriginPolicy: false,
    homeFillsViewer: false,
    visibilityRatio: 0.5,
    tileSources: tileSources,
  });

  let sourceItem = null;
  // Visual items keyed by run name.
  const visualItems = {};
  let activeMode = 'source';

  viewer.addHandler('open', () => {
    const world = viewer.world;
    if (world.getItemCount() >= 2) {
      sourceItem = world.getItemAt(0);
      const sb = sourceItem.getBounds();
      // Pin every visual layer to the source bounds.
      for (const run of runs) {
        const idx = runItemIndex[run.name];
        if (idx < world.getItemCount()) {
          const item = world.getItemAt(idx);
          visualItems[run.name] = item;
          item.setPosition(new OpenSeadragon.Point(sb.x, sb.y), true);
          item.setWidth(sb.width, true);
        }
      }
      viewer.viewport.fitBounds(sb, true);
    }
  });

  viewer.addHandler('open-failed', (event) => {
    document.getElementById('osd').innerHTML =
      `<div style="color:#f87171; padding:40px; font-family:monospace;">
        <h2>OSD failed to open</h2>
        <pre>${event.message || JSON.stringify(event)}</pre>
       </div>`;
  });

  viewer.addHandler('add-item-failed', (event) => {
    console.error('add-item-failed', event);
  });

  function activateButton(runName) {
    // Set the active run and show its overlay. If runName is null, show source.
    const isSource = !runName;
    activeMode = isSource ? 'source' : 'visual';
    if (runName) activeRunName = runName;

    // Update overlay opacities.
    for (const rn of Object.keys(visualItems)) {
      visualItems[rn].setOpacity(rn === runName ? 1 : 0);
    }
    // Update button highlight.
    document.querySelectorAll('.toggles button').forEach((b) => {
      if (b.dataset.mode === 'source') {
        b.classList.toggle('active', isSource);
      } else {
        b.classList.toggle('active', b.dataset.run === runName);
      }
    });
  }

  document.querySelectorAll('.toggles button').forEach((btn) => {
    btn.addEventListener('click', () => {
      if (btn.dataset.mode === 'source') {
        activateButton(null);
      } else {
        activateButton(btn.dataset.run);
      }
    });
  });

  document.addEventListener('keydown', (e) => {
    if (e.target.tagName === 'TEXTAREA' || e.target.tagName === 'INPUT') return;
    switch (e.key) {
      case '1':
        activateButton(null);
        break;
      case '2':
        if (runs.length > 0) activateButton(runs[0].name);
        break;
      case '3':
        if (runs.length > 1) activateButton(runs[1].name);
        break;
      case '4':
        if (runs.length > 2) activateButton(runs[2].name);
        break;
      case '0':
        viewer.viewport.goHome();
        break;
      case '+':
      case '=':
        viewer.viewport.zoomBy(1.4);
        viewer.viewport.applyConstraints();
        break;
      case '-':
      case '_':
        viewer.viewport.zoomBy(1 / 1.4);
        viewer.viewport.applyConstraints();
        break;
      case 'f':
      case 'F':
        viewer.setFullPage(!viewer.isFullPage());
        break;
    }
  });

})().catch((err) => {
  document.getElementById('slide-id').textContent = 'Error';
  document.getElementById('osd').innerHTML =
    `<div style="color:#f87171; padding:40px; font-family:monospace;">
      <h2>Failed to load viewer</h2>
      <pre>${err.message}</pre>
      <p>Check that manifest.json, source.dzi, and visual.dzi exist in this directory,
         and that you opened this page via http://… (not file://).</p>
    </div>`;
  console.error(err);
});
