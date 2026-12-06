# Parametric Male Anatomy Modeler

*[Version française](README.fr.md)*

A local desktop application that builds a 3D anatomical model of the human penis, scrotum and
pubic base, driven entirely by geometric parameters (lengths, thicknesses, angles, radii…). Every
slider updates the mesh live; the model can be measured, compared with everyday objects, saved,
and exported as meshes (OBJ / STL) or images (render, depth, normals, mask).

> **Content notice.** The project models adult male genital anatomy, in a clinical and
> geometric way (no texture photographs, no explicit scenes). It is intended for anatomy
> education, 3D modelling, art and reference work, and for adults.

Python · PySide6 (Qt 6) · PyVista / VTK · NumPy / SciPy · Numba. No network access, no account,
no telemetry: everything runs and stays on your computer.

## Contents

- [Features](#features)
- [Requirements](#requirements)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Usage](#usage)
- [Settings and diagram](#settings-and-diagram)
- [File formats](#file-formats)
- [Frame and units](#frame-and-units)
- [How the code works](#how-the-code-works)
- [Geometric construction (the maths)](#geometric-construction-the-maths)
- [Tests, performance and stability](#tests-performance-and-stability)
- [Known limitations](#known-limitations)
- [Troubleshooting](#troubleshooting)
- [Licence](#licence)

## Features

**Modelling**
- 117 settings in six tabs (Shaft, Glans, Skin, Posture, Scrotum, Internal), following a
  dimensioned geometric diagram: 18 base dimensions (`L_p`, `h_d,p`, `w_i`, `R_c`…) plus glans,
  foreskin, posture, veins, scrotum and base details.
- Smooth, watertight, oriented mesh (C² surfaces, no seams), rebuilt in about 0.1 s.
- Simulated scrotum: two testicles in a skin membrane at equilibrium under gravity; single
  continuous penis–scrotum skin.
- Branching vein network (random but reproducible tree, Murray's law), visible in relief and tint.
- Partial erection from 0 to 120 %, physically based: pressure, locking wall, beam under gravity,
  skin sliding and folds.
- Internal anatomy: corpora cavernosa, albuginea, corpus spongiosum, urethra, Buck's fascia,
  crura, bulb, vessels; translucent skin, sagittal and transverse sections.

**Working comfortably**
- Search by name, notation (`h_d,p`) or plate reference (`D-3`); ten dimensioned plates that
  follow the hovered setting; click a dimension to reach its slider.
- Undo / redo of everything; ↺ per slider and per section; per-section **padlock** and
  **“set as default for this model”** pin.
- Skin colour zones (shaft, band below the corona, raphe, glans, corona, frenulum, meatus,
  scrotum, hollows of the folds…) independent of the model parts, numbered colour slots and a
  gradient ↔ hard-cut slider for each junction.
- Favorites gallery with thumbnails; seven presets; random first names for new models.
- Views toolbar (front, 3/4, profiles, top, bottom, close-ups), reference image (3D plane or
  background), measuring ruler.
- Size comparison: a can, a bottle, a graduated A4 sheet, a banana… next to the model, and ratios
  to everyday references (“0.73 × an adult hand”).
- Measurements: ruler length (clinical protocol), bone-pressed length, girths, widths, volume,
  areas, mesh quality report.

**Rendering and export**
- Realistic skin shading (subsurface scattering approximation, Fresnel specular, wet mucosa,
  procedural pores and fine lines), skin presets, several lightings, ambient occlusion, PBR.
- Skin textures (colour, roughness, relief) on the shaft, inner foreskin, scrotum and glans,
  attached to the skin: they follow the foreskin as it slides. 48 skin tones, from ivory to deep
  ebony, in four undertones.
- Exports: OBJ (UVs, normals) and binary STL, in cm or mm for 3D printing; PNG renders plus depth
  (8 and 16 bits), normals and silhouette masks, pixel-aligned.

**Interface**
- English or French; dark or light theme; adjustable text size and interface scale (HiDPI).
- Settings files in JSON, readable by hand and stable across versions (older formats are
  converted on loading).

## Requirements

| | Minimum | Recommended |
|---|---|---|
| System | Windows 10/11 64-bit, macOS 12+, Linux (x86-64 or ARM64) | — |
| Python | 3.11 | 3.13 (the version used for development and tests) |
| Graphics | OpenGL 3.2 (any GPU or integrated graphics from the last ~10 years) | A dedicated or recent integrated GPU |
| Memory | 4 GB | 8 GB |
| Processor | 2 cores | 4+ cores (the single skin is computed in parallel) |
| Disk | ≈ 1.5 GB (mostly Qt and VTK in the virtual environment) | — |

Development and the test suite run on Windows 11. macOS and Linux use the same, portable code and
libraries, but have not been tested yet: feedback is welcome.

Virtual machines, remote desktop sessions and very old Intel chipsets sometimes offer only an
old OpenGL: the 3D view then stays black or the program stops at start-up (see
[Troubleshooting](#troubleshooting)).

## Installation

You need **Python** ([python.org](https://www.python.org/downloads/); on Windows, tick
“Add python.exe to PATH”) and the project folder (download the ZIP from the repository page and
unzip it, or `git clone` it). Then open a terminal **in the project folder**.

**Windows** (PowerShell):

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux**:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

On Linux, Qt also needs a few system libraries. On Debian / Ubuntu:

```bash
sudo apt install libgl1 libegl1 libxkbcommon-x11-0 libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 \
                 libxcb-shape0 libxcb-xinerama0 libxrender1
```

The installation downloads about 600 MB and takes a few minutes. Nothing is installed outside the
`.venv` folder: deleting the project folder removes everything.

## Quick start

**Launch**

- Windows: double-click `MODELEUR_3D.bat` (no console; `MODELEUR_3D.bat console` keeps it), or `.venv\Scripts\python.exe -m modeleur`. `CREER_RACCOURCI.bat` creates a "Modeleur 3D" shortcut with the application icon (`CREER_RACCOURCI.bat bureau`: also on the Desktop).
- macOS / Linux: `.venv/bin/python -m modeleur`

A settings file can be given on the command line:
`python -m modeleur prereglages/05_repos_prepuce_couvrant.json`.

The very first launch takes a little longer (up to a minute): Numba compiles the skin solver once
and keeps it in a cache.

**A five-minute tour**

1. Rotate the model with the left mouse button, zoom with the wheel; try the **View** buttons
   (Front, 3/4, Side…) at the top.
2. Move a slider in the left panel, for example *Shaft › Intermediate length*. The **Diagrams**
   tab (right) shows the dimension you hover.
3. Open **File › Presets** to load a ready-made configuration; **Ctrl+Z** brings back the previous
   one.
4. Choose an object in **Object ▾** to judge the size, and read the **Measurements** panel.
5. **Ctrl+D** adds the model to the favorites; **Ctrl+S** saves it as JSON; **Ctrl+E** exports
   the mesh, **Ctrl+Shift+E** the images.

The interface is **in English by default**; French can be chosen in **Settings → Language**, then
“Restart now” relaunches the program in the new language.

Files created next to the program: `config.ini` (preferences), `journal.log` (run log, useful for
reporting a problem) and `favoris/` (your favorites). None of them is shared or sent anywhere.

## Usage

| Area | Content |
|---|---|
| Left panel | All model settings, in six tabs (Shaft, Glans, Skin, Posture, Scrotum, Internal) split into short, collapsible sections. The diagram notation (`h_d,p`, `R_c`…) or the plate reference (`D-3`) is shown in blue next to each name. The search accepts a name, a notation or a reference and shows the number of results per tab. Each slider has a numeric field and a ↺ button (default value); the ↺ in a section header resets the whole section (undoable). Each section header also has a **padlock** that locks all its settings, and a **pin** that sets the section's current values as the *default for this model*: ↺ (section or slider) then returns to those values; the pin's menu offers “Reset to original values” and “Forget this model's default”. File › New always returns to the original defaults. Model defaults and locks are saved with the model (JSON file and favorites). The tooltip gives the diagram reference and the explanation. |
| Favorites tab | Next to the settings. “★ Add the current model to favorites” (Ctrl+D) saves the settings, the skin colour and a thumbnail of the view under a name. Gallery with thumbnail, name and ruler length (tooltip: date and measurements), search by name. Double-click or Load: reloads the model (undoable with Ctrl+Z), with or without its skin colour. Rename, Update (replace with the current model), Delete, Open folder. |
| Settings tab | Next to Favorites. Application settings, saved in `config.ini`: interface language (English or French, after a restart), dark or light theme and text size (applied immediately), interface scale 100–200 % for high-density screens (after a restart), lightweight preview while dragging, diagrams following the hovered setting, confirmation before discarding changes, and a button that puts the panels back in their original place. |
| Diagrams tab | Next to Rendering and Measurements. Ten dimensioned plates, drawn with the current values: A side view, B top view, C cross-section, D glans in profile, E underside of the glans and meatus, F foreskin, G posture, H scrotum, I pubic base, J internal anatomy. When hovering a setting in the left panel, the matching plate is shown and the dimension turns orange. Clicking a dimension or a legend line goes to the slider. |
| Views toolbar | View: Front, 3/4, Side, Top, Bottom, and “More ▾”: left three-quarter, left profile, low angle, high angle, rear three-quarter, close-ups of the glans, the underside of the glans (frenulum, V), the meatus and the scrotum. Scrotum button (show / hide, undoable). Ruler button (measuring ruler laid along the top). Anatomy button (internal organs) and Section button (sagittal section). |
| Central view | Rotate: left click. Pan: Shift + left click, or middle click. Zoom: wheel or right click. The **Rotation X Y Z ⟲** panel in the top-left corner locks rotation axes (world axes): X and Y free (default) = turntable, the horizon stays level and the model never turns upside down; X, Y and Z = free rotation; a single axis = rotation in the perpendicular plane (Z only: the Oxy plane). ⟲ levels the view. The choice is remembered. While rotating, the image rate is capped at 60 per second and ambient occlusion is paused, to spare the graphics card. |
| Rendering panel | Display (surface, wireframe, edges, colours by region / curvature / normals, section and meridian lines, silhouette, longitudinal axis, reference planes and diagram constructions, grid, 10 cm ruler, dorsal measuring ruler, sagittal section), Material (skin presets, skin tone, colours, skin textures: colour grain, roughness, relief, grain size; pigmentation variation, vein tint, skin lighting: scattering, velvet sheen, pores and fine lines; Phong or PBR), Lighting (Studio, Front, Grazing, Backlight, VTK kit, ambient occlusion), Reference (image as a 3D plane or as background), Camera (parallel / perspective, field of view), Compare (see below). |
| Colours tab | Rendering › Colours. The skin is split into zones independent of the model parts (`donnees/zones_couleur.json`): pubis and base, shaft, band below the corona (circumcision scar, remaining mucosa), glans, corona, frenulum, meatus, scrotum, hollows of the scrotal folds, raphe. Zones are painted bottom to top, each over the previous ones. **Colour slots** “Skin colour no. 1…”: 1 to 3 are the Skin, Glans and Scrotum colours of the material; no. 4 (scrotal folds) follows the scrotum colour until one is chosen (↺ returns to it); “Add a slot” creates more. Each zone takes a slot, or “Colour underneath” (it then changes nothing), and has a **sharpness** slider for its junction with what it covers: 0 % long gradient, 100 % hard cut. Hovering a zone highlights it in 3D; “Show the zones” paints each one in a marker colour. Saved with the material (files, favorites). |
| Size comparison | Rendering › Compare tab, or the **Object ▾** menu of the views toolbar. Places a familiar object next to the model, lying along the penis or standing on the ground: 33 cl soda can, 50 cl water bottle (translucent), A4 sheet graduated every centimetre, bank card, smartphone, ballpoint pen, banana, tennis ball, hen's egg, 1 € coin. The tab lists the model's ratios to everyday references, closest first, for ruler length (adult hand, forearm, hand span, foot, middle finger, thumb, A4 sheet…), girth (wrist, can, tennis ball, thumb), width (palm, can, thumb) and volume (can, bottle, tennis ball, egg): e.g. 0.73 × an adult hand. With an object selected, the ratios to that object come first. Values are rounded adult averages and standard formats: an order of magnitude, not a precise measurement. The object is saved with the scene state. |
| Measurements panel | First, the ruler length and the bone-pressed length. Then the diagram dimensions measured on the model (h_d, h_v and w in each plane, angles between planes), girths, lengths, volume, areas, recomputed on every change; button to analyse the mesh quality. |
| Status bar | Number of vertices and faces, build and display times, warnings (possible self-intersection, etc.). |

Shortcuts:

| Key | Action |
|---|---|
| Ctrl+N / Ctrl+O / Ctrl+S / Ctrl+Shift+S | New, open, save, save as (JSON) |
| Ctrl+Z / Ctrl+Y | Undo / redo (small movements of the same slider are merged) |
| Ctrl+D | Add the current model to favorites |
| Ctrl+1 … Ctrl+7 | Front, three-quarter, right profile, left profile, top, bottom, low-angle views |
| Ctrl+Shift+2 / 3 / 7 | Left three-quarter, rear three-quarter, high angle |
| Ctrl+8 / Ctrl+9 / Ctrl+Shift+9 / Ctrl+0 | Close-ups: glans, underside of the glans, meatus, scrotum |
| Ctrl+I | Import a reference image |
| Ctrl+E | Export the mesh (OBJ / STL) |
| Ctrl+Shift+E | Export images (render, depth, normals, mask) |
| Ctrl+P | Quick view capture |

A JSON file dropped on the window is opened. A dropped image becomes the reference image.
The File › Presets menu offers seven ready-made configurations, taken from the `prereglages/` folder.

In **Scrotum**, the option **Single penis–scrotum skin** (checked by default) makes the sac the
continuation of the penile skin: a single closed, seamless sheet, see “Single skin” below.
**Attachment under the penis** sets how far up the shaft the skin of the sac rises.

In **Foreskin**, the legacy option **Legacy junction + available skin (experimental)** welds the
sac to the root with a voxelised fillet (only when the single skin is unchecked). It is off by
default.
**Available skin length** sets a reference length in centimetres. Keeping this value fixed and
shortening the shaft segments shows the foreskin advancing and folds appearing. The foreskin
thickness bounds the relief of the folds.
The computation is static and parametric. The junction uses a triangulation and can slow down
updates. If the junction fails, the status bar says so and the separate pieces are shown.
Unchecking the option restores the classic model.

While a slider is moved, the model is rebuilt at half resolution if the full rebuild takes more
than 25 ms. The full model is restored on release (Edit › Lightweight preview while dragging).

## Settings and diagram

The base geometry follows the geometric parametrisation diagram: its vocabulary, its notations
and its 18 dimensions. Subscripts: p = proximal, i = intermediate, d = distal. For h, the first
subscript is d = dorsal or v = ventral.

| Group | Diagram dimensions | Role |
|---|---|---|
| A · Longitudinal axis and flexions | L_p, L_i, L_c, θ_p, θ_d | Position of the proximal, intermediate and pre-coronal planes, then of the corona; sagittal flexion angles between successive planes |
| A · Thicknesses | h_d,p, h_v,p, h_d,i, h_v,i, h_d,d, h_v,d | Distances from the axis to the dorsal and ventral surfaces, in each plane |
| B · Widths | w_p, w_i, w_d | Total width in each plane, at the level of the axis |
| C · Cross-section | δ_s, R_s | Corpus spongiosum: ventral offset of its centre and radius |
| A · Glans | R_c, R_a | Dorsal coronal radius and apical sphere radius |

The other settings complete the base geometry; they are dimensioned on plates D to J of the
Diagrams tab (reference shown next to their name):

- glans: length, projection and obliquity of the corona, sulcus, notch, frenulum, meatus;
- cross-section: dorsal flattening, grooves and the **Section roundness** slider. From 0 to 100 %,
  it progressively rounds the front silhouette of the shaft and the corona. The width and the
  dorsal and ventral thicknesses set the proportions of the oval;
- posture: root elevation, lateral orientation and curvature, torsion.

The foreskin, the scrotum, the base and the surface details are built on top of this base.

- Scrotum: “Show the scrotum” shows or hides it; “Tissue physics” chooses between the simulated
  sac (two testicles in a skin under gravity) and the older, instantaneous analytic shape.
- Veins: switch, split dorsal vein (variant), seed, number of lateral trunks, branching, spread,
  calibre, projection, depth under the skin, tortuosity.
- Base: “Suprapubic fat pad” does not change the shape; it is used for the bone-pressed length.

- The proximal plane is placed at the end of the fillet joining the pubis (a = fillet radius).
  Without a base, it is placed at the start of the rounded end.
- The root elevation (posture) adds to θ_p. With zero elevation, the angle between the proximal
  and intermediate planes is exactly θ_p.
- h_d is measured outside the dorsal groove. The raphe and the veins, added by displacement, are
  not counted.
- Display option › Reference planes and diagram constructions:
  - in red, the three planes and their names;
  - in blue, the longitudinal axis, the axis of the corpus spongiosum and the line of the corona;
  - in each plane, the corpora cavernosa, the corpus spongiosum and the urethra.

  With reduced opacity or the sagittal section, these constructions are visible inside.

## File formats

**Settings (JSON)**

```json
{
  "format": "modeleur3d-parametres", "version": 3, "application": "1.0.0", "date": "…",
  "parametres": { "axe": { "longueur_proximale": 4.5, "…": 0 }, "epaisseurs": { }, "…": { } },
  "scene": { "affichage": { }, "materiau": { }, "eclairage": { }, "camera": { } }
}
```

The keys stay in French whatever the interface language, so files are interchangeable.

- On loading, each value is converted and clamped to its range. An unknown key is ignored and
  reported.
- A plain dictionary `{ "axe": {…}, … }` is also accepted.
- Format 1 files (shaft described by three girths) are converted on loading. The conversion is
  approximate and reported by a note.
- Format 2 → 3: the old number of veins becomes the branching network (veins on if the number is
  positive, lateral trunks = number − 2), and the old width becomes the calibre (× 1.2).
- Writing is atomic: temporary file, then replacement.

**Favorites**: `favoris/` folder of the program. Each favorite is an ordinary settings file
`fav_<name>_<date>.json` (it also opens with File › Open), plus its name, skin colour and a few
measurements, and a thumbnail `fav_<name>_<date>.png`. Without a typed name, the favorite gets a
random first name (not already taken if possible). Renaming only changes the name in the JSON.

**First names**: they are listed in `donnees/prenoms.txt`, one per line (`#`
starts a comment). Add or remove names freely: the file is read again at each draw, no restart
needed. The 🎲 button in the “Add to favorites” and “Rename” boxes, and File › Another random
first name (Ctrl+R), draw another one.

**Model name**: never “untitled”. A new model (New, preset) gets a random first name, shown in the
window title, offered when saving (`<name>.json`), for exports and as the favorite name. An opened
file keeps its name, a loaded favorite keeps its own. To back up or share favorites, just copy this
folder. The folder is watched: a favorite copied or deleted by hand appears or disappears in the
tab without restarting.

**Meshes**

- *OBJ*: one object per piece (`verge`, `scrotum`), quads, smooth normals, UV coordinates
  (u = around, v = along the axis).
- *STL*: binary, triangulated.
- Unit of choice: centimetres, or millimetres for 3D printing.

**Images**, for each chosen view (`<prefix>_<view>…`):

- `<prefix>_<view>.png`: render as on screen, transparent background possible;
- `*_profondeur.png` (8 bits) and `*_profondeur_16bits.png` (16 bits): depth, white = near;
- `*_normales.png`: normals in camera space (R = right, G = up, B = towards the camera),
  background (128, 128, 255);
- `*_masque.png`: white silhouette on black.

For a given view, render, depth, normals and mask are computed with the same camera. They overlap
pixel for pixel. Standard views frame the displayed model automatically.

## Frame and units

- Units: centimetres.
- Axes: X lateral, Y vertical (up), Z forward.
- The origin is at the centre of the base of the penis, on the pubic plane (z = 0).
- The 10 cm ruler lies on the floor in the median plane, from z = 0.
- The measuring ruler starts at the pubis / penis junction, dorsal side, and goes to the tip of the
  glans. It is drawn just above the skin; two ticks link it to the starting point and to the tip.

## How the code works

### From a slider to the screen

```
 slider ──valeurModifiee──▶ undo command (QUndoStack) ──▶ Parametres (clamped values)
                                                               │ copy
                                                               ▼
                                     worker thread: construire_modele(params)
                                       1. appliquer_erection   apparent settings at the erection rate
                                       2. construire_verge     axis + radius function → swept grid
                                       3. simuler_peau         skin folds below full erection
                                       4. construire_scrotum   simulated sac (cached)
                                       5. construire_peau_unique  sac merged into the penile skin
                                       6. measurements (lengths, girths, areas, volumes)
                                                               │ Modele (pieces, axis, measurements)
                                                               ▼
                         Scene.afficher: VTK buffers updated in place (same topology → no new actors),
                         skin colours, extras (rulers, objects, sections), render
```

- **Settings are data.** `parametres.py` declares each setting once — default value, range,
  step, unit, label, help, diagram notation — with `reglage(...)` in a dataclass per group. The
  sliders, the search, the JSON files, undo and the robustness tests are all generated from these
  metadata; `interface/organisation.py` only decides in which tab and section each one appears.
- **The geometry is pure NumPy/SciPy/Numba**: it knows nothing about Qt or VTK, can run in a
  script, and is tested on its own.
- **One worker thread** computes the model so the interface never freezes. Requests that arrive
  while it is busy are merged (only the latest one is computed); while a slider is dragged, a
  half-resolution preview is used if a full rebuild takes more than 25 ms. The geometry caches
  (scrotum, sparse matrices, Numba kernels) are therefore never used by two computations at once.
- **Display in place.** The mesh topology depends only on the resolution, so when a setting
  changes only the vertex positions are copied into the existing VTK buffers.
- **Never crash on a setting.** Any exception in the geometry is logged in `journal.log`; the last
  good model stays on screen and the status bar shows the error.
- **Undo.** Every change goes through a `QUndoStack`: small moves of the same slider within two
  seconds merge into one step; presets, files and resets are one step each.
- **Languages.** Interface texts are written in French in the code, wrapped in `tr("…")`, and
  translated through tables (`traductions/en.py`, `traductions/reglages_en.py`). JSON keys stay in
  French, so files are the same in every language.

### Project structure

```
modeleur/
  i18n.py                interface language: tr(text) translates a French source text
  traductions/           translation tables: en.py (interface), reglages_en.py (labels and help)
  parametres.py          settings: dataclasses per group, metadata (ranges, steps, units,
                         labels, help), clamped read/write, (de)serialisation
  geometrie/             geometric engine, pure NumPy/SciPy, no graphics dependency
    fonctions.py         building blocks: C∞ transitions, angular bumps, superellipses, smooth max
    axe.py               longitudinal axis, flexions θ_p and θ_d, rotation-minimising frame
    verge.py             profiles, sections, glans, foreskin, base, details; sweep → mesh
    pubis.py             front face of the base: mons pubis, perineum, thighs, groin creases
    scrotum.py           simulated sac: membrane, testicles, gravity, contacts (preconditioned
                         L-BFGS), Catmull-Clark subdivision, wrinkles; analytic shape
    veines.py            branching vein network (random tree), relief and visibility
    erection.py          partial erection: pressure, locking wall, beam under gravity
                         and scrotal contact, skin advance
    peau_simulee.py      particle-and-constraint skin: sliding, gravity, folds
    peau_unique.py       single penis–scrotum skin (Numba)
    anatomie.py          internal organs derived from the surface: corpora cavernosa, albuginea,
                         spongiosum, glans, urethra, Buck's fascia, crura, bulb, vessels
    maillage.py          Piece structure, grid topology, normals, measurements, quality report
    modele.py            assembly: construire_modele(Parametres) → Modele
  rendu/scene.py         PyVista render engine: actors updated in place, materials,
                         lighting, extras (isolines, silhouette, rulers…), reference image
  rendu/peau.py          procedural skin colours, skin lighting and textures (injected GLSL)
  rendu/zones.py         skin colour zones: masks, gradients, slots
  rendu/objets.py        meshes and placement of the comparison objects
  donnees.py             access to the data files of donnees/
  comparaison.py         comparison objects and size references, ratios (no Qt / VTK)
  fichiers/              import / export: JSON, OBJ, STL, PNG and maps; favorites
  interface/             PySide6 interface: window, panels generated from the metadata,
                         settings tabs (organisation.py), dimensioned plates (schemas.py),
                         Colours tab (panneau_couleurs.py), Favorites and Settings tabs
                         (panneau_reglages.py), theme and text
                         size (apparence.py), dialogs, undo
tests/                   geometric, performance and interface tests (pytest)
prereglages/             JSON setting presets
textures/etude_peau_02/  skin textures: relief and roughness per zone, colour per skin tone
donnees/                 editable data, kept out of the code:
  prenoms.txt            random first names (one per line)
  materiaux.json         material presets (skin colours, clay, plaster…)
  zones_couleur.json     skin colour zones and slots (Colours tab)
  textures_peau.json     skin texture library, grain scale and relief strength
  comparaison.json       comparison objects and size references
```

The code (identifiers, comments) is written in French.

### Using the engine in a script

The geometric engine knows neither Qt nor VTK. It can therefore be used alone in a script:

```python
from modeleur.parametres import Parametres
from modeleur.geometrie import construire_modele
from modeleur.fichiers.maillages import exporter_obj

p = Parametres()
p.axe.longueur_proximale = 5.5           # L_p
p.axe.flexion_distale = -15              # θ_d
p.epaisseurs.ventrale_intermediaire = 2.2   # h_v,i
m = construire_modele(p)
exporter_obj("modele.obj", m.pieces.values())
print(m.mesures)
```

### Extending

**Adding a setting.** Declare a field with `reglage(default, min, max, step, unit, label, help)`
in the right group of `parametres.py`, then use it in `geometrie/`. The slider, JSON saving, undo
and robustness tests take it into account automatically. Also add its English label and help in
`traductions/reglages_en.py` (a test checks it).

**Adding an interface text.** Write it in French inside `tr("…")` (variable fields in braces:
`tr("Ouvrir {nom}", nom=…)`) and add its translation to `traductions/en.py`. The tests report any
text passed to `tr()` without an English translation.

**Adding data (no code).** Lists and presets live in `donnees/`, not in the code: first names
(`prenoms.txt`), material presets (`materiaux.json`, each entry starting from a `base`), skin
colour zones (`zones_couleur.json`: order, default slot and sharpness, parameters; a zone's `type`
picks one of the calculations of `rendu/zones.py`), comparison
objects and size references (`comparaison.json`; an object's `forme` picks one of the meshes of
`rendu/objets.py`). Keys starting with `_` are comments. `tests/test_donnees.py` checks these files
(known fields, valid colours, existing shapes). New texts show in French until they get a
translation in `traductions/en.py`.

## Geometric construction (the maths)

### Principle

The penis, glans, foreskin and base form a single surface swept along a curved axis. It is a
generalised surface of revolution with a varying section:

  X(a, φ) = C(a) + ρ(a, φ) · ( cos φ · N(a) + sin φ · B(a) )

- a is the arc length along the longitudinal axis, in cm.
- φ is the angle around the axis: φ = 0 dorsal side, φ = π ventral side.
- C(a) is the axis curve; (T, N, B) is its rotation-minimising frame.
- ρ(a, φ) is the radius function, which carries all the anatomy.

This choice decouples posture (the axis) from morphology (ρ). The reference planes of the diagram
are the planes normal to the axis: a plane is perpendicular to T, and its section is the outline
ρ(a, ·).

### Longitudinal axis and flexions (diagram A)

- The tangent is T(s) = (cos p · sin y, sin p, cos p · cos y), with:
  - a pitch p(s) = α · ψ(s / s_α) + Φ(s);
  - a yaw y(s) = azimuth · ψ(s / s_α) + Θ_l · G_l(s).
- α is the root elevation (plate G), reached over the straightening length s_α.
- Φ is the sagittal flexion of the diagram: a monotone Hermite interpolation (PCHIP) of the
  cumulative angles at the planes:
  - Φ(a_p) = 0;
  - Φ(a_p + L_p) = θ_p;
  - Φ(a_p + L_p + L_i) = θ_p + θ_d;
  - zero slope at the proximal and pre-coronal planes.
- Consequences:
  - the angle between two successive planes is exactly θ_p, then θ_d;
  - the local curvature κ = Φ' is continuous, zero at the end planes, and spread between them
    without overshoot: flexion angles are clearly distinct from local curvature.
- G_l is the cumulative distribution of a windowed Gaussian. Θ_l is the lateral curvature angle.
- The curve C(s) = ∫T is integrated by cumulative trapezoids over 4096 points, then evaluated by
  Hermite interpolation.
- Bishop (rotation-minimising) frame, analytic solution: with e_p = ∂T/∂p and
  e_y = ∂T/∂y / cos p, the normal is N = cos θ · e_p + sin θ · e_y, where θ' = y' · sin p. The tests
  compare it with the double reflection method (Wang et al., 2008): difference below 0.05°.
- Axial torsion adds a progressive rotation τ(s) of the sections.

### Cross-section (diagrams A, B and C)

- **Exact oval outline.** In the section plane, the axis passes between the two corpora cavernosa.
  The outline is a superellipse with variable semi-axes:

    |sin φ / a|ⁿ + |cos φ / b(φ)|ⁿ = ρ⁻ⁿ,  a = w / 2,  b(φ) = h_v + (h_d − h_v)(1 + cos φ)/2

  - So ρ(0) = h_d, ρ(π) = h_v and ρ(±π/2) = w/2, exactly.
  - The derivative of ρ·|sin φ| vanishes at ±π/2: the largest width of the section is w, at the
    level of the axis, as in the top view.
  - The exponent n(φ) moves smoothly from 2 (ventral side) to 2 + 2 × flattening (dorsal side).
    b and n are C∞ in φ: the outline is C².
- **Between the planes.** h_d, h_v and w follow a monotone piecewise cubic Hermite interpolation
  (PCHIP, C¹) through their values at the three planes: no overshoot between planes, and an
  extremum falls exactly on its plane (the intermediate width is the width at the intermediate
  plane, not a little further along the axis). Beyond them, the extension is affine (C¹).
- **Corpus spongiosum.**
  - It is the disc of centre (0, −δ_s) and radius R_s.
  - Near the ventral midline, the outline follows the arc concentric with the corpus spongiosum
    passing through the ventral point: E(Δ) = δ_s cos Δ + √(r_E² − δ_s² sin² Δ), with
    r_E = h_v − δ_s.
  - The blend uses a compactly supported C∞ weight, of half-width 0.9 · arcsin(R_s / δ_s).
  - h_v stays exact. R_s sets the extent of the relief and δ_s its sharpness.
  - If h_v = δ_s + R_s, the corpus spongiosum is tangent to the outline: this is the diagram's
    relation. If δ_s + R_s exceeds h_v, it bulges out, the ventral thickness becomes δ_s + R_s,
    and a note reports it.
- **Additional details.** Dorsal groove between the corpora cavernosa, and ventrolateral grooves on
  either side of the corpus spongiosum.

### Glans (diagram A)

- **Construction.** In each meridian plane (a, ρ), the glans profile is the outer envelope of two
  construction circles:
  - the coronal circle, of radius R_c, whose top lies at the corona projection above the shaft;
  - the apical sphere, of radius R_a, centred on the axis by default and tangent to the tip plane.
- **Profile.** It consists of the coronal arc, the common tangent segment, then the apical arc,
  which meets the axis perpendicularly at the tip. The common outer tangent is computed in closed
  form: n · (c₂ − c₁) = R_c − R_a.
- **Dorsal dip of the glans** sets, in centimetres, the depth of the concavity in the middle of the
  blend. The dip fades towards the sides and joins both arcs smoothly.
- **Apical sphere lowering** moves the tip towards the ventral side of the model. The displacement
  starts from zero at the corona and also carries the meatus and the foreskin. A negative value
  raises the tip. Both settings are zero by default.
- **Corona.**
  - It is oblique, more distal on the ventral side, with a V notch on the frenulum side.
  - The projection decreases towards the ventral side.
  - If the projection exceeds R_c, a quarter-ellipse back face extends the coronal circle down to
    the bottom of the sulcus.
- **Blend.** The shaft fades out from the point where the coronal circle leaves it. The shaft–glans
  union is a smooth maximum (C²), which forms the balano-preputial sulcus.
- **Meatus.** A slit carved by displacement along the normal.

### Foreskin, base and details

- **Foreskin.**
  - Draped envelope: sliding maximum of the underlying radius, smoothed by a Gaussian kernel, plus
    a thickness. It passes over the sulcus without dipping into it.
  - The free edge advances with the coverage parameter (0: retracted, 1: covering).
  - Distal overhang, rounded tip, folds and puckered opening.
  - Retracted roll setback: when erect, the inner layer unfolds over the shaft and the foreskin
    roll ends up 2 to 4 cm below the corona. The skin in between is slightly pinker (towards the
    glans tint). No effect when the glans is covered.
- **Pubic base.**
  - Domed superellipse plate.
  - The junction with the shaft is a G2 fillet (quarter superellipse of exponent 3) of adjustable
    radius. The proximal plane is placed at the end of this fillet.
  - The front face is a real pubic region (`geometrie/pubis.py`), a height field z = −h(x, y)
    shared by the penis, the scrotum simulation and the single skin:
    h = H_m·(1 − ψ(w)) (mons pubis, receding towards the edge) + g(ρ)·[p·s(t)·c(x) + groin crease].
    The perineum recedes by p under the root (s(t) = t²(2 − t), t = descent towards the bottom of
    the base), only between the thighs (c(x) = exp(−(x/e)⁴), e = half-gap of the thighs); the
    thighs stay forward and frame the scrotum. g(ρ) keeps the wall flat where the fillet joins
    it, and a saturated radius gives a zero radial slope at the rounded edge.
  - The scrotum hangs under the root, against this wall (its centre follows the receding
    perineum) instead of in front of a flat plate.
- **Details.**
  - Ventral raphe.
  - Veins: branching network, see below.

All transitions between regions use the C∞ function

  ψ(x) = f(x) / (f(x) + f(1 − x)),  f(x) = exp(−1/x) for x > 0, else 0.

All its derivatives vanish at the ends, which avoids any edge or break in reflections. Shape
unions use a smooth maximum (Quilez).

### Sampling and meshing

- Each meridian is first evaluated finely (700 to 3000 points). It is then resampled along a
  weighted arc length: weight per region and turning angle of the meridian curve. Sections thus
  concentrate on the corona, the sulcus, the foreskin edge and the fillet, and spread out along
  the shaft.
- The mesh is a grid (sections × meridians) closed by two poles: it is watertight, oriented
  (outward normals) and free of non-manifold edges.
- Its topology depends only on the resolution. When a setting changes, only the positions are
  replaced in the VTK buffers, without recreating the actors.
- Normals are smoothed per vertex: sum of the face normals weighted by area, through a cached
  sparse incidence matrix.

### Veins

Target anatomy: only superficial veins show under the skin. The superficial dorsal vein follows
the dorsal midline over almost the whole shaft. It arises near the glans from the union of two
dorsolateral veins, receives tributaries that wrap around the shaft, and leans to one side at the
root to drain into the external pudendal veins (most often on the left). The deep dorsal vein and
the dorsal arteries lie under Buck's fascia: invisible. “Supply and return” therefore does exist,
but only the superficial venous return is visible.

The network is a random tree, reproducible by seed, built in the unrolled plane (a, φ · ρ̄):

1. Roots at the base: the dorsal vein (leaning to the subject's left three times out of four, it
   reaches the midline within 1 to 2 cm) and 0 to 4 lateral trunks. The dorsal vein only divides
   into two dorsolateral veins between 62 and 86 % of the length. “Split dorsal vein” variant:
   division between 8 and 40 %, two dorsolateral veins along the dorsum.
2. Each vessel advances in 0.4 mm steps. Its direction β follows an Ornstein-Uhlenbeck random
   walk: pull towards a target direction plus Gaussian noise (the tortuosity). Dorsal veins are
   pulled towards their dorsolateral band.
3. At each step, the vessel divides with probability λ / (1 + 0.6 g), g being the generation: the
   further along, the more divisions, and small branches divide less. The daughter leaves
   obliquely to one side or the other; calibres follow Murray's law r³ = r₁³ + r₂³.
4. A vessel stops at the coronal sulcus, when it becomes too thin, when it reaches the ventral
   midline (corpus spongiosum), or when it touches another vein (anastomosis, detected by spatial
   hashing). Free ends taper.

Relief and tint: each vertex receives a compact bump h (1 − u²)³ (u = distance / width), wider
and lower the deeper the vein. The same distance gives a visibility, wider than the vessel
(scattering in the skin) and proportional to its calibre: the colour shifts towards a dark
blue-violet on large veins, while small ones show mostly through their relief.

### Scrotum

The sac is simulated: two testicles (rigid ellipsoids) in a skin membrane, at static equilibrium
under gravity. The energy minimised is

  E = stretching + bending + gravity + volume + contacts + cords

- **Stretching**: springs on the edges, with a tension-field membrane model (stiffness divided by
  25 in compression: the skin wrinkles instead of resisting).
- **Bending**: difference between the Laplacian and that of the rest shape. The raphe has a
  hollowed rest curvature.
- **Gravity** on the skin and the testicles, plus a volume penalty (fullness).
- **Penalised contacts**: skin / testicles inflated by the tissue thickness, skin / pubic wall,
  skin / penis seen as a chain of spheres. The septum keeps each testicle in its half; the
  spermatic cords limit their descent.
- **Solver**: preconditioned L-BFGS (graph Laplacian + contact diagonal, factorised once), Armijo
  line search, on a coarse cube sphere (≤ 16 × 16 per face). The result is subdivided
  (Catmull-Clark, cached sparse matrix), then receives the wrinkles (normal displacement weighted
  by compression) and the raphe.
- About 80 iterations, 75 ms. The result is cached: changing a penis setting that does not affect
  the sac does not rerun the computation. While a slider is dragged, the simulation restarts from
  the previous state.
- Settings: looseness (gravity), contraction (cold: stiffer skin, wrinkles, sac drawn up),
  fullness, tissue thickness, spacing and asymmetry of the testicles, neck, lowering, forward
  offset.
- With the single skin unchecked, it is a closed piece separate from the penis. Checked, the
  simulated sac is the starting shape of the single skin's pouch (below).

### Single skin (penis and scrotum)

The scrotal skin is the same sheet as the penile skin (module `peau_unique.py`):

- **Seam**: a rectangle of the penis grid, ventral side, is removed. It goes from the wall under
  the root (as far as the sac rests against it, like the perineum) to the underside of the shaft
  (“attachment under the penis”), over the whole ventral half of the base (55° to 100° on either
  side of the ventral meridian, depending on the sac width). The orientation of the pouch is
  derived from the penis faces bordering the seam. Its edge is the seam loop.
- **Pouch**: rings start from this loop and go down to a pole under the sac, as a regular
  spherical grid (vertices crowded at the corners of the seam spread out going down). Each
  meridian leaves the seam with a Hermite curve tangent to the penile skin, then follows the
  simulated sac where it emerges from the penis (the simulated sac rested against the base and
  overlapped it). The rings are at equal fractions of each meridian's length.
- **Fabric**: the pouch and a 1.2 cm band of penis around the seam are a membrane at static
  equilibrium: stretching (stiff in tension, soft in compression), bending (no rest curvature near
  the seam: the junction becomes a smooth fillet), gravity, adhesion to the simulated sac (only
  more than 2 cm from the seam), pressure of the tissue filling the sac (“Fullness” setting: the
  top of the sac stays full under the penis, without a pinched neck), contacts with the
  testicles, the penis and the wall, re-evaluated every 100 rounds; the back of the sac pressed
  against the wall spreads flat on it. A final pass pushes out of the penis any pouch vertex that
  stayed inside.
  Solved by per-vertex Gauss-Seidel, compiled with **Numba** (about 0.2 s, 400 rounds; 60 rounds
  in preview, starting from the previous equilibrium).
- **Continuous material**: the `poids_scrotum` attribute goes from 0 to 1 over about 2.6 cm on
  either side of the seam; tint, micro-relief and reflections blend. Dartos wrinkles and raphe on
  the pouch.
- The penis vertices keep their indices; the pouch is appended after them.

### Measured length

“Ruler length (pubis → tip)”: what a person would read with a straight ruler laid on top of the
penis, without pressing (NBPEL clinical protocol). Zero is at the pubic skin / penis junction,
dorsal side; the reading is taken opposite the tip of the glans. On a curved penis this is the
chord, shorter than the axis length or the length along the skin.

“Bone-pressed length”: the same plus the suprapubic fat pad, compressed when the ruler is pushed
down to the bone (BPEL protocol, the most used in studies).

### Skin rendering

- **Colour zones** (`rendu/zones.py`): each zone gives every vertex a signed distance d (cm,
  > 0 inside) to its edge, from the mesh attributes (axial position, distance to the sulcus foot
  of its meridian, arc from the ventral meridian, glans and scrotum weights, fold depth, regions).
  Its mask is m = s(½ + d / l), s(t) = 3t² − 2t³, with a gradient width
  l = l_min + (l_max − l_min)(1 − sharpness)², from 3 cm (0 %) down to 0.2 mm (100 %). Zones are
  painted bottom to top: c ← (1 − m) c + m · colour of their slot.
- **Per-vertex colours**: on top of the zones, slightly more pigmented shaft, deeper corona and
  sulcus, redder meatus. Three octaves of 3D noise give
  pigmentation and redness variation. Veins tint the skin. Zones (corona, sulcus, meatus) are
  softened over neighbouring vertices, without grid steps.
- **Darkened hollows and folds** (setting of the same name): concave curvature measured on the
  mesh at two scales (fine: folds and wrinkles; broad: sulcus, foot of the corona, junctions),
  which darkens and reddens the tint.
- **Lighting** (GLSL injected after VTK's):
  - subsurface scattering approximated by wrap lighting whose wrap depends on colour (red
    penetrates further into the shadow);
  - two-lobe normalised Blinn-Phong specular, weighted by Fresnel (Schlick, F₀ = 0.028);
  - backlit transmission on thin edges, and a slight grazing velvet sheen (absent on mucosa);
  - wet mucosa (glans, meatus, inner layer; setting “Mucosa: wet sheen”): sharper and stronger
    reflection, F₀ = 0.04;
  - procedural micro-relief (sparse pores, soft flexion lines, grain, ripples) in model
    coordinates, applied by normal perturbation (Mikkelsen); each octave fades below pixel size.
- Active in Surface mode, “Material” colours, without PBR. The Clay, Plaster and Grey presets
  turn it off.

### Internal anatomy

Reference document: [docs/anatomie_physique.md](docs/anatomie_physique.md) (components,
properties, connections, erection, sources; in French). The visible settings describe the erect
state; the organs are placed inside, section by section, along the same axis:

- **Skin + dartos, then Buck's fascia.** They are removed from the outline. What remains contains
  the three erectile bodies and the dorsal vessels.
- **Corpus spongiosum.** Disc (δ_s, R_s) of diagram C, minus the layers. It widens into the bulb
  behind the pubic wall and continues into the glans.
- **Corpora cavernosa.**
  - Two superellipses fill the dorsal part, on either side of the septum.
  - They are pushed out of the spongiosum and the vessels.
  - The tunica albuginea is their wall: thick dorsally, thin ventrally. The median septum is
    albuginea shared by both bodies.
  - Their blunt tips reach under the glans.
  - Behind the pubis, the crura curve back in a quarter circle, within the thickness of the base,
    then go down while spreading apart.
- **Urethra.** Transverse slit in the shaft, vertical at the meatus.
- **Vessels.** Deep dorsal vein, dorsal arteries and cavernous arteries.

Display (Display tab, or the Anatomy and Section buttons):
- **Without a section**, the skin becomes translucent.
- **With a section**, the cut faces are solid: clip_closed_surface, with a slight offset per organ
  so that the deeper ones come in front.
- The sagittal section can be offset laterally, for example −0.6 cm to cross the right corpus
  cavernosum. The cross-section goes from 0 % (pubis) to 100 % (tip).
- The organs are computed on first request (≈ 90 ms), then kept with the model.

### Erection (physics)

The “Erection (physics)” group heads the Posture tab. All other settings describe the state at
100 %; the **Erection** slider (0–120 %) derives the partial state from it, without touching the
saved settings (the model at 100 % is exactly the one described by the settings).

- **Pressure.** P = 8 + 92·rate^2.2 mmHg in the corpora cavernosa (100 mmHg at 100 %, 250 mmHg at
  120 %, rigid phase); 40 % of this pressure in the spongiosum and the glans.
- **Wall.** The albuginea is supple then locks: stretch rises quickly up to ~35 mmHg (sections)
  and ~45 mmHg (lengths), then hardly moves. The flaccid/erect ratios are adjustable: length 0.70,
  girth 0.80, glans 0.85. At rest the wall thickens and the veins fade.
- **Carriage.** The shaft is a discrete beam (48 segments) whose stiffness goes from 8 kPa
  (flaccid) to 3 MPa (rigid), held by the suspensory ligament and the crura, under its weight and
  in contact with the scrotum (penalty on an ellipse), solved by L-BFGS with an exact gradient.
  Its rest shape is chosen so that at 100 % it holds exactly the set posture and flexions.
  Lateral curvatures and azimuth fade out with locking. **Tone** (−1..1): +1 = retracted rest
  (cold, smaller shaft and glans), −1 = relaxed rest (warmth).
- **Skin.** Its length is preserved: when the shaft shortens, the retracted foreskin advances then
  covers the glans; once the glans is covered, the surplus lengthens the tip into a cone, and a
  foreskin that has passed the widest part of the glans closes over the tip.
- Measurements added: intracavernous pressure and relative rigidity.
- **Penis / scrotum contacts.** During the simulation, the skin of the sac stays outside a chain of
  spheres enclosing each section of the penis (centred on the thickest side). Then, a final pass
  compares each sac vertex to the real penis surface (signed distance to the nearest point) and
  pushes the skin out, with a dent spread over the neighbours, until nothing crosses (≈ 25 ms).
  Only the attachment, over the first 8 millimetres against the pubic wall, stays welded.
- Limits: the “ruler length” is meaningless for a hanging penis; the penis avoids an ellipse
  approximating the sac, not its simulated shape.

### Simulated skin (step 4)

[modeleur/geometrie/peau_simulee.py](modeleur/geometrie/peau_simulee.py). Below 100 %, the skin of
the shaft and the foreskin becomes a particle-and-constraint membrane (position-based dynamics,
Jacobi vectorised over the mesh grid):

- stretching stiff in tension, almost free in compression (it folds instead of pushing); bending
  by edges one vertex apart;
- adhesion to the body (areolar tissue of the dartos), strong where the skin rests, weak where the
  foreskin rests on nothing; gravity proportional to looseness;
- contact with the underlying body and the cap of the glans; root and uncovered glans fixed;
- rest lengths: the skin keeps its erect area, minus its own elastic retraction (≈ 18 %); the
  remaining surplus, measured edge by edge, becomes folds of height A = (λ/π)·√ε (height that
  preserves the skin length), longitudinal or ring-shaped.

Settings (Erection group): **Skin: suppleness** and **Skin: flaccid folds**. A full computation
takes ≈ 0.5 s; while a slider is dragged, the preview starts from the previous equilibrium with
12 iterations (≈ 0.13 s). From wall locking (≈ 75 %) on, the skin is no longer simulated and the
model is exactly the one described by the settings.

Foreskin: **Frenulum flaps** (0–1.5) sets how far the frenulum tongue advances on the glans when
the foreskin is retracted. The flaps always converge in a V towards the frenulum, over 1.2 cm at
most (0 = no V).

## Tests, performance and stability

```powershell
.venv\Scripts\python.exe -m pytest tests            # 249 tests, about 16 min
.venv\Scripts\python.exe -m pytest tests\test_performance.py -s   # timing table
```

On macOS / Linux: `.venv/bin/python -m pytest tests`.

The tests check:

- the basic functions, the Bishop frame against double reflection and the axis length;
- the flexion angles θ_p and θ_d between planes (exact, without overshoot, zero curvature at the
  end planes);
- watertightness, orientation and absence of degenerate triangles;
- the diagram dimensions measured on the mesh: h_d, h_v and w in the three planes, for random
  values (error below 0.3 %);
- the relation h_v = δ_s + R_s when the corpus spongiosum bulges out;
- the glans tangent to the coronal circle R_c and to the apical sphere R_a;
- the conversion of format 1 and 2 files;
- the convergence of the smoothing with resolution;
- constant topology;
- 60 random draws of all settings, and all settings at their minimum then at their maximum;
- reading the presets and JSON clamping;
- the simulated scrotum: testicles inside the sac, on either side of the septum, determinism,
  cache, effect of gravity and contraction, options;
- the vein network: determinism by seed, tree rooted at the base, decreasing calibres, Murray's
  law at each division, a single dorsal bifurcation, dorsal vein on the midline and divided near
  the glans (near the base in the split variant);
- the ruler length (between 85 % of the axis and the dorsal length, shorter on a curved penis) and
  the bone-pressed length;
- skin colours and the compilation of the skin shader for each lighting;
- internal anatomy: closed and oriented organs, contained in the skin, nested (cavernosa within
  the albuginea, urethra within the spongiosum), robust to presets and extreme settings;
  translucent display, sagittal and transverse sections;
- erection: identity and continuity at 100 %, wall law, flaccid size ratios, monotonicity, skin
  advance, simulated skin (unchanged at 100 %, deterministic, outside the body), presets and
  extreme settings at 0 and 50 %; penis and scrotum not crossing at 0, 40 and 100 %;
- favorites: random first name, saving, listing, renaming, updating, deleting, unreadable files;
- language: English by default, French on request, every setting and every interface text
  translated (same variable fields), no text requested without a translation during the
  interface runs;
- the interface: bursts of changes, undo / redo, all display modes, preview while dragging, files
  and exports, memory endurance, views toolbar, Favorites tab (adding, undoable loading, filter,
  renaming, updating, deleting), Settings tab (live theme and text size, language on restart,
  checkboxes linked to the menu, layout), comparison object (scene actors, ratios,
  toolbar menu, saved state); comparison ratios, object meshes and placement.

Measured times (Ryzen 9 5900X):

| Resolution (meridians × sections) | Vertices | Build |
|---|---|---|
| 64 × 130 (preview) | 10,596 | 28 ms |
| 96 × 200 | 25,156 | 53 ms |
| 128 × 260 (default) | 42,628 | 86 ms |
| 192 × 400 | 100,996 | 196 ms |
| 256 × 520 | 187,908 | 326 ms |

These times include the penis with its veins; the scrotum comes from the cache. A new simulation
of the sac adds about 75 ms.

- In the interface, a change to the penis takes about 90 to 130 ms, display included; a change to
  the scrotum, about 75 ms more.
- Stable memory: the engine alone stays at 83–84 MB over 1,200 rebuilds, and the interface does
  not grow over 300 changes.

## Known limitations

- **Poles.**
  - The two ends of the grid, at the meatus and at the back of the base, are closed with a fan of
    triangles.
  - This has no visible effect with smooth shading. In wireframe, a star of meridians shows at the
    meatus.
- **Separate pieces.**
  - Scrotum and penis are two distinct closed meshes, which can overlap, especially at rest.
  - For a one-piece 3D print, perform a boolean union in a mesh tool (Blender, for example). Most
    slicers also accept overlapping shells.
- **Self-intersection.**
  - Extreme curvatures combined with large girths can make the surface cross itself on the
    concave side.
  - The status bar reports it as soon as κ · ρmax exceeds 0.97.
- **Shadows.**
  - VTK cast shadows are disabled: they are unstable in Qt's OpenGL context.
  - Ambient occlusion (SSAO) provides the relief.
- **Section lines on the base.**
  - They follow the parametrisation of each meridian and therefore look wavy.
  - This is a display effect only.
- **Rendering.**
  - The skin is approximated: no true volumetric scattering or photographic texture. Hair is not
    modelled.
  - The skin shader needs at least two directional lights; otherwise VTK keeps its own lighting.
  - The PBR material is darker than the default Phong: increase the lighting intensity.
- **Simulated scrotum.**
  - Static equilibrium only: no dynamics (swinging).
  - Contact with the penis goes through a chain of spheres: a slight overlap remains possible with
    shapes very far from a cylinder.

## Troubleshooting

| Symptom | What to do |
|---|---|
| Black 3D view, or the program closes at start-up with an OpenGL error | Update the graphics driver. In a virtual machine or a remote session, enable 3D acceleration or run the program locally. On a laptop with two GPUs, choose the dedicated one for Python. |
| Linux: `qt.qpa.plugin: Could not load the Qt platform plugin "xcb"` | Install the system libraries listed under [Installation](#installation). On Wayland, `QT_QPA_PLATFORM=xcb` may help. |
| First launch is slow | Normal: Numba compiles the skin solver once (cache in `modeleur/geometrie/__pycache__`). |
| Interface too small or too large | **Settings → Interface scale** (100–200 %) and **Text size**. |
| Slow on a modest computer | Keep *Settings › Lightweight preview while dragging* on, and lower the resolution in *Internal › Mesh resolution*. |
| Something else | The run log `journal.log`, next to the program, contains the error details: attach it when reporting a problem. |

## Licence

[MIT](LICENSE) © 2026 HeureBleue. You may use, copy, modify and redistribute the code, including in
commercial work, provided the copyright notice and the licence text are kept. No warranty.
