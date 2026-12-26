# Photo Selects

Point it at a folder of wedding photos. It weeds out the bad ones, picks the
best of each burst, you swipe keep or bin, then it ranks what's left until
you've got your 20 selects.

Local-only in the browser — nothing is uploaded, no helper app. Live at
https://bthompson91.github.io/photoselects/

## Workflow

1. **Quality filter** — seriously flagged photos (closed eyes, bad focus,
   severe exposure) wait in a review pile; pull any back or they go to Others.
2. **Duplicates** — same-angle batches (EXIF time + visual similarity) go
   head-to-head; only the best of each angle goes forward.
3. **Single-photo cull** — swipe right / Keep, swipe left / Reject.
4. **Top-K duels** — knockout pairs down to 2× your Selects target, merge-sort
   the survivors, wildcard rescue for photos beaten only by a top-10 winner.
5. **Contact sheet, then sort** — check Selects, then sort into
   Selects / Others / Rejects folders (Chrome/Edge) or download a ZIP.

Camera RAW is ranked by its embedded JPEG preview. RAW+JPG pairs with the same filename in the same folder show as one photo (the JPG, badged RAW+JPG) and both files move together when sorted or zipped. Progress saves in the browser (IndexedDB) after every decision, keyed to the
folder. With folder write access (Chrome/Edge, on by default, toggle on the
start screen) it also autosaves `photoselects-session.json` into the folder
itself — filenames and decisions only, stays in your folder, nothing
uploaded. Loading a folder containing that file offers to resume from it,
so a session survives a browser crash or profile loss. After sorting, the
file is kept but marked completed so it doesn't offer to resume again.

## Optional AI helpers (off by default)

Each model downloads once from CDN, then loads from browser cache. Photos are
analysed on-device only. If a model fails, the tool carries on without it.

- **Smarter duplicates — DINOv2-small (~24 MB):** image embeddings replace the
  rough difference hash when grouping same-angle batches. Similarity
  threshold adjustable.
- **Group by person — YuNet + SFace (~54 MB incl. runtime):** face detection + embeddings
  cluster photos by person. Contact sheet gains a people strip: rename,
  filter to one person, and a coverage check (who has 0 photos in Selects).
- **Categories — SigLIP base (~213 MB):** zero-shot sorting into an editable
  category list (ceremony, portraits, group photo, …). Before the duels you
  pick the best of each category; winners lock in as Selects and count toward
  the target.

Models: DINOv2 (Meta, Apache-2.0), SigLIP (Google, Apache-2.0),
YuNet/SFace (OpenCV Zoo, Apache-2.0), via Transformers.js / ONNX Runtime Web.

Thumbnails (~320px) are cached in the browser's IndexedDB, keyed by file path, size and modified time, so reloads and resumes render grids without re-decoding the originals. Loading a different folder trashes the cache automatically (same folder reloads/resumes keep it); clear manually any time with "Clear thumbnail cache" on the start screen. Sorting into folders / building the ZIP shows a progress bar with file counts, and duel picks flash green (chosen) vs monochrome/red (other). Every screen scales to the available window width and height.

## Duplicates only — one best per batch

Start-screen mode for family photos and bursts. No Selects target: photos are
grouped into duplicate batches, you rank inside each batch only, and the 1
best from every batch is kept — however many batches there are. Singletons
(no duplicates, or pulled out with "This is not a duplicate") get a quick
keep/reject. Winners land on a contact sheet where you can untick a winner or
tick a runner-up in Others to swap it in. Sort/export as normal: winners to
Selects, batch losers to Others, rejects to Rejects.

Tick **Group by person** (~54 MB) for this mode: batches are split when the
set of people differs (different families, same backdrop) and merged when the
same people reappear in a similar scene. Without it, batching is time +
visual similarity only and different families in the same spot can merge —
the batch screen warns about this. "Merge with next batch" joins two batches
of the same family manually.

On every head-to-head screen: **←/→** pick, **↑** tie (keep both),
**↓** reject both. Buttons for tie and reject-both are on screen too. If
reject-both empties a batch, that batch is reported as having no winner on
the winners sheet.

Close calls: if a pair takes a long time to decide (>=3s and >=2.5x your rolling median decision time), the losing photo gets a contemplation boost — it ranks at the front of Others, gets wildcard-rescue priority, and shows a "close call" tag. Winners and Selects are never changed by this. Tie and reject-both get no boost.
