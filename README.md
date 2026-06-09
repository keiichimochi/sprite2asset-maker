# sprite2asset-maker

SpriteForge-style sprite sheet analyzer for action game sprites. It slices a PNG sheet, clusters detected frames into entities, generates normalized frame atlases, infers first-pass action patterns, and writes a local preview UI for human review.

## Quick Start

```bash
PYTHONPATH=src python3 -m spriteforge.cli analyze "assets/Ghouls 'n Ghosts-Arthur & Princess.png" --out output/ghouls-local
python3 -m http.server 8765 --bind 127.0.0.1 --directory output/ghouls-local
```

Open:

```text
http://127.0.0.1:8765/preview.html
```

The preview shows every detected entity and action pattern as animated Canvas cards. Use the speed slider, pause button, step button, and entity filter to inspect the generated motions.

## Outputs

Each run writes:

- `characters.json`: detected entities and frame membership
- `slicer_result.json`: raw frame boxes grouped by row
- `debug.log`: detection trace with contours, bbox splitting, rows, clustering, entities, and animation guesses
- `debug/detected_frames.png`: sheet overlay for cut verification
- `debug/foreground_mask.png`: foreground mask
- `montages/*.png`: numbered row montages for classifier review
- `<entity>/frames/*.png`: normalized individual frames
- `<entity>/packed.png`: packed atlas image
- `<entity>/atlas.json`: neutral runtime atlas and animations
- `<entity>/statemachine.json`: starter animation transition rules
- `preview.html`: zero-dependency action test UI

## AppServer Comparison

The configured CodexAppServer at `http://100.91.120.40:12345` was reachable and exposes upload, queue, browser, text generation, image generation, and job endpoints. It does not currently expose a dedicated image segmentation or sprite coordinate extraction endpoint.

For this project, local OpenCV is the better primary engine for Stage 1/1.5 because it directly returns deterministic frame coordinates and avoids network round trips. AppServer is still a good future fit for semantic naming or motion classification once a vision-capable text generation workflow is wired into the generated montages.

Baseline test on `assets/Ghouls 'n Ghosts-Arthur & Princess.png`:

- Local OpenCV pipeline: 93 frames, 9 entities, 32 previewed action cards
- Preview verification: loads at `http://127.0.0.1:8765/preview.html` with no console warnings/errors

## Notes

The current classifier is a deterministic heuristic so the full UI works without API keys. Confidence values are intentionally conservative; low-confidence cards are outlined for review. A VLM classifier can be added later at the `build_animations` / `classify_motion` boundary using the generated `montages`.
