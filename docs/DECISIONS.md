# Decisions

Assumptions made where the contracts were silent. All accepted by plan owner 5 Dec.

- Degrade background colour is the clean render's top-left pixel.
- `--n` is the total number of scenes, cycled over grid points.
- run.json keeps the base `knobs` alongside `grid`.
- G4 hashes are added per scene, since a scene's questions share one image.
- Empty `uses` means G3 checks all decoded margins.
- The task store has no geometry: verify and mutate rebuild it from seed + knobs, and fail if the
  rebuilt image does not match the stored one pixel for pixel.
- selftest runs 20 dummy scenes at each of 3 knob settings and fails on any family import error.
- Additions to the C1 layout: `acuity/core/{generate,store,selftest}.py`.
- ruff excludes `*.md` (its formatter rewrites code blocks in the contracts).
