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
- Psychophysics CI is BCa; staircases run at least 60 trials (max 80). Coverage is below the 0.90
  target (0.885 at beta_u 0.4, 0.805 at beta_u 0.8, 80 trials); the 0.85 selftest gate is unchanged
  and covers beta_u 0.4 only. Accepted by plan owner 5 Dec; see docs/CALIBRATION.md.
