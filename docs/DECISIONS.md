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
- Board family: templates are blur-matched, with a 0.9 correlation floor on the decoder. Accepted.
- "hard" preset is redefined per family as the hardest still-legible knob setting taken from that family's `samples/<family>/legibility_calibration.md`, not one global setting. It must be non-empty for both lcd7 and board (checked at S7).
- S6 number parsing keeps exact decimals: extra non-zero decimals beyond gold's places are NOT rounded (7.4 vs gold 7 is wrong; 7.50 vs 7.5 is right). Rounding to gold's places was tried and breaks the committed test `test_normalise[7.4-number-7-7.4]`, whose intent is that a rounded-away error stays wrong. Documented as intended strictness, not changed.
- Pilot stop-rule applied to gemini-3.5-flash-lite (4 runs: lcd7/board x blur/size, 36 tasks each, 138/144 correct): no floor and no non-monotone response on any family/knob, so the staircase plan proceeds (not the fixed-grid fallback). Caveat: the gates reject very hard scenes, so the pilot grid only reached blur 3 for board and size 6 only for board; lcd7 failures were parse_fail 5, abstain 1.
- gemini-3.8-flash evaluation is limited to n=21 successful calls by the free-tier daily quota (20 requests/day; confirmed by a direct probe returning 429 RESOURCE_EXHAUSTED, retry-after about 22h32m). Its pilot is frozen as-is: lcd7/blur 21 correct, 15 api_error (429/504); lcd7/size, board/blur and board/size were not completed. Documented as a limitation; the model stays in the comparison as quota-partial. All staircases and remaining fixed-grid runs use gemini-3.5-flash-lite only.
