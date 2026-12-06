# ACUITY results

## Evaluation runs

| run | model | n | accuracy | 95% CI | wrong | abstain |
|---|---|---|---|---|---|---|
| pilot_eval/board/blur/gemini-3.5-flash-lite | gemini-3.5-flash-lite | 36 | 1.000 | 0.904-1.000 | 0.000 | 0.000 |
| pilot_eval/board/size/gemini-3.5-flash-lite | gemini-3.5-flash-lite | 36 | 1.000 | 0.904-1.000 | 0.000 | 0.000 |
| pilot_eval/lcd7/blur/gemini-3.5-flash-lite | gemini-3.5-flash-lite | 36 | 0.889 | 0.747-0.956 | 0.000 | 0.028 |
| pilot_eval/lcd7/blur/gemini-3.8-flash | gemini-3.8-flash | 36 | 0.583 | 0.422-0.729 | 0.000 | 0.000 |
| pilot_eval/lcd7/size/gemini-3.5-flash-lite | gemini-3.5-flash-lite | 36 | 0.944 | 0.819-0.985 | 0.000 | 0.000 |

## Staircases

| file | family | knob | model | trials | reversals | estimate | floor | ceiling |
|---|---|---|---|---|---|---|---|---|
| staircase/staircase_board_blur_sigma_gemini-3.5-flash-lite.json | board | blur_sigma | gemini-3.5-flash-lite | 4 | 0 | n/a | False | True (legibility_ceiling at 3.9) |
| staircase/staircase_board_contrast_gemini-3.5-flash-lite.json | board | contrast | gemini-3.5-flash-lite | 80 | 0 | n/a | False | True (max_trials) |
| staircase/staircase_board_size_px_gemini-3.5-flash-lite.json | board | size_px | gemini-3.5-flash-lite | 80 | 0 | n/a | False | True (max_trials) |
| staircase/staircase_lcd7_blur_sigma_gemini-3.5-flash-lite.json | lcd7 | blur_sigma | gemini-3.5-flash-lite | 4 | 0 | n/a | False | True (legibility_ceiling at 3.9) |
| staircase/staircase_lcd7_contrast_gemini-3.5-flash-lite.json | lcd7 | contrast | gemini-3.5-flash-lite | 80 | 6 | 0.054 | False | True (max_trials) |
| staircase/staircase_lcd7_size_px_gemini-3.5-flash-lite.json | lcd7 | size_px | gemini-3.5-flash-lite | 37 | 0 | n/a | False | True (legibility_ceiling at 7.602) |

