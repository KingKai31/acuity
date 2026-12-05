# ACUITY CONTRACTS v1 (frozen; only the plan owner changes this file)

## C0 Stack
Python 3.11 (dev machine: Windows 11/10 + PowerShell, Python 3.11.9; judges/CI: Linux). Code must run identically on Windows and Linux: pathlib everywhere, manifest paths stored with as_posix(), no shell-specific code, text files LF (.gitattributes `* text=auto eol=lf`, `*.png binary`). Runtime deps: numpy, pillow, scipy, matplotlib (exact pins in requirements.txt). Dev: pytest, ruff, mypy (requirements-dev.txt). Eval SDK: requirements-eval.txt (S6 only): google-genai ONLY. Evaluated models (locked 5 Dec after S2 probe): gemini-3.5-flash-lite and gemini-3.8-flash, free tier, key in env GEMINI_API_KEY. Pacing: ≤1 call per 6 s per model, exponential backoff on 429 and 503 (5 s→60 s, ≤3 retries). Daily quota unmeasured. Documented limitation: both models are from one provider (OpenAI key had no credit; GitHub Models retired 30 Jul 2026; no Anthropic API key), so findings compare two capability tiers of one vendor, not vendors. CLI: argparse. No web frameworks. Font: DejaVu Sans Mono bundled at assets/fonts/DejaVuSansMono.ttf with its license file.

## C1 Layout
```
acuity/__init__.py  __version__ = "0.1.0"
acuity/__main__.py  CLI entry
acuity/core/types.py      Knobs, KnobSpec, KNOB_SPECS, Geometry, Scene, QA, Decoded, Mutant
acuity/core/rng.py        scene_seed(root_seed, family, index) -> int ; rng_for(seed) -> np.random.Generator
acuity/core/schema.py     task record build/validate (schema_version "1.0")
acuity/core/io.py         deterministic PNG/JSON writers, readers
acuity/core/manifest.py   manifest.jsonl + MANIFEST_SHA256
acuity/core/registry.py   get(name) / all_families(): auto-discovers every subpackage of acuity.families that exposes FAMILY (plus _dummy); selftest auto-collects selftest_hook() from acuity.families.* and acuity.psychophysics / acuity.eval if present
acuity/core/errors.py     AcuityError hierarchy
acuity/degrade/pipeline.py  apply()
acuity/verify/gates.py      run_gates()
acuity/verify/mutation.py   run_mutation()
acuity/stats.py           wilson_interval, mcnemar_exact
acuity/families/base.py   Family Protocol
acuity/families/_dummy.py test family (S1)
acuity/families/lcd7/     (S3)    acuity/families/board/   (S4)
acuity/psychophysics/     (S5)    acuity/eval/             (S6)
acuity/report/            (S7)
tests/  tools/  docs/  evidence/  results/  samples/
```

## C2 Types (acuity/core/types.py)
```python
KNOB_NAMES = ("size_px", "contrast", "blur_sigma", "tilt_deg")

@dataclass(frozen=True, slots=True)
class KnobSpec:
    name: str; lo: float; hi: float; harder_is_higher: bool; log_scale: bool

KNOB_SPECS = {
  "size_px":    KnobSpec("size_px",    6.0, 64.0, harder_is_higher=False, log_scale=True),   # character/digit height, output px
  "contrast":   KnobSpec("contrast",   0.05, 1.0, harder_is_higher=False, log_scale=True),   # fraction of full fg/bg luminance difference kept
  "blur_sigma": KnobSpec("blur_sigma", 0.0,  6.0, harder_is_higher=True,  log_scale=False),  # Gaussian sigma, px
  "tilt_deg":   KnobSpec("tilt_deg",   0.0, 60.0, harder_is_higher=True,  log_scale=False),  # rotation about vertical axis, perspective
}

@dataclass(frozen=True, slots=True)
class Knobs:
    size_px: float = 32.0; contrast: float = 1.0; blur_sigma: float = 0.0; tilt_deg: float = 0.0
    # validate ranges in __post_init__ against KNOB_SPECS; to_dict(); from_dict()

Point = tuple[float, float]
@dataclass(frozen=True, slots=True)
class Geometry:
    width: int; height: int
    regions: Mapping[str, tuple[Point, ...]]       # named polygons in image px. LAYOUT ONLY: must never encode an answer value.
    homography: tuple[float, ...] = (1,0,0, 0,1,0, 0,0,1)   # row-major 3x3, maps clean-render coords -> current image coords
    def transformed(self, H: np.ndarray, width: int, height: int) -> "Geometry"   # applies H to every polygon and composes homography

@dataclass(frozen=True, slots=True)
class Scene:
    family: str; family_version: str; scene_id: str; seed: int
    values: Mapping[str, str]      # answer-bearing fields; NEVER passed to decode()
    style: Mapping[str, str | float | int]

AnswerType = Literal["number", "time", "text", "yesno"]
@dataclass(frozen=True, slots=True)
class QA:
    qid: str; skill: str; question: str; answer: str; answer_type: AnswerType
    aliases: tuple[str, ...] = (); uses: tuple[str, ...] = ()   # keys of Scene.values the answer depends on

@dataclass(frozen=True, slots=True)
class Decoded:
    fields: Mapping[str, str]; margins: Mapping[str, float]   # margin in [0,1] per field, 0 = ambiguous, 1 = unambiguous

@dataclass(frozen=True, slots=True)
class Mutant:
    kind: str; qa: QA; image: np.ndarray | None; geometry: Geometry | None   # image None => original image with a wrong claimed answer in qa
```

## C3 Family protocol (acuity/families/base.py)
```python
class Family(Protocol):
    name: str; version: str; skills: tuple[str, ...]; legibility_margin: float
    def sample_scene(self, rng: np.random.Generator, scene_id: str, seed: int) -> Scene: ...
    def render(self, scene: Scene, size_px: float) -> tuple[np.ndarray, Geometry]: ...   # clean RGB uint8 HxWx3, dark fg on light bg OR declare inverted=True in style
    def questions(self, scene: Scene, rng: np.random.Generator) -> list[QA]: ...
    def decode(self, image: np.ndarray, geometry: Geometry) -> Decoded: ...             # pure function of pixels + layout. No access to Scene.values.
    def answer_from_decoded(self, decoded: Decoded, qa: QA) -> str | None: ...        # recompute canonical answer with the qa.skill logic; None if undecodable
    def mutants(self, scene: Scene, image: np.ndarray, geometry: Geometry, qa: QA, rng: np.random.Generator) -> list[Mutant]: ...
```
Independence rule: decode() receives layout (polygons, homography) but never values; tests must prove decode() gives the right answer when called in a fresh process with only image + geometry loaded from disk.

## C4 Seeds and IDs
scene_id = f"{family}-{root_seed}-{index:06d}". seed = int(np.random.SeedSequence([root_seed, zlib.crc32(family.encode()), index]).generate_state(1)[0]). Every random draw for a scene (values, style, questions, degradation) comes from rng_for(seed) in this fixed order: sample_scene → questions → degrade. task_id = f"{scene_id}-{qid}".

## C5 Degradation (acuity/degrade/pipeline.py)
`apply(image, geometry, knobs, *, background: tuple[int,int,int]) -> tuple[np.ndarray, Geometry]`. size_px is applied by render(), not here. Order: contrast → blur → tilt. contrast: out = bg + knobs.contrast * (img - bg) per channel. blur: scipy.ndimage.gaussian_filter per channel, sigma=blur_sigma, mode="nearest" (skip if 0). tilt: perspective homography of a plane rotated by tilt_deg about the vertical image axis, focal length = image width, centred; PIL Image.transform(PERSPECTIVE, BICUBIC, fillcolor=background); output canvas same size; geometry.transformed(H). Deterministic, no randomness. Final: clip and round to uint8.

## C6 Gates (acuity/verify/gates.py)
`run_gates(family, image, geometry, qa, seen_hashes) -> GateReport(passed: bool, failures: tuple[str,...], margin: float, decoded_answer: str | None)`.
G1 schema: qa fields valid, answer non-empty, answer_type valid. G2 decoded: family.answer_from_decoded(family.decode(image, geometry), qa) == qa.answer (or in aliases). G3 legibility: min(margins[k] for k in qa.uses) >= family.legibility_margin. G4 unique: sha256(PNG bytes) not in seen_hashes. A task is published only if all pass; otherwise one line goes to rejected.jsonl {task_id, failures, margin, knobs}.

## C7 Mutation (acuity/verify/mutation.py)
`run_mutation(run_dir) -> MutationReport` for every published task: generic mutants (S1: "claim_other_answer" = answer of another task with same skill and different answer; "claim_perturbed" = numeric ±1 in last digit / time ±1 min / yes<->no) + family.mutants(). Killed if G2 or G3 fails for the mutant. Report per kind: total, killed, kill_rate, survivor task_ids. Writes mutation_report.json and .md.

## C8 Task store
```
<run_dir>/run.json            {schema_version, acuity_version, root_seed, family, n_scenes, knobs_mode, knobs or grid}  (no timestamps)
<run_dir>/tasks/<scene_id>/image.png
<run_dir>/tasks/<scene_id>/<qid>.json
<run_dir>/rejected.jsonl
<run_dir>/manifest.jsonl      sorted lines {"path": relpath, "sha256": hex} for every file above except manifest and logs
<run_dir>/MANIFEST_SHA256     sha256 hex of manifest.jsonl
<run_dir>/run_log.txt         timings etc. (excluded from manifest)
```
Task JSON: {schema_version:"1.0", task_id, family, family_version, scene_id, seed, knobs:{...}, image:"image.png", image_sha256, question, answer, answer_type, aliases, skill, uses, values:{...}, gates:{passed, margin, decoded_answer}}. JSON written with sort_keys=True, indent=2, ensure_ascii=False, trailing newline. PNG written via Pillow with no metadata, compress_level=6, optimize=False.

## C9 CLI (python -m acuity)
generate --family F --n N --seed S --out DIR [--knobs '{"size_px":20}'] [--grid size_px=8,12,16] · verify DIR · mutate DIR · selftest · eval / staircase / report (stubs exit 2 "not implemented" until S7). Exit codes: 0 ok, 1 validation failure, 2 usage/not implemented, 3 runtime error. selftest prints exactly one final line: "ACUITY SELFTEST: PASS" or "ACUITY SELFTEST: FAIL (<reason>)".

## C10 Stats (acuity/stats.py)
wilson_interval(k, n, z=1.959964) -> (lo, hi); mcnemar_exact(b, c) -> two-sided p (binomial). 

## C11 Quality bar (every session)
ruff check . && ruff format --check . && mypy acuity && pytest -q all pass. Type hints everywhere in acuity/. No print() in library code (use logging); CLI prints. Errors raise AcuityError subclasses with clear messages. No network access in tests or selftest. No secrets in code, logs, or commits.

## C12 Docker and CI
Docker is not available on the dev machine. The Dockerfile is still required (judges run submissions in a standardized Docker environment, per the official guide) and is verified by GitHub Actions on every push: .github/workflows/ci.yml runs on ubuntu-latest: ruff, mypy, pytest, `python -m acuity selftest`, then `docker build -t acuity .` and `docker run --rm --network none acuity`. The Actions run URL is the Docker evidence. Reference platform for published sample hashes = the Linux CI run.
python:3.11-slim-bookworm base, non-root user, pip install --no-cache-dir -r requirements.txt, PYTHONHASHSEED=0, CMD ["python","-m","acuity","selftest"]. Must pass with `docker run --rm --network none acuity`.
