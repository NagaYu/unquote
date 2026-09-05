# Unquote — internal interface contract (v1)

**Every module MUST conform to this file.** It is the only coordination point between
independently-written modules. Do not change a signature listed here; if something is
genuinely wrong, implement it as specified and note the problem in a `# CONTRACT-ISSUE:`
comment.

## Ground rules

- Python >= 3.9. `from __future__ import annotations` at the top of every module.
- **Hard dependency budget**: `unquote/labels.py`, `types.py`, `features.py`, `decode.py`,
  `calibrate.py`, `savings.py`, `compose.py`, `damage.py` may import ONLY the stdlib +
  `numpy` (+ `regex` where noted). **They must not import torch.** Only `unquote/model.py`
  imports torch, and it does so lazily inside functions where practical.
- Every public function/class needs a docstring whose body contains a line
  `Substantiates: <claim>` where claim ∈ {`multilingual`, `body-loss-zero`,
  `token-reduction`, `speed`, `robustness`, `structure`}. A `tests/test_docstring_claims.py`
  enforces this. Use exactly that spelling.
- No network calls at import time. No `Date.now`-style nondeterminism without a seed:
  every randomised function takes `rng: random.Random` or `seed: int`.
- Style: type hints everywhere, `black`-ish 88–100 col, no `print()` in library code
  (use `logging.getLogger(__name__)`).

## Already written (DO NOT MODIFY — import from these)

### `unquote/labels.py`
```python
class Zone(IntEnum):  # BODY=0 QUOTE=1 ATTRIBUTION=2 SIGNATURE=3
                      # DISCLAIMER=4 MOBILE_FOOTER=5 AUTOREPLY=6 FORWARD_HEADER=7
    @classmethod
    def from_name(cls, name: str) -> "Zone"
NUM_ZONES: int = 8
ZONE_NAMES: List[str]; ZONE_BY_NAME: Dict[str, Zone]; ZONE_COLORS: Dict[Zone, str]
REMOVABLE: FrozenSet[Zone]          # everything except BODY
KEEP_BY_DEFAULT: FrozenSet[Zone]    # {BODY}
SIGNATURE_TAIL_ZONES: FrozenSet[Zone]  # {SIGNATURE, DISCLAIMER, MOBILE_FOOTER}
QUOTED_ZONES: FrozenSet[Zone]       # {QUOTE, ATTRIBUTION, FORWARD_HEADER}
FORBIDDEN_TRANSITIONS: FrozenSet[Tuple[Zone, Zone]]
ALLOWED_START: FrozenSet[Zone]
def transition_mask() -> List[List[bool]]   # mask[a][b] == b may follow a
def start_mask() -> List[bool]
def parse_keep_spec(spec: str) -> FrozenSet[Zone]   # always includes BODY
```

### `unquote/types.py`
```python
@dataclass(frozen=True) class Line: index: int; text: str; .is_blank
@dataclass class LabeledEmail:
    lines: List[str]; labels: List[Zone]; meta: Dict[str, object]
    .text -> str ; .body_lines() -> List[int]
    .zone_spans() -> List[Tuple[Zone,int,int]] ; .render(keep) -> str
    .to_dict()/.from_dict(d) ; classmethod .from_text(text, label=Zone.BODY, **meta)
@dataclass class Prediction:
    labels: List[Zone]; confidence: List[float]
    raw_labels: Optional[List[Zone]]; logprobs: Optional[np.ndarray]
    gated: List[int]; meta: Dict[str, object]
@dataclass class SavingsReport:
    original_tokens:int; kept_tokens:int; model:str; price_per_mtok_usd:float
    n_messages:int; tokenizer:str
    .removed_tokens .reduction_rate .cost_original_usd .cost_kept_usd .cost_saved_usd
def body_loss_rate(gold, pred, keep=KEEP_BY_DEFAULT) -> float
```

`LabeledEmail.meta` canonical keys (all optional, all lowercase strings):
`source`, `language` (ISO-639-1: `en de fr es pt ja zh ko ru it nl da ca`), `client`
(`gmail outlook apple_mail thunderbird mobile_ios mobile_android generic mutt evolution`),
`damage` (List[str]), `license`, `url`, `msgid`, `split`, `template_id`.

---

## Modules to write

### `unquote/features.py` — LineFeaturizer
```python
FEATURE_VERSION: int = 1
FEATURE_NAMES: List[str]          # stable order, len == NUM_FEATURES
NUM_FEATURES: int                 # target 64..96

@dataclass class LineFeatures:
    index: int; text: str; values: np.ndarray  # float32, shape (NUM_FEATURES,)
    quote_depth: int; is_blank: bool; script: str; lang_guess: Optional[str]

class LineFeaturizer:
    def __init__(self, include_lexical: bool = True, max_lines: int = 512) -> None
    def featurize(self, lines: Sequence[str]) -> np.ndarray      # (n, NUM_FEATURES) float32
    def featurize_detailed(self, lines: Sequence[str]) -> List[LineFeatures]
    def split_lines(self, text: str) -> List[str]                # CRLF/CR/LF normalise, no trailing empty
    @staticmethod
    def quote_depth(line: str) -> Tuple[int, str]                # (depth, text_without_markers)
```
- `include_lexical=False` must zero out every feature derived from a
  language/keyword regex (the ablation used to prove multilingual performance is
  not merely regex lookup). `FEATURE_NAMES` entries for those must be prefixed `lex_`.
- Quote markers to recognise: `>`, `>>`, `> >`, `|`, `:` (only in `: ` prefix form),
  and full-width `＞`. Depth counts markers, tolerating interleaved spaces.
- Must be pure-numpy fast: featurizing 512 lines should take < 3 ms.
- Exposes module-level regex tables **importable by compose.py**:
  `ATTRIBUTION_PATTERNS: Dict[str, List[str]]` (lang -> regex strings),
  `DISCLAIMER_PATTERNS`, `MOBILE_PATTERNS`, `AUTOREPLY_PATTERNS`,
  `FORWARD_HEADER_PATTERNS`, `SIGNATURE_DELIM_PATTERNS`.

### `unquote/compose.py` — synthetic thread composer
```python
@dataclass class Fragment: zone: Zone; lines: List[str]; meta: Dict[str,object]
@dataclass class ComposeConfig:
    max_depth:int=4; p_signature:float=0.7; p_disclaimer:float=0.15
    p_mobile:float=0.12; p_autoreply:float=0.03; p_forward:float=0.12
    p_inline_reply:float=0.25; p_top_post:float=0.75; languages:Sequence[str]=...
    clients:Sequence[str]=...
class ThreadComposer:
    def __init__(self, config: ComposeConfig | None = None) -> None
    def compose(self, rng: random.Random) -> LabeledEmail
    def compose_many(self, n: int, seed: int = 0) -> List[LabeledEmail]
BODY_PARAGRAPHS: Dict[str, List[str]]      # lang -> synthetic prose (NO real people)
ATTRIBUTION_TEMPLATES: Dict[str, Dict[str, List[str]]]  # lang -> client -> templates
```
- Attribution templates MUST cover at minimum: `en de fr es pt ja zh ko ru it nl`
  and clients `gmail outlook apple_mail thunderbird mutt evolution mobile_ios mobile_android`.
  Outlook must include the `-----Original Message-----` / `-----Ursprüngliche Nachricht-----`
  / `-----Message d'origine-----` / `-----元のメッセージ-----` family.
- All names/emails/phones are **synthetic** (use `example.com`, `+1 555 01xx`,
  invented names). Never copy a real person's details.
- Labels are assigned *during* composition from the fragment that produced each
  line — never re-derived by regex afterwards.
- `compose_many(n, seed)` must be deterministic for a given seed.

### `unquote/damage.py` — realism damage layers
```python
DAMAGE_LAYERS: Dict[str, Callable[[LabeledEmail, random.Random], LabeledEmail]]
def apply_damage(email: LabeledEmail, rng: random.Random,
                 layers: Optional[Sequence[str]] = None,
                 p: float = 0.5) -> LabeledEmail
```
Required layers, each preserving the line↔label alignment (if a layer splits a line
into two, both inherit the parent's label; if it deletes a line, delete the label):
`hard_wrap_72`, `quote_marker_loss`, `quote_marker_multiplication`, `html_to_text`,
`mojibake`, `blank_line_noise`, `link_expansion`, `table_collapse`,
`trailing_whitespace`, `unicode_lookalike`.
`email.meta["damage"]` accumulates the applied layer names.
**Invariant enforced by tests:** a damage layer may never change the *multiset of
non-blank body text content* to the point where a body line disappears entirely;
body lines may be wrapped/mangled but not dropped.

### `unquote/model.py` — ZoneTagger
```python
@dataclass class ModelConfig:
    vocab_size:int=32000; d_line:int=256; d_model:int=384; n_line_layers:int=2
    n_doc_layers:int=6; n_heads:int=6; max_tokens_per_line:int=32; max_lines:int=512
    dropout:float=0.1; n_features:int=NUM_FEATURES; n_zones:int=NUM_ZONES
    def n_params_estimate(self) -> int
PRESETS: Dict[str, ModelConfig]  # "tiny" (~8M), "small" (~35M), "base" (~80M)

class ZoneTaggerModel(torch.nn.Module):     # torch-only, in this file
    def forward(self, token_ids, token_mask, features, line_mask) -> emissions  # (B,L,Z)
    def crf_transitions(self) -> Tensor     # (Z, Z) learned, added to decode scores

class ZoneTagger:                            # the user-facing wrapper
    def __init__(self, backend: "TaggerBackend") -> None
    @classmethod
    def from_pretrained(cls, path_or_id: str, *, backend: str = "auto") -> "ZoneTagger"
    @classmethod
    def heuristic(cls) -> "ZoneTagger"       # weight-free fallback, see below
    def predict(self, text: str, *, gate: Optional["ConservativeGate"] = None) -> Prediction
    def predict_batch(self, texts: Sequence[str], *, gate=None) -> List[Prediction]
    def tag(self, text: str, **kw) -> LabeledEmail
    def clean(self, text: str, keep: Iterable[Zone] = KEEP_BY_DEFAULT, **kw) -> str
```
- `backend` ∈ `{"torch", "onnx", "heuristic", "auto"}`. `auto` = onnx if a `.onnx`
  sits next to the weights, else torch, else heuristic **with a `logging.warning`**.
- `ZoneTagger.heuristic()` is a transparent, feature-driven fallback so the CLI,
  tests and demo run with zero weights. It must be clearly named in output
  (`prediction.meta["backend"] == "heuristic"`) and the README must not present its
  numbers as the neural model's.
- Tokenizer: `unquote/tokenization.py` (you own it if you own model.py) wrapping
  HF `tokenizers` ByteLevelBPE, trained by `scripts/train_tokenizer.py`.

### `unquote/decode.py` — constrained Viterbi
```python
def constrained_viterbi(emissions: np.ndarray,           # (n, Z) log-scores
                        transitions: Optional[np.ndarray] = None,  # (Z, Z)
                        *, enforce_tail: bool = True,
                        start_mask_: Optional[np.ndarray] = None,
                        blank_lines: Optional[np.ndarray] = None) -> List[Zone]
def posterior_marginals(emissions, transitions=None, **kw) -> np.ndarray  # (n, Z) probs
def enforce_structure(labels: Sequence[Zone]) -> List[Zone]   # last-resort repair
```
- `enforce_tail=True` runs Viterbi over the **augmented state** `(zone, seen_trailer)`
  where `seen_trailer` latches once a `SIGNATURE_TAIL_ZONES` label is emitted; in the
  latched half, `BODY` is `-inf`. This is what makes "signature only at the tail"
  a *guarantee*, not a tendency.
- `posterior_marginals` must run the constrained forward–backward so that
  probabilities the gate calibrates are consistent with the decode.
- Pure numpy. Must handle n up to 4096 lines without recursion.

### `unquote/calibrate.py` — ConservativeGate
```python
@dataclass class GateConfig:
    thresholds: Dict[Zone, float]        # per-zone min confidence to remove
    default_threshold: float = 0.90
    blank_run_policy: str = "inherit"    # blank lines follow the surrounding zone
class TemperatureScaler:
    def fit(self, logits: np.ndarray, labels: np.ndarray) -> "TemperatureScaler"
    def transform(self, logits: np.ndarray) -> np.ndarray
    def save(self, path) / @classmethod load(cls, path)
class ConservativeGate:
    def __init__(self, config: GateConfig | None = None,
                 scaler: TemperatureScaler | None = None) -> None
    @classmethod
    def fit(cls, probs, gold, *, target_body_loss: float = 0.0,
            keep=KEEP_BY_DEFAULT) -> "ConservativeGate"
    def apply(self, prediction: Prediction) -> Prediction
    def sweep(self, probs, gold) -> List[Tuple[float, float, float]]  # (thr, loss, reduction)
```
- `fit` picks the **smallest** per-zone thresholds achieving `body_loss <= target`
  on the calibration split, so the reduction/safety trade-off is data-driven, not a
  magic number. `sweep` produces the points for the "reduction vs body-loss" figure.
- `apply` never changes a label *to* something removable; it only forces removable
  labels back to `BODY`. Record the indices in `Prediction.gated`.

### `unquote/savings.py` — TokenSavingsReporter
```python
MODEL_PRICES: Dict[str, float]     # model id -> USD per 1M input tokens, with a
                                   # PRICES_AS_OF date constant and a source note
PRICES_AS_OF: str
def count_tokens(text: str, tokenizer: str = "heuristic") -> int
class TokenSavingsReporter:
    def __init__(self, tokenizer: str = "heuristic",
                 model: str = "claude-sonnet-5") -> None
    def report(self, original: str, cleaned: str, n_messages: int = 1) -> SavingsReport
    def report_corpus(self, pairs: Sequence[Tuple[str, str]]) -> SavingsReport
    def format_report(self, report: SavingsReport) -> str
```
- `tokenizer` ∈ `{"heuristic", "tiktoken", "hf:<id>"}`; `heuristic` must be
  documented as approximate (state the ~chars/token assumption) and must not
  require a download. Prices must carry an "as of" date and a caveat that they change.

### `unquote/baselines.py` — comparison systems
```python
class Baseline(Protocol):
    name: str
    def predict(self, text: str) -> List[Zone]
class TalonBaseline(Baseline)             # quotations + signature.bruteforce
class EmailReplyParserBaseline(Baseline)
class LLMPromptBaseline(Baseline)         # offline-safe: cached JSONL or a callable
class UnquoteBaseline(Baseline)
def install_talon_shims() -> None
def available_baselines() -> Dict[str, Baseline]
```
- `install_talon_shims()` must inject a `cchardet` module backed by `chardet` and
  a `sklearn.externals.joblib` alias **before** importing talon (talon is
  unmaintained; without this it does not import on Python 3.13).
- talon's ML signature classifier fails to unpickle on modern scikit-learn
  (`NDArrayWrapper` has no `.T`). `TalonBaseline` must detect this, fall back to
  `talon.signature.bruteforce.extract_signature`, and set
  `self.notes = "..."` describing exactly what ran. The README reports this.
  **Do not silently compare against a crippled talon.**
- Baselines only produce the zones they can: map talon's "reply/signature/quote"
  onto `BODY/SIGNATURE/QUOTE`; anything it cannot express stays `BODY`.

### `unquote/cli.py`
```python
def main(argv: Optional[Sequence[str]] = None) -> int
```
Subcommands: `clean` (`unquote clean mail.txt --keep body,attribution`),
`tag` (coloured/JSON zone dump), `savings`, `bench`, `serve`.
Global flags: `--model`, `--backend`, `--threshold`, `--json`, `--no-color`.
Reads stdin when the path is `-`. Exit 0 on success, 2 on usage error.

### `unquote/scrub.py` — WRITTEN AND VERIFIED (do not modify)
```python
class PIIScrubber:
    def __init__(self, keep_list_addresses: bool = True, salt: str = "unquote-v1")
    def fake_email(real) / fake_name(real) / fake_phone(real) -> str   # stable, hash-derived
    def name_variants(full_name) -> List[str]
    def scrub_names(line, names, stats=None) -> str
    def scrub_line(line, stats=None) -> str
    def scrub_text(text, names=None) -> Tuple[str, ScrubStats]
    def scrub_lines(lines, names=None) -> Tuple[List[str], ScrubStats]
@dataclass class ScrubStats: emails phones urls_with_userinfo postal names lines_touched
def scrub_text(text, **kw) -> str
```
Verified on 300 real Apache/GNU/Python messages: 555 addresses replaced, 0 leaks,
line count preserved in every message.

**Name scrubbing requires the caller to supply the real names.** It does not guess which
capitalised words are people (that would mangle project and identifier names in bodies).
`build_dataset.py` MUST therefore extract the `From:` display name for every real message
and pass it as `names=[...]`, otherwise author names stay in the corpus.

### `scripts/build_dataset.py`
Fetches the real archives (Apache `lists.apache.org/api/mbox.lua?list=&domain=&d=YYYY-MM`,
Python `mail.python.org/pipermail/<list>/<YYYY>-<Month>.txt`, GNU
`lists.gnu.org/archive/mbox/<list>/<YYYY-MM>`, Debian per-message HTML at
`lists.debian.org/<list>/<YYYY>/<MM>/msgNNNNN.html` delimited by
`<!--X-Body-of-Message-->`), composes synthetics, applies damage, scrubs PII,
writes `data/processed/{train,validation,test}.jsonl`, and can `push_to_hub`.
**Must refuse to include Enron or any litigation-derived private corpus** — an
explicit deny-list with a comment explaining why.
PII scrubbing: replace real emails/phones/URLs-with-userinfo/street addresses in
*real* messages with synthetic placeholders before writing. Keep a
`--no-scrub` flag that is off by default and warns loudly.

### `scripts/train.py`, `scripts/export.py`, `scripts/train_tokenizer.py`
Standard argparse CLIs. `train.py`: CPU-friendly defaults, `--preset tiny|small|base`,
`--max-steps`, writes `model.pt` + `config.json` + `tokenizer.json` + `gate.json`.
`export.py`: `--onnx`, `--gguf` (document honestly if GGUF is not applicable to this
architecture rather than emitting a fake file), `--quantize dynamic-int8`,
`--push <repo-id>`.

### `benchmarks/evaluate.py`
Produces `benchmarks/results.json` with, per system × per stratum:
`f1_per_zone`, `macro_f1`, `body_loss_rate`, `token_reduction`, `cost_saved_usd`,
`ms_per_message`, `n_messages`. Strata: `overall`, `by_language`, `by_client`,
`by_damage`, `by_source`. Systems: `talon`, `email_reply_parser`, `llm_prompt`,
`unquote_fp32`, `unquote_int8`, `unquote_heuristic`.

### `figures/make_figures.py`
Reads `benchmarks/results.json`, writes `figures/lang_bars.png` (+`.svg`) and
`figures/reduction_vs_loss.png`. Must not invent data: if a system is missing from
results.json, omit it and annotate the figure.

### `app.py`
Gradio Blocks. Paste an email → colour-coded zones (use `ZONE_COLORS`), token savings,
side-by-side diff vs talon. Example inputs must be **synthetic only**.

### `tests/`
`test_body_loss.py`, `test_structure.py`, `test_multilingual.py`, `test_damage.py`,
`test_features.py`, `test_decode.py`, `test_calibrate.py`, `test_savings.py`,
`test_cli.py`, `test_docstring_claims.py`. Tests must pass with **no trained weights**
(heuristic backend) and must not hit the network.
