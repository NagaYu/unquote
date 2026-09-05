# Real-data labelling protocol (verified 2026-09-04)

How Unquote obtains zone labels for **real** mailing-list mail without hand-annotating
everything, and — just as importantly — where that method is weak.

## 1. Sources actually verified to work

| Source | Endpoint | Yield |
|---|---|---|
| Apache | `https://lists.apache.org/api/mbox.lua?list=<l>&domain=<d>&d=YYYY-MM` | mbox, thousands/month |
| Python | `https://mail.python.org/pipermail/<list>/<YYYY>-<Month>.txt` | mbox |
| GNU | `https://lists.gnu.org/archive/mbox/<list>/<YYYY-MM>` | mbox |
| Debian (multilingual) | `https://lists.debian.org/<list>/<YYYY>/<MM>/msgNNNNN.html` | per-message HTML |

Debian bodies live between `<!--X-Body-of-Message-->` and `<!--X-Body-of-Message-End-->`.
**Only keep messages whose body region contains a `<pre>` block** — those are the
plain-text parts that preserve line structure. HTML-only messages are dropped, because
without line structure there is nothing to line-tag.

Measured 2026-09-04: 10,798 English messages (Apache/Python/GNU) of which **6,869 are
replies whose parent message is also in the corpus**; 513 + N multilingual Debian messages
across de/fr/es/ca/ru/ko/pt/it/ja/zh/da/pl/tr/nl/sv.

## 2. QUOTE labels come from the parent message, not from a regex

This is the part that makes real-data evaluation non-circular.

For a reply `R` with `In-Reply-To`/`References` pointing at a parent `P` that we also hold:

1. Normalise every line of `P` (strip quote markers, NFKC, collapse whitespace, lowercase).
2. For each line of `R`: strip its quote markers and normalise.
   * marker present  -> `QUOTE` (direct evidence)
   * no marker, but the normalised text (>= 12 chars) occurs in `P` -> `QUOTE`
     (**this is the case rule-based tools miss**: a hard-wrapped quote whose continuation
     line lost its `>`)
   * otherwise -> candidate `BODY`
3. Blank lines inherit the surrounding zone.

Verified on 4,000 aligned pairs: 51.9% of lines are marker-quoted, **1.7% are quoted but
marker-less**, and **1,572 of 4,000 replies (39%) contain at least one marker-destroyed
quote line**. That measurement is itself a headline result: it quantifies how often the
marker-based assumption fails on real mail.

Precision of this step is high (a >=12-char line reproduced verbatim from the parent is a
quote). **Recall is imperfect**: when the reply re-wraps at a different width, a
continuation line may not match any single parent line. Such lines fall to `BODY`, which
is the *safe* direction for our headline metric but slightly deflates QUOTE recall in the
gold labels. This is disclosed in the model card.

## 2b. Splits: thread-disjoint, and real mail *is* in training

An earlier version of this protocol kept real mail out of training entirely, on
the theory that it made real-data evaluation unimpeachable. Measured, that was
a mistake worth recording:

| trained on | macro F1 (synthetic) | macro F1 (real) | body loss (real) |
|---|---|---|---|
| synthetic only | **0.982** | **0.321** | 0.550 |

The model learned the generator, not the task. Downstream, the conservative
gate could only respond to 55% ungated body loss by pushing every threshold to
1.0 — removing nothing at all. Withholding real data did not make the
evaluation honest; it made the artefact useless.

What actually protects the evaluation is **thread-disjoint splitting**. A reply
quotes its parent almost verbatim, so if the two land in different splits the
test set contains its own answer. Messages are therefore grouped by thread
(root `References` id, else `Message-ID`, else source+URL) and whole threads are
assigned to one split. Real threads split 60/20/20, synthetic 80/10/10.

Additionally, messages are deduplicated **by body text**, not by `Message-ID`:
cross-posted mail appears on several lists with different ids and identical
bodies, and the composer draws from a finite paragraph pool. `tests/test_splits.py`
asserts zero thread overlap and zero verbatim-body overlap between splits.

## 3. The other zones, and the circularity we must not hide

`ATTRIBUTION`, `SIGNATURE`, `DISCLAIMER`, `MOBILE_FOOTER`, `AUTOREPLY`, `FORWARD_HEADER`
have no equivalent external evidence in an archive. Deriving them with the same regexes
the model consumes and then scoring rule-based baselines on them **would be circular**.

Mitigation, all of which must be stated plainly in the dataset card and README:

* **Split the reporting.** Real-data `QUOTE`/`BODY` numbers (alignment-derived, external
  evidence) are reported separately from real-data `SIGNATURE`/`DISCLAIMER` numbers.
* **Hand-verified gold subset.** A stratified sample (by language and by client) is
  annotated independently, with disagreements adjudicated, and inter-annotator agreement
  is reported. Only this subset backs any `SIGNATURE`/`DISCLAIMER` claim on real data.
* **Never score a baseline against labels produced by that same baseline's rules.**
* Synthetic data carries no such caveat: its labels are correct by construction.

## 4. Client stratification uses real headers

`X-Mailer` / `User-Agent` observed in the fetched corpus: Gnus, Mozilla (Thunderbird),
Apple Mail, Evolution, Coremail, Wanderlust, mu4e, MH-E, WebService, Apache commit
mailers. Map these to the contract's `client` values; unknown -> `generic`.

## 5. Privacy and licensing

* **Public mailing lists only.** Posting to these lists is publication; the archives are
  world-readable and intended as a public record.
* **No litigation-derived private correspondence.** Enron and similar corpora are
  excluded even though they are downloadable, because those are private messages whose
  authors never consented to publication. `scripts/build_dataset.py` carries an explicit
  deny-list.
* **PII scrubbing before publication.** Real signatures carry real names, phone numbers,
  postal addresses and personal URLs. Before anything is pushed to the Hub, replace them
  with synthetic stand-ins (`@example.com`, `+1-555-01xx`, invented names), preserving
  line structure and length class so the structural task is unchanged.
* Demo/example text in `app.py` and the README is **synthetic only**.
