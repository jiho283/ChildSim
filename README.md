<h1 align="center">ChildSim: Steer the Thought, Keep the Talk<br>for a Simulated Child</h1>

<p align="center">
  <img src="https://img.shields.io/badge/paper-under%20review-b31b1b.svg" alt="paper: under review">&nbsp;
  <img src="https://img.shields.io/badge/model-Qwen3.5--27B-6f42c1.svg" alt="model: Qwen3.5-27B">&nbsp;
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-2ea44f.svg" alt="code: MIT"></a>&nbsp;
  <a href="data/LICENSE"><img src="https://img.shields.io/badge/data-CC%20BY--NC--SA%204.0-lightgrey.svg" alt="data: CC BY-NC-SA 4.0"></a>
</p>

<div align="center">
  <a href="https://jiho283.github.io" target="_blank"><b>Jiho&nbsp;Kim</b></a> &ensp;<b>&middot;</b>&ensp; <a href="https://mp2893.com" target="_blank"><b>Edward&nbsp;Choi</b></a><br>
  KAIST<br>
  <code>{jiho.kim, edwardchoi}@kaist.ac.kr</code>
</div>
<br>

<p align="center">
  <img src="assets/overview.png" width="100%" alt="Overview of ChildSim: the child-style model, the reality-bias direction and trace-only steering">
</p>
<p align="center"><sub>Examples are real age-4 outputs; the quoted turns come from CHILDES and the story from the ToM booklet of Richardson et al. (2018), as in the paper.</sub></p>

<b>Summary</b>: A simulated child should talk like a child of a given age and fail theory-of-mind (ToM) tasks about as
often as one. Prompting an LLM with the age keeps its ToM at the ceiling and its turns adult-long; fine-tuning on
children's turns alone drops ToM below children's and makes the turns too short. **ChildSim** handles the two separately: a reasoning model fine-tuned on
real children's conversational turns (CHILDES) and on correctly answered ToM stories talks like a child with adult ToM,
and at generation its ToM is lowered to each age by steering **only its reasoning trace** along a reality-bias
direction, calibrated to children's false-belief rates.

### Results at a glance

ToM: mean pass rate on a ToM test with item-level answers from real children. Talk: W1, the distance between the
system's and the children's turn-length distributions on the same conversation openings (tokens; 0 = children).
Qwen rows: mean of three training runs. ChildSim steers at 4 and 5–6; at 7–8 and 9–10 the unsteered model already
matches the children (α = 0).

| | ToM 4 | ToM 5–6 | ToM 7–8 | ToM 9–10 | Talk W1 (mean over ages) |
|---|:---:|:---:|:---:|:---:|:---:|
| Real children | .56 | .83 | .93 | .95 | 0 |
| Gemini / GPT, told the age | .99 / 1.00 | 1.00 / .96 | 1.00 / .96 | 1.00 / .99 | 6.78 / 2.96 |
| Fine-tuned on children's turns only | .49 | .55 | .61 | .65 | 2.28 |
| **ChildSim** (trace-only steering) | **.61** | **.67** | **.95** | **.96** | **.51** |

In a human evaluation with 41 raters, people pick the real child's turn over ChildSim's in .56 of pairs (.50 = cannot
be told apart), sort its turns by age about as well as real children's, and recognize the requested age in its answers
to ToM stories.

### What is in this repository

Everything needed to rebuild the paper's results **except text that we may not redistribute**:

* **CHILDES transcripts** (and anything that quotes them: the SFT corpus, the replay openings, model outputs on them,
  the human-evaluation items) are rebuilt from TalkBank with the scripts below. The replay openings ship as pointers
  with a SHA-1 per opening, so a rebuild is checked against the exact openings of the paper.
* **The ToM booklet and its child data** come from OSF (below).
* **Trained adapters** are not released (they are trained on CHILDES); `run/02_train.sh` retrains them.
* **Human-evaluation responses** are not released (rater privacy). The analysis script, the rating page and the
  assignment plan are.

## 1. Setup

```bash
conda create -n childsim python=3.11 && conda activate childsim
pip install -r requirements.txt -r requirements-train.txt
python -m spacy download en_core_web_sm
# vLLM (trace generation for training) in its own environment, as its pins differ:
conda create -n vllm python=3.11 && conda activate vllm && pip install vllm==0.19.1
```

API keys go in `.env` at the repository root (see `.env.example`): `GEMINI_API_KEY` (judge, data generation, Gemini
baselines), `OPENAI_API_KEY` (GPT baselines, calibration-story writer), `ANTHROPIC_API_KEY` (Claude judge). Setting
`GEMINI_ROUTE=gateway` with `GATEWAY_BASE_URL` / `GATEWAY_API_KEY` sends the Gemini calls to any OpenAI-compatible
endpoint instead of the Google API (we used one for part of the runs; the two routes agree, see `scripts/generate.py`).

Hardware used: 48 GB GPUs. Steering and generation with the 27B model use two (the model is split with
`STEER_MAX_GPU_MEM=44GiB`); QLoRA training of the 27B model uses four (1,700 steps per run).

## 2. Data

### 2.1 CHILDES (TalkBank)

CHILDES data are free for research under the TalkBank ground rules (CC BY-NC-SA; cite each corpus you use). We use
the 38 English corpora below, split by corpus so that no child appears on both sides. Downloading needs a free
TalkBank account (https://talkbank.org).

**By hand (how we downloaded them).** For each corpus, open its DOI link, log in, download the transcript zip (its
path on TalkBank is in the table) and unpack it so that the corpus folder keeps its name: `data/raw/eng/<Corpus>/`
for Gleason, HSLLD, OCSC and Sachs and `data/raw/train/eng/<Corpus>/` for the other 34, as we had them. Keep exactly
this placement: the training sample depends on it (`scripts/build_sft_corpus.py` takes turns in file order,
`data/raw/train` first, with seeded per-child caps). Then check the download:

```bash
python scripts/check_raw.py   # lists each corpus as ok / MISSING / INCOMPLETE / WRONG ROOT, and any other corpora found
```

**With the downloader.** `scripts/download_childes.py` logs in with `TALKBANK_EMAIL` / `TALKBANK_PASSWORD` from `.env`
(or the `Cookie:` header of a logged-in browser session in `.tb_session.txt`) and fetches the zips. It depends on
TalkBank's login page, which changes; if it fails, download by hand.

```bash
python scripts/download_childes.py --unpack   # each corpus into data/raw/eng/ or data/raw/train/eng/, as above
```

**Is it the paper's data?** TalkBank revises transcripts from time to time. Three checks in `run/01_data.sh` tell
whether a download reproduces our data: `scripts/rebuild_slots.py` compares every replay opening with its SHA-1,
`scripts/harvest_seeds.py` does the same for the adult example turns of the free conversations, and
`scripts/check_raw.py --built` checks that the 30,000 CHILDES turns all training runs use are in the rebuilt SFT
corpus.

<details>
<summary><b>Test split (8 corpora): replay openings for every talk measure, real children's turns as the reference.</b></summary>

| Corpus | DOI | Zip on TalkBank |
|---|---|---|
| Bliss | [10.21415/T58W28](https://doi.org/10.21415/T58W28) | `Eng-NA/Bliss.zip` |
| Evans | [10.21415/T54S4R](https://doi.org/10.21415/T54S4R) | `Eng-NA/Evans.zip` |
| Fletcher | [10.21415/T51P55](https://doi.org/10.21415/T51P55) | `Eng-UK/Fletcher.zip` |
| Garvey | [10.21415/T56W2N](https://doi.org/10.21415/T56W2N) | `Eng-NA/Garvey.zip` |
| Gleason | [10.21415/T5101R](https://doi.org/10.21415/T5101R) | `Eng-NA/Gleason.zip` |
| HSLLD | [10.21415/T5H88H](https://doi.org/10.21415/T5H88H) | `Eng-NA/HSLLD.zip` |
| Warren | [10.21415/T51G6G](https://doi.org/10.21415/T51G6G) | `Eng-NA/Warren.zip` |
| Wells | [10.21415/T5T60K](https://doi.org/10.21415/T5T60K) | `Eng-UK/Wells.zip` |

</details>

<details>
<summary><b>Training split (30 corpora): the child-style model's training turns.</b></summary>

| Corpus | DOI | Zip on TalkBank |
|---|---|---|
| Bates | [10.21415/T56W31](https://doi.org/10.21415/T56W31) | `Eng-NA/Bates.zip` |
| Belfast | [10.21415/T5VG79](https://doi.org/10.21415/T5VG79) | `Eng-UK/Belfast.zip` |
| Bloom | [10.21415/T50W4J](https://doi.org/10.21415/T50W4J) | `Eng-NA/Bloom.zip` |
| Bohannon | [10.21415/T5DS3V](https://doi.org/10.21415/T5DS3V) | `Eng-NA/Bohannon.zip` |
| Braunwald | [10.21415/T5D89Z](https://doi.org/10.21415/T5D89Z) | `Eng-NA/Braunwald.zip` |
| Brown | [10.21415/T5HK5G](https://doi.org/10.21415/T5HK5G) | `Eng-NA/Brown.zip` |
| Clark | [10.21415/T5HP44](https://doi.org/10.21415/T5HP44) | `Eng-NA/Clark.zip` |
| Demetras1 | [10.21415/T50036](https://doi.org/10.21415/T50036) | `Eng-NA/Demetras1.zip` |
| Demetras2 | [10.21415/T5TW3M](https://doi.org/10.21415/T5TW3M) | `Eng-NA/Demetras2.zip` |
| Forrester | [10.21415/T5N31C](https://doi.org/10.21415/T5N31C) | `Eng-UK/Forrester.zip` |
| Higginson | [10.21415/T5S31M](https://doi.org/10.21415/T5S31M) | `Eng-NA/Higginson.zip` |
| Howe | [10.21415/T5BP4K](https://doi.org/10.21415/T5BP4K) | `Eng-UK/Howe.zip` |
| Kuczaj | [10.21415/T5H30R](https://doi.org/10.21415/T5H30R) | `Eng-NA/Kuczaj.zip` |
| Lara | [10.21415/T5R88P](https://doi.org/10.21415/T5R88P) | `Eng-UK/Lara.zip` |
| MPI-EVA-Manchester | [10.21415/T5DW48](https://doi.org/10.21415/T5DW48) | `Eng-UK/MPI-EVA-Manchester.zip` |
| MacWhinney | [10.21415/T5JP4F](https://doi.org/10.21415/T5JP4F) | `Eng-NA/MacWhinney.zip` |
| Manchester | [10.21415/T54G6D](https://doi.org/10.21415/T54G6D) | `Eng-UK/Manchester.zip` |
| Morisset | [10.21415/T53895](https://doi.org/10.21415/T53895) | `Eng-NA/Morisset.zip` |
| Nelson | [10.21415/T56W4D](https://doi.org/10.21415/T56W4D) | `Eng-NA/Nelson.zip` |
| OCSC | [10.21415/60TV-D669](https://doi.org/10.21415/60TV-D669) | `Eng-NA/OCSC.zip` |
| Peters | [10.21415/T5NS4D](https://doi.org/10.21415/T5NS4D) | `Eng-NA/Peters.zip` |
| Post | [10.21415/T5DP46](https://doi.org/10.21415/T5DP46) | `Eng-NA/Post.zip` |
| Sachs | [10.21415/T5460C](https://doi.org/10.21415/T5460C) | `Eng-NA/Sachs.zip` |
| Suppes | [10.21415/T5WS4K](https://doi.org/10.21415/T5WS4K) | `Eng-NA/Suppes.zip` |
| Thomas | [10.21415/T5JG64](https://doi.org/10.21415/T5JG64) | `Eng-UK/Thomas.zip` |
| Tommerdahl | [10.21415/T51885](https://doi.org/10.21415/T51885) | `Eng-UK/Tommerdahl.zip` |
| Valian | [10.21415/T5ZS3T](https://doi.org/10.21415/T5ZS3T) | `Eng-NA/Valian.zip` |
| VanHouten | [10.21415/T5Z014](https://doi.org/10.21415/T5Z014) | `Eng-NA/VanHouten.zip` |
| VanKleeck | [10.21415/T54883](https://doi.org/10.21415/T54883) | `Eng-NA/VanKleeck.zip` |
| Weist | [10.21415/T5KW3F](https://doi.org/10.21415/T5KW3F) | `Eng-NA/Weist.zip` |

</details>

### 2.2 TalkMoves

Fourth-grade mathematics classroom transcripts add school-age turns to the training side (ages 9–10). Licence
CC BY-NC-SA (see the repository); cite Suresh et al. (2022), *The TalkMoves dataset: K-12 mathematics lesson transcripts annotated for
teacher and student discursive moves*, LREC.

```bash
git clone https://github.com/SumnerLab/TalkMoves data/raw/external/TalkMoves
python scripts/ingest_talkmoves.py        # -> data/raw/train/eng/TalkMoves (grade 4 -> age bin 9-10)
```

### 2.3 The ToM test (booklet of Richardson et al., 2018)

Items, scripts and item-level answers of 3–12-year-olds: Sotomayor-Enriquez, Gweon, Saxe & Richardson (2024),
*Open dataset of theory of mind reasoning in early to middle childhood*, Data in Brief 52, 109905
(https://doi.org/10.1016/j.dib.2023.109905; article CC BY 4.0). Materials and data: OSF https://osf.io/g5zpv/
(DOI 10.17605/OSF.IO/G5ZPV). Download `ToMBooklet1-Data.xlsx` and `ToMBooklet2-Data.xlsx` into
`data/external/saxe_tom_booklet/`, then

```bash
python scripts/build_saxe_booklet.py --validate
# -> data/probes/saxe_booklet.json (text version of the two booklets, script wording)
#    data/external/saxe_tom_booklet/child_norms.json (per-item pass rate of typically developing children by age)
```

### 2.4 Models

`Qwen/Qwen3.5-27B` (child-style model), `Qwen/Qwen3.5-9B` (traces that filter the training turns), and
`Qwen/Qwen3.5-2B` / `Qwen/Qwen3.5-4B` (model-size appendix), all from Hugging Face.

### 2.5 Released here (our own data; no CHILDES text)

| Path | What |
|---|---|
| `data/seeds/replay_contexts_v2test.pointers.json` | replay openings (the paper uses the 1,534 at ages 4–10): ids, metadata, SHA-1 of their text (`scripts/rebuild_slots.py`) |
| `data/seeds/dialogue_seeds.pointers.json` | adult example turns of the free conversations' adult simulator: per age and rank, count, corpora, SHA-1 of the text (`scripts/harvest_seeds.py`) |
| `data/steer/kl/stories.json`, `story_traces_*.json` | two-option stories and their traces (training story rows) |
| `data/steer/kl/episodes*.json`, `episode_traces*.json` | ToM story episodes (Gemini-written) and the model's traces on them |
| `data/steer/kl/subset*.json` | which CHILDES slots (ids only) enter each training corpus |
| `data/steer/agegraded/` | episodes with answers wrong at each age's literature rate (training to fail by age) |
| `data/train_sft/rationale/gold_*/eng/episodes.jsonl` | episode traces in training format (rebuilt by `02_train.sh` too) |
| `data/steer/fb_stories.json` | the 120 story pairs that define the reality direction |
| `data/steer/long_calib.json` | the 78 calibration stories (GPT-written) |
| `data/steer/targets_wl_78.json` | per-age false-belief targets of the calibration |
| `data/steer/reality_vectors_*.pt`, `random_vectors_*.pt` | the direction r of each run and its norm-matched random controls |
| `data/steer/calib_*.json`, `schedule_*.json` | calibration results at every strength and the chosen strength per age |
| `data/steer/trace_text_*.json` | the written sentences of the text-in-trace control |
| `data/human_eval/{windows,manual_keep,plans}.json` | human-evaluation openings (pointers) and the rater assignment plan |

The folder `data/steer/kl/`, the script `scripts/train/kl_data.py` and the run names ending in `nokl` keep the name of an
early design that added a KL term to SFT. The paper's runs train with cross-entropy only; no KL term is used.

Model generations are sampled (temperature 1.0 for talk, judges at temperature 0 but still not bit-reproducible
through the APIs), so regenerating LLM-written data gives different text; use the released files.

## 3. Running the pipeline

The scripts in `run/` are the paper's pipeline in order. Each is a plain list of commands (read it before running;
the steps are independent enough to run one at a time):

| Script | Produces |
|---|---|
| `run/01_data.sh` | CHILDES + TalkMoves extraction, splits, SFT corpus, replay openings, ToM-test battery |
| `run/02_train.sh` | traces, training corpora, the three runs of the child-style model (seeds 0, 2, 3), appendix models |
| `run/03_steer.sh` | directions, calibration grids and schedules for every steering arm, random draws, layer sweep |
| `run/04_tom_test.sh` | the ToM test for every arm (8 episodes per age, balanced option order), judge scoring |
| `run/05_talk.sh` | talk on the replay openings (500 at ages 4 and 5–6, 267 at 7–8 and 9–10) for every arm |
| `run/06_baselines.sh` | prompting baselines (API models, Qwen base, ability prompt), turns-only model, smaller models |
| `run/07_tables.sh` | every table of the paper (see below) |
| `run/08_human_eval.sh` | human-evaluation items, rating page, analysis, LLM judges |

`run/common.sh` holds the shared settings (GPU ids, model paths, run names).

## 4. Reproducing the tables

Table numbers are those of the paper PDF. `run/07_tables.sh` runs the table scripts in order (`run/08_human_eval.sh`
for Tables 22–26). Table 27 (exploratory judge runs) is not reproduced by this release.

<details>
<summary>Table-to-script map (all 40 tables)</summary>

| Paper | Script (output under `data/generated/eng/paper/review_cpu/` or `data/train_runs/review_cpu/`) |
|---|---|
| Tables 1, 14 (ages 4 and 5–6) | `scripts/paper/review_final_1115.py` (via `review_short_cpu.py`; 10,000 bootstrap draws) |
| Tables 1, 13 (ages 7–8 and 9–10) | `scripts/paper/review1120_at4gyo.py`, `review_clause_paper.py` |
| Tables 2–5, 7 | `scripts/paper/data_tables.py` |
| Table 6 | `scripts/paper/contamination_audit.py` |
| Tables 10, 11, 37 and the prompted, turns-only and answer-only rows of Tables 1, 13, 14, 31 | `scripts/paper/arm_stats.py` |
| Tables 12, 16 | `scripts/paper/talk_reference.py` |
| Table 15 | `scripts/paper/review_reanalysis_1115.py` (age-4 children: `review_booklet_stats.py`) |
| Table 17 | `scripts/paper/talk_per_run.py` |
| Tables 18, 31, 33 | `scripts/paper/review1117_talk.py` (incl. the random-direction rows of Table 18), `review1118_talk.py`, `review1118_booklet.py` |
| Table 19 | `scripts/paper/tom_by_category.py` |
| Table 20 | `scripts/paper/review_error_types_1115.py` (Gemini judge), `review1118_errors.py`; GPT second rater: `scripts/saxe_error_types.py --judge gpt --children-only` (in `run/04_tom_test.sh`) |
| Table 21 | `scripts/saxe_booklet_score.py --validate-judge --judge-backend gemini` / `gpt` (in `run/04_tom_test.sh`) |
| Tables 22, 25, 26 | `scripts/human_eval/analyze.py` (+ `judge_runs.py` for the LLM columns) |
| Appendix E.3 (speed exclusions, rater groups) | `scripts/human_eval/speed_check.py`, `rater_groups.py` |
| Tables 23, 24 | `scripts/human_eval/item_counts.py` |
| Tables 28, 29, 32 and the calibration columns of Tables 31, 34 | `scripts/paper/calib_tables.py` |
| Tables 30, 34 (ToM test) | `scripts/paper/steer_transfer.py` |
| Tables 35, 36 | `scripts/paper/at4g_tables.py`, `review1120_at4gyo.py` |
| Table 38 | `scripts/paper/review_trace_answer.py` |
| Table 39 | `scripts/paper/random_draws.py` |
| Table 40 | `scripts/paper/review1118_pooled.py` |
| Appendix F.6 (talk cost of text in the trace) | `scripts/paper/text_trace_talk.py` |
| Figures | `scripts/paper/make_figs.py` (values typed in from the tables) |

</details>

## 5. Repository layout

```
scripts/            data preparation, scoring, generation (generate.py: API backends and replay prompts; local models
                    run through steer/form_steer.py and saxe_booklet_run.py --backend hf-steer)
scripts/train/      trace corpora, episode corpora, SFT (sft.py), adapter merge
scripts/steer/      directions, calibration, schedules (belief_steer.py), steered talk (form_steer.py),
                    free conversations (free_chat.py)
scripts/paper/      table scripts, arm assembly, snapshot of the ToM-test arms
scripts/human_eval/ items, rating page (page_template.html, apps_script.gs), analysis, LLM judges
run/                the pipeline, in order
data/               released data (above)
```

Script docstrings refer to internal design notes (`docs/...`) that are not part of this release.

## Note

Model generations are sampled (temperature 1.0), and the API models change over time, so a rerun reproduces the
paper's numbers up to sampling noise rather than digit for digit; the released calibration files, schedules and
LLM-written data let you skip the regeneration steps. If something does not reproduce, please open an issue or email us.

## Acknowledgement

The children's talk comes from [CHILDES / TalkBank](https://talkbank.org) (each corpus is cited above and in the paper)
and the TalkMoves dataset; the ToM test and its item-level child data are those of Richardson et al. (2018) and
Sotomayor-Enriquez et al. (2024). We thank their authors for sharing them.

## Citation

```bibtex
@misc{kim2026childsim,
  title  = {ChildSim: Steer the Thought, Keep the Talk for a Simulated Child},
  author = {Jiho Kim and Edward Choi},
  year   = {2026},
  note   = {Under review}
}
```

## License

Code: MIT (`LICENSE`). The data we release under `data/`: CC BY-NC-SA 4.0 (`data/LICENSE`), matching the terms of
the CHILDES and TalkMoves data they are built from; parts of them are outputs of Qwen3.5, Gemini and GPT models.
Data and models from others are not redistributed and keep their own terms: CHILDES / TalkBank (CC BY-NC-SA, TalkBank
ground rules), TalkMoves (CC BY-NC-SA), the ToM booklet materials and data (OSF project g5zpv), and the Qwen3.5 models
(license on their Hugging Face pages).
