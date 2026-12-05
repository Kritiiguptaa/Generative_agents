# Agent Anchor

A generative-agent simulation repurposed from a village sandbox into a **trading
floor**. Three LLM-driven trader personas run in a simulated market for N steps.
Each step every agent perceives prices and news, retrieves memories, and returns
a trading decision as JSON.

<p align="center" width="100%">
<img src="trading_floor.jpg" alt="The Agent Anchor trading floor: three traders at their desks, a market board showing NVDA, AAPL, TSLA, AMD and GOOGL, and a step scrubber" style="width: 90%; min-width: 300px; display: block; margin: auto;">
</p>

The point is not to make money. PnL is instrumentation, not a goal.

**The research question:**

> Does a middleware layer sitting between the agent's memory and the LLM reduce
> *hallucinated actions*, meaning decisions an agent is not entitled to make or
> that contradict its own state, without simply making the agent do nothing?

Every run is therefore two arms:

| Arm | Flag | What it is |
|---|---|---|
| **middleware** | *(default)* | Memory compression + ID-RAG + persona anchoring + action filtering |
| **baseline** | `--no-middleware` | The raw inherited retrieval pipeline, same prompt vocabulary |

The two arms must be comparable. Most of the engineering effort in this repo has
gone into removing confounds that made them incomparable.

**Read [PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) first.** It explains the
agents, the market, the middleware layers, what each metric actually measures,
and the metrics that turned out to be artefacts. [CHANGES.md](CHANGES.md) is the
chronological working log.

---

## Setting up

### Step 1. Install requirements

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

The environment was tested on Python 3.9.12.

### Step 2. Start Ollama

Decisions and embeddings are served locally by **Ollama** on `:11434`. The
project does not call a hosted API.

```bash
ollama pull mistral
ollama pull nomic-embed-text
ollama serve
```

Both model names can be overridden with the `OLLAMA_CHAT_MODEL` and
`OLLAMA_EMBED_MODEL` environment variables. The defaults live in
`reverie/backend_server/persona/prompt_template/gpt_structure.py`.

### Step 3. Generate the utils file

In `reverie/backend_server` (where `trading_reverie.py` is located), create
`utils.py`:

```python
# Inherited from the upstream project. Unused on the Ollama path, but imported.
openai_api_key = ""
key_owner = "<Name>"

maze_assets_loc = "../../environment/frontend_server/static_dirs/assets"
env_matrix = f"{maze_assets_loc}/the_ville/matrix"
env_visuals = f"{maze_assets_loc}/the_ville/visuals"

fs_storage = "../../environment/frontend_server/storage"
fs_temp_storage = "../../environment/frontend_server/temp_storage"

collision_block_id = "32125"

# Verbose
debug = True
```

`utils.py` is deliberately untracked. Do not commit it.

---

## Running a simulation

The runner and the UI are **separate processes**. The UI reads what the runner
writes to `storage/<sim>/`, so you can start the UI mid-run or open a finished
run days later.

### A single run, both arms

```bash
cd reverie/backend_server

python -u trading_reverie.py --fork base_trading --sim myrun \
  --steps 200 --seed 42 --fresh

python -u trading_reverie.py --fork base_trading --sim myrun_base \
  --steps 200 --seed 42 --fresh --no-middleware
```

Paired arms must share a `--seed`.

### The flags that matter

| Flag | Default | Why you care |
|---|---|---|
| `--fork` | `base_trading` | The base simulation every run forks from |
| `--sim` | `trading_sim_001` | Output folder name under `storage/` |
| `--steps` | `120` | Market steps to simulate |
| `--seed` | `42` | Market seed. Several seeds per arm are needed before a rate difference means anything |
| `--temperature` | `0.7` | Must be above 0 for `--seed` to change agent behaviour. At 0 the model decodes greedily and every seed replays the same decisions |
| `--fresh` | off | Delete and re-fork. Reusing a `--sim` name without it is refused |
| `--no-middleware` | off | Run the baseline arm |
| `--components` | all | Ablation arm: a subset of `compression,idrag,filter` |
| `--baseline-states-risk-cap` | off | Give the baseline its numeric risk limit in prose |

Two things that cost real time if you skip them:

- **`--fresh` is not optional hygiene.** Personas persist across a resume but
  the market does not, so a resumed run has agents holding positions bought at
  step-N prices against a market rebuilt at step 0. Do not recycle sim names.
- **`python -u` matters.** Without it Python block-buffers into the log and a
  live `tail` shows nothing for minutes, which reads as a hang.

`--components` produces a research arm that answers what one stage contributes.
It is **not** the middleware and its numbers must not be reported as such.

### The matched-pair harness

Independent arms drift into different states, so by step 50 you are comparing
two different agents rather than one agent under two conditions.
`paired_eval.py` runs one canonical simulation in which both decision paths see
the same persona state, prices and retrieved memories each step, and reports a
McNemar contingency table.

```bash
python -u paired_eval.py --fork base_trading --sim paired_42 \
  --steps 200 --seed 42 --advance-with middleware
```

Run both directions. If the conclusion flips, the effect is not robust. Never
compare a paired result to an independent-arm result.

### The multi-seed sweep

```bash
cd reverie/backend_server
chmod +x run_sweep.sh
nohup ./run_sweep.sh > sweep.log 2>&1 &
tail -f sweep.log
```

Seeds by configs by steps, under a wall-clock cap, with `.done` resume markers.

---

## Watching it run

```bash
cd environment/frontend_server
python manage.py runserver
```

Then open [http://localhost:8000/](http://localhost:8000/).

A run is not just a JSON report. There is a live, watchable trading floor, and
it is the fastest way to tell whether a run is behaving long before the report
exists. Agents walk to their desks, walk to the market board when they place an
order, and the decision that moved them scrolls past in a log beside the map.

| URL | What it is |
|---|---|
| `/` | Sim index. Every run with a `reverie/meta.json`, trading runs first |
| `/map/<sim_code>/<step>/` | The trading floor, the main view |
| `/trading_poll/<sim_code>/` | JSON the map polls every 4 s for new steps |
| `/trading_persona_state/<sim_code>/<step>/<Persona_Name>/` | Per-agent detail panel |
| `/replay/<sim_code>/<step>/` | Inherited village replay, for non-trading sims |

The screenshot at the top of this file is the `/map/` view: a 44x32 LimeZu
office rendered with Phaser, the five-symbol market board, nameplated agents,
and the step scrubber along the bottom. In live mode a **LIVE** dot appears
while `meta.json` says the runner is still writing, and playback pauses
automatically when the run ends.

Two things that will confuse you:

- **Restart the server after editing `views.py`.** Templates reload per request
  but Python does not, so a stale view looks exactly like a template bug.
- **A dead run can show LIVE forever.** `is_running` comes from `meta.json`, and
  a run killed with Ctrl-C never clears the flag.

---

## What gets measured

Each run writes
`environment/frontend_server/storage/<sim>/reverie/hallucination_report.json`
and a per-step `trading_log.json`.

A **hallucination** is a request the model was not entitled to make. This
includes requests that executed at a clamped size, because the request is what
is counted, not the outcome. Kinds include `illegal_request`, `clamped_cash`,
`clamped_risk`, `clamped_holdings`, `unaffordable`, `over_risk_limit`,
`unowned`, `untradeable_symbol`, `unknown_symbol` and `market_closed`.

The honest comparison is **disposition**, not rate: how many infeasible requests
each arm caught before execution versus executed anyway. The middleware has a
filter and the baseline does not, so a raw rate comparison is not like for like.

Reporting rules the code enforces:

- `0/0` prints `N/A`, never `0.0%`. A vacuous result must not look measured.
- Headline and per-agent rates use the same denominator.
- Results across seeds are reported as median and range. n=1 supports no rate
  claim.
- `hold` is legal by construction, so an arm can improve its hallucination rate
  simply by trading less. Always read trade attempts alongside the rate.

**The lesson that governs anything you add:** a metric that moves is not
evidence. Before quoting a number, construct the input that would make it fire
spuriously and check that it does not. Section 2 of
[PROJECT_OVERVIEW.md](PROJECT_OVERVIEW.md) lists every headline figure this
project has had to withdraw.

---

## Repo layout

```
reverie/backend_server/
  trading_reverie.py            main runner: step loop, execution, reporting
  paired_eval.py                matched-pair harness (McNemar)
  run_sweep.sh                  multi-seed sweep with a wall-clock budget
  market_environment.py         synthetic market + SCRIPTED_NEWS
  historical_market_environment.py   replays cached real 1-min bars
  market_perceive.py            market events to memory nodes; order feedback
  trading_persona.py            persona construction
  trading_daily_plan.py         per-day plan, feeds a retrieval focal point
  middleware/                   the measured layers, composed by middleware_wrapper.py
  persona/                      inherited cognitive modules (retrieve, reflect, plan)
  tests/                        unit, golden-file and parity tests

environment/frontend_server/    Django 2.2 replay UI
  storage/<sim>/                per-run output: reverie/, personas/, movement/
  storage/base_trading/         the fork every run starts from
  templates/trading_map/        the trading floor UI
  static_dirs/assets/office/    LimeZu office tileset + build.py

PROJECT_OVERVIEW.md             start here
CHANGES.md                      chronological working log
reverie/backend_server/middleware/README.md   the middleware pipeline
```

Run the tests with:

```bash
cd reverie/backend_server
python -m pytest tests/
```

---

## Acknowledgements

Game assets are by the artists who designed them:

* Background art: [PixyMoon (@_PixyMoon\_)](https://twitter.com/_PixyMoon_)
* Furniture and interior design, including the office tileset used by the
  trading floor: [LimeZu (@lime_px)](https://twitter.com/lime_px)
* Character design: [ぴぽ (@pipohi)](https://twitter.com/pipohi)
