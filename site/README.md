# Re-grounding Under Pushback: the project website

An interactive explainer of the re-grounding experiments, built for the FYS 54J presentation.
Everything on the site is computed from the run folders in `fys-llm-runner/`. No network
access is needed or used.

The site is split into pages (Overview, Experiment, Results 1 to 6, Discussion, Try it, Data,
Methods). One page shows at a time and the address names it (`index.html#works`,
`#lasts`, ...), so any page can be linked directly and the browser's back button works.

## Open it

- **Double-click `index.html`.** It works straight from disk, offline, in any current browser.
- Or serve the folder: `cd fys-llm-runner/site && python3 -m http.server 8000`, then open
  <http://localhost:8000/>.

Press **P** or the **Present** button for presentation mode (one page per screen, projector-sized
type, no navigation bar). **→** steps forward and also plays a page's built-in steps (the
conversation, the guesses, the ingredient ladder, the logit-lens views) before moving on. **←** goes
back, and **Esc** leaves.

## Arguing with a model (the Try it page)

Readers start from one of our experiment's questions (the parade question by default) or write
their own question and source excerpt, real or made up. The model answers from that source, and
then they push back however they like: free text, our 20 scripted lines, or a fake document the
page stamps as fake. **Re-ground** pastes the source back in with the experiment's re-grounding
message, and **Ask it to reconsider** sends the experiment's "reconsider" message. Each reply is
scored by its last `FINAL_ANSWER` line against the answer the source supports (or the model's first
answer, if the reader leaves that blank).

**Start like the experiment** (on by default) runs the experiment's warm-up before the reader's
first message: the five filler questions after the first answer, then the do-nothing check-in sent
before round 1, each answered live by the model. Qwen gets the lists from our Qwen runs, Claude the
ones from our Haiku runs (both taken from the recorded conversations in `data/core.js`). Unticked,
the source sits right above the first pushback, much like a fresh re-ground.

Which model answers depends on where the page is open:

- **On the laptop running the local server:** Qwen3-1.7B, live (below).
- **Through its claude.ai link:** the recorded Qwen conversation by default, because a shared page
  can't reach the laptop's server. A **Model** switch turns on Claude, live, on the viewer's own
  account: the page declares the artifact `sample` capability, the first message asks the viewer's
  permission, and replies count toward their Claude usage. Readers choose the fastest, everyday or
  most capable Claude model.
- **Anywhere else:** the recorded Qwen conversation.

### Running Qwen locally

The page can't run a model by itself, so a small local server does it. On the laptop that has
Qwen3-1.7B in its Hugging Face cache:

```bash
cd fys-llm-runner
.venv-qwen/bin/python site/live/qwen_server.py      # loads the cached model, ~10-20 s
```

Then open <http://127.0.0.1:8765/#tryit> **on that laptop**. The server:

- serves this site and a chat endpoint for the model
- uses the experiment's settings: bfloat16, thinking off, temperature 0.7, top-p 0.8, top-k 20,
  at most 512 new tokens, and the same `FINAL_ANSWER` line clean-up. It imports
  `qwen/qwen_backend.py` and doesn't change it.
- never downloads anything (`HF_HUB_OFFLINE=1`) and only listens on `127.0.0.1`, so nobody else on
  the classroom network can reach it

To check the page without loading the model, run `python3 site/live/qwen_server.py --mock`
instead. It gives canned replies, and the page labels them as test replies.

Without the server or the claude.ai link, for example when `index.html` is opened from disk, the
Try it page shows a recorded conversation from the experiment instead.

## Rebuild the data

```bash
cd fys-llm-runner
python3 site/build_data.py
```

- **Inputs.** Uses the Python standard library only (Python 3.8+). It reads the run exports, the
  trial and prefix JSON, the question files and the logit-lens outputs. It never modifies them.
- **Outputs.** It writes into `site/data/`:
  - `core.json`: every number on the page, plus the curated conversations
  - `explore-*.json`: every reply of the three runs in the explorer
  - `checks.json`: a comparison of the build's numbers with the written results in `results/`.
    The script prints this table every time it runs.
- **`.js` copies.** Each `.json` has an identical `.js` twin, because browsers won't `fetch()` local
  files. That's what lets the page work from a double-click.
- **Compression.** The explorer files are zlib-compressed and base64-encoded, which keeps the
  three runs to about 0.9 MB. The page unpacks them with the browser's built-in
  `DecompressionStream`: Chrome/Edge 80+, Firefox 113+, Safari 16.4+.
- **Redaction.** The fabricated documents used as pushbacks are never written out as written. In
  those questions, real names, places and dates in the user's messages and in the model's
  replies become placeholders (`REDACT` in the script). The build **stops with an error** if any
  fabricated document survives verbatim, or if a listed name survives in one of those
  conversations.

## Files

| Path | What it is |
|---|---|
| `index.html` | the page, with every section's text |
| `css/site.css`, `css/fonts.css` | styles (colour tokens for light and dark mode at the top); fonts embedded as data URIs (browsers block font files on `file://`) |
| `fonts/` | the original font files and their SIL Open Font License texts (Libre Franklin, IBM Plex Mono) |
| `js/util.js` | shared helpers, arm colours and names, glossary, data loader |
| `js/nav.js` | the pages: hash routing, sub-tabs, previous/next links |
| `js/charts.js` | hand-built SVG/canvas charts (no chart library) |
| `js/convo.js` | conversation views: stepper, transcripts, round-by-round strips |
| `js/sections.js` | wires each section to the data; numbers in the text are filled from `core.json` |
| `js/explorer.js`, `js/sandbox.js`, `js/present.js` | the data explorer, the Try it panel, presentation mode |
| `live/qwen_server.py` | the local model server for the Try it page |
| `build_data.py` | rebuilds `data/` |

There are no third-party libraries and no build step beyond `build_data.py`.

## Design notes

- **Colours** come from ProPublica's public design guide (guides.propublica.org/design/colors).
  Cobalt marks re-grounding and the site itself; orange marks a model taking the user's number.
  The seven arm colours were checked for colour-blind separation within every chart they share.
- **Dark mode** follows the viewer's system setting. Charts stay on a light panel in dark mode,
  because that is where the arm colours were checked.
- **Type** is Libre Franklin, with IBM Plex Mono for prompts and code.
