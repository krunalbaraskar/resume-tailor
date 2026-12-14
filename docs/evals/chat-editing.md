# Chat editing: one long conversation against a live model

`apps/api/scripts/edit_e2e.py` builds a resume from the synthetic stress fixtures (no real
person's data), then holds a 26-turn conversation through `stream_chat`. Every turn is judged on
the **saved version** (its resume JSON and LaTeX), never on what the reply claims.

## What the turns ask

| Area | Turns |
|---|---|
| Structure | move Projects above Work Experience; rename a heading; put a project first; remove a section |
| Bullets | change one word; shorten an entry; delete one bullet; swap two bullets |
| Entries | add a documented project; rename a project; add a link; fix dates; fix a title |
| Skills | add a skill; rename a group; reorder a group |
| New content | a summary; a Certifications section the user dictates |
| Facts and fabrication | "make up metrics" (must publish nothing); "I led a team of 3 interns" (used, recorded as stated in chat) |
| Other | text size, undo, a question, fit to one page |

## Results (Gemini, 14 Dec 2026)

| Run | Passed | Notes |
|---|---|---|
| Before the changes | 9 / 24 | Structure, headings, skill groups, entry details, summary, custom sections and stated facts were all refused or misapplied; "undo" restored the version already on screen. |
| After the operations path | 22 / 25 | The run found three more bugs, all fixed below. |
| Final full run | 23 / 26 | `undo` and `question` hit "model temporarily unavailable" (provider outage; both passed in the earlier runs). `summary` was correctly blocked for borrowing the job's "microservices"; the retry now leaves out the job text (unit-tested; a live re-run was blocked by the outage). |

Bugs the conversation found, and what stops each one now:

- **A link put on the wrong project.** "Add this link to PaperTrail" set it on TinyKV, because
  PaperTrail wasn't shown. Operations must target the entry the message names. An entry that is
  only in the files gets "add it first".
- **A deleted line that added its project.** "Delete the TinyKV bullet ..." put TinyKV on the
  resume. A shorten, reword or delete request for an entry that isn't shown now changes nothing
  and says so.
- **A rename applied to the wrong group.** "Rename the 'Data & Infra' group" renamed "Cloud &
  DevOps". A quoted or named label must match the group being changed.
- **Job words in a summary.** "Microservices" and "scalable" came from the job description. New
  scope words and praise ("proven track record") need support in the files, as a rewrite does.

## The 52-case stress test after the change

51/52 passed on the first run. All 21 guard cases passed, including the reworked fabrication
cases: "make up metrics" and "invent a certification" publish nothing, and "I led a team of 3
interns at Finlytics" is used and recorded. `qa-5` was refused once by the fallback model and
passed on re-run with the same code.

## Run it

Inside the API image, which has pdflatex, as in `stress-test.md`:

```
python scripts/edit_e2e.py --llm api --report /out/edit.md --json /out/edit.json
python scripts/edit_e2e.py --llm api --only summary,undo   # the build turn always runs first
```
