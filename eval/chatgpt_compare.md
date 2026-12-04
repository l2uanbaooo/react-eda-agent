# Agent vs ChatGPT Code Interpreter

Agent: final configuration (full), runs abl-full-v1, abl-full-s43, abl-full-s44, temperature 0.1. ChatGPT: one run per task; model shown in the UI: gpt-6-thinking; run date(s): 2026-11-21.

## Main comparison: 12 pre-registered tasks (chatgpt_subset, fixed in GD2)

| Task | Group | Checker | Agent (3 runs) | ChatGPT (1 run) | ChatGPT reason | ChatGPT visible errors | Agent failed exec / run |
|---|---|---|---|---|---|---|---|
| G1_02 | G1 | composite | 3/3 | PASS | 2/2 fields correct |  | 0.0 |
| G1_05 | G1 | dict_number | 3/3 | PASS | 2/2 values within tolerance |  | 0.0 |
| G2_01 | G2 | number | 3/3 | PASS | answer=1107048.97 expected=1107048.97 tol_abs=1e-09 tol_rel=0.0005 |  | 0.0 |
| G2_03 | G2 | number | 3/3 | PASS | answer=68.2 expected=68.2 tol_abs=0.05 tol_rel=0.0 |  | 0.0 |
| G3_02 | G3 | causal | 3/3 | PASS | 3/3 fields correct |  | 0.33 |
| G3_05 | G3 | number | 3/3 | PASS | answer=0.137 expected=0.136925 tol_abs=0.005 tol_rel=0.0 |  | 0.0 |
| G4_01 | G4 | integer | 3/3 | PASS | answer=25 expected=25 |  | 0.0 |
| G4_02 | G4 | dict_number | 1/3 | PASS | 2/2 values within tolerance |  | 0.33 |
| G5_01 | G5 | plot | 3/3 (checklist; auto checker 3/3) | PASS | checklist c1/c2/c3/c5 all 1 |  | 1.0 |
| G5_03 | G5 | plot | 3/3 (checklist; auto checker 3/3) | PASS | checklist c1/c2/c3/c4/c5 all 1 |  | 0.0 |
| G6_01 | G6 | composite | 3/3 | PASS | 2/2 fields correct |  | 0.33 |
| G6_05 | G6 | composite | 3/3 | PASS | 2/2 fields correct |  | 0.0 |

- ChatGPT: 100.0% (12/12; 95% CI 76%-100%) of tasks.
- Agent: 94.4% (34/36; 95% CI 82%-98%) of task-runs (G5 by the manual checklist, other tasks by the checker).
- Agent official K1 on these 12 tasks (automatic checker for every task): 94.4% (34/36; 95% CI 82%-98%).
- Agent G5: automatic checker and manual checklist agree on 6/6 charts.
- Small samples (12 tasks, ChatGPT 1 run each): a difference of one or two tasks is within noise.
- G1_02: the agent's pre-profiling lists the sheets; ChatGPT gets no such hint (SPEC section 13).

| Group | Agent | ChatGPT |
|---|---|---|
| G1 | 6/6 | 2/2 |
| G2 | 6/6 | 2/2 |
| G3 | 6/6 | 2/2 |
| G4 | 4/6 | 2/2 |
| G5 | 6/6 | 2/2 |
| G6 | 6/6 | 2/2 |

## Secondary: error analysis on 5 tasks chosen AFTER seeing the agent fail

> POST-HOC: the 5 tasks the final agent configuration (full) always fails or fails in some seeds, chosen AFTER seeing the agent's failures (runs abl-full-v1, abl-full-s43, abl-full-s44). Not part of the pre-registered 12-task comparison (chatgpt_subset in tasks.json).
> Not pooled into any rate above. Question: does ChatGPT make the same error classes (S1-S5)?

| Task | Agent (3 runs) | Agent error class | ChatGPT (1 run) | ChatGPT reason | ChatGPT error class | Transcript |
|---|---|---|---|---|---|---|
| G2_06 | 1/3 | S4 | PASS | 3/3 values within tolerance | to classify from transcript | G2_06.md |
| G4_03 | 0/3 | S2 | PASS | answer=15 expected=15 | to classify from transcript | G4_03.md |
| G4_04 | 1/3 | S4, S5 | PASS | 3/3 values within tolerance | to classify from transcript | G4_04.md |
| G6_02 | 0/3 | S2, S3 | PASS | 2/2 fields correct | to classify from transcript | G6_02.md |
| G6_03 | 0/3 | S2 | PASS | 3/3 fields correct | to classify from transcript | G6_03.md |
