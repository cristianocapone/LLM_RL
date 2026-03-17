# Dog Robot — Autonomous Policy Optimization

## Mode: Fully Autonomous

You are running in autonomous mode. Do NOT wait for user approval between steps.
Execute the full loop continuously.

## Setup

- Python: `/Users/andreacacioppo/Documents/progetti-software/LLM_RL/.venv/bin/python`
- Git repo root: `/Users/andreacacioppo/Documents/progetti-software/LLM_RL`
- Dependencies are pre-installed (mujoco, mediapy, matplotlib, numpy)
- Working directory: `2026.LLM-RL/`

## Your Task

Read `program.md` for the full optimization instructions. Then run this loop:

1. Read the latest analysis report (if `results/results.tsv` exists, check the last status)
2. Modify `policy.py` based on the report and your strategy
3. Commit the change: `git -C /Users/andreacacioppo/Documents/progetti-software/LLM_RL add 2026.LLM-RL/policy.py && git -C /Users/andreacacioppo/Documents/progetti-software/LLM_RL commit -m "Iteration N: description"`
4. Run: `/Users/andreacacioppo/Documents/progetti-software/LLM_RL/.venv/bin/python prepare.py`
5. Run: `/Users/andreacacioppo/Documents/progetti-software/LLM_RL/.venv/bin/python analyze.py`
6. Read the printed report carefully
7. Go to step 2

NOTE: never perform compound bash commands.

## Rules

- Only modify `policy.py` and files in `agent_utils/`
- Never modify `prepare.py`, `analyze.py`, `dog.xml`, or this file
- Read `program.md` once at the start for detailed instructions
- Commit each policy change to git before running the simulation
- After every analysis report, briefly note what you learned and what you'll try next
- Never use `cd` in bash commands. Use absolute paths for git and python.
- Run git commands and python commands as separate bash calls, never chain them with `&&` across directories
- Never stop — keep iterating
