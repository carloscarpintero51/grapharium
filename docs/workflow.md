# Workflow with git and GitHub

The idea: `main` always has working code. Every change is made in a **branch**, reviewed in
a **Pull Request (PR)** on GitHub and, when it is ready, **merged** into `main`.

```
main ──●─────────────────────●──────  (always stable)
        \                   /
         ●──●──●  feat/violin           (your work, isolated)
              ↑
           commits
```

> The repo is private and, on a free account, GitHub doesn't enforce the protection rules
> of `main`: nothing prevents a direct push. The workflow depends on following these steps.

## Terminal or VS Code

Each step can be done with commands in the terminal or with buttons in the **Source
Control** panel of VS Code (`Ctrl+Shift+G`). They do exactly the same.

- **Status bar** (bottom left): shows the current branch; click to switch or create
  branches. Next to it, the ↻ icon syncs (pull + push).
- **`···` menu** of the Source Control panel: Pull, Push, Fetch, Branch, Stash...
- **See which command each button runs**: `Ctrl+Shift+U` (Output panel) and choose **Git**
  in the dropdown. Useful to learn the commands by using the buttons.

## The cycle of a task

### 1. Start from an up-to-date `main`

```bash
git switch main          # go to the main branch
git pull                 # get the latest from GitHub
```

**VS Code:** click the branch name (status bar) → `main`. Then `···` → **Pull**.

### 2. Create a branch for the task

```bash
git switch -c feat/violin-chart
```

**VS Code:** click the branch name → **Create new branch...** → type `feat/violin-chart`. It
is created from the branch you are on (that's why step 1 comes first).

Prefixes: `feat/` (new chart or feature), `fix/` (fix a bug), `docs/` (documentation only),
`chore/` (configuration, structure, maintenance).

### 3. Work and commit

A commit is a "snapshot" of the project with a description. Several small, meaningful
commits are better than a huge one.

```bash
git status               # which files changed
git diff                 # what changed exactly (quit with q)
git add <files>          # choose what goes in the snapshot (staging)
git commit -m "feat: add violin chart"
```

**VS Code:**

| Terminal | Source Control |
|---|---|
| `git status` | The **Changes** list: `M` = modified, `U` = new (untracked), `D` = deleted |
| `git diff` | Click a file: before and after side by side |
| `git add <file>` | **`+`** button next to the file → it moves to **Staged Changes** |
| `git restore --staged <file>` | **`−`** button next to the file in Staged Changes |
| `git commit -m "..."` | Type the message in the box at the top → **Commit** (`Ctrl+Enter`) |

> ⚠️ Avoid the `+` in the *Changes* heading (same as `git add .`, it adds everything). And
> if you press **Commit** with nothing in *Staged Changes*, VS Code offers to include all
> the changes: say no and choose the files with `+`.

Message format (Conventional Commits): `<type>: <what it does, in English, in the
imperative>`. Examples: `feat: add zoom to line chart`, `fix: handle NaN in waterfall`,
`docs: add chart request template`.

### 4. Push the branch to GitHub

```bash
git push -u origin feat/violin-chart    # -u only the first time
```

**VS Code:** after the first commit, the blue button says **Publish Branch** (same as
`git push -u`). In later pushes it says **Sync Changes** (pull + push).

### 5. Open the Pull Request

GitHub shows a **"Compare & pull request"** button (or go to
`https://github.com/carloscarpintero51/grapharium/pull/new/<branch>`).

- Check the direction: **base: `main`** ← **compare: `<your branch>`**.
- Title: same as a commit (`feat: add violin chart`).
- Description: what it does, how to test it, a screenshot of the chart.
- Review the **"Files changed"** tab: it is your last review before merging.

> Optional: with GitHub CLI (`winget install GitHub.cli`, then `gh auth login`) the PR can
> be opened from the terminal with `gh pr create`.

### 6. Merge

In the PR, the **"Squash and merge"** button: it joins all the commits of the branch into a
single one in `main`, so the history stays clean (one commit per chart). Then **"Delete
branch"** (automatic if *Automatically delete head branches* is on in Settings).

### 7. Clean up locally

```bash
git switch main
git pull                          # brings the merge
git branch -D feat/violin-chart   # deletes the local branch
git fetch --prune                 # forgets the branches that no longer exist on GitHub
```

Why `-D` (force) and not `-d`? With *squash*, the commit that goes into `main` is a new one,
so git doesn't recognize the branch as "merged" and `-d` refuses. It is safe because you
already saw the merge on GitHub.

**VS Code:**

| Terminal | Source Control |
|---|---|
| `git switch main` | Click the branch name → `main` |
| `git pull` | `···` → **Pull** |
| `git branch -D <branch>` | `···` → **Branch** → **Delete Branch...** → accept **Force Delete** |
| `git fetch --prune` | `···` → **Fetch (Prune)** (or turn on the `git.pruneOnFetch` setting) |
| `git push origin --delete <branch>` | `···` → **Branch** → **Delete Remote Branch...** (if it wasn't deleted on GitHub) |

## Rescue commands

| Situation | Command | VS Code |
|---|---|---|
| Which branch am I on and what changed? | `git status` | Status bar + *Changes* list |
| See the history | `git log --oneline --graph` | **Graph** section of the Source Control panel |
| Discard the changes of a file (not committed) | `git restore <file>` | **↶** button (*Discard Changes*) next to the file |
| Undo the `git add` of a file | `git restore --staged <file>` | **`−`** button in *Staged Changes* |
| Fix the message of the last commit (before pushing) | `git commit --amend` | `···` → **Commit** → **Commit (Amend)** |
| Put aside unfinished changes to switch branches | `git stash` / `git stash pop` | `···` → **Stash** → **Stash** / **Pop Stash...** |
| Make git clean up stale remote branches on every sync | `git config --global fetch.prune true` |  |

> ⚠️ *Discard Changes* and `git restore` delete uncommitted changes: they can't be
> recovered.
