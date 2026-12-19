## Agent skills

### Issue tracker

Issues and specs are tracked in GitHub Issues (`Joekingshing/asr`) via the `gh` CLI. See `docs/agents/issue-tracker.md`.

### Triage labels

Uses the five default triage labels (`needs-triage`, `needs-info`, `ready-for-agent`, `ready-for-human`, `wontfix`). See `docs/agents/triage-labels.md`.

### Domain docs

Single-context layout (`GLOSSARY.md` and `docs/adr/` at the repo root). See `docs/agents/domain.md`.

## Git workflow

This repo follows classic **Gitflow** with `develop` as the default branch and `--no-ff` merges. Read `docs/agents/gitflow.md` before creating branches, opening PRs, cutting a `release/*`, shipping a `hotfix/*`, or tagging `main`.

## Local deployment

Deliver Windows builds, configs, and local model assets to `E:\FlowASR` (`/mnt/e/FlowASR`). Read `docs/agents/local-deploy.md` before building, packaging, deploying `FlowASR.exe`, or running Windows GPU tests.
