# Gitflow

Classic Gitflow branching, merging, and release rules for `Joekingshing/asr`.

## Long-lived branches

- **`main`**: production releases only. Every commit on `main` is a merge from `release/*` or `hotfix/*` and carries an annotated semantic version tag (`vX.Y.Z`).
- **`develop`**: integration branch and GitHub default branch. All day-to-day work integrates here.

## Supporting branches

| Branch | Branch from | Merge into | Merge mode | After merge |
| --- | --- | --- | --- | --- |
| `feature/<slug>` | `develop` | `develop` (via PR) | `--no-ff` (merge commit) | Delete branch |
| `release/<X.Y.Z>` | `develop` | `main` and `develop` | `--no-ff` (merge commit) | Tag `main` as `v<X.Y.Z>`, delete branch |
| `hotfix/<slug>` | `main` | `main` and `develop` (or active `release/*`) | `--no-ff` (merge commit) | Tag `main` as `v<X.Y.Z>`, delete branch |

## Feature workflow

1. Start from an up-to-date `develop`: `git checkout develop && git pull --ff-only && git checkout -b feature/<slug>`.
2. Commit work on `feature/<slug>` and push it to `origin`.
3. Open a PR targeting `develop` (`gh pr create --base develop ...`).
4. Merge with a merge commit (`gh pr merge --merge --delete-branch`), preserving branch topology.

Done when the PR is merged into `develop` with a merge commit and `feature/<slug>` is deleted locally and remotely.

## Release workflow

1. Branch `release/<X.Y.Z>` from `develop`.
2. Accept only release preparation (version bumps, changelog, bug fixes) on this branch.
3. Merge `release/<X.Y.Z>` into `main` with `--no-ff`, then create and push an annotated tag: `git tag -a v<X.Y.Z> -m "Release v<X.Y.Z>" && git push origin main --follow-tags`.
4. Back-merge `release/<X.Y.Z>` into `develop` with `--no-ff` and push `develop`.
5. Delete `release/<X.Y.Z>` locally and remotely.

Done when `v<X.Y.Z>` is tagged on `main`, `develop` contains all release commits, and the release branch is deleted.

## Hotfix workflow

1. Branch `hotfix/<slug>` from `main`.
2. Implement and verify the fix on `hotfix/<slug>`.
3. Merge `hotfix/<slug>` into `main` with `--no-ff`, tag the new patch version (`v<X.Y.Z>`), and push `main` with tags.
4. Back-merge `hotfix/<slug>` into `develop` with `--no-ff` (or into the active `release/*` branch if one exists) and push.
5. Delete `hotfix/<slug>` locally and remotely.

Done when `main` carries the tagged fix, `develop` (or active `release/*`) has the back-merge, and the hotfix branch is deleted.
