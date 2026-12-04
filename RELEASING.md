# Releasing

The source repository is canonical. The Hugging Face kernel repository distributes the compiled bundle. Releases are tag-triggered and target Hub branch `v1`; the existing `v0` branch is not a release target.

## One-time GitHub setup

1. Create the public, empty repository `m4zar/maxsim-metal`. Push the reviewed `main` branch only. This source checkout has the complete history and the existing Hub ref `origin/v0`.
2. Add a ruleset for `main` that requires pull request review and blocks force pushes and deletion. Add a tag ruleset for `v*` that blocks updates and deletion. Do not create a GitHub `v1` tag until the release has passed a manual validation run.
3. Create the `hub-release` environment. Require a reviewer, disable administrator bypass, and restrict deployments to the `v1` tag.
4. Add `HF_TOKEN` only as a secret in `hub-release`, scoped to write access for `kernels/m4zar/maxsim-metal`. Do not add a repository or organization secret with this name.
5. Leave the repository variable `HUB_SYNC_ENABLED` unset or set to `false` until the first release is approved. Configure a self-hosted macOS 26 Apple Silicon runner with working MPS, Nix, Xcode Metal Toolchain, and Python 3.12. Its labels must include `self-hosted`, `macos`, and `arm64`.

## Preflight and release

1. From the Actions page, run **Validate and sync kernel** with `workflow_dispatch` against the reviewed `main` commit. The validation job builds the candidate and runs the full suite in fresh environments with `kernels` 0.18.3 and 0.19.1. It does not access the Hub write secret or upload anything.
2. Review the successful run and confirm the published `v0` ref is unchanged. Confirm the bundle contains `CARD.md`; the builder writes that card as `README.md` on both Hub `main` and `v1`.
3. Set `HUB_SYNC_ENABLED` to `true`, create the annotated Git tag `v1` at the reviewed commit, and push that tag to GitHub. The environment reviewer must approve the deployment.
4. The workflow builds and tests before the separate publish job can access `HF_TOKEN`. It transfers the tested candidate as a short-lived workflow artifact. The publish job refuses to run if Hub `v1` already exists, uploads the tested `build/` bundle explicitly to Hub `v1`, then checks that Hub `v0` still points to its pre-release commit.
5. Review the Actions log and both Hub refs. If a tag run fails after upload, stop and investigate before retrying. The existing tag and Hub `v1` must not be overwritten.

The workflow accepts only a push of the Git tag `v1` and a manual dispatch. It has no pull request, fork, or branch-push trigger. A manual dispatch performs validation only, even when `HUB_SYNC_ENABLED` is `true`.

## Reused release evidence

The release gates follow the repository dossier and PR process notes for checking real hardware and running the documented suite in a clean environment. The prior published-suite incident showed that a passing build did not guarantee loading under `kernels` 0.19.1, so both released loader versions are tested separately. The kernels-community VOUCHED precedent applies to admission into that community monorepo; it is not a condition for this standalone source repository. The measured README results come only from the three named reports in its benchmark tables.
