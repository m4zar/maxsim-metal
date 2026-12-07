# Releasing

The source repository is canonical. The Hugging Face kernel repository distributes the compiled bundle. Releases are tag-triggered and target Hub branch `v1`; the existing `v0` branch is not a release target.

## One-time GitHub setup

1. Create the public, empty repository `m4zar/maxsim-metal`. Push the reviewed `main` branch only. This source checkout has the complete history and the existing Hub ref `origin/v0`.
2. Add a ruleset for `main` that requires pull request review and blocks force pushes and deletion. Add a tag ruleset for `v*` that blocks updates and deletion. Do not create a GitHub `v1` tag until the release has passed a manual validation run.
3. Create the `hub-release` environment. Require a reviewer, disable administrator bypass, and restrict deployments to the `v1` tag.
4. Add `HF_TOKEN` only as a secret in `hub-release`, scoped to write access for `kernels/m4zar/maxsim-metal`. Do not add a repository or organization secret with this name.
5. Leave the repository variable `HUB_SYNC_ENABLED` unset or set to `false` until the first release is approved. Configure a self-hosted macOS 26 Apple Silicon runner with working MPS, Nix, Xcode Metal Toolchain, and Python 3.12. Its labels must include `self-hosted`, `macos`, and `arm64`.

## Preflight and release

1. From the Actions page, run **Validate and sync kernel** with `workflow_dispatch` against the reviewed `main` commit. The validation job builds and hashes the candidate, archives that exact source commit into a clean temporary tree, and places the candidate bundle in that tree. In fresh environments with `kernels` 0.18.3 and 0.19.1, it installs Transformers from immutable source archives at commits `6280bfe74f4809302af80c39a435a07e9204f344` and `d4b94d3f58c736a673ece14a6b2df8d8f93f136d`, respectively. These pins activate the Sentence Transformers integration for each loader version. It confirms the local loader resolves `MaxSim` from the candidate bundle, checks that copy against the original candidate hash, runs the full suite against that tree, and verifies the bundle SHA-256 is unchanged afterward. The expected result is 119 passed, zero failures, errors, or skips for each version. This job does not access the Hub write secret or upload anything.
2. Review the successful run and confirm the published `v0` ref is unchanged. Confirm the bundle contains `CARD.md`; the builder writes that card as `README.md` on both Hub `main` and `v1`.
3. Set `HUB_SYNC_ENABLED` to `true`, create the annotated Git tag `v1` at the reviewed commit, and push that tag to GitHub. The environment reviewer must approve the deployment.
4. The workflow builds and tests before the separate publish job can access `HF_TOKEN`. It transfers the candidate as a short-lived workflow artifact. Before the upload step can use the secret, the publish job hashes the restored artifact and compares it with the candidate hash carried from validation. The publish job refuses to run if Hub `v1` already exists, uploads the verified `build/` bundle explicitly to Hub `v1`, then checks that Hub `v0` still points to its pre-release commit.
5. Review the Actions log and both Hub refs. If a tag run fails after upload, stop and investigate before retrying. The existing tag and Hub `v1` must not be overwritten.

The workflow accepts only a push of the Git tag `v1` and a manual dispatch. It has no pull request, fork, or branch-push trigger. A manual dispatch performs validation only, even when `HUB_SYNC_ENABLED` is `true`.

## Deferred Hub items (publication window)

Two findings were resolved during the publication window on 2026-12-07, not in this source checkout.

### Hub `main` carries the built bundle

- **Done 2026-12-07.** Hub `main` was replaced with an exact copy of the published `v0` tree (commit `bd6e1ae`), so `main` contains `build/` and the card. `v0` was left unchanged. The GitHub repository is the source home.
- **Why.** Every `kernels-community` repo keeps `build/` in `main` and in all `v<N>` refs. The `kernels` loader needs an explicit `version` or `revision`, and `revision="main"` now resolves to a loadable bundle.
- **Verify.** `get_kernel("m4zar/maxsim-metal", revision="main", trust_remote_code=True)` and `version=0` both load `MaxSim`; the recursive tree of `main` matches `v0` file by file.
- **Later releases.** After a new `v<N>` is verified, copy its tree to Hub `main` the same way.

### `hub-release` environment approval

- **What.** Create the `hub-release` environment, require a reviewer, disable administrator bypass, and restrict deployments to the `v1` tag (see One-time GitHub setup, step 3). The environment reviewer approves the deploy job that writes to Hub `v1`.
- **Why.** The approval state lives in GitHub repository settings and cannot be verified from the source checkout; it is only observable during the window.
- **Verify.** In repository Settings > Environments, confirm `hub-release` exists, has required reviewers, no administrator bypass, and deployments restricted to the `v1` tag.

## Reused release evidence

The release gates follow the repository dossier and PR process notes for checking real hardware and running the documented suite in a clean environment. The prior published-suite incident showed that a passing build did not guarantee loading under `kernels` 0.19.1, so both released loader versions are tested separately. The kernels-community VOUCHED precedent applies to admission into that community monorepo; it is not a condition for this standalone source repository. The measured README results come from the benchmark scripts in `benchmarks/`.

## Environment check (2026-12-07)

Read back with `gh api repos/m4zar/maxsim-metal/environments/hub-release` and its deployment policies:

- required reviewer: m4zar
- admin bypass: off
- deployments allowed only from the tag `v1`
- `HF_TOKEN` and `HUB_SYNC_ENABLED` are not set yet
