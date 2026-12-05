# Affon CI and releases

The [Affon Buildkite pipeline](https://buildkite.com/neucine/affon-ci) runs a short
Mac check for ordinary branch and pull request commits. Release builds produce
one archive each for macOS arm64, Linux x64, and Windows x64. The macOS binary
contains CPU and Metal providers. Linux and Windows each contain CPU and CUDA
providers. CUDA libraries are loaded at runtime, so CPU Sessions work without
an NVIDIA installation. The CPU isolation profile is only a test build and is
never uploaded as a release asset.

Each job builds from its own manifest on its own host:

| Host | Manifest | Providers |
| --- | --- | --- |
| macOS arm64 | `cyna.macos.toml` | CPU, Metal |
| Linux x64 | `cyna.linux.toml` | CPU, CUDA |
| Windows x64 | `cyna.windows.toml` | CPU, CUDA |

There is no cross-platform target in a platform manifest and no CPU-only or
accelerator-only user download.

The platform build and test helpers build only on their matching host.
`tools/release.sh` also rejects a release platform that differs from the
current host, so CI cannot accidentally publish a native binary under another
platform's name.

The release helper selects the matching platform manifest before building,
regardless of a developer's last local test profile. All three release jobs
must use a Cyna compiler with `SharedHandle` protocol support for
`@ownership.shared`, plus package-root imports such as `import tensor as t;`.

## Prepare a release

Create a branch named `release/vX.Y.Z`. Set the version in
`src/affon.cy` and
update the Unix installer and release notes for that version. Each push runs
the full checks on both release hosts. Fixes pushed to the branch start a new
candidate build.

Merge the release pull request into `master` after its candidate passes. The
resulting `master` build checks the merged commit again on both hosts. When both
archives pass checksum checks, approve **Approve Affon release** in that build.
The same build then tags the commit, uploads those verified archives to R2 and
GitHub, checks the remote Mac install, and updates affon.ai. Approval does not
rebuild the binaries.

A failed job can be retried on the same commit. A source fix needs a new commit
and a new build. The Windows installer remains pinned to the last Windows
release, v0.4.1.
