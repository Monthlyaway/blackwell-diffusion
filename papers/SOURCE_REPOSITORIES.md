# Fixed third-party source snapshots

The four repositories below are preserved as ordinary source files at their reviewed upstream revisions. Original nested Git metadata was moved intact to the locally retained, ignored `artifacts/archive/20261206-paused/nested-git/` directory. No upstream source files, licenses, or local review metadata were removed.

`SOURCE_REPOSITORIES.json` records each remote, commit, tree, original working-tree status, original tracked-file list and SHA256 checksums. The list checksum is computed over the exact NUL-terminated output of `git ls-files -z`. Per-file checksums cover file bytes; symbolic-link entries, if any, cover the link target bytes.

| Snapshot | Upstream commit | Files |
|---|---|---:|
| `papers/followup_20261206/jdus/repository` | `eb9a6d4e0b4221a7ad1e4d7f3cbbc267b6cfd0c3` | 44 |
| `papers/followup_20261206/asymmetric/qronos_repository` | `fa88103f1f2b7d04aac3eedc66a274dcfda1c1fa` | 704 |
| `papers/followup_20261206/asymmetric/gptaq_repository` | `d6bd2e41e9abc8f22a76d6ea789c450b6c143ced` | 62 |
| `papers/followup_20261206/loraq/tensorcast` | `46ded7295fba6e638e9b55ac93f2bdf016d7f6df` | 42 |

The TensorCast snapshot also retains the previously untracked `review_metadata.json`, which records additional inspected branch revisions. The other three upstream working trees were clean before archival.

Parent ignore rules match the following upstream-tracked files; these are part of the fixed snapshots and require explicit staging:

- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/LICENSE.txt`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/css/all.min.css`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/js/all.min.js`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/js/all.min.js.LICENSE.txt`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/webfonts/fa-brands-400.ttf`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/webfonts/fa-brands-400.woff2`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/webfonts/fa-regular-400.ttf`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/webfonts/fa-regular-400.woff2`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/webfonts/fa-solid-900.ttf`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/webfonts/fa-solid-900.woff2`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/webfonts/fa-v4compatibility.ttf`
- `papers/followup_20261206/asymmetric/qronos_repository/docs/_static/vendor/fontawesome/6.1.2/webfonts/fa-v4compatibility.woff2`
- `papers/followup_20261206/asymmetric/qronos_repository/src/brevitas/graph/hadamard_tensors.pt`

These snapshots record the source versions inspected during this study; they do not imply that all upstream programs were executed or validated.
