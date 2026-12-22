# NOTICE — Ai00-X Engine

`ai00-engine` (crate `ai00_engine`) is a modified derivative of **RustingStrata v1.8.8** by
**Vasyl Trefilov** (https://github.com/RustingStudio/RustingStrata).

> Uses RustingStrata by Vasyl Trefilov.

It is distributed under the **RustingStrata License 1.0** — see [LICENSE.md](LICENSE.md).
The original copyright notice and license are kept verbatim.

## Modifications made by the Ai00-X project

1. Renamed the crate/binary to `ai00_engine` / `ai00-engine` and vendored the source into the
   Ai00-X client workspace (`client/src/engines/ai00-engine`) as a standalone Cargo workspace.
2. Runtime data/cache directories renamed to `ai00_engine` so they do not collide with an
   installed upstream RustingStrata.
3. Disabled the upstream self-updater: `update::notice()` no longer contacts GitHub at startup and
   `update` refuses to replace the binary (`src/update.rs`). `ai00-engine` is shipped and updated
   with the Ai00-X desktop client.
4. Ai00-X specific engine work (model families, server endpoints, integration hooks) is added in
   subsequent commits and documented in the workspace `参考/` records.
