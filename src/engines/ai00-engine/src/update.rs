//! Ai00-X modification: upstream RustingStrata's self-updater (GitHub release check and binary swap) is disabled.
//! `ai00-engine` ships and updates together with the Ai00-X desktop client, so it must never replace itself with an
//! upstream binary or call GitHub at startup.

use anyhow::bail;

/// Upstream printed a "newer release is out" line from a background GitHub request; removed for Ai00-X.
pub fn notice() {}

/// Self-update is disabled: the engine is versioned and updated with the Ai00-X client.
pub fn run(_check: bool) -> anyhow::Result<()> {
    bail!("ai00-engine is updated together with the Ai00-X desktop client")
}
