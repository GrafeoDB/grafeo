//! Writes `0.6.3/encrypted.grafeo` and its sidecar WAL: an encrypted file with eager-open chunks
//! (#713). A wheel has no encryption, so a program on the released crate writes it. As the
//! `main.rs` of a new package elsewhere, run from the repository root:
//!
//! ```toml
//! [dependencies]
//! grafeo-common = { version = "=0.6.3", features = ["encryption"] }
//! grafeo-engine = { version = "=0.6.3", features = ["encryption"] }
//! ```
//!
//! The file holds 40 people, and its WAL the 2 a session wrote that ended without a close.
//! Regenerate it only to add content: `tests/lazy_open.rs` describes what it holds.

use std::path::Path;
use std::sync::Arc;

use grafeo_common::encryption::KeyChain;
use grafeo_engine::config::EncryptionConfig;
use grafeo_engine::{Config, GrafeoDB};

fn open() -> GrafeoDB {
    let path = Path::new("crates/grafeo-engine/tests/fixtures/released/0.6.3/encrypted.grafeo");
    let key = Arc::new(KeyChain::new([0x63; 32]));
    let config = Config::persistent(path).with_encryption(EncryptionConfig::new(key));
    GrafeoDB::with_config(config).unwrap()
}

fn main() {
    let db = open();
    assert_eq!(
        db.node_count().unwrap(),
        0,
        "remove the file to write it again"
    );
    db.execute(
        "UNWIND range(1, 40) AS i INSERT (:Person {name: 'person ' || CAST(i AS STRING), commits: i})",
    )
    .unwrap();
    db.close().unwrap();
    let db = open();
    for name in ["Dinesh", "Gilfoyle"] {
        db.execute(&format!("INSERT (:Person {{name: '{name}'}})"))
            .unwrap();
    }
    // The writes stay in the WAL: no close, no checkpoint.
    std::process::exit(0);
}
