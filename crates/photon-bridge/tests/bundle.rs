use std::fs;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use photon_core::burn_tensor::Device;
use photon_core::{Photon, PhotonConfig};

#[test]
fn loads_json_and_binary_bundles() {
    let bundle = Photon::new(PhotonConfig::tiny(), &Device::flex()).to_bundle();
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("photon-bridge-{stamp}"));
    fs::create_dir_all(&dir).unwrap();

    let json = dir.join("tiny.json");
    fs::write(&json, serde_json::to_vec(&bundle).unwrap()).unwrap();
    let binary = dir.join("tiny.photon");
    fs::write(&binary, bundle.to_bytes()).unwrap();

    for path in [&json, &binary] {
        let output = Command::new(env!("CARGO_BIN_EXE_photon-bridge"))
            .arg("--bundle")
            .arg(path)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains("forward: 4 prompt tokens"), "{stdout}");
    }

    fs::remove_dir_all(&dir).unwrap();
}
