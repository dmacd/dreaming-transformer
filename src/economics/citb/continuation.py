"""Registration and optimizer selection for the follow-up to the completed 19-task pilot."""

from pathlib import Path

from .files import CONFIG, ROOT, digest, read, save


def protocol():
    return read(Path(__file__).with_name("continuation.json"))


def register():
    spec = protocol()
    bank_hash = read(ROOT / "data-manifest.json")["bank_hash"]
    original = read(ROOT / "pilot-complete.json")
    if spec["bank_hash"] != bank_hash or spec["pilot_signature"] != digest([CONFIG, bank_hash]):
        raise ValueError("The follow-up requires the registered pilot settings and splits")
    if original["signature"] != spec["pilot_signature"] or original["horizons"] != [19]:
        raise ValueError("Unexpected source campaign")
    if spec["long_policies"] != CONFIG["policies"] or spec["long_milestones"] != CONFIG["milestones"]:
        raise ValueError("Long-stream settings differ from registration")
    path = ROOT / "continuation-registration.json"
    if path.exists() and read(path) != spec:
        raise ValueError("An incompatible follow-up already occupies this results directory")
    if not path.exists():
        save(path, spec)


def registration():
    registered = read(ROOT / "continuation-registration.json")
    if registered != protocol():
        raise ValueError("The recorded follow-up protocol differs from the source registration")
    return registered


def candidate_folder(order, dose):
    return ROOT / "momentum-control" / str(order) / dose


def selected_setting():
    record = read(ROOT / "optimizer-selection.json")
    expected = "reset" if record["primary"]["delta"]["low"] > 0 else "original"
    if record["registration"] != digest(registration()) or record["selected"] != expected:
        raise ValueError("Optimizer selection does not match the signed follow-up registration")
    return expected
