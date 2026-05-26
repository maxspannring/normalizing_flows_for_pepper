import json
import math
import shlex
import subprocess
from pathlib import Path

import h5py


INPUT_DIR = Path("/home/dwang/z4j_evaluation/intermediate_hdf5")
INI_DIR = Path("/home/dwang/z4j_evaluation/replay_ini")
OUTPUT_DIR = Path("/home/dwang/z4j_evaluation/replayed_hdf5")

PROCESS_MAPPING_JSON = Path("/home/dwang/z4j_evaluation/process_name_to_pepper_process.json")
MANIFEST_PATH = OUTPUT_DIR / "replay_manifest.json"

INPUT_PATTERN = "accepted_random_numbers_NF_*.hdf5"
EXPECTED_N_FILES = 134
MAX_BATCH_SIZE = 131072

PEPPER_EXE = "pepper"
RUN_CWD = Path("/home/dwang/z4j_evaluation")
OVERWRITE = False


def as_python_str(x):
    if isinstance(x, bytes):
        return x.decode()
    return str(x)


def load_process_mapping(path=PROCESS_MAPPING_JSON):
    with open(path, "r") as f:
        mapping = json.load(f)

    print(f"[INFO] loaded process mapping from {path}")
    print(f"[INFO] mapping entries = {len(mapping)}")

    return mapping


def process_mapping_keys_from_hdf5_path(path):
    stem = path.stem
    keys = [stem]

    marker = "2_6__"
    idx = stem.find(marker)
    if idx >= 0:
        keys.append(stem[idx:])

    return keys


def resolve_pepper_process(input_path, mapping):
    for key in process_mapping_keys_from_hdf5_path(input_path):
        if key in mapping:
            return mapping[key], key

    raise KeyError(
        f"No process mapping found for {input_path.name}. "
        f"Tried keys: {process_mapping_keys_from_hdf5_path(input_path)}"
    )


def event_count_from_input_hdf5(path):
    with h5py.File(path, "r") as f:
        return int(f["randomNumbers"].shape[0])


def replay_batch_settings(n_events):
    if n_events < 1:
        raise ValueError(f"Cannot replay zero events")

    if n_events <= MAX_BATCH_SIZE:
        return 1, n_events

    return math.ceil(n_events / MAX_BATCH_SIZE), MAX_BATCH_SIZE


def make_ini_text(process, n_batches, batch_size, input_path, output_path):
    return f"""[main]
process = {process}
n_batches = {n_batches}
mu2 = H_Tp^2/2
helicity_integrator = false
collision_energy = 13000

[cuts]
jets.pt_min = 20
jets.y_max  = 5
jets.dr_min = 0.4
ll.m_min    = 66.0
ll.m_max    = 116.0

[main.cpu]
batch_size = 0

[main.gpu]
batch_size = {batch_size}

[events]
input_path = {input_path}
output_path = {output_path}
unweighting_disabled = true
output_disabled = false
zero_weight_output_disabled = true
particles_output_enabled = true
leading_colour_flow_output_enabled = true
random_numbers_output_enabled = false

[phase_space]
integrator = chili(basic)
use_cached_results = true
write_cached_results = false
cache_path = /home/dwang/z4j_evaluation/pepper_cache
"""


def infer_output_event_count(path):
    with h5py.File(path, "r") as f:
        if "weights" in f:
            return int(f["weights"].shape[0])
        if "randomNumbers" in f:
            return int(f["randomNumbers"].shape[0])

    raise KeyError(f"Cannot infer event count from output file: {path}")


def run_one_replay(i, n_total, input_path, mapping):
    process, mapping_key = resolve_pepper_process(input_path, mapping)
    n_events = event_count_from_input_hdf5(input_path)
    n_batches, batch_size = replay_batch_settings(n_events)

    stem = input_path.stem
    ini_path = INI_DIR / f"replay_{stem}.ini"
    output_path = OUTPUT_DIR / f"pepper_events_{stem}.hdf5"

    print("\n" + "=" * 80)
    print(f"[{i:03d}/{n_total:03d}] input       = {input_path}")
    print(f"[{i:03d}/{n_total:03d}] process     = {process}")
    print(f"[{i:03d}/{n_total:03d}] mapping key = {mapping_key}")
    print(f"[{i:03d}/{n_total:03d}] events      = {n_events}")
    print(f"[{i:03d}/{n_total:03d}] n_batches   = {n_batches}")
    print(f"[{i:03d}/{n_total:03d}] batch_size  = {batch_size}")
    print("=" * 80)

    if output_path.exists() and not OVERWRITE:
        n_existing = infer_output_event_count(output_path)
        print(f"[SKIP] output already exists with {n_existing} events: {output_path}")

        return {
            "input_path": str(input_path),
            "ini_path": str(ini_path),
            "output_path": str(output_path),
            "process": process,
            "mapping_key": mapping_key,
            "n_input_events": n_events,
            "n_output_events": n_existing,
            "n_batches": n_batches,
            "batch_size": batch_size,
            "status": "skipped_exists",
        }

    if output_path.exists() and OVERWRITE:
        output_path.unlink()

    ini_text = make_ini_text(
        process=process,
        n_batches=n_batches,
        batch_size=batch_size,
        input_path=input_path,
        output_path=output_path,
    )
    ini_path.write_text(ini_text)

    cmd = [PEPPER_EXE, str(ini_path)]
    print(f"[RUN] {shlex.join(cmd)}")

    subprocess.run(cmd, cwd=RUN_CWD, check=True)

    if not output_path.exists():
        raise RuntimeError(f"Pepper finished but output was not created: {output_path}")

    n_output = infer_output_event_count(output_path)

    if n_output != n_events:
        raise RuntimeError(
            f"Output event count mismatch for {input_path.name}: "
            f"input={n_events}, output={n_output}, "
            f"n_batches={n_batches}, batch_size={batch_size}"
        )

    print(f"[DONE] wrote {n_output} events to {output_path}")

    return {
        "input_path": str(input_path),
        "ini_path": str(ini_path),
        "output_path": str(output_path),
        "process": process,
        "mapping_key": mapping_key,
        "n_input_events": n_events,
        "n_output_events": n_output,
        "n_batches": n_batches,
        "batch_size": batch_size,
        "status": "done",
    }


def replay_all_processes():
    INI_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    mapping = load_process_mapping()
    paths = sorted(INPUT_DIR.glob(INPUT_PATTERN))

    if len(paths) != EXPECTED_N_FILES:
        raise RuntimeError(
            f"Expected {EXPECTED_N_FILES} input HDF5 files in {INPUT_DIR}, "
            f"but found {len(paths)}"
        )

    manifest = []

    for i, input_path in enumerate(paths, start=1):
        result = run_one_replay(i, len(paths), input_path, mapping)
        manifest.append(result)

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)

    total_input = sum(row["n_input_events"] for row in manifest)
    total_output = sum(row["n_output_events"] for row in manifest)

    print("\n" + "=" * 80)
    print(f"[DONE] replayed files = {len(manifest)}")
    print(f"[DONE] total input events  = {total_input}")
    print(f"[DONE] total output events = {total_output}")
    print(f"[DONE] manifest = {MANIFEST_PATH}")
    print("=" * 80)

    return manifest


replay_manifest = replay_all_processes()
