"""The real-data run (scripts/run_local_eicu.sh), tested on synthetic files in the eICU layout only."""
import os
import pathlib
import subprocess

import duckdb
import pandas as pd

from harmonifl import network, synth
from harmonifl.adapters import eicu

SCRIPT = pathlib.Path(__file__).resolve().parents[1] / "scripts" / "run_local_eicu.sh"


def test_the_listed_columns_are_all_the_real_path_needs(tables, tmp_path):
    for name, columns in eicu.COLUMNS.items():
        assert set(columns) <= set(tables[name].columns), name
    # Files with nothing but the listed columns still build every hospital, so the preflight misses none.
    synth.write_eicu_tables(tables, tmp_path / "full")
    synth.write_eicu_tables({name: tables[name][columns] for name, columns in eicu.COLUMNS.items()},
                            tmp_path / "bare")
    full = network.build_network_from_eicu(tmp_path / "full", tmp_path / "a", min_stays=1)
    bare = network.build_network_from_eicu(tmp_path / "bare", tmp_path / "b", min_stays=1)
    assert [i.hospital_id for i in bare] == [i.hospital_id for i in full]
    for a, b in zip(full, bare):
        for table in ("person", "visit_detail", "measurement", "death"):
            count = f"SELECT count(*) FROM {table}"
            assert duckdb.connect(b.db_path, read_only=True).execute(count).fetchone() == \
                duckdb.connect(a.db_path, read_only=True).execute(count).fetchone(), table


def test_preflight_names_missing_columns_never_values(tables, tmp_path):
    d = tmp_path / "eicu"
    synth.write_eicu_tables(tables, d)
    assert network.preflight_eicu(d, tmp_path / "out", 0, 0) == []
    tables["patient"].drop(columns=["age", "uniquepid"]).assign(ethnicity="SECRET-VALUE").to_csv(
        d / "patient.csv.gz", index=False)
    (d / "lab.csv.gz").write_bytes(b"labname,labresult\nSECRET-VALUE,1\n")  # not gzip
    problems = network.preflight_eicu(d, tmp_path / "out", 0, 0)
    assert problems == ["patient.csv.gz: missing columns uniquepid, age", "lab.csv.gz: cannot read its header line"]
    # Disk and memory: checked where the output will go, even before that folder exists.
    short = network.preflight_eicu(d, tmp_path / "not" / "yet", 1e9, 1e9)[2:]
    assert len(short) == 2 and "GiB free on the disk" in short[0] and "GiB of memory" in short[1]
    assert not any("SECRET" in p for p in problems + short)


def test_staging_spills_inside_the_output_folder(tables, tmp_path, monkeypatch):
    connections, connect = [], duckdb.connect

    def spy(*args, **kwargs):
        con = connect(*args, **kwargs)
        if not args:
            connections.append(con)
        return con

    monkeypatch.setattr(network.duckdb, "connect", spy)
    synth.write_eicu_tables(tables, tmp_path / "eicu")
    network.build_network_from_eicu(tmp_path / "eicu", tmp_path / "out" / "network", min_stays=1)
    (spill,), = connections[0].execute("SELECT current_setting('temp_directory')").fetchall()
    assert pathlib.Path(spill) == tmp_path / "out" / "network" / "staging" / "tmp"


def test_hourly_vital_medians_are_taken_per_hospital(tmp_path):
    """Staging copies vitalPeriodic's in-window rows unaggregated, so its memory doesn't grow with the table; each
    hospital's OMOP vitals are still the hourly medians of its own 5-minute rows."""
    t = synth.generate(synth.SynthConfig(regions={"Midwest": 2}, n_unknown_region=0, stays_per_hospital=(40, 60),
                                         vital_interval_min=5, seed=3))
    synth.write_eicu_tables(t, tmp_path / "eicu")
    infos = network.build_network_from_eicu(tmp_path / "eicu", tmp_path / "net", min_stays=1)
    vp = t["vitalPeriodic"]
    vp = vp[vp.observationoffset.between(-1440, 2880)].assign(observationoffset=lambda d: d.observationoffset // 60 * 60)
    staged = tmp_path / "net" / "staging" / "vitalPeriodic.parquet"
    assert duckdb.connect().execute(f"SELECT count(*) FROM '{staged}'").fetchone() == (len(vp),)
    hourly = vp.groupby(["patientunitstayid", "observationoffset"])[eicu.VITAL_PERIODIC].median().reset_index()
    expected = hourly.melt(id_vars=["patientunitstayid", "observationoffset"], var_name="col").dropna()
    assert expected.groupby(["patientunitstayid", "observationoffset"]).size().max() > 1  # several vitals an hour
    names = ", ".join(f"'{c}'" for c in eicu.VITAL_PERIODIC)
    got = pd.concat([duckdb.connect(i.db_path, read_only=True).execute(
        "SELECT m.visit_detail_id AS patientunitstayid, m.measurement_source_value AS col, m.value_as_number AS value, "
        "m.measurement_datetime - d.visit_detail_start_datetime AS since FROM measurement m JOIN visit_detail d "
        f"USING (visit_detail_id) WHERE m.measurement_source_value IN ({names})").df() for i in infos])
    got["observationoffset"] = (got.pop("since").dt.total_seconds() // 60).astype(int)
    key = ["patientunitstayid", "observationoffset", "col"]
    got, expected = (d.sort_values(key).reset_index(drop=True)[[*key, "value"]] for d in (got, expected))
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)


def _runner(tmp_path):
    """The real script with a stand-in `harmonifl` that records each call and fails the command in $FAIL."""
    data, bin_dir, calls = tmp_path / "eicu", tmp_path / "bin", tmp_path / "calls"
    data.mkdir()
    bin_dir.mkdir()
    for name in eicu.COLUMNS:
        (data / f"{name}.csv.gz").touch()
    stub = bin_dir / "harmonifl"
    stub.write_text(f"""#!/bin/sh
echo "$*" >> "{calls}"
if [ "$1" = "harmonize-eicu" ]; then mkdir -p "$5/network"; echo eicu > "$5/network/SOURCE"; echo "[]" > "$5/network/registry.json"; fi
if [ "$1" = "$FAIL" ]; then
  echo "Traceback (most recent call last):" >&2
  echo '  File "x.py", line 1, in <module>' >&2
  echo "duckdb.ConversionException: Conversion Error: CSV Error on Line: 7" >&2
  echo "Original Line: 141,SECRET-VALUE,57" >&2
  exit 1
fi
echo "$1 finished"
""")
    stub.chmod(0o755)

    def run(fail="", **env):
        calls.write_text("")
        done = subprocess.run(["bash", str(SCRIPT), str(data), str(tmp_path / "private")], text=True,
                              capture_output=True, env={**os.environ, "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
                                                        "FAIL": fail, **env})
        return done, [line.split()[0] for line in calls.read_text().splitlines()]
    return run


def test_run_local_eicu_keeps_error_messages_private(tmp_path):
    run = _runner(tmp_path)
    done, calls = run(fail="harmonize-eicu")
    assert done.returncode == 1 and calls == ["preflight-eicu", "crosssite-check", "harmonize-eicu"]
    log = tmp_path / "private" / "logs" / "2-harmonize.log"
    assert "Step 2-harmonize failed (duckdb.ConversionException)" in done.stderr and str(log) in done.stderr
    assert "SECRET" not in done.stdout + done.stderr and "SECRET-VALUE" in log.read_text()


def test_run_local_eicu_picks_up_where_it_stopped(tmp_path):
    run = _runner(tmp_path)
    private = tmp_path / "private"
    done, calls = run(fail="suite")
    assert done.returncode == 1 and calls == ["preflight-eicu", "crosssite-check", "harmonize-eicu", "calibration",
                                              "suite"]
    (private / "ledger.jsonl").write_text("{}\n")  # what an unfinished suite leaves behind
    done, calls = run()
    assert done.returncode == 0 and calls == ["suite", "share"]
    assert "crosssite-check finished" in done.stdout  # a skipped step still shows its result
    assert not (private / "ledger.jsonl").exists() and len(list((private / "logs").glob("ledger.unfinished.*"))) == 1
    assert run()[1] == []  # everything finished: nothing runs again
    # Another threshold reruns the preflight only; redoing step 2 redoes everything after it.
    assert run(MIN_MEMORY_GIB="8")[1] == ["preflight-eicu"]
    (private / "logs" / "2-harmonize.done").unlink()
    assert run(MIN_MEMORY_GIB="8")[1] == ["harmonize-eicu", "calibration", "suite", "share"]


def test_run_local_eicu_never_reports_a_synthetic_network_as_eicu(tmp_path):
    run = _runner(tmp_path)
    network = tmp_path / "private" / "network"
    assert run(fail="suite")[1][-1] == "suite"
    for change in (lambda: (network / "SOURCE").write_text("synthetic"), lambda: (network / "SOURCE").unlink()):
        change()
        done, calls = run()
        assert done.returncode == 1 and calls == [] and "No eICU network" in done.stderr
