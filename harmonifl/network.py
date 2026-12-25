"""Assemble a simulated hospital network: per-hospital source files -> per-hospital OMOP DB.

Each hospital directory holds only that hospital's rows. Hospitals in `fhir_regions` expose
FHIR R4 NDJSON instead of eICU tables (one of them also uses local lab codes), so the
federation is heterogeneous in *format* while ground truth is preserved.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import pathlib
import shutil
from dataclasses import asdict, dataclass

import duckdb
import pandas as pd

from . import synth
from .adapters import eicu, fhir
from .omop import create_node_db, insert, load_source_to_concept_map
from .vocab import Vocabulary


@dataclass
class NodeInfo:
    hospital_id: int
    region: str  # "Unassigned" when eICU has no region
    teaching: bool
    beds: str
    source_format: str  # "eicu" | "fhir"
    db_path: str


def build_network(tables: dict[str, pd.DataFrame], workdir: str | pathlib.Path,
                  fhir_regions: tuple[str, ...] = ("West",), vocab: Vocabulary | None = None) -> list[NodeInfo]:
    workdir = pathlib.Path(workdir)
    vocab = vocab or Vocabulary()
    stcm = load_source_to_concept_map(vocab)
    hospitals = tables["hospital"].set_index("hospitalid")
    infos, local_code_site_done = [], False
    for hid, node_tables in synth.split_by_hospital(tables).items():
        h = hospitals.loc[hid]
        region = h.region if isinstance(h.region, str) else "Unassigned"
        raw = workdir / f"h{hid:03d}" / "raw"
        if region in fhir_regions:
            fmt = "fhir"
            fhir.write_ndjson(fhir.render(node_tables, stcm, local_codes=not local_code_site_done, seed=hid), raw)
            local_code_site_done = True
            frames = fhir.to_omop(fhir.read_ndjson(raw), vocab, stcm, care_site_id=hid)
        else:
            fmt = "eicu"
            synth.write_eicu_tables(node_tables, raw)
            frames = eicu.to_omop(synth.read_eicu_tables(raw), vocab, stcm)
        db = workdir / f"h{hid:03d}" / "omop.duckdb"
        con = create_node_db(db, vocab, stcm)
        insert(con, frames)
        con.close()
        infos.append(NodeInfo(int(hid), region, bool(h.teachingstatus), str(h.numbedscategory), fmt, str(db)))
    (workdir / "registry.json").write_text(json.dumps([asdict(i) for i in infos], indent=1))
    (workdir / "SOURCE").write_text("synthetic")
    return infos


def load_registry(workdir: str | pathlib.Path) -> list[NodeInfo]:
    return [NodeInfo(**d) for d in json.loads((pathlib.Path(workdir) / "registry.json").read_text())]


def build_network_from_eicu(eicu_dir: str | pathlib.Path, workdir: str | pathlib.Path,
                            min_stays: int = 100, max_offset_min: int = 2880) -> list[NodeInfo]:
    """Real eICU-CRD (or the open demo) -> one OMOP DB per hospital. RUN THIS LOCALLY ONLY.

    The big tables are first staged to Parquet (first 48 h only, via DuckDB, streaming), then each
    hospital is converted separately so the whole database never sits in memory. Staged files are
    derived credentialed data: keep them out of git and away from any online service.
    """
    eicu_dir, workdir = pathlib.Path(eicu_dir), pathlib.Path(workdir)
    stage = workdir / "staging"
    stage.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute(f"SET temp_directory = '{stage / 'tmp'}'")  # spilled rows stay here, not in the current folder
    stcm_names = load_source_to_concept_map(Vocabulary())
    labs = ", ".join("'" + x.replace("'", "''") + "'" for x in
                     stcm_names[stcm_names.source_vocabulary_id == "EICU_LAB"].source_code)
    src = lambda name: f"read_csv('{eicu_dir / (name + '.csv.gz')}', header=true)"  # noqa: E731
    window = f"BETWEEN -1440 AND {max_offset_min}"
    hourly = ", ".join(f"median({c}) AS {c}" for c in eicu.VITAL_PERIODIC)
    queries = {
        "hospital": f"SELECT * FROM {src('hospital')}",
        "patient": f"SELECT * FROM {src('patient')}",
        # Only the study's lab panel is in scope; other lab names never enter the OMOP node.
        "lab": f"SELECT patientunitstayid, labresultoffset, labname, labresult, labmeasurenamesystem "
               f"FROM {src('lab')} WHERE labresultoffset {window} AND labname IN ({labs})",
        # eICU stores 5-minute vitals. Staging only labels each row with its hour, a streaming copy; the hourly
        # medians are taken per hospital below, because over the whole table they need memory in proportion to
        # it (docs/12, full-size rehearsal).
        "vitalPeriodic": f"SELECT patientunitstayid, (observationoffset // 60) * 60 AS observationoffset, "
                         f"{', '.join(eicu.VITAL_PERIODIC)} FROM {src('vitalPeriodic')} WHERE observationoffset {window}",
        "vitalAperiodic": f"SELECT patientunitstayid, observationoffset, "
                          f"{', '.join(eicu.VITAL_APERIODIC)} FROM {src('vitalAperiodic')} "
                          f"WHERE observationoffset {window}",
    }
    for name, sql in queries.items():
        con.execute(f"COPY ({sql}) TO '{stage / (name + '.parquet')}' (FORMAT parquet)")
    sizes = con.execute(f"SELECT hospitalid, count(*) FROM '{stage / 'patient.parquet'}' GROUP BY 1").fetchall()
    vocab = Vocabulary()
    stcm = load_source_to_concept_map(vocab)
    infos = []
    for hid, n in sorted(sizes):
        if n < min_stays:
            continue
        q = lambda sql: con.execute(sql).df()  # noqa: E731
        stays = f"(SELECT patientunitstayid FROM '{stage / 'patient.parquet'}' WHERE hospitalid = {hid})"
        tables = {"hospital": q(f"SELECT * FROM '{stage / 'hospital.parquet'}' WHERE hospitalid = {hid}"),
                  "patient": q(f"SELECT * FROM '{stage / 'patient.parquet'}' WHERE hospitalid = {hid}")}
        for name in ("lab", "vitalAperiodic"):
            tables[name] = q(f"SELECT * FROM '{stage / (name + '.parquet')}' WHERE patientunitstayid IN {stays}")
        tables["vitalPeriodic"] = q(f"SELECT patientunitstayid, observationoffset, {hourly} FROM "
                                    f"'{stage / 'vitalPeriodic.parquet'}' WHERE patientunitstayid IN {stays} GROUP BY 1, 2")
        for df in tables.values():
            df.columns = [c.lower() for c in df.columns]
        h = tables["hospital"].iloc[0]
        db = workdir / f"h{hid:03d}" / "omop.duckdb"
        node = create_node_db(db, vocab, stcm)
        insert(node, eicu.to_omop(tables, vocab, stcm))
        node.close()
        region = h.region if isinstance(h.region, str) and h.region else "Unassigned"
        infos.append(NodeInfo(int(hid), region, str(h.teachingstatus).lower() in ("true", "t", "1"),
                              str(h.numbedscategory), "eicu", str(db)))
    (workdir / "registry.json").write_text(json.dumps([asdict(i) for i in infos], indent=1))
    (workdir / "SOURCE").write_text("eicu")
    return infos


def preflight_eicu(eicu_dir: str | pathlib.Path, out: str | pathlib.Path, min_free_gib: float,
                   min_memory_gib: float) -> list[str]:
    """Problems that would stop `build_network_from_eicu` partway: a column it reads is missing, too little
    free disk where OUT goes, too little memory. Reads only each table's header line, and the messages
    name only expected columns and machine sizes, never a value from the files."""
    problems = []
    for name, columns in eicu.COLUMNS.items():
        path = pathlib.Path(eicu_dir) / f"{name}.csv.gz"
        try:
            with gzip.open(path, "rt", newline="") as f:
                header = {c.strip().lower() for c in next(csv.reader(f))}
        except (OSError, EOFError, StopIteration, UnicodeDecodeError, csv.Error):
            problems.append(f"{path.name}: cannot read its header line")
            continue
        missing = [c for c in columns if c not in header]
        if missing:
            problems.append(f"{path.name}: missing columns {', '.join(missing)}")
    disk = pathlib.Path(out).resolve()
    while not disk.exists():
        disk = disk.parent
    free = shutil.disk_usage(disk).free / 2**30
    if free < min_free_gib:
        problems.append(f"{free:.1f} GiB free on the disk that will hold {out}; asked for {min_free_gib:g} GiB")
    memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    if memory < min_memory_gib:
        problems.append(f"{memory:.1f} GiB of memory; asked for {min_memory_gib:g} GiB")
    return problems
