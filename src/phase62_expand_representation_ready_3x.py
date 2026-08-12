from __future__ import annotations

import csv
import json
import time
import urllib.request
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from tqdm import tqdm

from phase60_expanded_real_dataset_qc_test import row_qc, write_csv


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase62_pubchem_representation_ready_3x"
CID_INDEX = ROOT / "phase59_pubchem_expanded_four_chirality" / "phase59_pubchem_cid_index.csv"
BASE_QC = ROOT / "phase60_expanded_real_dataset_qc_outputs" / "phase60_molecule_qc.csv"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov"
TARGETS = {"central": 351, "axial": 249, "planar": 285, "helical": 147}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get_json(url: str) -> dict:
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e
            time.sleep(2 + attempt * 3)
    raise last


def props_for_cid(cid: str) -> dict | None:
    props = "MolecularFormula,MolecularWeight,SMILES,ConnectivitySMILES,IUPACName,InChIKey"
    url = f"{PUBCHEM}/rest/pug/compound/cid/{cid}/property/{props}/JSON"
    data = get_json(url)
    rows = data.get("PropertyTable", {}).get("Properties", [])
    return rows[0] if rows else None


def candidate_row(idx: dict, props: dict) -> dict | None:
    smiles = props.get("SMILES") or props.get("ConnectivitySMILES") or ""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumHeavyAtoms() < 4 or mol.GetNumHeavyAtoms() > 80:
        return None
    if Descriptors.MolWt(mol) > 1200:
        return None
    return {
        "dataset": "phase62_pubchem_representation_ready_3x",
        "chirality_type": idx["chirality_type"],
        "source_query": idx["source_query"],
        "source_scaffold_smiles": idx["source_scaffold_smiles"],
        "pubchem_cid": idx["pubchem_cid"],
        "pubchem_url": idx["pubchem_url"],
        "molecular_formula": props.get("MolecularFormula", ""),
        "molecular_weight": props.get("MolecularWeight", ""),
        "canonical_smiles": props.get("ConnectivitySMILES", ""),
        "isomeric_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
        "iupac_name": props.get("IUPACName", ""),
        "inchikey": props.get("InChIKey", ""),
        "confidence_tier": "pubchem_scaffold_candidate_rdkit_3d_ready",
        "source": "PubChem PUG-REST CID index + property endpoint",
        "source_kind": "official_database_scaffold_candidate",
    }


def slim_ready(row: dict) -> dict:
    return {
        "chirality_type": row["chirality_type"],
        "source_query": row.get("source_query", ""),
        "pubchem_cid": row["pubchem_cid"],
        "pubchem_url": row.get("pubchem_url", f"{PUBCHEM}/compound/{row['pubchem_cid']}"),
        "isomeric_smiles": row["isomeric_smiles"],
        "inchikey": row.get("inchikey", ""),
        "rdkit_parse_ok": row.get("rdkit_parse_ok", True),
        "rdkit_3d_embed_ok": row.get("rdkit_3d_embed_ok", True),
        "heavy_atoms": row.get("heavy_atoms", ""),
        "mol_wt": row.get("mol_wt", ""),
        "ring_count": row.get("ring_count", ""),
        "assigned_central_centers": row.get("assigned_central_centers", ""),
        "all_rdkit_chiral_centers": row.get("all_rdkit_chiral_centers", ""),
        "stereo_bonds": row.get("stereo_bonds", ""),
        "signed_volume": row.get("signed_volume", ""),
        "mirror_signed_volume": row.get("mirror_signed_volume", ""),
        "signed_flip_ok": row.get("signed_flip_ok", True),
        "distance_mirror_delta": row.get("distance_mirror_delta", 0.0),
        "representation_ready": row.get("representation_ready", True),
        "source": row.get("source", "phase60_existing_ready"),
    }


def save_outputs(rows: list[dict], failures: list[dict]) -> None:
    OUT.mkdir(exist_ok=True)
    write_csv(OUT / "phase62_representation_ready_3x.csv", rows)
    for ctype in TARGETS:
        write_csv(OUT / f"{ctype}_representation_ready_3x.csv", [r for r in rows if r["chirality_type"] == ctype])
    write_csv(OUT / "phase62_failures.csv", failures or [{"chirality_type": "", "pubchem_cid": "", "error": ""}])
    summary = {
        "protocol": "phase62_expand_pubchem_representation_ready_to_3x",
        "source": "PubChem PUG-REST official database + RDKit 3D QC",
        "targets": TARGETS,
        "counts": {k: sum(r["chirality_type"] == k for r in rows) for k in TARGETS},
        "total": len(rows),
        "outputs": {"csv": str(OUT / "phase62_representation_ready_3x.csv")},
        "failures_n": len(failures),
    }
    (OUT / "phase62_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    OUT.mkdir(exist_ok=True)
    base = [slim_ready(r) for r in read_csv(BASE_QC) if str(r.get("representation_ready")).lower() == "true"]
    rows = list(base)
    seen = {(r["chirality_type"], r["pubchem_cid"]) for r in rows}
    failures: list[dict] = []
    index = read_csv(CID_INDEX)

    for ctype in TARGETS:
        candidates = [r for r in index if r["chirality_type"] == ctype and (ctype, r["pubchem_cid"]) not in seen]
        with tqdm(total=TARGETS[ctype], initial=sum(r["chirality_type"] == ctype for r in rows), desc=f"Phase62 {ctype}") as bar:
            for idx in candidates:
                if sum(r["chirality_type"] == ctype for r in rows) >= TARGETS[ctype]:
                    break
                try:
                    props = props_for_cid(idx["pubchem_cid"])
                    if not props:
                        continue
                    cand = candidate_row(idx, props)
                    if not cand:
                        continue
                    qc = row_qc(cand)
                    if qc.get("representation_ready") is True:
                        rows.append({**qc, "source": cand["source"]})
                        seen.add((ctype, idx["pubchem_cid"]))
                        bar.update(1)
                except Exception as e:
                    failures.append({"chirality_type": ctype, "pubchem_cid": idx["pubchem_cid"], "error": str(e)})
                if len(rows) % 50 == 0:
                    save_outputs(rows, failures)
                time.sleep(0.25)
    save_outputs(rows, failures)
    print((OUT / "phase62_summary.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
