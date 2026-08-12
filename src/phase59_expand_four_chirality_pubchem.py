from __future__ import annotations

import csv
import argparse
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Draw


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase59_pubchem_expanded_four_chirality"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov"

# ponytail: scaffold-based PubChem expansion; replace with downloaded SDF/SI tables
# if reviewer-grade labels for every noncentral enantiomer become necessary.
QUERIES = {
    "central": [
        ("lactic_acid_center", "C[C@H](O)C(=O)O"),
        ("alpha_amino_acid_center", "N[C@H](C)C(=O)O"),
        ("ibuprofen_center", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"),
        ("mandelic_acid_center", "O=C(O)[C@H](O)c1ccccc1"),
    ],
    "axial": [
        ("binaphthyl", "c1ccc2ccccc2c1-c1c2ccccc2ccc1"),
        ("binol", "Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12"),
        ("dimethoxy_binaphthyl", "COc1ccc2ccccc2c1-c1c(OC)ccc2ccccc12"),
        ("gossypol_like", "Oc1c(C=O)c(O)c(C)c2c1cccc2-c1c(O)c(C=O)c(O)c(C)c2ccccc12"),
    ],
    "planar": [
        ("paracyclophane", "c1cc2ccc1CCc1ccc(cc1)CC2"),
        ("substituted_paracyclophane", "c1cc2ccc(CC2)c1"),
        ("trans_cyclooctene", "C1=C/CCCCCC/1"),
        ("cyclooctene_ring", "C1=CCCCCCC1"),
    ],
    "helical": [
        ("five_six_helicene_core", "c1ccc2c(c1)ccc1ccc3ccccc3c12"),
        ("six_helicene", "c1ccc2c(c1)ccc1ccc3ccc4ccccc4c3c12"),
        ("benzo_c_phenanthrene", "c1ccc2c(c1)ccc1ccccc12"),
        ("chrysene_like", "c1ccc2cc3ccccc3cc2c1"),
    ],
}


def get_json(url: str) -> dict:
    last_error = None
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last_error = e
            time.sleep(2 + attempt * 3)
    raise last_error


def fastsubstructure_cids(smiles: str, max_records: int) -> list[int]:
    q = urllib.parse.quote(smiles, safe="")
    url = f"{PUBCHEM}/rest/pug/compound/fastsubstructure/smiles/{q}/cids/JSON?MaxRecords={max_records}"
    data = get_json(url)
    return data.get("IdentifierList", {}).get("CID", [])


def props_for_cids(cids: list[int]) -> list[dict]:
    if not cids:
        return []
    props = "MolecularFormula,MolecularWeight,SMILES,ConnectivitySMILES,IUPACName,InChIKey"
    url = f"{PUBCHEM}/rest/pug/compound/cid/{','.join(map(str, cids))}/property/{props}/JSON"
    try:
        data = get_json(url)
        return data.get("PropertyTable", {}).get("Properties", [])
    except Exception:
        if len(cids) == 1:
            raise
        rows = []
        for cid in cids:
            try:
                rows.extend(props_for_cids([cid]))
            except Exception:
                pass
            time.sleep(0.4)
        return rows


def chiral_centers(mol: Chem.Mol) -> list[tuple[int, str]]:
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    return Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)


def embed_ok(mol: Chem.Mol) -> bool:
    if mol is None or mol.GetNumAtoms() == 0:
        return False
    m = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20260812
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    return AllChem.EmbedMolecule(m, params) == 0


def confidence(chirality_type: str, query_name: str, mol: Chem.Mol, smiles: str) -> str:
    centers = chiral_centers(mol)
    assigned_centers = [c for c in centers if c[1] != "?"]
    if chirality_type == "central":
        return "high_official_smiles_with_assigned_rdkit_center" if assigned_centers else "low_no_assigned_center"
    if chirality_type == "axial" and ("binaphthyl" in query_name or "binol" in query_name):
        return "medium_pubchem_scaffold_axial_candidate"
    if chirality_type == "planar" and ("paracyclophane" in query_name or "cyclooctene" in query_name):
        return "medium_pubchem_scaffold_planar_candidate"
    if chirality_type == "helical" and ("helicene" in query_name or "phenanthrene" in query_name or "chrysene" in query_name):
        return "medium_pubchem_scaffold_helical_candidate"
    return "low_scaffold_candidate"


def collect(max_per_query: int = 200, prop_batch: int = 10, do_embed: bool = False) -> tuple[list[dict], list[dict]]:
    rows, failures, seen = [], [], set()
    for chirality_type, queries in QUERIES.items():
        for query_name, scaffold in queries:
            try:
                cids = fastsubstructure_cids(scaffold, max_per_query)
            except Exception as e:
                failures.append({"chirality_type": chirality_type, "query_name": query_name, "stage": "cids", "error": str(e)})
                continue

            for i in range(0, len(cids), prop_batch):
                try:
                    props_batch = props_for_cids(cids[i : i + prop_batch])
                except Exception as e:
                    failures.append({"chirality_type": chirality_type, "query_name": query_name, "stage": "props", "error": str(e)})
                    continue
                for p in props_batch:
                    smiles = p.get("IsomericSMILES") or p.get("CanonicalSMILES") or p.get("SMILES") or p.get("ConnectivitySMILES") or ""
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is None or mol.GetNumAtoms() == 0:
                        continue
                    can_iso = Chem.MolToSmiles(mol, isomericSmiles=True)
                    key = (chirality_type, p.get("CID"), can_iso)
                    if key in seen:
                        continue
                    seen.add(key)
                    tier = confidence(chirality_type, query_name, mol, can_iso)
                    if tier.startswith("low"):
                        continue
                    rows.append(
                        {
                            "dataset": "phase59_pubchem_expanded_four_chirality",
                            "chirality_type": chirality_type,
                            "source_query": query_name,
                            "source_scaffold_smiles": scaffold,
                            "pubchem_cid": p.get("CID", ""),
                            "pubchem_url": f"{PUBCHEM}/compound/{p.get('CID', '')}",
                            "molecular_formula": p.get("MolecularFormula", ""),
                            "molecular_weight": p.get("MolecularWeight", ""),
                            "canonical_smiles": p.get("CanonicalSMILES", p.get("ConnectivitySMILES", "")),
                            "isomeric_smiles": can_iso,
                            "iupac_name": p.get("IUPACName", ""),
                            "inchikey": p.get("InChIKey", ""),
                            "rdkit_chiral_centers": chiral_centers(mol),
                            "rdkit_3d_embed_ok": embed_ok(mol) if do_embed else "",
                            "confidence_tier": tier,
                            "source": "PubChem PUG-REST fastsubstructure + property endpoint",
                            "source_kind": "official_database_scaffold_candidate",
                        }
                    )
                time.sleep(0.5)
            time.sleep(1.0)
    return rows, failures


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def draw_grid(chirality_type: str, rows: list[dict]) -> None:
    mols, legends = [], []
    for row in rows[:12]:
        mol = Chem.MolFromSmiles(row["isomeric_smiles"])
        if mol is None:
            continue
        mols.append(mol)
        legends.append(f"{row['source_query']}\nCID {row['pubchem_cid']}")
    if mols:
        Draw.MolsToGridImage(mols, molsPerRow=4, subImgSize=(300, 220), legends=legends).save(
            OUT / f"{chirality_type}_representatives.png"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-per-query", type=int, default=200)
    parser.add_argument("--prop-batch", type=int, default=10)
    parser.add_argument("--embed-check", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    rows, failures = collect(max_per_query=args.max_per_query, prop_batch=args.prop_batch, do_embed=args.embed_check)
    rows.sort(key=lambda r: (r["chirality_type"], r["source_query"], int(r["pubchem_cid"] or 0)))

    write_csv(OUT / "phase59_pubchem_expanded_four_chirality.csv", rows)
    write_jsonl(OUT / "phase59_pubchem_expanded_four_chirality.jsonl", rows)
    write_csv(OUT / "phase59_fetch_failures.csv", failures or [{"chirality_type": "", "query_name": "", "stage": "", "error": ""}])

    counts = {}
    for chirality_type in QUERIES:
        class_rows = [r for r in rows if r["chirality_type"] == chirality_type]
        counts[chirality_type] = len(class_rows)
        write_csv(OUT / f"{chirality_type}_dataset.csv", class_rows)
        write_jsonl(OUT / f"{chirality_type}_dataset.jsonl", class_rows)
        draw_grid(chirality_type, class_rows)

    summary = {
        "protocol": "phase59_pubchem_official_scaffold_expansion",
        "source": "PubChem PUG-REST official database",
        "counts": counts,
        "total": len(rows),
        "confidence_note": "central rows require assigned RDKit central stereocenters; axial/planar/helical rows are PubChem scaffold candidates and should be filtered/curated before label-level claims.",
        "outputs": {
            "csv": str(OUT / "phase59_pubchem_expanded_four_chirality.csv"),
            "jsonl": str(OUT / "phase59_pubchem_expanded_four_chirality.jsonl"),
        },
        "failures": failures,
    }
    (OUT / "phase59_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
