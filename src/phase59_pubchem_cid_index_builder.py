from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Draw


RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "phase59_pubchem_expanded_four_chirality"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov"

QUERIES = {
    "central": [
        ("lactic_acid_center", "C[C@H](O)C(=O)O"),
        ("alpha_amino_acid_center", "N[C@H](C)C(=O)O"),
        ("ibuprofen_center", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"),
        ("mandelic_acid_center", "O=C(O)[C@H](O)c1ccccc1"),
        ("chiral_alcohol_center", "C[C@H](O)c1ccccc1"),
    ],
    "axial": [
        ("binaphthyl", "c1ccc2ccccc2c1-c1c2ccccc2ccc1"),
        ("binol", "Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12"),
        ("dimethoxy_binaphthyl", "COc1ccc2ccccc2c1-c1c(OC)ccc2ccccc12"),
    ],
    "planar": [
        ("paracyclophane", "c1cc2ccc1CCc1ccc(cc1)CC2"),
        ("trans_cyclooctene", "C1=C/CCCCCC/1"),
        ("cyclooctene_ring", "C1=CCCCCCC1"),
    ],
    "helical": [
        ("six_helicene", "c1ccc2c(c1)ccc1ccc3ccc4ccccc4c3c12"),
        ("benzo_c_phenanthrene", "c1ccc2c(c1)ccc1ccccc12"),
        ("chrysene_like", "c1ccc2cc3ccccc3cc2c1"),
    ],
}

REPRESENTATIVES = {
    "central": [
        ("L-lactic acid", "C[C@@H](O)C(=O)O"),
        ("D-alanine", "C[C@@H](N)C(=O)O"),
        ("S-ibuprofen", "CC(C)Cc1ccc([C@H](C)C(=O)O)cc1"),
        ("S-mandelic acid", "O=C(O)[C@H](O)c1ccccc1"),
    ],
    "axial": [
        ("BINOL", "Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12"),
        ("2,2'-dimethoxy-binaphthyl", "COc1ccc2ccccc2c1-c1c(OC)ccc2ccccc12"),
        ("2,2'-binaphthalene", "c1ccc2ccccc2c1-c1c2ccccc2ccc1"),
        ("Gossypol", "CC1=CC2=C(C(=C(C(=C2C(C)C)O)O)C=O)C(=C1C3=C(C4=C(C=C3C)C(=C(C(=C4C=O)O)O)C(C)C)O)O"),
    ],
    "planar": [
        ("trans-cyclooctene", "C1=C/CCCCCC/1"),
        ("cis-cyclooctene", "C1=C\\CCCCCC/1"),
        ("[2.2]paracyclophane", "c1cc2ccc1CCc1ccc(cc1)CC2"),
        ("[2.2.2.2.2]paracyclophane", "C1CC2=CC=C(CCC3=CC=C(CCC4=CC=C(CCC5=CC=C(CCC6=CC=C1C=C6)C=C5)C=C4)C=C3)C=C2"),
    ],
    "helical": [
        ("[6]helicene", "c1ccc2c(c1)ccc1ccc3ccc4ccccc4c3c12"),
        ("benzo[c]phenanthrene", "c1ccc2c(c1)ccc1ccccc12"),
        ("chrysene", "c1ccc2cc3ccccc3cc2c1"),
        ("helicene-like PAH", "c1ccc2c(c1)ccc1c3ccccc3ccc21"),
    ],
}


def get_json(url: str) -> dict:
    last = None
    for attempt in range(5):
        try:
            with urllib.request.urlopen(url, timeout=90) as r:
                return json.loads(r.read().decode("utf-8"))
        except Exception as e:
            last = e
            time.sleep(2 + 2 * attempt)
    raise last


def cids_for(scaffold: str, max_records: int) -> list[int]:
    q = urllib.parse.quote(scaffold, safe="")
    url = f"{PUBCHEM}/rest/pug/compound/fastsubstructure/smiles/{q}/cids/JSON?MaxRecords={max_records}"
    data = get_json(url)
    return data.get("IdentifierList", {}).get("CID", [])


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(rows[0]) if rows else ["chirality_type", "source_query", "pubchem_cid"]
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def draw_reps(chirality_type: str) -> None:
    mols, legends = [], []
    for name, smiles in REPRESENTATIVES[chirality_type]:
        mol = Chem.MolFromSmiles(smiles)
        if mol:
            mols.append(mol)
            legends.append(name)
    Draw.MolsToGridImage(mols, molsPerRow=2, subImgSize=(360, 260), legends=legends).save(
        OUT / f"{chirality_type}_representatives.png"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-records", type=int, default=1000)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    rows, failures, seen = [], [], set()
    for chirality_type, queries in QUERIES.items():
        for query_name, scaffold in queries:
            try:
                cids = cids_for(scaffold, args.max_records)
                for cid in cids:
                    key = (chirality_type, cid)
                    if key in seen:
                        continue
                    seen.add(key)
                    rows.append(
                        {
                            "dataset": "phase59_pubchem_cid_index_four_chirality",
                            "chirality_type": chirality_type,
                            "source_query": query_name,
                            "source_scaffold_smiles": scaffold,
                            "pubchem_cid": cid,
                            "pubchem_url": f"{PUBCHEM}/compound/{cid}",
                            "source": "PubChem PUG-REST fastsubstructure CID endpoint",
                            "source_kind": "official_database_scaffold_cid_index",
                            "confidence_tier": "cid_index_requires_property_completion",
                        }
                    )
            except Exception as e:
                failures.append({"chirality_type": chirality_type, "source_query": query_name, "error": str(e)})
            time.sleep(0.8)

    write_csv(OUT / "phase59_pubchem_cid_index.csv", rows)
    for chirality_type in QUERIES:
        class_rows = [r for r in rows if r["chirality_type"] == chirality_type]
        write_csv(OUT / f"{chirality_type}_cid_index.csv", class_rows)
        draw_reps(chirality_type)

    summary = {
        "protocol": "phase59_pubchem_fastsubstructure_cid_index",
        "source": "PubChem PUG-REST official database",
        "counts": {k: sum(r["chirality_type"] == k for r in rows) for k in QUERIES},
        "total": len(rows),
        "note": "CID index is the scalable official-source layer. Run property completion later for SMILES/representation-ready rows.",
        "outputs": {"cid_index_csv": str(OUT / "phase59_pubchem_cid_index.csv")},
        "failures": failures,
    }
    (OUT / "phase59_cid_index_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
