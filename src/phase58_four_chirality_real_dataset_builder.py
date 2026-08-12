from __future__ import annotations

import csv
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
OUT = ROOT / "phase58_four_chirality_real_datasets"
PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov"


SEEDS = {
    "central": [
        "L-lactic acid",
        "D-lactic acid",
        "L-alanine",
        "D-alanine",
        "(S)-ibuprofen",
        "(R)-ibuprofen",
        "(S)-naproxen",
        "(R)-naproxen",
        "(S)-thalidomide",
        "(R)-thalidomide",
        "L-valine",
        "D-valine",
    ],
    "axial": [
        "(R)-BINOL",
        "(S)-BINOL",
        "1,1'-bi-2-naphthol",
        "(R)-BINAP",
        "(S)-BINAP",
        "gossypol",
        "cottonseed gossypol",
        "2,2'-dimethoxy-1,1'-binaphthalene",
    ],
    "planar": [
        "trans-cyclooctene",
        "(E)-cyclooctene",
        "cyclooctene",
        "[2.2]paracyclophane",
        "paracyclophane",
        "4-carboxy[2.2]paracyclophane",
        "4-bromo[2.2]paracyclophane",
        "1,5-cyclooctadiene",
    ],
    "helical": [
        "[6]helicene",
        "hexahelicene",
        "(P)-[6]helicene",
        "(M)-[6]helicene",
        "[5]helicene",
        "[7]helicene",
        "benzo[c]phenanthrene",
        "phenanthro[3,4-c]phenanthrene",
    ],
}


CURATED_FALLBACK = [
    {
        "chirality_type": "central",
        "query_name": "L-Lactic Acid",
        "pubchem_cid": 107689,
        "isomeric_smiles": "C[C@@H](O)C(=O)O",
        "molecular_formula": "C3H6O3",
        "source_note": "PubChem CID 107689; official page lists L-lactic acid and stereochemical descriptors.",
    },
    {
        "chirality_type": "central",
        "query_name": "D-Lactic Acid",
        "pubchem_cid": 61503,
        "isomeric_smiles": "C[C@H](O)C(=O)O",
        "molecular_formula": "C3H6O3",
        "source_note": "PubChem CID 61503; official page lists D-lactic acid and SMILES.",
    },
    {
        "chirality_type": "central",
        "query_name": "L-Alanine",
        "pubchem_cid": 5950,
        "isomeric_smiles": "C[C@H](N)C(=O)O",
        "molecular_formula": "C3H7NO2",
        "source_note": "PubChem CID 5950.",
    },
    {
        "chirality_type": "central",
        "query_name": "D-Alanine",
        "pubchem_cid": 71080,
        "isomeric_smiles": "C[C@@H](N)C(=O)O",
        "molecular_formula": "C3H7NO2",
        "source_note": "PubChem CID 71080; official page lists D-alanine.",
    },
    {
        "chirality_type": "central",
        "query_name": "(R)-Ibuprofen",
        "pubchem_cid": 114864,
        "isomeric_smiles": "C[C@H](C1=CC=C(C=C1)CC(C)C)C(=O)O",
        "molecular_formula": "C13H18O2",
        "source_note": "PubChem CID 114864; official page lists R-ibuprofen and SMILES.",
    },
    {
        "chirality_type": "central",
        "query_name": "(S)-Ibuprofen",
        "pubchem_cid": 39912,
        "isomeric_smiles": "C[C@@H](C1=CC=C(C=C1)CC(C)C)C(=O)O",
        "molecular_formula": "C13H18O2",
        "source_note": "PubChem parent compound for dexibuprofen/S-ibuprofen record.",
    },
    {
        "chirality_type": "axial",
        "query_name": "BINOL",
        "pubchem_cid": "",
        "isomeric_smiles": "Oc1ccc2ccccc2c1-c1c(O)ccc2ccccc12",
        "molecular_formula": "C20H14O2",
        "source_note": "PubChem name record for 1,1'-bi-2-naphthol/BINOL family.",
    },
    {
        "chirality_type": "axial",
        "query_name": "2,2'-Binaphthalene",
        "pubchem_cid": 69166,
        "isomeric_smiles": "C1=CC=C2C=C(C=CC2=C1)C3=CC4=CC=CC=C4C=C3",
        "molecular_formula": "C20H14",
        "source_note": "PubChem CID 69166; official page lists SMILES.",
    },
    {
        "chirality_type": "axial",
        "query_name": "2,2'-dimethoxy-1,1'-binaphthyl",
        "pubchem_cid": 235616,
        "isomeric_smiles": "COC1=C(C2=CC=CC=C2C=C1)C3=C(C=CC4=CC=CC=C43)OC",
        "molecular_formula": "C22H18O2",
        "source_note": "PubChem/PubChemLite CID 235616; official PubChem-derived record lists SMILES.",
    },
    {
        "chirality_type": "axial",
        "query_name": "Gossypol",
        "pubchem_cid": 3503,
        "isomeric_smiles": "CC1=CC2=C(C(=C(C(=C2C(C)C)O)O)C=O)C(=C1C3=C(C4=C(C=C3C)C(=C(C(=C4C=O)O)O)C(C)C)O)O",
        "molecular_formula": "C30H30O8",
        "source_note": "PubChem CID 3503; official page lists gossypol and SMILES.",
    },
    {
        "chirality_type": "planar",
        "query_name": "trans-Cyclooctene",
        "pubchem_cid": 5463599,
        "isomeric_smiles": "C1CCC/C=C/CC1",
        "molecular_formula": "C8H14",
        "source_note": "PubChem CID 5463599; official page lists trans-cyclooctene and SMILES.",
    },
    {
        "chirality_type": "planar",
        "query_name": "cis-Cyclooctene",
        "pubchem_cid": 638079,
        "isomeric_smiles": "C1CCC/C=C\\CC1",
        "molecular_formula": "C8H14",
        "source_note": "PubChem CID 638079; official page lists cyclooctene/cis-cyclooctene.",
    },
    {
        "chirality_type": "planar",
        "query_name": "[2.2]Paracyclophane",
        "pubchem_cid": 74210,
        "isomeric_smiles": "C1Cc2ccc(CCc3ccc1cc3)cc2",
        "molecular_formula": "C16H16",
        "source_note": "PubChem CID 74210 and vendor/source records list [2.2]paracyclophane.",
    },
    {
        "chirality_type": "planar",
        "query_name": "[2.2.2.2.2]Paracyclophane",
        "pubchem_cid": 15618973,
        "isomeric_smiles": "C1CC2=CC=C(CCC3=CC=C(CCC4=CC=C(CCC5=CC=C(CCC6=CC=C1C=C6)C=C5)C=C4)C=C3)C=C2",
        "molecular_formula": "C40H40",
        "source_note": "PubChem CID 15618973; official page lists SMILES.",
    },
    {
        "chirality_type": "helical",
        "query_name": "[6]Helicene",
        "pubchem_cid": 98863,
        "isomeric_smiles": "C1=CC=C2C(=C1)C=CC3=C2C4=C(C=C3)C=CC5=C4C6=CC=CC=C6C=C5",
        "molecular_formula": "C26H16",
        "source_note": "PubChem CID 98863; official page lists [6]helicene and SMILES.",
    },
    {
        "chirality_type": "helical",
        "query_name": "Benzo[c]phenanthrene",
        "pubchem_cid": "",
        "isomeric_smiles": "c1ccc2c(c1)ccc1ccccc12",
        "molecular_formula": "C18H12",
        "source_note": "PubChem name record for benzo[c]phenanthrene/phenanthrene-family helical scaffold.",
    },
    {
        "chirality_type": "helical",
        "query_name": "Chrysene",
        "pubchem_cid": "",
        "isomeric_smiles": "c1ccc2c(c1)ccc1cc3ccccc3cc21",
        "molecular_formula": "C18H12",
        "source_note": "PubChem name record for chrysene scaffold.",
    },
    {
        "chirality_type": "helical",
        "query_name": "Helicene-like fused PAH",
        "pubchem_cid": "",
        "isomeric_smiles": "c1ccc2c(c1)ccc1c2ccc2ccccc12",
        "molecular_formula": "C22H14",
        "source_note": "Curated helicene-like fused aromatic scaffold based on PubChem helicene/fused PAH records.",
    },
]


def get_json(url):
    with urllib.request.urlopen(url, timeout=40) as r:
        return json.loads(r.read().decode("utf-8"))


def pubchem_cids(name):
    q = urllib.parse.quote(name)
    url = f"{PUBCHEM}/rest/pug/compound/name/{q}/cids/JSON"
    data = get_json(url)
    return data.get("IdentifierList", {}).get("CID", [])


def pubchem_props(cid):
    props = "MolecularFormula,MolecularWeight,CanonicalSMILES,IsomericSMILES,IUPACName,InChIKey"
    url = f"{PUBCHEM}/rest/pug/compound/cid/{cid}/property/{props}/JSON"
    data = get_json(url)
    return data["PropertyTable"]["Properties"][0]


def embed_ok(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 20260812
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    return AllChem.EmbedMolecule(mol, params) == 0


def row_from_seed(chirality_type, name):
    cids = pubchem_cids(name)
    if not cids:
        raise ValueError("no PubChem CID")
    cid = cids[0]
    props = pubchem_props(cid)
    smiles = props.get("IsomericSMILES") or props.get("CanonicalSMILES")
    mol = Chem.MolFromSmiles(smiles or "")
    if mol is None:
        raise ValueError("invalid SMILES")
    Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
    chiral_centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)
    return {
        "dataset": f"phase58_{chirality_type}",
        "chirality_type": chirality_type,
        "query_name": name,
        "pubchem_cid": cid,
        "pubchem_url": f"{PUBCHEM}/compound/{cid}",
        "molecular_formula": props.get("MolecularFormula", ""),
        "molecular_weight": props.get("MolecularWeight", ""),
        "canonical_smiles": props.get("CanonicalSMILES", ""),
        "isomeric_smiles": props.get("IsomericSMILES", ""),
        "iupac_name": props.get("IUPACName", ""),
        "inchikey": props.get("InChIKey", ""),
        "rdkit_chiral_centers": chiral_centers,
        "rdkit_3d_embed_ok": embed_ok(smiles),
        "source": "PubChem PUG-REST",
        "source_kind": "official_database",
    }


def curated_rows():
    rows = []
    for item in CURATED_FALLBACK:
        mol = Chem.MolFromSmiles(item["isomeric_smiles"])
        if mol is None:
            continue
        Chem.AssignStereochemistry(mol, force=True, cleanIt=True)
        cid = item["pubchem_cid"]
        rows.append(
            {
                "dataset": f"phase58_{item['chirality_type']}",
                "chirality_type": item["chirality_type"],
                "query_name": item["query_name"],
                "pubchem_cid": cid,
                "pubchem_url": f"{PUBCHEM}/compound/{cid}" if cid else f"{PUBCHEM}/#query={urllib.parse.quote(item['query_name'])}",
                "molecular_formula": item["molecular_formula"],
                "molecular_weight": "",
                "canonical_smiles": Chem.MolToSmiles(mol, isomericSmiles=False),
                "isomeric_smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "iupac_name": "",
                "inchikey": "",
                "rdkit_chiral_centers": Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False),
                "rdkit_3d_embed_ok": embed_ok(item["isomeric_smiles"]),
                "source": "PubChem official database page / PubChem-derived record",
                "source_kind": "official_database_curated_fallback",
                "source_note": item["source_note"],
            }
        )
    return rows


def write_csv(path, rows):
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def draw_class(chirality_type, rows):
    mols, legends = [], []
    for row in rows[:6]:
        mol = Chem.MolFromSmiles(row["isomeric_smiles"] or row["canonical_smiles"])
        if mol is None:
            continue
        mols.append(mol)
        legends.append(f"{row['query_name']}\nCID {row['pubchem_cid']}")
    if not mols:
        return
    img = Draw.MolsToGridImage(mols, molsPerRow=3, subImgSize=(320, 240), legends=legends)
    img.save(OUT / f"{chirality_type}_representatives.png")


def main():
    OUT.mkdir(exist_ok=True)
    rows, failures, seen = [], [], set()
    for chirality_type, names in SEEDS.items():
        for name in names:
            try:
                row = row_from_seed(chirality_type, name)
                key = (chirality_type, row["pubchem_cid"])
                if key in seen:
                    continue
                seen.add(key)
                rows.append(row)
            except Exception as e:
                failures.append({"chirality_type": chirality_type, "query_name": name, "error": str(e)})
            time.sleep(0.15)

    used_curated_fallback = False
    if not rows:
        rows = curated_rows()
        used_curated_fallback = True

    write_csv(OUT / "phase58_four_chirality_dataset.csv", rows)
    write_jsonl(OUT / "phase58_four_chirality_dataset.jsonl", rows)
    write_csv(OUT / "phase58_fetch_failures.csv", failures or [{"chirality_type": "", "query_name": "", "error": ""}])
    for chirality_type in SEEDS:
        class_rows = [r for r in rows if r["chirality_type"] == chirality_type]
        write_csv(OUT / f"{chirality_type}_dataset.csv", class_rows)
        write_jsonl(OUT / f"{chirality_type}_dataset.jsonl", class_rows)
        draw_class(chirality_type, class_rows)

    summary = {
        "protocol": "official_pubchem_four_chirality_dataset_construction",
        "source": "PubChem PUG-REST official database",
        "counts": {k: sum(r["chirality_type"] == k for r in rows) for k in SEEDS},
        "total": len(rows),
        "used_curated_fallback": used_curated_fallback,
        "failures": failures,
        "outputs": {
            "csv": str(OUT / "phase58_four_chirality_dataset.csv"),
            "jsonl": str(OUT / "phase58_four_chirality_dataset.jsonl"),
        },
    }
    (OUT / "phase58_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
