"""Check project code coverage without printing any rows from Athena."""
import argparse
from pathlib import Path

from .ancestors import load_ancestors
from .vocab import Vocabulary


def coverage(root: Path) -> dict[tuple[str, str], str]:
    vocabulary = Vocabulary()
    missing = set(vocabulary.load_athena(root / "CONCEPT.csv"))
    matched = [cid for key, cid in vocabulary.ids.items()
               if key not in missing and key[0] in ("LOINC", "SNOMED")]
    ancestors = load_ancestors(root, matched)
    results = {}
    for key, cid in sorted(vocabulary.ids.items()):
        if key in missing:
            status = "no match"
        elif key[0] == "UCUM":
            status = "matched unit"
        elif ancestors[cid]:
            status = "has broader code"
        else:
            status = "no broader code"
        results[key] = status
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory containing the two extracted Athena tables")
    results = coverage(parser.parse_args().root)
    for vocab in sorted({key[0] for key in results}):
        codes = {code: status for (name, code), status in results.items() if name == vocab}
        missing = [code for code, status in codes.items() if status == "no match"]
        print(f"{vocab}: {len(codes) - len(missing)}/{len(codes)} matched")
        print("  No match:", ", ".join(missing) or "none")
        if vocab != "UCUM":
            gaps = [code for code, status in codes.items() if status == "no broader code"]
            print("  No broader code:", ", ".join(gaps) or "none")


if __name__ == "__main__":
    main()
