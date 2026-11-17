"""Compare ton dépôt à l'archive vishing_src_vN.zip et signale ce qui manque ou diffère.

Usage (à la racine du dépôt) :
    python tools/sync_check.py chemin/vers/vishing_src_v4.zip              # rapport seul
    python tools/sync_check.py chemin/vers/vishing_src_v4.zip --copy-missing   # copie les fichiers MANQUANTS uniquement

Ne remplace JAMAIS un fichier existant : les fichiers « DIFFÉRENT » sont à comparer à la main (ce sont peut-être les tiens).
Les fins de ligne Windows (CRLF) ne comptent pas comme une différence.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from pathlib import Path

TEXT = (".py", ".yaml", ".yml", ".ini", ".md", ".txt", ".gitignore")


def digest(data: bytes, name: str) -> str:
    if name.endswith(TEXT):
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("archive")
    ap.add_argument("--repo", default=".", help="racine du dépôt (défaut : dossier courant)")
    ap.add_argument("--copy-missing", action="store_true")
    a = ap.parse_args(argv)

    repo, z = Path(a.repo), zipfile.ZipFile(a.archive)
    names = [n for n in z.namelist() if not n.endswith("/") and "__pycache__" not in n and not n.endswith(".pyc")]
    prefix = names[0].split("/")[0] + "/"
    missing, different, same = [], [], 0
    for n in sorted(names):
        rel = n[len(prefix):]
        data, dst = z.read(n), repo / rel
        if not dst.exists():
            missing.append(rel)
            if a.copy_missing:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(data)
        elif digest(dst.read_bytes(), rel) == digest(data, rel):
            same += 1
        else:
            different.append(rel)

    verb = "COPIÉ" if a.copy_missing else "MANQUANT"
    for r in missing:
        print(f"{verb:9} {r}")
    for r in different:
        print(f"{'DIFFÉRENT':9} {r}")
    print(f"\n{same} identiques, {len(different)} différents, {len(missing)} manquants" +
          (" (copiés)" if a.copy_missing and missing else ""))
    if different:
        print("Les fichiers DIFFÉRENT n'ont pas été touchés : compare-les avec ceux de l'archive avant de les remplacer.")
    return 1 if (missing and not a.copy_missing) else 0


if __name__ == "__main__":
    sys.exit(main())
