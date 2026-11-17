"""Fusionne les NOUVELLES sections de params_new_stages.yaml dans ton params.yaml, sans toucher à l'existant,
puis vérifie que tous les `params:` déclarés dans dvc.yaml existent dans params.yaml.

    python tools/merge_params.py pipeline_config/params_new_stages.yaml            # diagnostic seul (rien n'est écrit)
    python tools/merge_params.py pipeline_config/params_new_stages.yaml --write    # ajoute les sections manquantes (sauvegarde .bak)

Règles : une section déjà présente (ex. `seed`) n'est jamais modifiée ; les commentaires et le format de ton fichier sont conservés
(les nouvelles sections sont ajoutées en fin de fichier, telles quelles).
"""
from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

import yaml

TOP = re.compile(r"^([A-Za-z_][\w-]*)\s*:")


def split_blocks(text: str) -> dict[str, str]:
    """{clé de premier niveau: texte du bloc, commentaires qui le précèdent inclus}."""
    blocks, cur, pending = {}, None, []
    for line in text.splitlines(keepends=True):
        m = TOP.match(line)
        if m:
            cur = m.group(1)
            blocks[cur] = "".join(pending) + line
            pending = []
        elif cur is not None and (line.startswith((" ", "\t")) or not line.strip()):
            blocks[cur] += line
        elif line.lstrip().startswith("#"):
            pending.append(line)
            cur = None
    return blocks


def resolve(params: dict, dotted: str) -> bool:
    node = params
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return False
        node = node[part]
    return True


def dvc_param_refs(dvc_path: Path):
    stages = (yaml.safe_load(dvc_path.read_text(encoding="utf-8")) or {}).get("stages", {})
    for name, st in stages.items():
        for entry in st.get("params", []) or []:
            if isinstance(entry, str):
                yield name, "params.yaml", entry
            elif isinstance(entry, dict):
                for f, keys in entry.items():
                    for k in keys or []:
                        yield name, f, k


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("new_params")
    ap.add_argument("--params", default="params.yaml")
    ap.add_argument("--dvc", default="dvc.yaml")
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)

    cur_path, new_path = Path(a.params), Path(a.new_params)
    cur_text = cur_path.read_text(encoding="utf-8") if cur_path.exists() else ""
    cur = yaml.safe_load(cur_text) or {}
    print(f"Sections de premier niveau dans {a.params} : {', '.join(cur) or '(aucune)'}\n")

    new_text = new_path.read_text(encoding="utf-8")
    new_blocks, new = split_blocks(new_text), yaml.safe_load(new_text)
    to_add = [k for k in new if k not in cur]
    skipped = [k for k in new if k in cur]
    print("Déjà présentes (non modifiées) :", ", ".join(skipped) or "aucune")
    print("À ajouter                      :", ", ".join(to_add) or "aucune")

    if a.write and to_add:
        shutil.copy(cur_path, str(cur_path) + ".bak") if cur_path.exists() else None
        add = "\n# --- étapes issues des notebooks (ajouté par tools/merge_params.py) ---\n" + "\n".join(new_blocks[k].rstrip("\n") + "\n" for k in to_add)
        merged = cur_text.rstrip("\n") + "\n" + add
        yaml.safe_load(merged)                                  # doit rester un YAML valide avant d'écrire
        cur_path.write_text(merged, encoding="utf-8")
        cur = yaml.safe_load(merged)
        print(f"\nÉcrit : {len(to_add)} section(s) ajoutée(s). Sauvegarde : {a.params}.bak")
    elif to_add:
        print("\n(diagnostic seul : relance avec --write pour ajouter)")

    missing = []
    if Path(a.dvc).exists():
        for stage, f, key in dvc_param_refs(Path(a.dvc)):
            if f == "params.yaml" and not resolve(cur, key):
                missing.append((stage, key))
        print(f"\nVérification de {a.dvc} : {len(missing)} paramètre(s) déclaré(s) introuvable(s) dans {a.params}")
        for stage, key in missing:
            print(f"   étape {stage:28} -> clé manquante : {key}")
        if missing:
            print("\nCes clés doivent exister dans params.yaml. Si elles viennent de TES sections d'origine,\n"
                  "ton params.yaml a perdu du contenu : restaure-le (git diff params.yaml / git restore params.yaml) puis relance.")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
