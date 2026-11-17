"""Ajoute les étapes de pipeline_config/dvc_new_stages.yaml à la fin de dvc.yaml, sans toucher à l'existant.

    python tools/merge_dvc.py            # diagnostic seul
    python tools/merge_dvc.py --write    # écrit (sauvegarde dvc.yaml.bak)
"""
import argparse
import shutil
import sys
from pathlib import Path

import yaml

ap = argparse.ArgumentParser()
ap.add_argument("--new", default="pipeline_config/dvc_new_stages.yaml")
ap.add_argument("--dvc", default="dvc.yaml")
ap.add_argument("--write", action="store_true")
a = ap.parse_args()

dvc, new = Path(a.dvc), Path(a.new)
cur_text = dvc.read_text(encoding="utf-8")
cur = yaml.safe_load(cur_text) or {}
new_text = new.read_text(encoding="utf-8")
new_stages = yaml.safe_load(new_text)["stages"]

if list(cur)[-1:] != ["stages"]:
    sys.exit(f"Abandon : 'stages' n'est pas la dernière section de {dvc} (sections : {list(cur)}). Fusion à faire à la main.")
clash = [s for s in new_stages if s in cur["stages"]]
to_add = [s for s in new_stages if s not in cur["stages"]]
print("Déjà présentes :", ", ".join(clash) or "aucune")
print("À ajouter      :", ", ".join(to_add) or "aucune")
if clash:
    sys.exit("Abandon : des étapes portent déjà ce nom. Renomme-les ou fusionne à la main.")

body = new_text.split("\nstages:\n", 1)[1] if "\nstages:\n" in new_text else new_text.split("stages:\n", 1)[1]
merged = cur_text.rstrip("\n") + "\n" + body.rstrip("\n") + "\n"
result = yaml.safe_load(merged)                      # doit rester valide
assert set(result["stages"]) == set(cur["stages"]) | set(new_stages)
if a.write and to_add:
    shutil.copy(dvc, str(dvc) + ".bak")
    dvc.write_text(merged, encoding="utf-8")
    print(f"Écrit : {len(to_add)} étape(s). Sauvegarde : {dvc}.bak")
else:
    print("(diagnostic seul : relance avec --write)")