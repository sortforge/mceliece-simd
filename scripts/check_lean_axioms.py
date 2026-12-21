#!/usr/bin/env python3
"""Verify every declaration across all Lean 4 project modules uses only standard axioms."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys


def load_roots(proofs_dir: pathlib.Path) -> list[str]:
    text = (proofs_dir / "lakefile.toml").read_text()
    m = re.search(r"roots\s*=\s*\[([^\]]+)\]", text)
    if not m:
        raise SystemExit("FAIL: could not parse roots from proofs/lakefile.toml")
    roots = re.findall(r'"([A-Za-z0-9_.]+)"', m.group(1))
    if not roots:
        raise SystemExit("FAIL: no roots found in proofs/lakefile.toml")
    return roots


def main() -> int:
    proofs_dir = pathlib.Path(__file__).resolve().parent.parent / "proofs"
    roots = load_roots(proofs_dir)
    imports = "\n".join(f"import {r}" for r in roots)
    roots_arr = ", ".join(f"`{r}" for r in roots)

    snippet = f"""import Lean
{imports}

open Lean

#eval show CoreM Unit from do
  let env ← getEnv
  let roots : Array Name := #[{roots_arr}]
  let allowed : Array Name := #[`propext, `Classical.choice, `Quot.sound]
  let isProjectMod (m : Name) : Bool :=
    roots.any fun r => m == r || r.isPrefixOf m
  let mut checked : Nat := 0
  let mut failed : Nat := 0
  for i in [:env.header.moduleNames.size] do
    let modName := env.header.moduleNames[i]!
    if isProjectMod modName then
      let mdata := env.header.moduleData[i]!
      for j in [:mdata.constNames.size] do
        let cName := mdata.constNames[j]!
        let cInfo := mdata.constants[j]!
        if cInfo matches .axiomInfo _ then
          IO.eprintln s!"FAIL: {{cName}} declares a custom axiom in {{modName}}"
          failed := failed + 1
        else if !cName.isInternal && (cInfo matches .thmInfo _ || cInfo matches .defnInfo _) then
          let axioms ← collectAxioms cName
          let bad := axioms.filter fun a => !allowed.contains a
          checked := checked + 1
          if !bad.isEmpty then
            IO.eprintln s!"FAIL: {{cName}} uses disallowed axioms: {{bad.toList}}"
            failed := failed + 1
  if checked == 0 then
    throwError "no project declarations found"
  if failed > 0 then
    throwError s!"{{failed}} declaration(s) failed axiom check"
  IO.println s!"PASS: {{checked}} declarations across {{roots.size}} roots depend only on standard axioms"
"""
    proc = subprocess.run(
        ["lake", "env", "lean", "--stdin"],
        cwd=proofs_dir,
        input=snippet,
        text=True,
        capture_output=True,
    )
    if proc.stdout:
        sys.stdout.write(proc.stdout)
    if proc.stderr:
        sys.stderr.write(proc.stderr)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
