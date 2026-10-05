"""
Phase 0 -- Check HFSS Design Variables (v2)
============================================
Connects to the existing HFSS project and:
  1. Lists all design variables and their current values
  2. Uses oEditor API to get each object's properties & dimensions
  3. Parses the .aedt file directly to find variable usage in geometry
  4. Prints a variable -> geometry mapping summary

Usage:
    python check_variables.py
"""

from ansys.aedt.core import Hfss
import re
import os

AEDT_PATH = r"C:\Users\yaswa\Documents\Ansoft\Project2.aedt"

# ---------------------------------------------------------------
# Connect to existing HFSS project
# ---------------------------------------------------------------
hfss = Hfss(project=AEDT_PATH, design="HFSSDesign2")

# ---------------------------------------------------------------
# 1. List ALL design variables and their current values
# ---------------------------------------------------------------
print("=" * 60)
print("ALL DESIGN VARIABLES")
print("=" * 60)

variables = hfss.variable_manager.design_variables
if variables:
    max_name_len = max(len(name) for name in variables)
    for name, var in sorted(variables.items()):
        print(f"  {name:<{max_name_len + 2}} = {var.evaluated_value}")
else:
    print("  (No design variables found)")

# Project-level variables
proj_variables = hfss.variable_manager.project_variables
if proj_variables:
    print("\nProject Variables:")
    for name, var in sorted(proj_variables.items()):
        print(f"  {name} = {var.evaluated_value}")

all_var_names = sorted(set(variables.keys()) | set(proj_variables.keys()))

# ---------------------------------------------------------------
# 2. Use oEditor API to get object properties
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("DETAILED GEOMETRY -- oEditor PROPERTIES")
print("=" * 60)

hfss.modeler  # force init
oeditor = hfss.modeler.oeditor

for obj_name in sorted(hfss.modeler.object_names):
    obj = hfss.modeler[obj_name]
    print(f"\n  {'-' * 56}")
    print(f"  OBJECT: {obj_name}")
    print(f"  {'-' * 56}")
    print(f"    Type       : {obj.object_type}")
    print(f"    Material   : {obj.material_name or '(none/PEC)'}")

    # Bounding box
    try:
        bb = obj.bounding_box
        if bb and len(bb) == 6:
            xmin, ymin, zmin, xmax, ymax, zmax = bb
            print(f"    Bounding Box:")
            print(f"      X: {xmin:.4f} -> {xmax:.4f}  (size: {xmax - xmin:.4f})")
            print(f"      Y: {ymin:.4f} -> {ymax:.4f}  (size: {ymax - ymin:.4f})")
            print(f"      Z: {zmin:.4f} -> {zmax:.4f}  (size: {zmax - zmin:.4f})")
    except Exception as e:
        print(f"    Bounding Box: (error: {e})")

    # Faces / vertices
    try:
        print(f"    Faces      : {len(obj.faces)}")
        print(f"    Vertices   : {len(obj.vertices)}")
    except Exception:
        pass

    # Use oEditor.GetChildObject to get property tree
    try:
        child = oeditor.GetChildObject(obj_name)
        if child:
            # Get all property names (category 0 = all)
            prop_names = child.GetPropNames(0)
            if prop_names:
                print(f"    Properties ({len(prop_names)}):")
                for pname in prop_names:
                    try:
                        val = child.GetPropValue(pname)
                        val_str = str(val) if val else ""
                        # Flag design variables found in value
                        used = [v for v in all_var_names if v in val_str]
                        marker = f"  <-- uses: {used}" if used else ""
                        print(f"      {pname}: {val_str}{marker}")
                    except Exception:
                        print(f"      {pname}: (could not read)")
    except Exception as e:
        print(f"    oEditor properties: (error: {e})")

# ---------------------------------------------------------------
# 3. Parse the .aedt file to find variable usage in geometry
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("VARIABLE USAGE FROM .aedt FILE PARSING")
print("=" * 60)

# The .aedt file is a structured text file; variable references
# appear as e.g. "Wf", "L1+L2", "2*r1" in geometry command blocks
var_contexts = {v: [] for v in all_var_names}

try:
    # Try reading with different encodings
    aedt_content = None
    for enc in ["utf-8", "utf-16", "utf-16-le", "latin-1"]:
        try:
            with open(AEDT_PATH, "r", encoding=enc) as f:
                aedt_content = f.read()
            break
        except (UnicodeError, UnicodeDecodeError):
            continue

    if aedt_content:
        lines = aedt_content.splitlines()
        print(f"  .aedt file: {len(lines)} lines, {len(aedt_content)} chars")

        # Search for variable references with surrounding context
        # Look for lines containing variable names as whole words in geometry sections
        for var_name in all_var_names:
            # Match as a whole word (not part of a longer name)
            # Use word boundary but also match when adjacent to operators: +, -, *, /, (, )
            pattern = re.compile(
                r'(?<![A-Za-z0-9_])' + re.escape(var_name) + r'(?![A-Za-z0-9_])'
            )
            matches = []
            for i, line in enumerate(lines):
                stripped = line.strip()
                if pattern.search(stripped):
                    # Skip lines that are just variable declarations
                    if "VariableProp" in stripped and f"'{var_name}'" in stripped:
                        continue
                    # Skip empty or trivial lines
                    if stripped and len(stripped) > 2:
                        matches.append((i + 1, stripped[:120]))

            if matches:
                var_contexts[var_name] = matches

        # Print results
        print()
        for var_name in all_var_names:
            contexts = var_contexts[var_name]
            if contexts:
                print(f"  {var_name} -- found in {len(contexts)} line(s):")
                for line_num, content in contexts[:8]:  # show up to 8 matches
                    print(f"    L{line_num}: {content}")
                if len(contexts) > 8:
                    print(f"    ... and {len(contexts) - 8} more")
            else:
                print(f"  {var_name} -- [!] NOT REFERENCED anywhere in .aedt")
            print()
    else:
        print("  [!] Could not read .aedt file with any encoding")

except Exception as e:
    print(f"  [!] Error parsing .aedt file: {e}")

# ---------------------------------------------------------------
# 4. Excitations / boundaries
# ---------------------------------------------------------------
print("=" * 60)
print("EXCITATIONS & BOUNDARIES")
print("=" * 60)
for exc_name, exc_info in hfss.design_excitations.items():
    print(f"  Excitation: {exc_name} -> {exc_info}")
for b in hfss.boundaries:
    print(f"  Boundary:   {b.name} -> {b.type}")

# ---------------------------------------------------------------
# 5. Summary
# ---------------------------------------------------------------
print("\n" + "=" * 60)
print("VARIABLE -> GEOMETRY SUMMARY")
print("=" * 60)

target_stub = ["W2", "W3", "L4", "L5", "L6", "d"]
feed_patch = ["Wf", "L1", "r1"]

for label, var_list in [("Feed/Patch params", feed_patch), ("Stub params (for optimization)", target_stub)]:
    print(f"\n  {label}:")
    for v in var_list:
        n_refs = len(var_contexts.get(v, []))
        val = variables.get(v)
        val_str = val.evaluated_value if val else "?"
        if n_refs > 0:
            print(f"    [OK] {v} = {val_str}  ({n_refs} references in .aedt)")
        else:
            print(f"    [X]  {v} = {val_str}  [!] NOT USED IN GEOMETRY")

print("\n  Other variables:")
others = [v for v in all_var_names if v not in target_stub and v not in feed_patch]
for v in others:
    n_refs = len(var_contexts.get(v, []))
    val = variables.get(v)
    val_str = val.evaluated_value if val else "?"
    status = f"({n_refs} refs)" if n_refs > 0 else "[!] UNUSED"
    print(f"    {v} = {val_str}  {status}")


