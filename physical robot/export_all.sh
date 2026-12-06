#!/usr/bin/env bash
# Export every part to stl/ (and the spacer outline to DXF).  Needs OpenSCAD on PATH.
# Faster with a recent nightly:  OSCAD_FLAGS="--backend=manifold" ./export_all.sh
set -e
cd "$(dirname "$0")"
mkdir -p stl
OPENSCAD=${OPENSCAD:-openscad}
parts=(rear_ring pod front_plate hub collar spool spacer_ring clamp_nut_rear clamp_nut_front
       skin_tpu tpu_coupon skin_cone skin_mold_a skin_mold_b skin_core_rear skin_core_front skin_mold_top)
for p in "${parts[@]}"; do
  echo "-> $p"
  "$OPENSCAD" $OSCAD_FLAGS -D "part=\"$p\"" -o "stl/$p.stl" print_parts.scad
done
"$OPENSCAD" -D 'part="spacer_dxf"' -o stl/spacer_ring.dxf print_parts.scad
echo "done: $(ls stl | wc -l) files in stl/"
