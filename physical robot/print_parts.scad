// =====================================================================
//  Tactile Snake CONTINUUM module v0.5 - pick a part, F6, export (or ./export_all.sh)
//  spacer_dxf: F6 then export as DXF/SVG for laser-cutting 3 mm clear acrylic.
// =====================================================================
include <lib.scad>

part = "rear_ring"; // [rear_ring, pod, front_plate, hub, collar, spool, spacer_ring, spacer_dxf, skin_tpu, tpu_coupon]

module flip(ztop) translate([0, 0, ztop]) rotate([180, 0, 0]) children();

if (part == "rear_ring")              rear_ring();                                   // socket down; support inside the socket only
else if (part == "pod")               flip(z_pf) pod();                              // front rim down
else if (part == "front_plate")       translate([0, 0, -z_pf]) front_plate();
else if (part == "hub")               flip(z_mate) hub();
else if (part == "collar")            translate([0, 0, -z_c0]) collar();
else if (part == "spool")             spool_local();                                 // print 4
else if (part == "spacer_ring")       translate([0, 0, spacer_t/2]) spacer_local();  // clear resin ...
else if (part == "spacer_dxf")        spacer_2d();                                   // ... or laser cut this
else if (part == "skin_tpu")          flip(z_l1r + tri_L + band_len) skin_tpu(as_printed = true);   // front band down, no supports
else if (part == "tpu_coupon")        flip(2*tri_S + 4) tpu_coupon();                // print first: stiffness, feel, leaks
