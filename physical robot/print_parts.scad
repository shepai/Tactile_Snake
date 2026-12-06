// =====================================================================
//  Tactile Snake CONTINUUM module - pick a part, F6, export (or export_all.sh)
//  spacer_dxf: F6 then export as DXF/SVG for laser-cutting 3 mm clear acrylic.
// =====================================================================
include <lib.scad>

part = "tpu_coupon"; // [rear_ring, pod, front_plate, hub, collar, spool, spacer_ring, spacer_dxf, clamp_nut_rear, clamp_nut_front, skin_tpu, tpu_coupon, skin_cone, skin_mold_a, skin_mold_b, skin_core_rear, skin_core_front, skin_mold_top]

module flip(ztop) translate([0, 0, ztop]) rotate([180, 0, 0]) children();
z_split = z_l1r + L_cast/2;

if (part == "rear_ring")              rear_ring();                                   // socket down; support inside the socket only
else if (part == "pod")               flip(z_pf) pod();                              // front rim down
else if (part == "front_plate")       translate([0, 0, -z_pf]) front_plate();
else if (part == "hub")               flip(z_mate) hub();
else if (part == "collar")            translate([0, 0, -z_c0]) collar();
else if (part == "spool")             spool_local();                                 // print 4
else if (part == "spacer_ring")       translate([0, 0, spacer_t/2]) spacer_local();  // print n_spacers (clear resin) ...
else if (part == "spacer_dxf")        spacer_2d();                                   // ... or laser cut this
else if (part == "clamp_nut_rear")    translate([0, 0, -z_sb]) clamp_nut_rear();
else if (part == "clamp_nut_front")   translate([0, 0, -(z_l1p - sq_len)]) clamp_nut_front();
else if (part == "skin_tpu")          flip(z_l1p) skin_tpu(as_printed = true);        // front end down, no supports
else if (part == "tpu_coupon")        flip(2*tri_S + 4) tpu_coupon();                // print first: stiffness, feel, leaks
else if (part == "skin_cone")         flip(z_l0r + 0.5) skin_cone();                 // PETG, assembly aid
else if (part == "skin_mold_a")       translate([0, 0, -(z_l0r - 6)]) mold_outer_half(1, z_l0r, zc1, skin_mold_R, 8) skin_filled();
else if (part == "skin_mold_b")       translate([0, 0, -(z_l0r - 6)]) mold_outer_half(-1, z_l0r, zc1, skin_mold_R, 8) skin_filled();
else if (part == "skin_core_rear")    flip(z_split) mold_core_half(false, z_split) skin_core();
else if (part == "skin_core_front")   translate([0, 0, -z_split]) mold_core_half(true, z_split) skin_core();
else if (part == "skin_mold_top")     flip(zc1 + 4) mold_top(zc1, skin_mold_R, 8, (li_r + lo_r)/2);
