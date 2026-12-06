// =====================================================================
//  Tactile Snake CONTINUUM module - assembly preview (F5).
//  bend_deg towards bend_dir (0 = +X, 90 = up), shortened by compress_mm.
//  The TPU bellows skin is drawn in any pose; the silicone skin only straight.
// =====================================================================
include <lib.scad>

n_modules   = 1;     // [1:4]
bend_deg    = 0;     // [0:45]
bend_dir    = 90;    // [0:360]
compress_mm = 0;     // [0:25]
show_skin   = true;
skin_type   = "tpu"; // [tpu, silicone]
cutaway     = true;

rotate([0, 0, 90]) rotate([90, 0, 0])
for (i = [0:n_modules - 1]) translate([0, 0, i*pitch])
    difference() {
        snake_module(bend_deg, bend_dir, compress_mm, show_skin, skin_type);
        if (cutaway) translate([0, -200, -50]) cube([200, 400, pitch + 150]);
    }
