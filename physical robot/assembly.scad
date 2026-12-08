// =====================================================================
//  Tactile Snake CONTINUUM module v0.5 - assembly preview (F5).
//  bend_deg towards bend_dir (0 = +X, 90 = up), shortened by compress_mm.
// =====================================================================
include <lib.scad>

n_modules   = 1;     // [1:4]
bend_deg    = 0;     // [0:35]
bend_dir    = 90;    // [0:360]
compress_mm = 0;     // [0:10]
show_skin   = true;
cutaway     = true;

rotate([0, 0, 90]) rotate([90, 0, 0])
for (i = [0:n_modules - 1]) translate([0, 0, i*pitch])
    difference() {
        snake_module(bend_deg, bend_dir, compress_mm, show_skin);
        if (cutaway) translate([0, -200, -50]) cube([200, 400, pitch + 150]);
    }
