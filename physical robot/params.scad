// =====================================================================
//  Tactile Snake - CONTINUUM module (v0.5) : PARAMETERS
//  The whole module between the two rings bends, under one printed TPU skin.
//    rear ring : female "screw-in" socket, rear camera, tendon anchors, skin seat
//    body      : 4 tendons, each inside a column of return springs, guided at
//                constant radius by thin clear spacer rings; TPU triangle-tile skin over it
//    pod       : skin seat, front camera, 4 x N20 worm gearmotors with spools
//    front     : front plate + hub + spinning threaded collar ("screw-out", hollow)
//  v0.5: no clamp nuts.  Each skin end is a band that sits in a recessed seat against a
//  shoulder, flush with the outside, and screws down radially; an O-ring under the band seals.
//  Units mm.  +Z forward, +Y up.  z = 0 rear end; modules mate at z_sb.
// =====================================================================
$fa = 3;
$fs = 0.4;
clr = 0.3;

// ---------------- body ----------------
body_len    = 92;      // mounted length between the seat ends
n_spacers   = 3;
spacer_t    = 3;       // 3 mm clear acrylic (laser cut) or clear resin
spacer_ri   = 27.5;
spacer_ro   = 35.5;
tendon_az   = [45, 135, 225, 315];
wire_az     = 0;
tendon_d    = 0.8;     // Dyneema
spring_od   = 4;       // return springs around each tendon: OD 4 keeps the markers beside each tendon visible (OD 6 hides 1 in 5)
seat_end    = 2;
seat_mid    = 0.8;

// ---------------- motors: N20 worm gearmotor with encoder ----------------
// (*) measure yours: typical 1220WG-N20VA sizes, not a datasheet
gb_ax   = 18;  gb_u = 12;  gb_t = 10;  can_d = 12;
mt_len  = 40;          // (*) total length incl. encoder
mt_shaft_z = 6;        // (*) shaft centre from the gearbox front end
sp_r    = 3.5;  sp_w = 6;  sp_fl_r = 5.5;
u_t     = 30;

// ---------------- module coupling ----------------
cp_r = 21;  cp_e = 1.0;  cp_pitch = 3;  cp_len = 9.5;  sock_len = 10.5;
hub_r = 11;  hub_bore = 8;  fl_r = 15;  fl_t = 7.5;  collar_grip = 5.5;
hub_base_r = 17.5;  hub_scr_r = 14;          // hub bolts to the front plate outside its O-ring
face_or_id = 20;  face_or_cs = 1.5;          // module-to-module face seal (also used under the hub)
key_d = 2;  key_r = 13.6;  key_a = 90;

// ---------------- skin seats (replace the clamp nuts) ----------------
r_seat     = 38;       // seat radius = skin band inner radius
band_t     = 2.4;      // skin band thickness -> shoulder radius r_seat + band_t (flush with the skin)
band_len   = 14;       // band / seat length
shoulder_len = 2;
or_cs      = 1.5;      // O-ring cord under each band (73 x 1.5 or 74 x 1.5)
or_dp      = 1.1;  or_w = 2.1;
scr_az     = [10, 60, 100, 150, 190, 240, 280, 330];   // 8 radial screws per end, clear of motors/tendons/wires
scr_from_shoulder = 3; // screws sit on the outside (shoulder) side of the O-ring
ins_hole_r = 1.8;  ins_depth = 5;            // M2.5 heat-set inserts (3.6 mm hole)
band_hole_r = 1.45;  band_cb_r = 2.6;  band_cb_d = 1.3;   // M2.5 button head, counterbored into the band
rear_bk    = 8;        // rear camera bulkhead thickness (holds the rear inserts)
fp_t       = 6;        // front plate thickness

// ---------------- printed TPU TRIANGLE-TILE skin ----------------
// Flat inside: thick triangular tiles joined by thin V folds that stand OUT of the surface.
// Folds have spare material, so the skin bends by folds opening/closing, not by stretching TPU.
// One fold family runs along the body; the other two run at +-60 deg and do the bending.
// Printed upright, front end down, no supports.  Fold flank angle tri_beta sets how far the
// diagonal fold walls lean in the print: 40 deg -> 34 deg lean (v0.4 was 44 deg and gapped).
tri_nu     = 24;     // columns around (multiple of 8: tendons + wires stay behind fold lines)
tri_rlat   = 40.6;   // radius the lattice is laid out at
tri_bulge  = 3;      // inner surface grows this much at mid-body (sim bulb)
tri_gap    = 0.8;    // tile inner face sits this far outside the seat at the ends (skin stays proud of the shoulders)
tri_t      = 1.6;    // tile thickness: thick tiles stay flat, so deformation stays in the folds
tri_th     = 0.45;   // fold wall (perpendicular) = one 0.45 mm line.  Stiffness ~ t^3
tri_wf     = 0.33;   // fold width as a fraction of the tile side
tri_beta   = 40;     // fold flank angle from the surface (lean in print = asin(sin(beta)*sin60))
tri_round  = 0.10;   // apex rounding (0 = sharp V)
tri_pre    = 6;      // skin printed this much longer than body_len, mounted compressed:
                     // balances fold opening/closing so it bends both ways without shortening
mk_len     = 3.0;  mk_d = 2.0;  mk_lean = 30;   // cone marker on every tile, leaning 30 deg off the axis,
                                                // tip pointing at the rear camera (prints vertical-ish)
tri_res    = 0.4;    // mesh size (mm) for the skin polyhedron

// ---------------- cameras ----------------
front_cam  = true;
fc_lens_r  = 7.5;
cam_w = 21.5;  cam_h = 18;  cam_pocket = 1.5;      // use a >= 180 deg fisheye on both cameras
led_r = 24;  led_az = [90, 180, 270];  led_d = 3.2;

// ---------------- hardware ----------------
ins_r = 2.1;  m3_r = 1.7;
pod_scr_az = [81, 171, 261];    // front plate M3 (use bonded sealing washers: they are inside the O-ring)
