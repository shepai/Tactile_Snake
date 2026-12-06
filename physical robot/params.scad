// =====================================================================
//  Tactile Snake - CONTINUUM module (v0.4) : PARAMETERS
//  The whole module between the two rings bends, under a full tactile skin.
//    rear ring : female "screw-in" socket, camera, tendon anchors, clamp thread + land
//    body      : 4 tendons, each inside a column of return springs, guided at
//                constant radius by thin (clear) spacer rings; skin over everything
//    pod       : land + clamp thread, 4 x N20 worm gearmotors with spools
//    front     : front plate + hub + spinning threaded collar ("screw-out", hollow)
//  4 tendons -> bend in any direction + shorten (follow-the-leader style).
//  Units mm.  +Z forward, +Y up.  z = 0 rear end; modules mate at z_sb.
// =====================================================================
$fa = 3;
$fs = 0.4;
clr = 0.3;

// ---------------- body ----------------
body_len    = 92;      // rest length between ring faces (sim bulb 120 incl. lands)
n_spacers   = 3;       // spacer rings along the body
spacer_t    = 3;       // 3 mm clear acrylic (laser cut) or clear resin
spacer_ri   = 27.5;
spacer_ro   = 35.5;
tendon_az   = [45, 135, 225, 315];
wire_az     = 0;       // wire sheath runs here, beside the tendons
tendon_d    = 0.8;     // Dyneema
spring_od   = 6;       // return springs around each tendon
seat_end    = 2;       // spring seat depth in the rings
seat_mid    = 0.8;     // spring seat depth in the spacers (each face)

// ---------------- motors: N20 worm gearmotor with encoder ----------------
// (*) measure yours: these are typical 1220WG-N20VA sizes, not a datasheet
gb_ax   = 18;          // gearbox length along the motor axis
gb_u    = 12;          // gearbox width (radial in the pod)
gb_t    = 10;          // gearbox thickness (output shaft comes out of this face)
can_d   = 12;
mt_len  = 40;          // (*) total length incl. encoder
mt_shaft_z = 6;        // (*) shaft centre from the gearbox front end
sp_r    = 3.5;         // spool drum radius (smaller = more tension, less speed)
sp_w    = 6;
sp_fl_r = 5.5;
u_t     = 30;          // tendon position, radial, in each motor's frame

// ---------------- coupling (same as v0.3) ----------------
cp_r = 21;  cp_e = 1.0;  cp_pitch = 3;  cp_len = 9.5;  sock_len = 10.5;
hub_r = 11;  hub_bore = 8;  fl_r = 15;  fl_t = 7.5;  collar_grip = 5.5;
face_or_id = 20;  face_or_cs = 1.5;
key_d = 2;  key_r = 13.6;  key_a = 90;

// ---------------- rings, skin, clamp nuts ----------------
land_d   = 76;  land_len = 14;
ct_r = 39.2;  ct_e = 0.8;  ct_pitch = 3;  ct_len = 12;
sq_len = 8;  sq_squeeze = 0.4;  nut_od = 88;
pod_r    = 38.3;
skin_t   = 2.5;
skin_interf = 0.5;
skin_mid_od = 94;
skin_prestretch = 0.35;   // body part of the skin is cast this much shorter, then stretched on (keeps the inner side of a 30 deg bend taut)
bead_r = 0.9;  gr_w = 3;  gr_dp = 1.0;
mk_rings = 7;  mk_per_ring = 16;  mk_r = 0.9;

// ---------------- printed TPU TRIANGLE-TILE skin (alternative to the cast silicone skin) ----------------
// Flat inside: 1.2 mm triangular tiles joined by thin V fold-joints that stand OUT of the surface.
// The folds have spare material, so the skin bends by folds opening/closing, not by stretching TPU.
// One edge family runs along the body (prints vertically); the other two run at +-60 deg and do the bending.
// No fold runs around the body, so everything prints without supports (front end down).
tri_nu     = 16;     // columns around: 16 puts the tendons + wires behind axial folds (no tile hidden behind a spring)
tri_rlat   = 40.6;   // radius the lattice is laid out at (sets tile size with tri_nu)
tri_bulge  = 3;      // inner surface grows this much at mid-body (sim bulb, OD ~90 across the folds)
tri_gap    = 0.5;    // tile inner face sits this far outside the land at the ends
tri_t      = 1.2;    // tile thickness
tri_th     = 0.5;    // fold wall thickness (one wide perimeter).  Stiffness ~ t^3: the main softness knob
tri_w      = 4;      // fold width at the surface
tri_h      = 2.7;    // fold height (outward).  2h/w <= ~1.4 keeps the +-60 deg folds printable
tri_sleeve_t = 2.2;  // clamp sleeves (seal with RTV on the land; the clamp nut retains)
mk_len     = 2.2;  mk_d = 2.0;      // cone marker on every tile, tilted 45 deg towards the rear camera
tri_res    = 0.6;    // mesh size (mm) for the skin polyhedron
// ---------------- front camera (in the pod, looking back along the body) ----------------
front_cam  = true;
fc_lens_r  = 7.5;    // lens barrel hole; lens tip sits flush with the pod's rear face (z_l0p)
// ---------------- camera ----------------
cam_w = 21.5;  cam_h = 18;  cam_pocket = 1.5;      // use a >= 180 deg fisheye on both cameras
led_r = 24;  led_az = [90, 180, 270];  led_d = 3.2;

// ---------------- hardware ----------------
ins_r = 2.1;  m3_r = 1.7;
