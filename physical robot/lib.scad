// =====================================================================
//  Tactile Snake - CONTINUUM module (v0.5) : GEOMETRY LIBRARY
// =====================================================================
include <params.scad>

// ---------------- stations ----------------
z_sb  = sock_len;                  // socket bottom = rear mating face
z_l0r = z_sb + shoulder_len;       // rear seat starts (skin band butts against the shoulder here)
z_l1r = z_l0r + band_len;          // body starts
z_bk1 = z_sb + rear_bk;            // rear camera bulkhead front face
z_l0p = z_l1r + body_len;          // body ends, pod seat starts
z_l1p = z_l0p + band_len;          // pod seat ends at the shoulder
z_bh1 = z_l0p + 4;                 // pod bulkhead front = motor bay start
z_pf  = z_bh1 + mt_len + 1;        // pod front rim (O-ring face)
z_fp  = z_pf + fp_t;               // front plate face
z_c1  = z_fp + 4 + 2 + collar_grip + cp_len;
z_mate= z_c1 + 0.5;
z_c0  = z_c1 - cp_len - collar_grip;
pitch = z_mate - z_sb;
r_sh  = r_seat + band_t;           // shoulder radius = skin band outer radius (flush)
pod_r = r_sh;
z_ins_r = z_l0r + scr_from_shoulder;     // rear band screws
z_ins_p = z_l1p - scr_from_shoulder;     // front band screws

// motors
u_c   = u_t - sp_r - tendon_d/2;
t_sp  = gb_t/2 + 0.5 + 1 + sp_w/2;
R_t   = sqrt(u_t*u_t + t_sp*t_sp);
a_t   = atan2(t_sp, u_t);
function mot_az(i) = tendon_az[i] - a_t;
z_gb1 = z_pf - 0.5;
z_sh  = z_gb1 - mt_shaft_z;

// spacers
sp_gap = (body_len - n_spacers*spacer_t)/(n_spacers + 1);
function spacer_s(k) = (k*sp_gap + (k - 0.5)*spacer_t)/body_len;

echo(str("MODULE PITCH = ", pitch, " mm; body ", body_len, " mm; tendon radius ", R_t, " mm"));

// ---------------- helpers ----------------
module tube_z(z0, z1, r) translate([0, 0, z0]) cylinder(h = z1 - z0, r = r);
module ring_z(z0, z1, ro, ri) difference() { tube_z(z0, z1, ro); tube_z(z0 - 0.01, z1 + 0.01, ri); }
module box(x0, x1, y0, y1, z0, z1) translate([x0, y0, z0]) cube([x1 - x0, y1 - y0, z1 - z0]);
module at_polar(r, a) rotate([0, 0, a]) translate([r, 0, 0]) children();
module face_oring_cut(z_face, id, cs) ring_z(z_face - 0.75*cs, z_face + 0.01, id/2 + 1.4*cs, id/2);
module face_groove(z_face, ri, ro, dp, up = true)          // annular face groove, opening at +z (up) or -z
    if (up) ring_z(z_face - dp, z_face + 0.01, ro, ri); else ring_z(z_face - 0.01, z_face + dp, ro, ri);
module seat_oring(zc) ring_z(zc - or_w/2, zc + or_w/2, r_seat + 1, r_seat - or_dp);      // groove under a skin band
module radial_insert(a, z) rotate([0, 0, a]) translate([r_seat - ins_depth, 0, z]) rotate([0, 90, 0])
    cylinder(h = ins_depth + 3, r = ins_hole_r, $fn = 20);
module ecc_thread(z0, len, r, e, pitch)
    translate([0, 0, z0]) linear_extrude(height = len, twist = -360*len/pitch, slices = ceil(48*len/pitch), convexity = 4)
        translate([e, 0]) circle(r = r, $fn = 120);
module knurl(z0, z1, r, n = 30) for (i = [0:n - 1]) rotate([0, 0, i*360/n]) translate([r + 0.6, 0, z0 - 1]) cylinder(h = z1 - z0 + 2, r = 1.6);

// =====================================================================
//  REAR RING: socket, rear camera bulkhead (holds the band inserts), tendon anchors, skin seat
// =====================================================================
module anchor_cut(az, hole_r, win) rotate([0, 0, az]) {
    translate([R_t, 0, 0]) {
        tube_z(z_l1r - seat_end, z_l1r + 1, spring_od/2 + 0.25);       // spring seat
        tube_z(z_bk1 + 3, z_l1r + 1, hole_r);                          // tendon / wire hole
    }
    box(R_t - 7, R_t + 0.5, -win, win, z_bk1 - 0.01, z_bk1 + 3.5);      // window: knot / crimp bead sits here
}
module rear_ring() difference() {
    union() {
        tube_z(0, z_sb + 0.01, 27);
        tube_z(z_sb, z_l0r + 0.01, r_sh);                                      // shoulder (flush with the skin band)
        tube_z(z_l0r, z_l1r, r_seat);                                          // seat for the skin band
    }
    ecc_thread(-1, sock_len + 1, cp_r + clr, cp_e, cp_pitch);                  // female socket
    difference() {                                                             // cavity, leaving 5 bosses
        tube_z(z_bk1, z_l1r + 1, r_seat - 3);
        for (az = concat(tendon_az, [wire_az])) at_polar(R_t, az) tube_z(z_bk1 - 1, z_l1r + 2, 4.5);
    }
    for (az = tendon_az) anchor_cut(az, 0.8, 2);
    anchor_cut(wire_az, 2.75, 3);
    tube_z(z_sb - 0.01, z_sb + 2, 9);                                          // connector recess
    at_polar(key_r, key_a) tube_z(z_sb - 0.01, z_sb + 4, key_d/2 + 0.05);
    hull() {                                                                   // slanted wire pass
        translate([0, -5, z_sb - 0.01]) cylinder(h = 0.01, r = 2);
        translate([0, -13, z_bk1]) cylinder(h = 0.02, r = 2);
    }
    translate([-cam_w/2, -cam_h/2, z_bk1 - cam_pocket]) cube([cam_w, cam_h, cam_pocket + 1]);
    for (a = led_az) at_polar(led_r, a) tube_z(z_bk1 - 2.5, z_bk1 + 1, led_d/2);
    seat_oring(z_l1r - 3);                                                     // O-ring: body side of the screws
    for (a = scr_az) radial_insert(a, z_ins_r);                                // into the solid bulkhead
}

// =====================================================================
//  SPACER RING (clear acrylic, laser cut from spacer_2d, or clear resin)
// =====================================================================
module spacer_2d() difference() {
    circle(r = spacer_ro);
    circle(r = spacer_ri);
    for (az = tendon_az) at_polar(R_t, az) circle(r = tendon_d/2 + 0.6);
    at_polar(R_t, wire_az) circle(r = 3);
}
module spacer_local() difference() {
    translate([0, 0, -spacer_t/2]) linear_extrude(height = spacer_t) spacer_2d();
    for (az = tendon_az, s = [-1, 1]) at_polar(R_t, az)
        translate([0, 0, s > 0 ? spacer_t/2 - seat_mid : -spacer_t/2 - 0.01]) cylinder(h = seat_mid + 0.01, r = spring_od/2 + 0.25);
}

// =====================================================================
//  POD: skin seat + shoulder, bulkhead, 4 motor pockets, front camera, front O-ring face
// =====================================================================
module motor_pocket(i) rotate([0, 0, mot_az(i)]) {
    box(u_c - can_d/2 - 0.2, u_c + can_d/2 + 0.2, -can_d/2 - 0.2, can_d/2 + 0.2, z_bh1, z_pf + 1);
    box(u_c - sp_fl_r - 0.7, u_c + sp_fl_r + 0.7, gb_t/2, gb_t/2 + 0.5 + sp_w + 2 + 0.7, z_sh - sp_fl_r - 1.5, z_pf + 1);
    translate([u_t, t_sp, 0]) tube_z(z_l0p - 1, z_sh, 1.0);
}
module pod() difference() {
    union() {
        tube_z(z_l0p, z_l1p + 0.01, r_seat);
        tube_z(z_l1p, z_pf, pod_r);
    }
    for (i = [0:3]) motor_pocket(i);
    tube_z(z_bh1, z_pf + 1, 9);                                                // cable bore / service loop
    if (front_cam) {
        tube_z(z_l0p - 1, z_l0p + 10.5, fc_lens_r);
        translate([-cam_w/2 - 0.5, -cam_h/2 - 0.5, z_l0p + 10.5]) cube([cam_w + 1, cam_h + 1, 9]);
        for (a = led_az) at_polar(led_r, a) tube_z(z_l0p - 1, z_bh1 + 1, led_d/2);
    }
    for (az = tendon_az) at_polar(R_t, az) tube_z(z_l0p - 0.01, z_l0p + seat_end, spring_od/2 + 0.25);
    at_polar(R_t, wire_az) tube_z(z_l0p - 1, z_bh1 + 1, 2.75);
    hull() { at_polar(R_t - 2, wire_az) tube_z(z_bh1 - 0.5, z_bh1 + 3, 2.75); tube_z(z_bh1 - 0.5, z_bh1 + 3, 6); }
    for (a = pod_scr_az) at_polar(32, a) tube_z(z_pf - 6, z_pf + 1, ins_r);
    seat_oring(z_l0p + 3);                                                     // O-ring: body side of the screws
    for (a = scr_az) radial_insert(a, z_ins_p);
    face_groove(z_pf, 36.85, 38.95, or_dp);                                    // front plate seal (73 x 1.5)
}

// =====================================================================
//  SPOOLS, FRONT PLATE, HUB, COLLAR
// =====================================================================
module spool_local() difference() {
    union() {
        cylinder(h = 1, r = sp_fl_r);
        cylinder(h = sp_w + 2, r = sp_r);
        translate([0, 0, sp_w + 1]) cylinder(h = 1, r = sp_fl_r);
    }
    difference() {
        translate([0, 0, -1]) cylinder(h = sp_w + 4, r = 1.55);
        translate([1.05, -2, -2]) cube([2, 4, sp_w + 6]);
    }
    translate([0, 0, 1 + sp_w/2]) rotate([0, 90, 0]) cylinder(h = 2*sp_r + 2, r = tendon_d/2 + 0.25, center = true);
    translate([0, 0, 1 + sp_w/2]) rotate([90, 0, 0]) cylinder(h = 2*sp_r + 2, r = 0.9, center = true);
}
module spool(i) rotate([0, 0, mot_az(i)]) translate([u_c, gb_t/2 + 0.5, z_sh]) rotate([-90, 0, 0]) spool_local();

module front_plate() difference() {
    tube_z(z_pf, z_fp, pod_r);
    tube_z(z_pf - 1, z_fp + 1, 8.5);
    for (a = pod_scr_az) at_polar(32, a) { tube_z(z_pf - 1, z_fp + 1, m3_r); tube_z(z_fp - 2, z_fp + 1, 4); }   // sealing-washer counterbore
    for (a = [0, 120, 240]) at_polar(hub_scr_r, a) tube_z(z_fp - 4, z_fp + 1, ins_r);                         // blind inserts for the hub
    face_groove(z_fp, 9.5, 11.6, or_dp);                                        // hub seal (20 x 1.5), inside the hub screws
}
module hub() difference() {
    union() {
        tube_z(z_fp, z_fp + 4, hub_base_r);
        tube_z(z_fp + 3.99, z_mate - fl_t + 0.01, hub_r);
        tube_z(z_mate - fl_t, z_mate, fl_r);
    }
    tube_z(z_fp - 1, z_mate + 1, hub_bore);
    tube_z(z_mate - 6, z_mate + 1, 9);
    face_oring_cut(z_mate, face_or_id, face_or_cs);
    at_polar(key_r, key_a) tube_z(z_mate - 4, z_mate + 1, key_d/2 + 0.05);
    for (a = [0, 120, 240]) at_polar(hub_scr_r, a) {
        tube_z(z_fp - 1, z_fp + 5, m3_r);
        translate([0, 0, z_fp + 4 - 1.7]) cylinder(h = 1.71, r1 = m3_r, r2 = m3_r + 1.7);
    }
}
module collar() difference() {
    union() {
        ecc_thread(z_c1 - cp_len, cp_len, cp_r, cp_e, cp_pitch);
        tube_z(z_c0, z_c1 - cp_len + 0.01, 25);
    }
    tube_z(z_c0 + 2.5, z_c1 + 1, fl_r + 0.4);
    tube_z(z_c0 - 1, z_c0 + 2.51, hub_r + 0.4);
    knurl(z_c0, z_c1 - cp_len, 25, 24);
}

// =====================================================================
//  BENT-POSE MAP (constant curvature): bend th deg towards azimuth ph, body length l
// =====================================================================
function arc_o(s, th, ph, l) = abs(th) < 0.01 ? [0, 0, l*s] :
    let(rho = l/(th*PI/180), a = th*s) [rho*(1 - cos(a))*cos(ph), rho*(1 - cos(a))*sin(ph), rho*sin(a)];
function rotp(k, a, p) = p*cos(a) + cross(k, p)*sin(a) + k*(k*p)*(1 - cos(a));
function arc_pt(s, th, ph, l, p) = [0, 0, z_l1r] + arc_o(s, th, ph, l) + rotp([-sin(ph), cos(ph), 0], th*s, p);
module at_arc(s, th, ph, l) translate([0, 0, z_l1r] + arc_o(s, th, ph, l)) rotate(a = th*s, v = [-sin(ph), cos(ph), 0]) children();

// =====================================================================
//  PRINTED TPU TRIANGLE-TILE SKIN
//  One polyhedron from a height field on the (bulged) cylinder, in PRINTED coordinates
//  z = 0 .. tri_L (tri_pre longer than the body); mounted / posed through arc_pt(z/tri_L).
//    inner surface = base radius + fold profile y(d), d = distance to the nearest lattice line
//    outer surface = inner + thickness (tile, or fold wall corrected for its slope)
// =====================================================================
tri_L  = body_len + tri_pre;
tri_da = 360/tri_nu;
tri_du = 2*PI*tri_rlat/tri_nu;
tri_S  = tri_du*2/sqrt(3);
tri_w  = tri_wf*tri_S;
tri_k  = tan(tri_beta);                                           // steepest flank slope
tri_n1 = sqrt(1 + tri_round*tri_round) - tri_round;               // rounding normaliser
tri_h  = tri_k*tri_w/2*tri_n1;                                    // fold height (keeps max slope = tri_k)
function tri_fr(x, p) = abs(x - p*round(x/p));
function tri_d(z, ps) = let(u = ps*PI/180*tri_rlat)
    min(tri_fr(u, tri_du), min(tri_fr(-0.5*u + sqrt(3)/2*z, tri_du), tri_fr(0.5*u + sqrt(3)/2*z, tri_du)));
function tri_rb(z) = r_seat + tri_gap + tri_bulge*sin(180*min(max(z, 0), tri_L)/tri_L);
function tri_y(d) = let(x = 2*d/tri_w) x < 1 ? tri_h*(1 - (sqrt(x*x + tri_round*tri_round) - tri_round)/tri_n1) : 0;
function tri_sl(d) = let(x = 2*d/tri_w) x < 1 ? tri_h*2/tri_w*x/sqrt(x*x + tri_round*tri_round)/tri_n1 : 0;
function tri_tk(d) = d < tri_w/2 ? tri_th*sqrt(1 + pow(tri_sl(d), 2))
                   : d < tri_w/2 + 0.4 ? tri_th + (tri_t - tri_th)*(d - tri_w/2)/0.4 : tri_t;
function tri_r(z, ps, side) = let(d = tri_d(z, ps)) tri_rb(z) + tri_y(d) + (side > 0 ? tri_tk(d) : 0);
function tri_pt(z, ps, side, th, ph, l, bent) = let(r = tri_r(z, ps, side), p = [r*cos(ps), r*sin(ps), 0])
    bent ? arc_pt(z/tri_L, th, ph, l, p) : p + [0, 0, z];
function hf_io(i, j, np) = i*np + (j % np);
function hf_ii(i, j, np, nz) = nz*np + i*np + (j % np);

echo(str("SKIN: ", tri_nu, " columns, tile side ", tri_S, " mm, fold ", tri_w, " wide x ", tri_h,
         " tall, printed ", tri_L, " mm (mounted ", body_len, ")"));

module tri_wall(z0, z1, th, ph, l, bent) {
    nz = ceil((z1 - z0)/tri_res) + 1;
    np = tri_nu*ceil(tri_du/tri_res);
    pts = concat(
        [for (i = [0:nz - 1], j = [0:np - 1]) tri_pt(z0 + i*(z1 - z0)/(nz - 1), j*360/np,  1, th, ph, l, bent)],
        [for (i = [0:nz - 1], j = [0:np - 1]) tri_pt(z0 + i*(z1 - z0)/(nz - 1), j*360/np, -1, th, ph, l, bent)]);
    faces = concat(
        [for (i = [0:nz - 2], j = [0:np - 1]) [hf_io(i, j, np), hf_io(i + 1, j, np), hf_io(i + 1, j + 1, np), hf_io(i, j + 1, np)]],
        [for (i = [0:nz - 2], j = [0:np - 1]) [hf_ii(i, j, np, nz), hf_ii(i, j + 1, np, nz), hf_ii(i + 1, j + 1, np, nz), hf_ii(i + 1, j, np, nz)]],
        [for (j = [0:np - 1]) [hf_io(0, j, np), hf_io(0, j + 1, np), hf_ii(0, j + 1, np, nz), hf_ii(0, j, np, nz)]],
        [for (j = [0:np - 1]) [hf_io(nz - 1, j, np), hf_ii(nz - 1, j, np, nz), hf_ii(nz - 1, j + 1, np, nz), hf_io(nz - 1, j + 1, np)]]);
    polyhedron(points = pts, faces = faces, convexity = 10);
}

// tile centroids [z, psi] (printed coordinates): two tiles per column pair per lattice row
function tri_tiles(z0, z1) = [for (i = [0:tri_nu - 1], j = [-1:ceil(tri_L/tri_S) + 1], lr = [0, 1])
    let(zc = j*tri_S + ((i + lr) % 2)*tri_S/2 + tri_S/2, ps = (i + (lr == 0 ? 1/3 : 2/3))*tri_da)
    if (zc > z0 + tri_S/4 && zc < z1 - tri_S/4) [zc, ps]];
module mk_shape() cylinder(h = mk_len + 0.3, d1 = mk_d, d2 = 0.45*mk_d, $fn = 12);
module tri_marker(zc, ps, th, ph, l, bent) {
    r = tri_r(zc, ps, -1) + 0.3;
    if (bent) at_arc(zc/tri_L, th, ph, l) rotate([0, 0, ps]) translate([r, 0, 0]) rotate([0, -(180 - mk_lean), 0]) mk_shape();
    else translate([0, 0, zc]) rotate([0, 0, ps]) translate([r, 0, 0]) rotate([0, -(180 - mk_lean), 0]) mk_shape();
}
module tri_markers(z0, z1, th, ph, l, bent) for (t = tri_tiles(z0, z1)) tri_marker(t[0], t[1], th, ph, l, bent);

// skin bands: sit on the seats, butt against the shoulders, flush outside; radial M2.5 screws
module band_holes(z) for (a = scr_az) rotate([0, 0, a]) {
    translate([r_seat - 1, 0, z]) rotate([0, 90, 0]) cylinder(h = band_t + 2, r = band_hole_r, $fn = 16);
    translate([r_sh - band_cb_d, 0, z]) rotate([0, 90, 0]) cylinder(h = band_cb_d + 1, r = band_cb_r, $fn = 24);
}
module tri_rear_band()  difference() { ring_z(z_l0r, z_l1r + 0.6, r_sh, r_seat); band_holes(z_ins_r); }
module tri_front_band() difference() { ring_z(z_l0p - 0.6, z_l1p, r_sh, r_seat); band_holes(z_ins_p); }

// mounted / posed preview, or as printed (as_printed = true: straight, tri_pre longer)
module skin_tpu(th = 0, ph = 0, comp = 0, as_printed = false) {
    l = body_len - comp;
    union() {
        tri_rear_band();
        if (as_printed) {
            translate([0, 0, z_l1r]) { tri_wall(0, tri_L, 0, 0, 0, false); tri_markers(0, tri_L, 0, 0, 0, false); }
            translate([0, 0, tri_L - body_len]) tri_front_band();
        } else {
            tri_wall(0, tri_L, th, ph, l, true);
            tri_markers(0, tri_L, th, ph, l, true);
            at_arc(1, th, ph, l) translate([0, 0, -z_l0p]) tri_front_band();
        }
    }
}
// two lattice rows between rigid rings: print first, press tiles on a kitchen scale, flex it, leak-test it
module tpu_coupon() union() {
    tri_wall(0, 2*tri_S, 0, 0, 0, false);
    tri_markers(0, 2*tri_S, 0, 0, 0, false);
    ring_z(-4, 0.6, r_seat + tri_gap + 3, r_seat - 1);
    ring_z(2*tri_S - 0.6, 2*tri_S + 4, tri_rb(2*tri_S) + 3, r_seat - 1);
}

// =====================================================================
//  ASSEMBLY PREVIEW
// =====================================================================
module xn20_dummy(i) rotate([0, 0, mot_az(i)]) {
    color("DimGray") translate([u_c, 0, 0]) tube_z(z_gb1 - mt_len, z_gb1 - gb_ax, can_d/2);
    color("Gray") box(u_c - gb_u/2, u_c + gb_u/2, -gb_t/2, gb_t/2, z_gb1 - gb_ax, z_gb1);
}
module front_group() {
    color("Gainsboro") pod();
    for (i = [0:3]) { xn20_dummy(i); color("Orange") spool(i); }
    color("LightSteelBlue") front_plate();
    color("Gainsboro") hub();
    color("SteelBlue") collar();
}
module tendon_line(az, th, ph, l) {
    p = [R_t*cos(az), R_t*sin(az), 0];
    pts = concat([[R_t*cos(az), R_t*sin(az), z_bk1 + 3.5]],
                 [for (k = [0:n_spacers + 1]) arc_pt(k/(n_spacers + 1), th, ph, l, p)],
                 [arc_pt(1, th, ph, l, p + [0, 0, z_sh - z_l0p])]);
    color("Red") for (k = [0:len(pts) - 2]) hull() { translate(pts[k]) sphere(r = 0.5, $fn = 8); translate(pts[k + 1]) sphere(r = 0.5, $fn = 8); }
    color("Silver", 0.5) for (k = [1:len(pts) - 3]) hull() { translate(pts[k]) sphere(r = spring_od/2, $fn = 10); translate(pts[k + 1]) sphere(r = spring_od/2, $fn = 10); }
}
module snake_module(th = 0, ph = 0, comp = 0, skin = true) {
    l = body_len - comp;
    color("Gainsboro") rear_ring();
    color("DeepSkyBlue") translate([-cam_w/2, -cam_h/2, z_bk1 - cam_pocket]) cube([cam_w, cam_h, 12]);
    if (front_cam) at_arc(1, th, ph, l) color("DeepSkyBlue") translate([-cam_w/2, -cam_h/2, 0]) cube([cam_w, cam_h, 12]);
    for (k = [1:n_spacers]) color("LightCyan", 0.6) at_arc(spacer_s(k), th, ph, l) spacer_local();
    for (az = tendon_az) tendon_line(az, th, ph, l);
    at_arc(1, th, ph, l) translate([0, 0, -z_l0p]) front_group();
    if (skin) color("DimGray", 0.45) skin_tpu(th, ph, comp);
}
