// =====================================================================
//  Tactile Snake - CONTINUUM module (v0.4) : GEOMETRY LIBRARY
// =====================================================================
include <params.scad>

// ---------------- stations ----------------
z_sb  = sock_len;                  // socket bottom = rear mating face
z_bk1 = z_sb + 5;                  // camera bulkhead front face
z_l0r = z_sb + ct_len;             // rear land
z_l1r = z_l0r + land_len;          // body starts (rear ring front face)
z_l0p = z_l1r + body_len;          // body ends (pod rear face)
z_l1p = z_l0p + land_len;
z_bh1 = z_l0p + 4;                 // pod bulkhead front = motor bay start
z_pf  = z_bh1 + mt_len + 1;        // pod front rim
z_fp  = z_pf + 4;                  // front plate face
z_c1  = z_fp + 4 + 2 + collar_grip + cp_len;
z_mate= z_c1 + 0.5;
z_c0  = z_c1 - cp_len - collar_grip;
pitch = z_mate - z_sb;

li_r = land_d/2 - skin_interf;
lo_r = li_r + skin_t;

// motors
u_c   = u_t - sp_r - tendon_d/2;             // motor axis radius
t_sp  = gb_t/2 + 0.5 + 1 + sp_w/2;           // spool drum centre (tangential)
R_t   = sqrt(u_t*u_t + t_sp*t_sp);           // tendon radius in the body
a_t   = atan2(t_sp, u_t);
function mot_az(i) = tendon_az[i] - a_t;     // motor centre-line so the tendon lands on tendon_az
z_gb1 = z_pf - 0.5;
z_sh  = z_gb1 - mt_shaft_z;

// spacers
sp_gap = (body_len - n_spacers*spacer_t)/(n_spacers + 1);
function spacer_s(k) = (k*sp_gap + (k - 0.5)*spacer_t)/body_len;    // k = 1..n, fraction along the body

echo(str("MODULE PITCH = ", pitch, " mm; body ", body_len, " mm; tendon radius ", R_t,
         " mm; spacer gap ", sp_gap, " mm"));

// ---------------- helpers ----------------
module tube_z(z0, z1, r) translate([0, 0, z0]) cylinder(h = z1 - z0, r = r);
module ring_z(z0, z1, ro, ri) difference() { tube_z(z0, z1, ro); tube_z(z0 - 0.01, z1 + 0.01, ri); }
module box(x0, x1, y0, y1, z0, z1) translate([x0, y0, z0]) cube([x1 - x0, y1 - y0, z1 - z0]);
module at_polar(r, a) rotate([0, 0, a]) translate([r, 0, 0]) children();
function rev(v) = [for (i = [len(v) - 1:-1:0]) v[i]];
module face_oring_cut(z_face, id, cs) ring_z(z_face - 0.75*cs, z_face + 0.01, id/2 + 1.4*cs, id/2);
module groove(zc, d) ring_z(zc - gr_w/2, zc + gr_w/2, d/2 + 1, d/2 - gr_dp);
module ecc_thread(z0, len, r, e, pitch)
    translate([0, 0, z0]) linear_extrude(height = len, twist = -360*len/pitch, slices = ceil(48*len/pitch), convexity = 4)
        translate([e, 0]) circle(r = r, $fn = 120);
module knurl(z0, z1, r, n = 30) for (i = [0:n - 1]) rotate([0, 0, i*360/n]) translate([r + 0.6, 0, z0 - 1]) cylinder(h = z1 - z0 + 2, r = 1.6);

// =====================================================================
//  REAR RING: socket, camera bulkhead, tendon anchors, clamp thread, land
// =====================================================================
module anchor_cut(az, hole_r, win) rotate([0, 0, az]) {
    translate([R_t, 0, 0]) {
        tube_z(z_l1r - seat_end, z_l1r + 1, spring_od/2 + 0.25);       // spring seat
        tube_z(z_bk1 + 3, z_l1r + 1, hole_r);                          // tendon / wire hole
    }
    box(R_t - 7, R_t + 0.5, -win, win, z_bk1 + 3, z_bk1 + 9);           // window to tie off / feed wires
}
module rear_ring() difference() {
    union() {
        tube_z(0, z_sb + 0.01, 27);
        ecc_thread(z_sb, ct_len, ct_r, ct_e, ct_pitch);
        tube_z(z_l0r, z_l1r, land_d/2);
    }
    ecc_thread(-1, sock_len + 1, cp_r + clr, cp_e, cp_pitch);                  // female socket
    difference() {                                                             // cavity, leaving 5 bosses
        tube_z(z_bk1, z_l1r + 1, land_d/2 - 3);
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
    groove(z_l0r + 3, land_d);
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
module spacer_local() difference() {     // centred on z = 0
    translate([0, 0, -spacer_t/2]) linear_extrude(height = spacer_t) spacer_2d();
    for (az = tendon_az, s = [-1, 1]) at_polar(R_t, az)
        translate([0, 0, s > 0 ? spacer_t/2 - seat_mid : -spacer_t/2 - 0.01]) cylinder(h = seat_mid + 0.01, r = spring_od/2 + 0.25);
}

// =====================================================================
//  POD: land, bulkhead with spring seats, 4 motor pockets, clamp thread
// =====================================================================
module motor_pocket(i) rotate([0, 0, mot_az(i)]) {
    box(u_c - can_d/2 - 0.2, u_c + can_d/2 + 0.2, -can_d/2 - 0.2, can_d/2 + 0.2, z_bh1, z_pf + 1);
    box(u_c - sp_fl_r - 0.7, u_c + sp_fl_r + 0.7, gb_t/2, gb_t/2 + 0.5 + sp_w + 2 + 0.7, z_sh - sp_fl_r - 1.5, z_pf + 1);
    translate([u_t, t_sp, 0]) tube_z(z_l0p - 1, z_sh, 1.0);                    // tendon channel
}
module pod() difference() {
    union() {
        tube_z(z_l0p, z_l1p + 0.01, land_d/2);
        tube_z(z_l1p, z_pf, pod_r);
        ecc_thread(z_l1p, ct_len, ct_r, ct_e, ct_pitch);
    }
    for (i = [0:3]) motor_pocket(i);
    tube_z(z_bh1, z_pf + 1, 9);                                                // wire service loop
    if (front_cam) {
        tube_z(z_l0p - 1, z_l0p + 10.5, fc_lens_r);                            // lens, tip flush with the pod's rear face
        translate([-cam_w/2 - 0.5, -cam_h/2 - 0.5, z_l0p + 10.5]) cube([cam_w + 1, cam_h + 1, 9]);   // board + connector, between the motors
        for (a = led_az) at_polar(led_r, a) tube_z(z_l0p - 1, z_bh1 + 1, led_d/2);
    }
    for (az = tendon_az) at_polar(R_t, az) tube_z(z_l0p - 0.01, z_l0p + seat_end, spring_od/2 + 0.25);
    at_polar(R_t, wire_az) tube_z(z_l0p - 1, z_bh1 + 1, 2.75);
    hull() { at_polar(R_t - 2, wire_az) tube_z(z_bh1 - 0.5, z_bh1 + 3, 2.75); tube_z(z_bh1 - 0.5, z_bh1 + 3, 6); }
    for (a = [81, 171, 261]) at_polar(32, a) tube_z(z_pf - 6, z_pf + 1, ins_r);
    groove(z_l1p - 3, land_d);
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
    difference() {                                                             // 3 mm D-bore
        translate([0, 0, -1]) cylinder(h = sp_w + 4, r = 1.55);
        translate([1.05, -2, -2]) cube([2, 4, sp_w + 6]);
    }
    translate([0, 0, 1 + sp_w/2]) rotate([0, 90, 0]) cylinder(h = 2*sp_r + 2, r = tendon_d/2 + 0.25, center = true);
    translate([0, 0, 1 + sp_w/2]) rotate([90, 0, 0]) cylinder(h = 2*sp_r + 2, r = 0.9, center = true);   // M2 grub
}
module spool(i) rotate([0, 0, mot_az(i)]) translate([u_c, gb_t/2 + 0.5, z_sh]) rotate([-90, 0, 0]) spool_local();

module front_plate() difference() {
    tube_z(z_pf, z_fp, pod_r);
    tube_z(z_pf - 1, z_fp + 1, 8.5);
    for (a = [81, 171, 261]) at_polar(32, a) { tube_z(z_pf - 1, z_fp + 1, m3_r); tube_z(z_fp - 1.8, z_fp + 1, 3); }
    for (a = [0, 120, 240]) at_polar(12.5, a) tube_z(z_fp - 3.8, z_fp + 1, ins_r);
}
module hub() difference() {
    union() {
        tube_z(z_fp, z_fp + 4, fl_r);
        tube_z(z_fp + 3.99, z_mate - fl_t + 0.01, hub_r);
        tube_z(z_mate - fl_t, z_mate, fl_r);
    }
    tube_z(z_fp - 1, z_mate + 1, hub_bore);
    tube_z(z_mate - 6, z_mate + 1, 9);
    face_oring_cut(z_mate, face_or_id, face_or_cs);
    at_polar(key_r, key_a) tube_z(z_mate - 4, z_mate + 1, key_d/2 + 0.05);
    for (a = [0, 120, 240]) at_polar(12.5, a) {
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
//  CLAMP NUTS
// =====================================================================
module clamp_nut_rear() difference() {
    tube_z(z_sb, z_l0r + sq_len, nut_od/2);
    ecc_thread(z_sb - 1, ct_len + 1.01, ct_r + clr, ct_e, ct_pitch);
    translate([0, 0, z_l0r - 0.01]) cylinder(h = sq_len + 0.02, r1 = lo_r - sq_squeeze, r2 = lo_r + 0.4);
    knurl(z_sb, z_l0r + sq_len, nut_od/2, 36);
}
module clamp_nut_front() difference() {
    tube_z(z_l1p - sq_len, z_l1p + ct_len, nut_od/2);
    ecc_thread(z_l1p - 0.01, ct_len + 1, ct_r + clr, ct_e, ct_pitch);
    translate([0, 0, z_l1p - sq_len - 0.01]) cylinder(h = sq_len + 0.02, r1 = lo_r + 0.4, r2 = lo_r - sq_squeeze);
    knurl(z_l1p - sq_len, z_l1p + ct_len, nut_od/2, 36);
}

// =====================================================================
//  SKIN: rest shape, and the shorter cast shape that is stretched onto the frame
// =====================================================================
L_cast  = body_len/(1 + skin_prestretch);
rmid_c  = skin_mid_od/2*sqrt(1 + skin_prestretch);
t_cast  = skin_t*sqrt(1 + skin_prestretch);
function sk_ro(s, L, rm) = lo_r + (rm - lo_r)*sin(180*s/L);
function sk_outer(L, rm, n = 48) = concat([[lo_r, z_l0r], [lo_r, z_l1r]],
    [for (i = [1:n - 1]) [sk_ro(L*i/n, L, rm), z_l1r + L*i/n]],
    [[lo_r, z_l1r + L], [lo_r, z_l1r + L + land_len]]);
function sk_inner(L, rm, t, n = 48) = concat([[li_r, z_l0r], [li_r, z_l1r]],
    [for (i = [1:n - 1]) [sk_ro(L*i/n, L, rm) - t, z_l1r + L*i/n]],
    [[li_r, z_l1r + L], [li_r, z_l1r + L + land_len]]);
module bead_torus(zc) translate([0, 0, zc]) rotate_extrude($fn = 120) translate([li_r + 0.25, 0]) circle(r = bead_r, $fn = 20);
module marker(i, j, L, rm, t) {
    s = L*(i + 1)/(mk_rings + 1);
    rotate([0, 0, 360/(4*mk_per_ring) + j*360/mk_per_ring + (i % 2)*180/mk_per_ring])
        translate([sk_ro(s, L, rm) - t, 0, z_l1r + s]) sphere(r = mk_r, $fn = 14);
}
module markers(L, rm, t) for (i = [0:mk_rings - 1], j = [0:mk_per_ring - 1]) marker(i, j, L, rm, t);
module skin_shape(L, rm, t) union() {
    rotate_extrude(convexity = 4, $fn = 120) polygon(concat(sk_outer(L, rm), rev(sk_inner(L, rm, t))));
    bead_torus(z_l0r + 3);
    bead_torus(z_l1r + L + land_len - 3);
    markers(L, rm, t);
}
module skin_rest() skin_shape(body_len, skin_mid_od/2, skin_t);     // mounted silicone shape (preview)
module skin_cast() skin_shape(L_cast, rmid_c, t_cast);              // silicone, stretched on by skin_prestretch
module skin_filled() rotate_extrude(convexity = 4, $fn = 120)
    polygon(concat([[0, z_l0r]], sk_outer(L_cast, rmid_c), [[lo_r, z_l1r + L_cast + land_len + 1], [0, z_l1r + L_cast + land_len + 1]]));
zc1 = z_l1r + L_cast + land_len;
module skin_core() difference() {
    rotate_extrude(convexity = 4, $fn = 120) polygon(concat(
        [[0, z_l0r - 6], [8, z_l0r - 6], [8, z_l0r]], sk_inner(L_cast, rmid_c, t_cast), [[8, zc1], [8, zc1 + 10], [0, zc1 + 10]]));
    bead_torus(z_l0r + 3);
    bead_torus(zc1 - 3);
    markers(L_cast, rmid_c, t_cast);
    tube_z(z_l0r - 7, zc1 + 11, 2.8);
    translate([0, 0, z_l0r - 6.01]) cylinder(h = 5, r = 4.8, $fn = 6);
    translate([0, 0, zc1 + 5.01]) cylinder(h = 5, r = 4.8, $fn = 6);
}


// =====================================================================
//  PRINTED TPU TRIANGLE-TILE SKIN
//  Built as one polyhedron from a height field on the (bulged) cylinder:
//    inner surface = base radius + fold profile y(d),  d = distance to the nearest lattice line
//    outer surface = inner + thickness (tile or fold wall, corrected for the fold slope)
//  z is along the body (0 .. body_len); in a posed preview every vertex goes through arc_pt.
// =====================================================================
tri_da = 360/tri_nu;
tri_du = 2*PI*tri_rlat/tri_nu;                 // column spacing (mm of arc at tri_rlat)
tri_S  = tri_du*2/sqrt(3);                      // lattice triangle side
tri_k  = 2*tri_h/tri_w;                         // fold flank slope
function tri_fr(x, p) = abs(x - p*round(x/p));
function tri_d(z, ps) = let(u = ps*PI/180*tri_rlat)
    min(tri_fr(u, tri_du), min(tri_fr(-0.5*u + sqrt(3)/2*z, tri_du), tri_fr(0.5*u + sqrt(3)/2*z, tri_du)));
function tri_rb(z) = li_r + tri_gap + tri_bulge*sin(180*min(max(z, 0), body_len)/body_len);
function tri_y(d) = d < tri_w/2 ? tri_h*(1 - 2*d/tri_w) : 0;
function tri_tk(d) = d < tri_w/2 ? tri_th*sqrt(1 + tri_k*tri_k)
                   : d < tri_w/2 + 0.4 ? tri_th + (tri_t - tri_th)*(d - tri_w/2)/0.4 : tri_t;
function tri_r(z, ps, side) = let(d = tri_d(z, ps)) tri_rb(z) + tri_y(d) + (side > 0 ? tri_tk(d) : 0);
function tri_pt(z, ps, side, th, ph, l, bent) = let(r = tri_r(z, ps, side), p = [r*cos(ps), r*sin(ps), 0])
    bent ? arc_pt(z/body_len, th, ph, l, p) : p + [0, 0, z];
function hf_io(i, j, np) = i*np + (j % np);
function hf_ii(i, j, np, nz) = nz*np + i*np + (j % np);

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

// tile centroids: [z, psi]; two tiles per column pair per lattice row
function tri_tiles(z0, z1) = [for (i = [0:tri_nu - 1], j = [-1:ceil(body_len/tri_S) + 1], lr = [0, 1])
    let(zc = j*tri_S + ((i + lr) % 2)*tri_S/2 + tri_S/2, ps = (i + (lr == 0 ? 1/3 : 2/3))*tri_da)
    if (zc > z0 + tri_S/4 && zc < z1 - tri_S/4) [zc, ps]];
module mk_shape() cylinder(h = mk_len + 0.3, d1 = mk_d, d2 = 0.5*mk_d, $fn = 12);
module tri_marker(zc, ps, th, ph, l, bent) {
    r = tri_r(zc, ps, -1) + 0.3;
    if (bent) at_arc(zc/body_len, th, ph, l) rotate([0, 0, ps]) translate([r, 0, 0]) rotate([0, -135, 0]) mk_shape();
    else translate([0, 0, zc]) rotate([0, 0, ps]) translate([r, 0, 0]) rotate([0, -135, 0]) mk_shape();
}
module tri_markers(z0, z1, th, ph, l, bent) for (t = tri_tiles(z0, z1)) tri_marker(t[0], t[1], th, ph, l, bent);
module tri_rear_sleeve()  { ring_z(z_l0r, z_l1r + 0.6, li_r + tri_sleeve_t, li_r); bead_torus(z_l0r + 3); }
module tri_front_sleeve() { ring_z(z_l0p - 0.6, z_l1p, li_r + tri_sleeve_t, li_r); bead_torus(z_l1p - 3); }

// mounted / posed preview, or as printed (as_printed = true: straight, at the body length)
module skin_tpu(th = 0, ph = 0, comp = 0, as_printed = false) {
    l = body_len - comp;
    bent = !as_printed;
    union() {
        tri_rear_sleeve();
        if (as_printed) translate([0, 0, z_l1r]) { tri_wall(0, body_len, 0, 0, 0, false); tri_markers(0, body_len, 0, 0, 0, false); }
        else { tri_wall(0, body_len, th, ph, l, true); tri_markers(0, body_len, th, ph, l, true); }
        if (as_printed) tri_front_sleeve(); else at_arc(1, th, ph, l) translate([0, 0, -z_l0p]) tri_front_sleeve();
    }
}
// two lattice rows with rigid end rings: print first, press tiles on a kitchen scale, flex it, leak-test it
module tpu_coupon() union() {
    tri_wall(0, 2*tri_S, 0, 0, 0, false);
    tri_markers(0, 2*tri_S, 0, 0, 0, false);
    ring_z(-4, 0.6, li_r + tri_gap + 3, li_r - 1);
    ring_z(2*tri_S - 0.6, 2*tri_S + 4, tri_rb(2*tri_S) + 3, li_r - 1);
}
// slide-on cone: sits over the rear socket + clamp thread so the TPU sleeves can pass over the thread
module skin_cone() difference() {
    union() {
        tube_z(z_sb - 1, z_l0r + 0.5, 41.6);
        translate([0, 0, z_sb - 26]) cylinder(h = 25.01, r1 = 30, r2 = 41.6);
    }
    tube_z(z_sb - 1.01, z_l0r + 1, 40.6);
    translate([0, 0, z_sb - 26.01]) cylinder(h = 25.02, r1 = 28.4, r2 = 40.6);   // hollow cone, prints without bridging
}

// ---------------- molds + clamp ring (generic) ----------------
module mold_outer_half(s, z0, z1, Rm, spig_r) intersection() {
    difference() {
        union() {
            tube_z(z0 - 6, z1, Rm);
            for (sy = [-1, 1]) translate([s > 0 ? 0 : -6, sy > 0 ? Rm - 2 : -Rm - 10, z0 - 6]) cube([6, 12, z1 - z0 - 4]);
        }
        children(0);
        tube_z(z0 - 7, z0 + 0.01, spig_r + 0.15);
        for (sy = [-1, 1], zz = [z0 + 4, (z0 + z1)/2, z1 - 16])
            translate([0, sy*(Rm + 4), zz]) rotate([0, 90, 0]) cylinder(h = 20, r = 2.2, center = true);
    }
    translate([s > 0 ? 0 : -300, -300, -100]) cube([300, 600, 900]);
}
module mold_core_half(front, z_split) difference() {
    intersection() {
        children(0);
        if (front) tube_z(z_split, 1000, 300); else tube_z(-1000, z_split, 300);
    }
    for (a = [0, 120, 240]) at_polar(15, a) tube_z(z_split - 6, z_split + 6, 1.6);
}
module mold_top(z1, Rm, spig_r, r_pour) difference() {
    union() { tube_z(z1, z1 + 4, Rm + 4); ring_z(z1 - 5, z1 + 0.01, Rm + 4, Rm + 0.2); }
    tube_z(z1 - 1, z1 + 5, spig_r + 0.2);
    for (a = [0, 180]) at_polar(r_pour, a) tube_z(z1 - 1, z1 + 5, 3.5);
    for (a = [45:90:315]) at_polar(r_pour, a) tube_z(z1 - 1, z1 + 5, 1.25);
}
skin_mold_R = rmid_c + t_cast + 6;

// =====================================================================
//  BENT-POSE PREVIEW (constant curvature): bend th deg towards azimuth ph,
//  body shortened by comp mm.  Everything forward of the body follows.
// =====================================================================
function arc_o(s, th, ph, l) = abs(th) < 0.01 ? [0, 0, l*s] :
    let(rho = l/(th*PI/180), a = th*s) [rho*(1 - cos(a))*cos(ph), rho*(1 - cos(a))*sin(ph), rho*sin(a)];
function rotp(k, a, p) = p*cos(a) + cross(k, p)*sin(a) + k*(k*p)*(1 - cos(a));
function arc_pt(s, th, ph, l, p) = [0, 0, z_l1r] + arc_o(s, th, ph, l) + rotp([-sin(ph), cos(ph), 0], th*s, p);
module at_arc(s, th, ph, l) translate([0, 0, z_l1r] + arc_o(s, th, ph, l)) rotate(a = th*s, v = [-sin(ph), cos(ph), 0]) children();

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
    color("Goldenrod") clamp_nut_front();
}
module tendon_line(az, th, ph, l) {
    p = [R_t*cos(az), R_t*sin(az), 0];
    pts = concat([[R_t*cos(az), R_t*sin(az), z_bk1 + 6]],
                 [for (k = [0:n_spacers + 1]) arc_pt(k/(n_spacers + 1), th, ph, l, p)],
                 [arc_pt(1, th, ph, l, p + [0, 0, z_sh - z_l0p])]);
    color("Red") for (k = [0:len(pts) - 2]) hull() { translate(pts[k]) sphere(r = 0.5, $fn = 8); translate(pts[k + 1]) sphere(r = 0.5, $fn = 8); }
    color("Silver", 0.5) for (k = [1:len(pts) - 3]) hull() { translate(pts[k]) sphere(r = spring_od/2, $fn = 10); translate(pts[k + 1]) sphere(r = spring_od/2, $fn = 10); }
}
module snake_module(th = 0, ph = 0, comp = 0, skin = true, skin_type = "tpu") {
    l = body_len - comp;
    color("Gainsboro") rear_ring();
    color("Goldenrod") clamp_nut_rear();
    color("DeepSkyBlue") translate([-cam_w/2, -cam_h/2, z_bk1 - cam_pocket]) cube([cam_w, cam_h, 12]);
    if (front_cam) at_arc(1, th, ph, l) color("DeepSkyBlue") translate([-cam_w/2, -cam_h/2, 0]) cube([cam_w, cam_h, 12]);
    for (k = [1:n_spacers]) color("LightCyan", 0.6) at_arc(spacer_s(k), th, ph, l) spacer_local();
    for (az = tendon_az) tendon_line(az, th, ph, l);
    at_arc(1, th, ph, l) translate([0, 0, -z_l0p]) front_group();
    if (skin && skin_type == "tpu") color("DimGray", 0.45) skin_tpu(th, ph, comp);
    else if (skin && th == 0 && comp == 0) color("DarkSlateGray", 0.35) skin_rest();
}
