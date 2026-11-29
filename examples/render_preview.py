"""Matplotlib preview of the snake (no MuJoCo needed): python examples/render_preview.py"""
import numpy as np, math
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from softsnake import *
from softsnake.tactile import project_points, splat_dots

cfg = SnakeConfig(n_modules=6); m = cfg.module
xml, lay = build_mjcf(cfg)
g = preset("sidewinding", ramp_time=0)(0.6, cfg.n_modules)
def Rz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
def Ry(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def Rx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])

hl,hw,hh = cfg.head_size
z0 = 0.12
yaw0 = 0.5
R0 = Rz(yaw0); p0 = np.array([0,0,z0])
frames=[]; R,p = R0,p0
first_x = -hl - m.neck_length/2
for i in range(cfg.n_modules):
    p = p + R @ np.array([first_x if i==0 else -m.pitch,0,0])
    R = R @ Rz(g["pan"][i]*0.9) @ Ry(g["tilt"][i]*0.6) @ Rx(0)
    frames.append((R.copy(),p.copy()))

fig = plt.figure(figsize=(14,8), facecolor="#14181d")
ax = fig.add_subplot(111, projection="3d", facecolor="#14181d")
ls = LightSource(azdeg=315, altdeg=50)
def surf(X,Y,Z,col,alpha=1):
    ax.plot_surface(X,Y,Z,color=col,shade=True,lightsource=ls,linewidth=0,antialiased=True,alpha=alpha,rstride=1,cstride=1)
def ell(R,p,c,a,b,cc,col,n=28,alpha=1):
    u,v = np.meshgrid(np.linspace(0,np.pi,n),np.linspace(0,2*np.pi,n))
    P = np.stack([c[0]+a*np.cos(u), b*np.sin(u)*np.cos(v), cc*np.sin(u)*np.sin(v)],-1)
    W = P@R.T+p; surf(W[...,0],W[...,1],W[...,2],col,alpha)
def cyl(R,p,x0,x1,r,col,n=20):
    t,x = np.meshgrid(np.linspace(0,2*np.pi,n),np.linspace(x0,x1,2))
    P=np.stack([x,r*np.cos(t),r*np.sin(t)],-1)@R.T+p; surf(P[...,0],P[...,1],P[...,2],col)

skin="#eeb9a2"; metal="#8c9096"
# floor shadow-ish grid
xs=np.linspace(-1.0,0.25,2); ys=np.linspace(-0.55,0.35,2)
# head
ell(R0,p0,(0,0,0),hl,hw,hh,skin)
for s in (1,-1):
    e=R0@np.array([0.62*hl,s*0.5*hw,0.45*hh])+p0
    ax.scatter(*e,color="k",s=60,depthshade=False)
tg=[R0@np.array(v)+p0 for v in ([hl*.95,0,-.2*hh],[hl*1.4,0,-.2*hh])]
ax.plot(*np.array(tg).T,color="#c8202a",lw=2)
for s in (1,-1):
    tt=[R0@np.array(v)+p0 for v in ([hl*1.4,0,-.2*hh],[hl*1.6,s*0.014,-.2*hh])]
    ax.plot(*np.array(tt).T,color="#c8202a",lw=2)
cyl(R0,p0,-0.8*hl,first_x,m.neck_radius,metal)
pos,nrm,_,_,ring,phi = skin_geometry(m)
mk = pos - m.skin.marker_depth*m.skin.node_radius*nrm
outer = pos + m.skin.node_radius*nrm
for i,(R,p) in enumerate(frames):
    cyl(R,p,0.0,-0.006,m.flange_radius,"#5b5f66")
    cyl(R,p,-0.006,m.bulb_center_x+m.bulb_half_length*0.85,m.neck_radius,metal)
    cyl(R,p,m.bulb_center_x-m.bulb_half_length*0.85,-m.pitch,m.neck_radius,metal)
    ell(R,p,(m.bulb_center_x,0,0),m.bulb_half_length,m.bulb_radius,m.bulb_radius,skin)
    # markers dimpled on skin surface (visible pattern)
    W = (outer*1.0)@R.T+p
    vis = (W[:,2] > p[2]-0.01)
    ax.scatter(W[vis,0],W[vis,1],W[vis,2]+0.0005,s=5,color="#7a4c3c",depthshade=False,alpha=.55)
R,p = frames[-1]
L=cfg.tail_length
for u0,u1,rr in [(0,.35,.9),(.35,.7,.6),(.7,1,.3)]:
    for uu in np.linspace(u0,u1,4):
        c=R@np.array([-m.pitch-uu*L,0,.15*uu*L])+p
    a=R@np.array([-m.pitch-u0*L,0,.15*u0*L])+p; b=R@np.array([-m.pitch-u1*L,0,.15*u1*L])+p
    ax.plot(*np.array([a,b]).T,color=skin,lw=rr*14,solid_capstyle="round")
# floor
X,Y=np.meshgrid(np.linspace(-0.85,0.2,22),np.linspace(-0.45,0.35,17))
pass
allp=np.array([f[1] for f in frames]+[p0])
allp=np.array([f[1] for f in frames]+[p0])
lo,hi=allp.min(0)-0.08,allp.max(0)+0.08
ctr=(lo+hi)/2; span=max(hi[0]-lo[0],hi[1]-lo[1])/2
ax.set_xlim(ctr[0]-span,ctr[0]+span); ax.set_ylim(ctr[1]-span,ctr[1]+span); ax.set_zlim(0,0.25)
ax.set_box_aspect((1,1,0.25/(2*span)))
ax.view_init(elev=30,azim=-115); ax.set_axis_off()
plt.subplots_adjust(0,0,1,1)
plt.savefig("snake_render.png",dpi=130,facecolor=fig.get_facecolor())

# cutaway of one module + tactile views
fig2=plt.figure(figsize=(14,5),facecolor="#14181d")
ax2=fig2.add_subplot(131,projection="3d",facecolor="#14181d")
ax=ax2
I=np.eye(3); o=np.zeros(3)
u,v=np.meshgrid(np.linspace(0,np.pi,30),np.linspace(-0.5*np.pi,0.5*np.pi,30))  # back half only
a_,R_=m.bulb_half_length,m.bulb_radius
P=np.stack([m.bulb_center_x+a_*np.cos(u),R_*np.sin(u)*np.cos(v),R_*np.sin(u)*np.sin(v)],-1)
surf(P[...,0],P[...,1],P[...,2],skin,0.55)
ax.scatter(mk[:,0],mk[:,1],mk[:,2],s=6,color="white",depthshade=False)
cyl(I,o,0,-0.006,m.flange_radius,"#5b5f66")
cyl(I,o,-0.006,m.bulb_center_x+a_*0.9,m.neck_radius,metal)
cyl(I,o,m.bulb_center_x-a_*0.9,-m.pitch,m.neck_radius,metal)
bx=m.bulb_center_x+0.45*a_; hx,hy=0.32*a_,0.45*R_
for zz in (-hy,hy):
    Xb,Yb=np.meshgrid([bx-hx,bx+hx],[-hy,hy]); surf(Xb,Yb,np.full_like(Xb,zz),"#3b6fd1")
for yy in (-hy,hy):
    Xb,Zb=np.meshgrid([bx-hx,bx+hx],[-hy,hy]); surf(Xb,np.full_like(Xb,yy),Zb,"#3b6fd1")
for xx in (bx-hx,bx+hx):
    Yb,Zb=np.meshgrid([-hy,hy],[-hy,hy]); surf(np.full_like(Yb,xx),Yb,Zb,"#3b6fd1")
cam=lay.modules[0].skin.camera_pos
ax.scatter(*cam,color="#22d3ee",s=60,marker="^",depthshade=False)
ax.plot([0.012,0.03],[0,0],[0,0],color="#facc15",lw=2)
ax.text(0.03,0,0.012,"to next\nmodule",color="w",fontsize=8)
ax.text(bx,0,hy+0.02,"pan/tilt/roll\nbox",color="w",fontsize=8,ha="center")
ax.text(cam[0],0,-0.03,"camera",color="#22d3ee",fontsize=8,ha="center")
ax.set_xlim(-0.15,0.03); ax.set_ylim(-0.09,0.09); ax.set_zlim(-0.06,0.06)
ax.set_box_aspect((1.8,1.8,1.2)); ax.view_init(22,-70); ax.set_axis_off()
ax.set_title("module cutaway",color="w")

# tactile: rest vs pressed (approximate indentation field on top)
c=m.camera
def tactile_img(disp):
    pts = mk + disp[:,None]*nrm
    rel=pts-cam; pc=np.stack([-rel[:,1],rel[:,2],-rel[:,0]],1)
    uv,vis,d=project_points(pc,320,240,"fisheye",fisheye_fov_deg=c.fisheye_fov_deg)
    rest=np.linalg.norm(mk-cam,axis=1)
    return splat_dots(uv[vis],(4.0*rest/d)[vis],320,240)
press_c = np.array([m.bulb_center_x+0.01,0,m.bulb_radius])
dd = np.linalg.norm(outer-press_c,axis=1)
disp = -0.013*np.exp(-(dd/0.025)**2)
for k,(dv,t) in enumerate([(np.zeros(len(mk)),"internal camera — at rest"),(disp,"pressed from above (illustrative)")]):
    a=fig2.add_subplot(1,3,k+2); a.imshow(tactile_img(dv),cmap="gray"); a.set_title(t,color="w"); a.axis("off")
plt.tight_layout()
plt.savefig("snake_module.png",dpi=120,facecolor=fig2.get_facecolor())
