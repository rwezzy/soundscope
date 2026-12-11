"""Shared mesh construction and preview helpers; dimensions are millimetres."""
from pathlib import Path
import numpy as np
import manifold3d as m
import trimesh
HERE=Path(__file__).resolve().parent
OUT=HERE/'print_files'
OUT.mkdir(exist_ok=True)
CZ=78.0

def box(lo, hi):
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    return m.Manifold.cube(tuple(hi-lo)).translate(tuple(lo))

def cyl_y(radius, y0, y1, x=0, z=CZ, radius_end=None):
    return m.Manifold.cylinder(y1-y0, radius, radius if radius_end is None else radius_end,
                               circular_segments=160).rotate((-90, 0, 0)).translate((x,y0,z))

def ring(r0, r1, y0, y1):
    return cyl_y(r1,y0,y1) - cyl_y(r0,y0-1,y1+1)

def sector(angle, width=9., radius=70.):
    a = np.radians([angle-width/2, angle+width/2])
    points = [[0,0], [radius*np.cos(a[0]),radius*np.sin(a[0])],
              [radius*np.cos(a[1]),radius*np.sin(a[1])]]
    # XY extrusion -> XZ with thickness along Y.
    # Include the tripod carrier's -47 mm back plane in this angular mask.
    return m.CrossSection([points]).extrude(60).rotate((90,0,0)).translate((0,5,CZ))

def rim_seat(angle, width=9.):
    # Only a 0.9 mm band of the bare PCB rim is captured. No springs squeeze it.
    backing = ring(49.1,60,-36,-1.8)
    outer_wall = ring(50.6,60,-1.8,3.8)
    # 45-degree lead-in keeps the small front lip printable face-up.
    lip = cyl_y(60,.6,2.1) - cyl_y(50.6,.6,2.1,radius_end=49.1)
    lip += ring(49.1,60,2.1,3.8)
    return (backing + outer_wall + lip) ^ sector(angle,width)

def joint_coupon():
    # Slot sizes match the stand sockets. Test these using the separate plug.
    return (box((0,0,0),(25,18,8))
            -box((8,5,1),(16.5,11.5,9))
            -box((2,5.8,1),(6.9,10.7,9)))

def joint_plug():
    part = box((0,0,0),(25,18,3))
    part += box((8.25,5.25,3),(16.25,11.25,9))
    part += box((2.25,6.05,3),(6.65,10.45,9))
    return part

def mesh(part):
    raw=part.to_mesh()
    return trimesh.Trimesh(vertices=np.asarray(raw.vert_properties)[:,:3],faces=np.asarray(raw.tri_verts),process=True)

def print_pose(part, back_flat=False):
    if back_flat: part=part.rotate((90,0,0))
    tm=mesh(part)
    return part.translate(tuple(-tm.bounds[0]))

def export(name,part,back_flat=False):
    p=print_pose(part,back_flat)
    tm=mesh(p)
    assert tm.is_watertight and tm.is_volume, name
    assert len(p.decompose())==1, (name,'disconnected parts')
    assert max(tm.extents[:2])<220 and tm.extents[2]<220,(name,'build volume')
    tm.export(OUT/name)
    return dict(file=name,bounds_mm=tm.extents.round(2).tolist(),watertight=bool(tm.is_watertight),
                connected_bodies=len(p.decompose()),solid_volume_cm3=round(tm.volume/1000,2))

def triangle_scene(parts):
    triangles=[]; colors=[]
    from matplotlib.colors import to_rgb
    for p,col in parts:
        tm=mesh(p); triangles.append(tm.triangles)
        colors.append(np.tile(to_rgb(col),(len(tm.faces),1)))
    return np.concatenate(triangles),np.concatenate(colors)

def render(parts,az=-65,el=18,size=1000):
    # Z-buffer renderer: visible surfaces come from the exported CAD geometry.
    from PIL import Image
    triangles,colors=triangle_scene(parts)
    az,el=np.radians([az,el])
    view=np.array([np.cos(el)*np.cos(az),np.cos(el)*np.sin(az),np.sin(el)])
    right=np.array([-np.sin(az),np.cos(az),0]); up=np.cross(view,right)
    q=triangles@np.stack([right,up,view]).T
    lo=q[:,:,:2].min(axis=(0,1)); hi=q[:,:,:2].max(axis=(0,1))
    scale=(size-70)/max(hi-lo)
    q[:,:,0]=(q[:,:,0]-(lo[0]+hi[0])/2)*scale+size/2
    q[:,:,1]=-(q[:,:,1]-(lo[1]+hi[1])/2)*scale+size/2
    depth=np.full((size,size),-np.inf); pixels=np.full((size,size,3),[246,248,250],dtype=np.uint8)
    normals=np.cross(triangles[:,1]-triangles[:,0],triangles[:,2]-triangles[:,0])
    normals/=np.maximum(np.linalg.norm(normals,axis=1,keepdims=True),1e-10)
    light=np.array([-.4,.5,1]); light/=np.linalg.norm(light)
    shades=.65+.35*np.maximum(normals@light,0)
    for t,c,s in zip(q,colors,shades):
        x0,y0,z0=t[0];x1,y1,z1=t[1];x2,y2,z2=t[2]
        den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den)<1e-8:continue
        xmin=max(0,int(np.floor(t[:,0].min())));xmax=min(size-1,int(np.ceil(t[:,0].max())))
        ymin=max(0,int(np.floor(t[:,1].min())));ymax=min(size-1,int(np.ceil(t[:,1].max())))
        yy,xx=np.mgrid[ymin:ymax+1,xmin:xmax+1]; xx=xx+.5; yy=yy+.5
        a=((y1-y2)*(xx-x2)+(x2-x1)*(yy-y2))/den
        b=((y2-y0)*(xx-x2)+(x0-x2)*(yy-y2))/den; cc=1-a-b
        zz=a*z0+b*z1+cc*z2; current=depth[ymin:ymax+1,xmin:xmax+1]
        hit=(a>=-1e-8)&(b>=-1e-8)&(cc>=-1e-8)&(zz>current)
        current[hit]=zz[hit]; pixels[ymin:ymax+1,xmin:xmax+1][hit]=np.clip(c*s*255,0,255).astype(np.uint8)
    return Image.fromarray(pixels)
