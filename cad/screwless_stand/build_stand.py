"""SoundScope screwless desk stand v2, dimensions in millimetres.

Generate with Python + manifold3d, trimesh, numpy, matplotlib, Pillow.
This is a fit-testable prototype, not a physically validated product.
No robot mounting hardware or live configuration is changed by this script.
"""
from pathlib import Path
import json
import zipfile
import shutil
import numpy as np
import manifold3d as m
import trimesh

HERE = Path(__file__).resolve().parent
OUT = HERE / 'print_files'
OUT.mkdir(exist_ok=True)
P = dict(board_diameter=100.0, board_thickness=1.2,
         pcb_slot=2.4, radial_clearance=0.6, rim_overlap=0.9,
         camera_width=90.0, camera_height=25.0, camera_depth=30.0,
         camera_pocket_width=91.6, camera_pocket_depth=31.8,
         board_z=78.0, rgb_offset_from_body_center=11.0,
         lens_above_board=110.0, downward_tilt_deg=15.0,
         joint_clearance_per_side=0.25, frame_back_y=-36.0)
# Assembly axes before tilt: X right when looking at the sensor fronts,
# Y out toward the scene, Z up. PCB inlet face at Y=0, back at Y=-1.2.
CZ = P['board_z']
CAM_X = -P['rgb_offset_from_body_center']
LENS_Z = CZ + P['lens_above_board']
CAM_BOTTOM = LENS_Z - 12.5
CAM_FRONT = 0.5
CAM_REAR_STOP = CAM_FRONT - P['camera_pocket_depth']
PIVOT = np.array([0., -33., 24.])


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
    return m.CrossSection([points]).extrude(50).rotate((90,0,0)).translate((0,5,CZ))


def rim_seat(angle, width=9.):
    # Only a 0.9 mm band of the bare PCB rim is captured. No springs squeeze it.
    backing = ring(49.1,60,-36,-1.8)
    outer_wall = ring(50.6,60,-1.8,3.8)
    # 45-degree lead-in keeps the small front lip printable face-up.
    lip = cyl_y(60,.6,2.1) - cyl_y(50.6,.6,2.1,radius_end=49.1)
    lip += ring(49.1,60,2.1,3.8)
    return (backing + outer_wall + lip) ^ sector(angle,width)


def build_frame():
    frame = ring(54,60,-36,-30) ^ box((-80,-40,0),(80,10,116))
    for x in (-61,61):
        frame += box((x-5,-36,24),(x+5,-30,CAM_BOTTOM))
        frame += box((x-4,-36,4),(x+4,-30,24.1))
    # No supports touch the reset/mute buttons at 3/9 o'clock or diagonal mics.
    for angle in (200,255,285,340):
        frame += rim_seat(angle, 8 if angle in (255,285) else 9)
    for x in (-44,44):
        frame += box((x-4.5,-36,102),(x+4.5,-30,116))
        frame -= box((x-2.45,-36.25,107.5),(x+2.45,-31.35,117))
    # Open camera tray and rear cross-member. Optical face and side ports open.
    frame += box((-68,-36,CAM_BOTTOM-4),(68,-30,CAM_BOTTOM))
    frame += box((CAM_X-48,-36,CAM_BOTTOM-4),(CAM_X+48,2.5,CAM_BOTTOM))
    # A large cooling opening under the central rear portion of the camera.
    frame -= box((CAM_X-17,-28,CAM_BOTTOM-5),(CAM_X+17,-8,CAM_BOTTOM+1))
    for sx in (-1,1):
        # Restraints sit in the front half; rear-side USB/sync plug paths stay open.
        x0 = CAM_X + sx*45.8
        lo,hi = sorted((x0, x0+sx*3.2))
        frame += box((lo,-14,CAM_BOTTOM),(hi,-6,CAM_BOTTOM+16))
    for x in (CAM_X-23,CAM_X+23):
        frame += box((x-4,-34.3,CAM_BOTTOM),(x+4,CAM_REAR_STOP,CAM_BOTTOM+4))
    # Low front stops touch the lower housing border, below all optical windows.
    for x in (CAM_X-16,CAM_X+16):
        frame += box((x-4,.5,CAM_BOTTOM),(x+4,2.5,CAM_BOTTOM+1.8))
    for x in (CAM_X-54,CAM_X+54):
        frame += box((x-6.5,-36,CAM_BOTTOM-4),(x+6.5,-3,CAM_BOTTOM))
        frame -= box((x-2.45,-14.25,CAM_BOTTOM-5),(x+2.45,-4.15,CAM_BOTTOM+1))
    return frame


def build_mic_keeper():
    cap = ring(54,60,-36,-30) ^ box((-80,-40,116),(80,10,145))
    for a in (70,110):
        cap += rim_seat(a,9) ^ box((-80,-40,116),(80,10,145))
    for x in (-44,44):
        cap += box((x-4.5,-36,116),(x+4.5,-30,121))
        cap += box((x-2.2,-36,108),(x+2.2,-31.6,116.1))
    return cap


def build_camera_keeper():
    top = CAM_BOTTOM + 26.5
    cap = box((CAM_X-58,-14,top),(CAM_X+58,-4.4,top+4))
    for x in (CAM_X-54,CAM_X+54):
        cap += box((x-4,-14,CAM_BOTTOM),(x+4,-4.4,top+.1))
        cap += box((x-2.2,-14,CAM_BOTTOM-7),(x+2.2,-4.4,CAM_BOTTOM+.1))
    return cap


def tilt(part):
    return part.translate(tuple(-PIVOT)).rotate((-P['downward_tilt_deg'],0,0)).translate(tuple(PIVOT))


def build_base():
    # Generous fore/aft footprint; a book can ballast the flat rear area.
    base = box((-90,-105,0),(90,65,7))
    for x in (-61,61):
        boss = tilt(box((x-10,-44,-1),(x+10,-22,24)))
        boss = boss ^ box((-100,-120,0),(100,80,30))
        base += boss
        socket = tilt(box((x-4.25,-36.25,3.5),(x+4.25,-29.75,25)))
        base -= socket
    # A shallow rear label recess is kept separate from the functional joints.
    return base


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


def board_fit_coupon():
    # One actual rim support, mounted on a short printed foot for easy handling.
    part = rim_seat(285,8)
    # Exported flat on its back like the production rim support.
    return part


def camera_fit_coupon():
    # A small camera-bottom cross-section; no forces should be needed to fit.
    part = box((-49,-34.3,0),(49,2.5,3))
    for s in (-1,1):
        x0=s*45.8; lo,hi=sorted((x0,x0+s*3.2))
        part += box((lo,-14,3),(hi,-6,19))
    part += box((-10,-34.3,3),(10,-31.3,7))
    part += box((-10,.5,3),(10,2.5,4.8))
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


def make_preview(base,frame,mic_cap,cam_cap):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    # Simplified device envelopes; detailed housings/ports are not manufacturer CAD.
    cam=box((CAM_X-45,-29.5,CAM_BOTTOM),(CAM_X+45,.5,CAM_BOTTOM+25))
    board=cyl_y(50,-1.2,0)
    optics=[]
    for x,r in [(-25,6),(0,4),(11,4),(25,6)]:
        optics.append((tilt(cyl_y(r,.51,.9,x=CAM_X+x,z=LENS_Z)),'#84caea'))
    parts=[(base,'#24435a'),(tilt(frame),'#167b88'),(tilt(mic_cap),'#efae42'),
           (tilt(cam_cap),'#efae42'),(tilt(cam),'#2a3037'),(tilt(board),'#253d32')]+optics
    for x in (-33,33):
        for z in (-33,33):
            parts.append((tilt(cyl_y(2.2,.05,.65,x=x,z=CZ+z)),'#bcf2da'))
    fig,axes=plt.subplots(1,3,figsize=(17,8),facecolor='#f6f8fa')
    for ax,(az,el,title) in zip(axes,[(65,12,'Assembled — front'),(145,14,'Side — 15° desk view'),(65,18,'Printed parts — exploded')]):
        pp=parts
        if 'exploded' in title:
            pp=[(base,'#24435a'),(tilt(frame).translate((0,0,35)),'#167b88'),
                (tilt(mic_cap).translate((-120,0,20)),'#efae42'),
                (tilt(cam_cap).translate((0,0,100)),'#efae42')]
        ax.imshow(render(pp,az,el,900)); ax.axis('off'); ax.set_title(title,fontsize=13,color='#233f51')
    fig.suptitle('SoundScope · screwless desk stand v2',fontsize=22,color='#233f51',y=.96)
    fig.text(.5,.11,'4 printed assembly parts  •  no purchased fasteners  •  camera and microphone move together',ha='center',fontsize=13,color='#24435a')
    fig.text(.5,.065,'Teal/navy: frame + base   |   Amber: removable keepers   |   Dark: simplified device envelopes',ha='center',fontsize=11,color='#4c6170')
    fig.text(.5,.025,'FIT-TESTABLE PROTOTYPE — physical fit, retention and acoustic checks still required',ha='center',fontsize=11,color='#9b5425')
    fig.savefig(HERE/'stand_preview.png',dpi=140,facecolor=fig.get_facecolor());plt.close(fig)


def verify(base,frame,mic_cap,cam_cap):
    bodies=[base,tilt(frame),tilt(mic_cap),tilt(cam_cap)]
    collisions=[]
    for i in range(4):
        for j in range(i+1,4):
            vol=(bodies[i]^bodies[j]).volume()
            if vol>0.02: collisions.append([i,j,vol])
    # Nominal PCB must not intersect printed holders.
    pcb=cyl_y(50,-1.2,0)
    body=box((CAM_X-45,-29.5,CAM_BOTTOM),(CAM_X+45,.5,CAM_BOTTOM+25))
    camera_max=box((CAM_X-45.25,-30,CAM_BOTTOM),(CAM_X+45.25,.5,CAM_BOTTOM+25.5))
    usb_plug_envelope=box((-9,-10,CZ+50),(9,5,CZ+88))
    # Broad rear-side outward corridors, not a claim to model the actual plugs.
    cam_usb_corridors=[]
    for side in (-1,1):
        x0,x1=sorted((CAM_X+side*45,CAM_X+side*100))
        cam_usb_corridors.append(box((x0,-36,CAM_BOTTOM+2),(x1,-16,CAM_BOTTOM+23)))
    fitted_coupon=joint_plug().rotate((180,0,0)).translate((0,16.5,11))
    clearances=dict(board_intersection_mm3=(pcb^(frame+mic_cap)).volume(),
                    camera_intersection_mm3=(body^(frame+cam_cap)).volume(),
                    camera_max_envelope_intersection_mm3=(camera_max^(frame+cam_cap)).volume(),
                    example_usb_plug_intersection_mm3=(usb_plug_envelope^(frame+mic_cap)).volume(),
                    camera_rear_side_plug_corridor_intersection_mm3=sum((c^(frame+cam_cap)).volume() for c in cam_usb_corridors),
                    test_coupon_assembled_intersection_mm3=(fitted_coupon^joint_coupon()).volume(),
                    usb_vertical_gap_under_tray_mm=CAM_BOTTOM-4-(CZ+50),
                    lens_to_board_mm=[0,-1.1,-110])
    assert not collisions,collisions
    assert clearances['board_intersection_mm3']<.02,clearances
    assert clearances['camera_intersection_mm3']<.02,clearances
    for key,val in clearances.items():
        if 'intersection' in key:
            assert abs(val)<.02,(key,val)
            if abs(val)<1e-6:clearances[key]=0.0
    return dict(assembly_intersections=collisions,nominal_envelope_checks=clearances,
                limitation='Envelope checks do not validate actual fit, load, cable bend, thermal or acoustic behavior.')


def main():
    base,frame,mic_cap,cam_cap=build_base(),build_frame(),build_mic_keeper(),build_camera_keeper()
    report=verify(base,frame,mic_cap,cam_cap)
    entries=[('01_base.stl',base,False),('02_frame.stl',frame,True),
             ('03_microphone_keeper.stl',mic_cap,True),('04_camera_keeper.stl',cam_cap,True),
             ('TEST_joint_socket.stl',joint_coupon(),False),('TEST_joint_plug.stl',joint_plug(),False),
             ('TEST_board_rim.stl',board_fit_coupon(),True),('TEST_camera_seat.stl',camera_fit_coupon(),False)]
    exports=[export(*item) for item in entries]
    report.update(revision='v2 — front-half camera restraints, open rear-side plug paths',parameters_mm=P,parts=exports)
    (HERE/'geometry_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    make_preview(base,frame,mic_cap,cam_cap)
    package=HERE/'SoundScope_screwless_stand_v2_PRINT.zip'
    with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(OUT.glob('*.stl')): archive.write(p,'print_files/'+p.name)
        for name in ['PRINT_AND_ASSEMBLY.txt','geometry_checks.json','stand_preview.png','build_stand.py']:
            p=HERE/name
            if p.exists():archive.write(p,p.name)
    # Keep the earlier download path current, too; never leave the known bad v1 ZIP.
    shutil.copyfile(package,HERE/'SoundScope_screwless_stand_PRINT.zip')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
