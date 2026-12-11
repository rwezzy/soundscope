"""Compact shared Gemini 2 / bare reSpeaker carrier, millimetres.

The camera stays directly screwed to its supplied tripod. A single frame and
two gently seated printed wedges couple the sensors for a stationary demo.
"""
from pathlib import Path
import importlib.util
import json
import zipfile
import numpy as np
import manifold3d as m
import trimesh

HERE=Path(__file__).resolve().parent
OUT=HERE/'print_files'
OUT.mkdir(exist_ok=True)
MIC_Z=85.0
REAR=-14.0
PCB_BACK=-1.5
PCB_FRONT=.3
ROOF=26.3


def box(lo,hi):
    return m.Manifold.cube(tuple(np.subtract(hi,lo))).translate(lo)


def cyl_y(r,y0,y1,x=0,z=MIC_Z,r_end=None):
    return m.Manifold.cylinder(y1-y0,r,r if r_end is None else r_end,circular_segments=160).rotate((-90,0,0)).translate((x,y0,z))


def ring(r0,r1,y0,y1):
    return cyl_y(r1,y0,y1)-cyl_y(r0,y0-1,y1+1)


def sector(angle,width=8):
    a,b=np.radians([angle-width/2,angle+width/2])
    return m.CrossSection([[[0,0],[70*np.cos(a),70*np.sin(a)],[70*np.cos(b),70*np.sin(b)]]]).extrude(25).rotate((90,0,0)).translate((0,5,MIC_Z))


def seat(angle):
    back=ring(49.1,56,REAR,PCB_BACK)
    outer=ring(50.6,56,PCB_BACK,3)
    # Smooth 45-degree growth of the shallow front lip in the print direction.
    lip=cyl_y(56,PCB_FRONT,1.8)-cyl_y(50.6,PCB_FRONT,1.8,r_end=49.1)
    lip+=ring(49.1,56,1.8,3)
    return (back+outer+lip)^sector(angle)


def build_frame():
    # Open central underside: the camera meets its metal tripod head directly.
    p=box((-48.4,REAR,ROOF),(48.4,-4,ROOF+2.8))
    for side in (-1,1):
        lo,hi=sorted((side*45.8,side*48.4))
        p+=box((lo,REAR,-2.8),(hi,-4,ROOF+2.8))
        lo2,hi2=sorted((side*33,side*48.4))
        p+=box((lo2,REAR,-2.8),(hi2,-4,-.3))
        # Narrow side-entry window for the printed tapered key; solid rails
        # remain at the front and back of the collar for roof stiffness.
        p-=box((lo-1,-12.3,22.1),(hi+1,-5.7,ROOF))
    # Ramped stops touch only the top housing border. Their underside grows at
    # 45 degrees in the print direction, rather than making a floating lip.
    for x in (-18,18):
        p+=box((x-3,-4,ROOF),(x+3,.9,ROOF+2.8))
        p+=m.Manifold.batch_hull([
            box((x-3,.8,ROOF),(x+3,.81,ROOF+2.8)),
            box((x-3,2.9,24.2),(x+3,3.2,ROOF+2.8))])
    # Thin lower arc, held by two short roots from the roof.
    arc=ring(53,56,REAR,REAR+3)^box((-60,REAR-1,28),(60,4,70))
    for a in (200,255,285,340):arc+=seat(a)
    for x in (-15,15):
        arc+=box((x-3,REAR,ROOF+2.6),(x+3,REAR+3,35))
    return (p+arc).simplify(.0001)


def wedge():
    # Tip -> thick end. Top is flat; the camera-facing underside is tapered.
    p=m.Manifold.batch_hull([
        box((0,-3,-.4),(.1,3,0)),
        box((31.9,-3,-4),(32,3,0))])
    p+=box((32,-5,-4),(36,5,0))
    return p.simplify(.0001)


def mesh(p):
    raw=p.to_mesh()
    tm=trimesh.Trimesh(vertices=np.asarray(raw.vert_properties)[:,:3],faces=np.asarray(raw.tri_verts),process=True)
    tm.update_faces(tm.nondegenerate_faces());tm.update_faces(tm.unique_faces());tm.remove_unreferenced_vertices()
    return tm


def bed_pose(p,rotate):
    p=p.rotate(rotate)
    return p.translate(tuple(-mesh(p).bounds[0]))


def camera_body():
    # Nominal 90 x 25 rounded cross-section, extruded through the 30 mm depth.
    return (box((-32.5,-29.5,0),(32.5,.5,25))
            +cyl_y(12.5,-29.5,.5,x=-32.5,z=12.5)
            +cyl_y(12.5,-29.5,.5,x=32.5,z=12.5))


def main():
    frame=build_frame();key=wedge()
    frame_print=bed_pose(frame,(90,0,0))
    key_print=bed_pose(key,(180,0,0))
    # Three bodies in one STL: all required parts printed together, flat.
    print_set=m.Manifold.batch_boolean([
        frame_print,
        key_print.translate((5,92,0)),
        key_print.translate((49,92,0))],m.OpType.Add)
    exports={
        '01_shared_frame.stl':frame_print,
        '02_wedge_PRINT_TWO.stl':key_print,
        'PRINT_SET_ALL_THREE_PARTS.stl':print_set}
    parts=[]
    for name,p in exports.items():
        tm=mesh(p)
        assert tm.is_watertight and tm.is_volume,name
        bodies=len(p.decompose())
        assert bodies==(3 if name.startswith('PRINT_SET') else 1),(name,bodies)
        tm.export(OUT/name)
        parts.append(dict(file=name,bodies=bodies,bounds_mm=tm.extents.round(2).tolist(),
                          solid_volume_cm3=round(tm.volume/1000,3)))
    max_camera=box((-45.25,-30,0),(45.25,.5,25.5))
    board=cyl_y(50,-1.2,0)
    zones={
        'camera_max_envelope':max_camera,
        'PCB_nominal':board,
        'tripod_access_66mm':box((-33,-80,-100),(33,30,0)),
        'camera_USB_left':box((-100,-36,2),(-45,-16,23)),
        'camera_other_connector':box((45,-36,2),(100,-16,23)),
        'microphone_USB_up':box((-9,-10,MIC_Z+50),(9,5,MIC_Z+95)),
    }
    for x in (-33,33):
        for z in (MIC_Z-33,MIC_Z+33):
            zones[f'inlet_{x}_{z}']=box((x-3,-6,z-3),(x+3,5,z+3))
    checks={n:round((frame^v).volume(),7) for n,v in zones.items()}
    assert all(abs(v)<.01 for v in checks.values()),checks
    # Illustrative wedge positions: actual insertion depends on the camera.
    right=key.translate((25.5,-9,ROOF));left=right.mirror((1,0,0))
    for n,p in [('right',right),('left',left)]:
        assert abs((p^frame).volume())<.01,(n,'frame collision')
        assert abs((p^camera_body()).volume())<.01,(n,'nominal camera collision')
    report=dict(parts=parts,clearance_intersections_mm3=checks,
                physical_fit_status='User reported loose camera with both wedges and inadequate PCB retention on 2026-11-03. Do not reprint as a working mount; see FIT_FAILURE_REVIEW.txt.',
                mic_center_above_camera_bottom_mm=MIC_Z,
                mic_center_above_RGB_mm=MIC_Z-12.5,
                mic_center_left_of_RGB_front_view_mm=11,
                PCB_slot_mm=1.8,frame_print_orientation='flat back on bed',
                limits=['Physical fit and wedge retention have not been tested.',
                        'Tripod head dimensions/load rating are unknown; 66 mm is a design opening.',
                        'Actual cable plugs and slack must be checked before use.',
                        'Stationary near-upright tripod setup only; not for the moving robot wrist.'])
    (HERE/'geometry_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    spec=importlib.util.spec_from_file_location('render_helpers',HERE/'geometry_helpers.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    scene=[(frame,'#167e8c'),(right,'#ecb045'),(left,'#ecb045'),
           (camera_body(),'#263038'),(board,'#284538')]
    for x,r in [(-25,6),(0,4),(11,4),(25,6)]:
        scene.append((cyl_y(r,.51,.9,x=x,z=12.5),'#8bcce5'))
    for x in (-33,33):
        for z in (MIC_Z-33,MIC_Z+33):
            scene.append((cyl_y(2,.01,.4,x=x,z=z),'#b1e1cc'))
    # Example plugs/cables, not manufacturer-exact plug dimensions.
    scene.append((box((-72,-29,7),(-44,-20,18)),'#8761b6'))
    scene.append((box((-4,-5,133),(4,1,148)),'#8761b6'))
    scene.append((m.Manifold.cylinder(25,2,circular_segments=24).translate((0,-2,148)),'#8761b6'))
    # Original tripod is schematic only; its camera joint has no intervening print.
    scene.append((m.Manifold.cylinder(8,14,circular_segments=48).translate((0,-23,-8)),'#a7b0b7'))
    scene.append((m.Manifold.cylinder(25,6,circular_segments=32).translate((0,-23,-33)),'#a7b0b7'))
    for a in (30,150,270):
        t=np.radians(a)
        ends=[m.Manifold.sphere(3,circular_segments=16).translate(v) for v in
              [(0,-23,-30),(48*np.cos(t),-23+48*np.sin(t),-55)]]
        scene.append((m.Manifold.batch_hull(ends),'#a7b0b7'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,8),facecolor='#f6f8fa')
    axes[0].imshow(helper.render(scene,az=65,el=10,size=900))
    axes[1].imshow(helper.render([(frame_print,'#167e8c'),
        (key_print.translate((5,92,0)),'#ecb045'),(key_print.translate((49,92,0)),'#ecb045')],az=70,el=50,size=900))
    for ax in axes:ax.axis('off')
    axes[0].set_title('Sensors share one frame; original tripod retained')
    axes[1].set_title('Print together: frame + two gentle fit wedges')
    fig.suptitle('SoundScope | compact shared mount',fontsize=18,y=.97)
    fig.text(.5,.075,'Both USB paths open. Camera still screws directly onto its existing tripod.',ha='center',fontsize=11)
    fig.text(.5,.035,'Fit prototype | Grey tripod and purple plugs are schematic | No extra purchased parts',ha='center',fontsize=9)
    fig.savefig(HERE/'compact_shared_preview.png',dpi=130);plt.close(fig)
    with zipfile.ZipFile(HERE/'SoundScope_COMPACT_SHARED_PRINT.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write(OUT/'PRINT_SET_ALL_THREE_PARTS.stl','PRINT_SET_ALL_THREE_PARTS.stl')
        for name in ['PRINT_THIS.txt','FIT_FAILURE_REVIEW.txt','compact_shared_preview.png','geometry_checks.json',
                     'slice_estimates.json','build_mount.py','geometry_helpers.py']:
            if (HERE/name).exists():z.write(HERE/name,name)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
