"""Tripod-preserving Gemini 2 / reSpeaker carrier, fit prototype v1.

The camera remains directly screwed onto its supplied tripod. No plastic,
washer, nut, or added screw is inserted into that threaded connection.
Manufacturers publish camera/PCB dimensions, not the supplied tripod head.
The 66 mm underside opening is a design allowance, not a tripod measurement.
"""
from pathlib import Path
import json
import zipfile
import numpy as np
import manifold3d as m
from geometry_helpers import box,ring,sector,rim_seat,cyl_y,mesh,export,render,joint_coupon,joint_plug

HERE=Path(__file__).resolve().parent
OUT=HERE/'print_files'
OUT.mkdir(exist_ok=True)
CAM_TOP=25.0
ROOF=25.8
ROOF_TOP=29.8
BOARD_X=11.0
BOARD_Z=122.5
SHIFT=(BOARD_X,0,BOARD_Z-78)
PARTS=[]


def place_board(p):return p.translate(SHIFT)


def long_rim(angle,width=9):
    # Extend the back support; keep the shallow component-free rim contact.
    return rim_seat(angle,width)+(ring(49.1,60,-47,-36)^sector(angle,width))


def build_collar():
    # Roof: contact is on the camera shell, no force is applied to optical glass.
    p=box((-61,-50,ROOF),(72,-4.4,ROOF_TOP))
    p-=box((-27,-31,ROOF-1),(27,-12,ROOF_TOP+1))
    for side in (-1,1):
        x=52*side
        lo,hi=sorted((side*45.8,side*58.2))
        p+=box((lo,-14,-2),(hi,-4.4,ROOF_TOP))
        p-=box((x-2.45,-14.25,-3),(x+2.45,-4.15,8.6))
        # Cross pin locks the separately printed bottom hook to the collar.
        p-=box((x-1.5,-16,1.5),(x+1.5,-2,4.5))
    # Front housing-border stops, all above the optical apertures.
    for x in (-16,16):
        p+=box((x-4,-4.4,23.8),(x+4,2.5,ROOF_TOP))
        p-=box((x-5,-5,22),(x+5,.5,ROOF))
    # Rear stops touch only the upper shell border; rear heatsink stays open.
    for x in (-23,23):
        p+=box((x-4,-34.3,22.8),(x+4,-31.3,ROOF+.1))
    # Mic-frame sockets are BEHIND the rear-side USB plug corridors.
    for x in (BOARD_X-44,BOARD_X+44):
        p+=box((x-7,-50,8.8),(x+7,-38,ROOF_TOP))
        p-=box((x-4.25,-47.25,9.3),(x+4.25,-40.75,ROOF_TOP+1))
    return p


def build_hook(side):
    # Right-hand coordinates, then mirror for the left-hand part.
    p=box((33,-14,-5.8),(55.5,-4.4,-2))
    p+=box((33,-14,-2),(44.5,-4.4,-.3))
    p+=box((49.8,-14,-2.1),(54.2,-4.4,8.1))
    p-=box((50.5,-16,1.5),(53.5,-2,4.5))
    return p if side>0 else p.mirror((1,0,0))


def pin_at(x):
    p=box((x-1.4,-15.5,1.6),(x+1.4,-4.35,4.4))
    p+=box((x-3,-4.4,0),(x+3,-1.5,6))
    return p


def build_mic_frame():
    p=ring(54,60,-47,-41)^box((-80,-52,0),(80,10,116))
    for a in (200,255,285,340):p+=long_rim(a,8 if a in (255,285) else 9)
    for x in (-44,44):
        p+=box((x-4.5,-47,102),(x+4.5,-41,116))
        p-=box((x-2.45,-47.25,107.5),(x+2.45,-42.35,117))
    p=place_board(p)
    for x in (BOARD_X-44,BOARD_X+44):
        p+=box((x-5,-47,ROOF_TOP),(x+5,-41,91))
        p+=box((x-4,-47,9.8),(x+4,-41,ROOF_TOP+.1))
    return p


def build_mic_keeper():
    p=ring(54,60,-47,-41)^box((-80,-52,116),(80,10,145))
    for a in (70,110):p+=long_rim(a,9)^box((-80,-52,116),(80,10,145))
    for x in (-44,44):
        p+=box((x-4.5,-47,116),(x+4.5,-41,121))
        p+=box((x-2.2,-47,108),(x+2.2,-42.6,116.1))
    return place_board(p)


def build_pin_coupon():
    return box((0,0,0),(16,10,8))-box((6.5,-1,2.5),(9.5,11,5.5))


def z_cyl(r,z0,z1,x=0,y=-24):
    return m.Manifold.cylinder(z1-z0,r,circular_segments=64).translate((x,y,z0))


def check(parts):
    names=list(parts)
    intersections=[]
    for i in range(len(names)):
        for j in range(i+1,len(names)):
            vol=(parts[names[i]]^parts[names[j]]).volume()
            if abs(vol)>.02:intersections.append([names[i],names[j],vol])
    assert not intersections,intersections
    assembly=m.Manifold.batch_boolean(list(parts.values()),m.OpType.Add)
    camera=box((-45.25,-30,0),(45.25,.5,25.5))
    board=cyl_y(50,-1.2,0,x=BOARD_X,z=BOARD_Z)
    zones={
        'camera_max_box':camera,
        'pcb':board,
        'tripod_head_access_66mm_wide':box((-33,-100,-100),(33,35,0)),
        'camera_USB_side':box((-100,-36,2),(-45,-16,23)),
        'camera_other_side':box((45,-36,2),(100,-16,23)),
        # 18 mm wide, 15 mm deep straight plug; exits upward into unobstructed air.
        'microphone_USB_upward':box((BOARD_X-9,-10,BOARD_Z+50),(BOARD_X+9,5,BOARD_Z+95)),
    }
    checks={}
    for name,zone in zones.items():
        v=(assembly^zone).volume()
        assert abs(v)<.02,(name,v)
        checks[name]=0.0 if abs(v)<1e-6 else v
    # Explicit gentle routes for the free cable segments: schematic 4 mm OD,
    # 25 mm centreline bend radius. Actual supplied cable radius is unspecified.
    paths=[]
    t=np.linspace(0,np.pi/2,31)
    # Camera left plug extends 35 mm, then cable turns down outside the carrier.
    cam_path=np.array([[-80-25*np.sin(a),-24.5,12.5-25*(1-np.cos(a))] for a in t])
    cam_path=np.vstack(([-45,-24.5,12.5],[-80,-24.5,12.5],cam_path,[-105,-24.5,-65]))
    # Microphone plug goes up 40mm, then the cable bends rearwards above the rig.
    mic_path=np.array([[BOARD_X,-1-25*(1-np.cos(a)),BOARD_Z+90+25*np.sin(a)] for a in t])
    mic_path=np.vstack(([BOARD_X,-1,BOARD_Z+50],[BOARD_X,-1,BOARD_Z+90],mic_path,[BOARD_X,-90,BOARD_Z+115]))
    for name,path in [('camera_cable_route',cam_path),('microphone_cable_route',mic_path)]:
        tube=m.Manifold()
        for a,b in zip(path[:-1],path[1:]):
            if np.linalg.norm(b-a)<1e-7:continue
            balls=[m.Manifold.sphere(2,circular_segments=16).translate(tuple(v)) for v in (a,b)]
            tube+=m.Manifold.batch_hull(balls)
        vol=(assembly^tube).volume()
        assert abs(vol)<.02,(name,vol)
        checks[name]=0.0
        paths.append(tube)
    return dict(mesh_intersections_mm3=checks,part_intersections=intersections,
                underside_open_width_mm=66,
                camera_plug_zone_mm={'front_to_back':20,'height':21,'outward_length':55},
                microphone_plug_zone_mm={'width':18,'depth':15,'height':45},
                example_cable_diameter_mm=4,example_bend_centerline_radius_mm=25,
                nominal_array_position_camera_frame_mm=[-1.1,0,110],
                limitations=['No dimensions or load rating for the actual tripod head were located.',
                             'USB envelopes and routes are explicit design assumptions, not measurements of the user cables.',
                             'Physical fit, retention, stiffness, temperature and tripod stability have not been tested.']),paths


def preview(parts,cables):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    scene=[]
    for n,p in parts.items():scene.append((p,'#e9ac47' if 'hook' in n or 'pin' in n or 'keeper' in n else '#167b88'))
    scene += [(box((-45,-29.5,0),(45,.5,25)),'#2b3339'),
              (cyl_y(50,-1.2,0,x=BOARD_X,z=BOARD_Z),'#284538')]
    for x,r in [(-25,6),(0,4),(11,4),(25,6)]:scene.append((cyl_y(r,.51,.9,x=x,z=12.5),'#81c7e4'))
    for x in (-33,33):
        for dz in (-33,33):scene.append((cyl_y(2,.01,.6,x=BOARD_X+x,z=BOARD_Z+dz),'#b5e4d1'))
    scene += [(cables[0],'#835fba'),(cables[1],'#835fba')]
    # Illustrative tripod, NOT the measured shape of the supplied item.
    scene += [(z_cyl(14,-8,0),'#a8b1b7'),(z_cyl(9,-47,-8),'#a8b1b7')]
    for angle in (30,150,270):
        a=np.radians(angle)
        foot=m.Manifold.sphere(4,circular_segments=16).translate((65*np.cos(a),-24+65*np.sin(a),-68))
        top=m.Manifold.sphere(5,circular_segments=16).translate((0,-24,-42))
        scene.append((m.Manifold.batch_hull([foot,top]),'#a8b1b7'))
    fig,axes=plt.subplots(1,2,figsize=(14,9),facecolor='#f6f8fa')
    for ax,az,title in zip(axes,[65,145],['Front — microphone above camera','Side — both cable paths open']):
        ax.imshow(render(scene,az,10,1000));ax.axis('off');ax.set_title(title,color='#203a4c',fontsize=13)
    fig.suptitle('SoundScope · carrier for the existing tripod',fontsize=20,color='#203a4c',y=.97)
    fig.text(.5,.115,'Camera stays directly screwed to the tripod. All added parts are printed.',ha='center',fontsize=13,color='#203a4c')
    fig.text(.5,.075,'Purple: example cables   |   Grey: illustrative tripod, not a measured model',ha='center',fontsize=11,color='#536571')
    fig.text(.5,.035,'FIT PROTOTYPE — check the camera collar and tripod opening before printing the microphone frame',ha='center',fontsize=10,color='#9b5425')
    fig.savefig(HERE/'tripod_carrier_preview.png',dpi=140,facecolor=fig.get_facecolor());plt.close(fig)


def main():
    parts={'collar':build_collar(),'left_hook':build_hook(-1),'right_hook':build_hook(1),
           'left_pin':pin_at(-52),'right_pin':pin_at(52),'mic_frame':build_mic_frame(),
           'mic_keeper':build_mic_keeper()}
    report,cables=check(parts)
    # Collar is printed upside down on its broad top face; others flat on back.
    exp=[export('01_camera_collar.stl',parts['collar'].rotate((180,0,0))),
         export('02_left_hook.stl',parts['left_hook'],True),
         export('03_right_hook.stl',parts['right_hook'],True),
         export('04_lock_pin_PRINT_TWO.stl',parts['right_pin'].rotate((-90,0,0))),
         export('05_microphone_frame.stl',parts['mic_frame'],True),
         export('06_microphone_keeper.stl',parts['mic_keeper'],True),
         export('TEST_pin_socket.stl',build_pin_coupon()),
         export('TEST_joint_socket.stl',joint_coupon()),
         export('TEST_joint_plug.stl',joint_plug())]
    report.update(parts=exp,quantity={'04_lock_pin_PRINT_TWO.stl':2},revision='tripod carrier v1')
    (HERE/'geometry_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    preview(parts,cables)
    with zipfile.ZipFile(HERE/'SoundScope_tripod_carrier_PRINT.zip','w',zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.glob('*.stl')):
            stage='Stage_2_microphone' if f.name.startswith(('05_','06_')) else 'Stage_1_fits_and_camera'
            z.write(f,stage+'/'+f.name)
        for name in ['build_tripod_carrier.py','geometry_helpers.py','geometry_checks.json','tripod_carrier_preview.png','PRINT_AND_ASSEMBLY.txt']:
            f=HERE/name
            if f.exists():z.write(f,name)
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
