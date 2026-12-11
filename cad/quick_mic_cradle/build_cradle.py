"""Small tabletop reSpeaker XVF3800 cradle; millimetres, no added fasteners.

Separate from the Gemini 2's original tripod. Fit prototype, not a wrist mount.
"""
from pathlib import Path
import importlib.util
import json
import zipfile

import manifold3d as m
import numpy as np
import trimesh

HERE = Path(__file__).resolve().parent
OUT = HERE / 'print_files'
OUT.mkdir(exist_ok=True)
CZ = 55.0
SLOT = 1.8
BACK = -0.6 - SLOT / 2
FRONT = -0.6 + SLOT / 2


def box(lo, hi):
    return m.Manifold.cube(tuple(np.subtract(hi, lo))).translate(lo)


def cyl(r, y0, y1):
    return m.Manifold.cylinder(y1-y0, r, circular_segments=180).rotate((-90,0,0)).translate((0,y0,CZ))


def ring(r0, r1, y0, y1):
    return cyl(r1,y0,y1)-cyl(r0,y0-1,y1+1)


def sector(a, width=8):
    a0,a1=np.radians([a-width/2,a+width/2])
    return m.CrossSection([[[0,0],[65*np.cos(a0),65*np.sin(a0)],
                            [65*np.cos(a1),65*np.sin(a1)]]]).extrude(15).rotate((90,0,0)).translate((0,5,CZ))


def seat(a):
    # Narrow rim overlap avoids the microphones and peripheral components.
    back=ring(49.1,54.5,-5,BACK)
    front=ring(49.1,54.5,FRONT,3)
    floor=ring(50.6,54.5,BACK,FRONT)
    return (back+front+floor)^sector(a)


def build():
    p=box((-55,-5,0),(55,4,2.4))
    for x in (-38,38):
        p+=box((x-6,-28,0),(x+6,28,2.4))
    for a in (200,255,285,340):
        p+=seat(a)
    for x in (-50.5,50.5):
        leg=box((x-3,-5,2),(x+3,BACK,42))
        p+=leg-cyl(49.1,-6,4)
        # Grow the front of each upper seat gradually, avoiding an unsupported
        # horizontal overhang when printed upright without supports.
        ramp=m.Manifold.batch_hull([
            box((x-3,-5,27),(x+3,BACK,27.2)),
            box((x-3,-5,33),(x+3,3,33.2))])
        p+=ramp-cyl(50.6,-6,4)
    # Raised front arrow; only one orientation, no text-dependent fonts.
    arrow=m.CrossSection([[[-3,0],[-1,0],[-1,-3],[1,-3],[1,0],[3,0],[0,3]]]).extrude(.5).translate((0,0,2.4))
    return (p+arrow).simplify(.0001)


def mesh(p):
    raw=p.to_mesh()
    result=trimesh.Trimesh(vertices=np.asarray(raw.vert_properties)[:,:3],faces=np.asarray(raw.tri_verts),process=True)
    result.update_faces(result.nondegenerate_faces())
    result.update_faces(result.unique_faces())
    result.remove_unreferenced_vertices()
    return result


def main():
    part=build()
    tm=mesh(part)
    assert tm.is_watertight and tm.is_volume
    assert len(part.decompose())==1
    board=cyl(50,-1.2,0)
    zones={'board':board,
           'upward_USB_plug':box((-9,-10,105),(9,5,150))}
    for x in (-33,33):
        for z in (CZ-33,CZ+33):
            zones[f'microphone_inlet_{x}_{z}']=box((x-3,-6,z-3),(x+3,5,z+3))
    checks={name:round((part^zone).volume(),8) for name,zone in zones.items()}
    assert all(abs(v)<.001 for v in checks.values()),checks
    tm.export(OUT/'SoundScope_microphone_cradle_PRINT_ONE.stl')
    report=dict(bounds_mm=tm.extents.round(3).tolist(),solid_volume_cm3=round(tm.volume/1000,3),
                watertight=bool(tm.is_watertight),connected_bodies=1,
                board_diameter_mm=100,board_thickness_mm=1.2,pcb_slot_mm=SLOT,
                nominal_board_center_height_mm=CZ,contact_angles_deg=[200,255,285,340],
                rim_overlap_mm=.9,clearance_intersections_mm3=checks,
                limits=['Not physically printed or fitted; verify edge clearances.',
                        'Camera and microphone are independently supported; moving either changes calibration.',
                        'Cable tug can slide or tip the assembly; leave slack resting on the desk.',
                        'Lower microphones are near the table; tabletop reflections may affect localization.',
                        'No robot or software geometry configuration is changed.'])
    (HERE/'geometry_checks.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    # Preview uses the same geometry as the exported STL.
    spec=importlib.util.spec_from_file_location('render_helpers',HERE/'geometry_helpers.py')
    helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
    scene=[(part,'#137f8b'),(board,'#284538')]
    for x in (-33,33):
        for z in (CZ-33,CZ+33):
            d=m.Manifold.cylinder(.5,2,circular_segments=24).rotate((-90,0,0)).translate((x,.01,z))
            scene.append((d,'#c3e7d0'))
    plug=box((-4,-5,102),(4,1,117))
    cable=m.Manifold.cylinder(35,2,circular_segments=24).translate((0,-2,117))
    scene.extend([(plug,'#8662bb'),(cable,'#8662bb')])
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(12,7),facecolor='#f6f8fa')
    axes[0].imshow(helper.render(scene,az=65,el=12,size=850))
    axes[1].imshow(helper.render([(part,'#137f8b')],az=65,el=30,size=850))
    for ax in axes:ax.axis('off')
    axes[0].set_title('Microphone upright; USB exits upward')
    axes[1].set_title('One small part, printed feet-down')
    fig.suptitle('SoundScope | quick microphone cradle',fontsize=18,y=.97)
    fig.text(.5,.075,'Camera stays on its existing tripod, beside this stand. No extra screws or parts.',ha='center',fontsize=11)
    fig.text(.5,.035,'Fit prototype | Keep both sensors still after calibration | USB cable shown schematically',ha='center',fontsize=9)
    fig.savefig(HERE/'quick_cradle_preview.png',dpi=130);plt.close(fig)
    with zipfile.ZipFile(HERE/'SoundScope_QUICK_cradle_PRINT.zip','w',zipfile.ZIP_DEFLATED) as package:
        package.write(OUT/'SoundScope_microphone_cradle_PRINT_ONE.stl','SoundScope_microphone_cradle_PRINT_ONE.stl')
        for name in ['PRINT_THIS.txt','quick_cradle_preview.png','geometry_checks.json',
                     'slice_estimates.json','build_cradle.py','geometry_helpers.py']:
            if (HERE/name).exists():package.write(HERE/name,name)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
