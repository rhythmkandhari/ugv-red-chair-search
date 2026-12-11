"""A chair built from boxes and cylinders, as an SDF model string.

Origin: floor, centre of the seat. The seat opens towards +x, the backrest is at -x.
The slatted back and round legs matter: pretrained YOLO11n found a solid box chair
in 0 of 30 test frames.
"""

SEAT = 0.45      # seat width and depth, m
HEIGHT = 0.915   # top of the backrest, m
BACK = -0.2      # x of the backrest
LEG_RADIUS = 0.022


def parts():
    """Every piece as (x, y, z, sx, sy, sz, is_dark_shade, is_round)."""
    def box(x, y, z, sx, sy, sz, dark=False):
        return x, y, z, sx, sy, sz, dark, False

    pieces = [box(0, 0, 0.45, SEAT, SEAT, 0.04),
              box(BACK, 0, 0.87, 0.03, SEAT, 0.09),
              box(BACK, 0, 0.65, 0.03, SEAT, 0.05, dark=True)]
    pieces += [box(BACK, y, 0.74, 0.02, 0.05, 0.2, dark=True) for y in (-0.1, 0, 0.1)]
    pieces += [box(BACK, y, 0.68, 0.04, 0.04, 0.46) for y in (-0.2, 0.2)]
    pieces += [(x, y, 0.215, 2 * LEG_RADIUS, 2 * LEG_RADIUS, 0.43, y > 0, True)
               for x in (-0.2, 0.2) for y in (-0.2, 0.2)]
    return pieces


def chair_sdf(name, rgb, x=0.0, y=0.0, yaw=0.0):
    xml = ''
    for i, (px, py, pz, sx, sy, sz, dark, is_round) in enumerate(parts()):
        geometry = (f'<cylinder><radius>{LEG_RADIUS}</radius><length>{sz}</length></cylinder>'
                    if is_round else f'<box><size>{sx} {sy} {sz}</size></box>')
        colour = '{:.3f} {:.3f} {:.3f} 1'.format(*(c * (0.6 if dark else 1.0) for c in rgb))
        body = f'<pose>{px} {py} {pz} 0 0 0</pose><geometry>{geometry}</geometry>'
        xml += (f'<collision name="c{i}">{body}</collision>'
                f'<visual name="v{i}">{body}<material><ambient>{colour}</ambient>'
                f'<diffuse>{colour}</diffuse></material></visual>')
    return (f'<model name="{name}"><static>true</static>'
            f'<pose>{x} {y} 0 0 0 {yaw}</pose><link name="body">{xml}</link></model>')
