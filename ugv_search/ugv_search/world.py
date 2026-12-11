"""SDF world text. Two side lights give the chair faces different shades."""


def _static(name, rgb, x, y, yaw, z, geometry):
    colour = '{} {} {} 1'.format(*rgb)
    body = f'<pose>0 0 {z} 0 0 0</pose><geometry>{geometry}</geometry>'
    return (f'<model name="{name}"><static>true</static><pose>{x} {y} 0 0 0 {yaw}</pose>'
            f'<link name="body"><collision name="c">{body}</collision><visual name="v">{body}'
            f'<material><ambient>{colour}</ambient><diffuse>{colour}</diffuse></material>'
            '</visual></link></model>')


def box_sdf(name, rgb, x, y, yaw, sx, sy, height):
    return _static(name, rgb, x, y, yaw, height / 2, f'<box><size>{sx} {sy} {height}</size></box>')


def cylinder_sdf(name, rgb, x, y, yaw, r, height):
    return _static(name, rgb, x, y, yaw, height / 2,
                   f'<cylinder><radius>{r}</radius><length>{height}</length></cylinder>')


def _light(name, direction, level):
    return (f'<light name="{name}" type="directional">'
            f'<diffuse>{level} {level} {level} 1</diffuse>'
            f'<direction>{direction}</direction><cast_shadows>false</cast_shadows></light>')


def world_sdf(models, light=0.5):
    return ('<?xml version="1.0"?><sdf version="1.6"><world name="default">'
            '<include><uri>model://sun</uri></include>'
            '<include><uri>model://ground_plane</uri></include>'
            + _light('front', '1 0.4 -0.5', light) + _light('side', '0.3 -1 -0.4', light)
            + ''.join(models)
            # true model poses on /gazebo/model_states, for scoring only
            + '<plugin name="state" filename="libgazebo_ros_state.so">'
              '<ros><namespace>/gazebo</namespace></ros><update_rate>20</update_rate></plugin>'
            + '</world></sdf>\n')
