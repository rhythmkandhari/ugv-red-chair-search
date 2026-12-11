"""SDF world text. Extra lights give the chair faces different shades."""


def _light(name, direction):
    return (f'<light name="{name}" type="directional"><diffuse>0.5 0.5 0.5 1</diffuse>'
            f'<direction>{direction}</direction><cast_shadows>false</cast_shadows></light>')


def world_sdf(models):
    return ('<?xml version="1.0"?><sdf version="1.6"><world name="default">'
            '<include><uri>model://sun</uri></include>'
            '<include><uri>model://ground_plane</uri></include>'
            + _light('front', '1 0.4 -0.5') + _light('side', '0.3 -1 -0.4')
            + ''.join(models) + '</world></sdf>\n')
