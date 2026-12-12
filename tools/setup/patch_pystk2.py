"""Patch pystk2 0.7.4's pystk_cpp/state.cpp so that every player with a camera exposes its view and projection.
usage: python tools/setup/patch_pystk2.py <pystk2 source>/pystk_cpp/state.cpp

The mask labels of kartbridge.env.seg_labels unproject the depth buffer through the camera's matrices. The official
0.7.4 never fills `players[i].camera`: the four lines of PyPlayer::update that would are commented out. Two changes:

  1. The camera fill comes back, for players that have a camera only: Camera::getCamera(n) indexes a vector without
     a bounds check, and with AI-driven karts more players than cameras come through PyPlayer::update (a segfault
     in world.update() otherwise).
  2. PyCamera::update builds both matrices from the camera node's current state, as CCameraSceneNode::render() and
     recalculateProjectionMatrix() do. The node's stored view matrix is only rebuilt inside its render(), and the
     shadow pass renders it again with other near and far planes, so reading it gave matrices 40 to 70 m off the
     kart once it moved.

Each change is applied once; a file that already holds it is left as it is, and a file that holds neither the old
nor the new text stops the script, so that a changed pystk2 is patched by hand rather than silently.
"""
import argparse
from pathlib import Path

FILL_OLD = ('\t\t// if (!GUIEngine::isNoGraphics()) {\n'
            '\t\t// \tif (!camera)\n'
            '\t\t// \t\tcamera.reset(new PyCamera());\n'
            '\t\t// \tcamera->update(player_id);\n'
            '\t\t// }')
FILL_NEW = ('\t\tif (!GUIEngine::isNoGraphics() && player_id >= 0 && (unsigned int)player_id < Camera::getNumCameras()) {\n'
            '\t\t\tif (!camera)\n'
            '\t\t\t\tcamera.reset(new PyCamera());\n'
            '\t\t\tcamera->update(player_id);\n'
            '\t\t}')
MATRICES_OLD = ('\t\tview = n->getViewMatrix();\n'
                '\t\tprojection = n->getProjectionMatrix();')
MATRICES_NEW = ('\t\tn->updateAbsolutePosition();\n'
                '\t\tcore::vector3df pos = n->getAbsolutePosition(), target = n->getTarget(), up = n->getUpVector();\n'
                '\t\tcore::vector3df dir = target - pos;\n'
                '\t\tdir.normalize();\n'
                '\t\tup.normalize();\n'
                '\t\tif (core::equals(core::abs_<f32>(dir.dotProduct(up)), 1.f))\n'
                '\t\t\tup.X += 0.5f;\n'
                '\t\tview.buildCameraLookAtMatrixLH(pos, target, up);\n'
                '\t\tview *= n->getViewMatrixAffector();\n'
                '\t\tprojection.buildProjectionMatrixPerspectiveFovLH(n->getFOV(), n->getAspectRatio(), '
                'n->getNearValue(), n->getFarValue());')
CAMERA_INCLUDE = '#include "graphics/camera/camera.hpp"\n'
ENGINE_INCLUDE = '#include "guiengine/engine.hpp"\n'


def patched(text):
    """The text of state.cpp with both changes and the include GUIEngine::isNoGraphics needs; raises if it does not
    look like 0.7.4's."""
    for name, old, new in [('PyPlayer::update', FILL_OLD, FILL_NEW), ('PyCamera::update', MATRICES_OLD, MATRICES_NEW)]:
        if new in text:
            print(f'{name}: already patched')
        elif text.count(old) == 1:
            text = text.replace(old, new)
            print(f'{name}: patched')
        else:
            raise SystemExit(f'{name} does not look as in pystk2 0.7.4; patch it by hand')
    if ENGINE_INCLUDE not in text:
        if text.count(CAMERA_INCLUDE) != 1:
            raise SystemExit('the camera include is not where pystk2 0.7.4 has it; add guiengine/engine.hpp by hand')
        text = text.replace(CAMERA_INCLUDE, CAMERA_INCLUDE + ENGINE_INCLUDE)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('state_cpp', type=Path, help="pystk2's pystk_cpp/state.cpp")
    path = parser.parse_args().state_cpp
    text = path.read_text()
    new = patched(text)
    if new != text:
        path.write_text(new)


if __name__ == '__main__':
    main()
