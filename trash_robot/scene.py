"""Locate the trash scene so both the sim server and offline tools can load it.

The scene <include>s stretch.xml / docking_station.xml by relative path, so it must be
loaded from inside the installed stretch_mujoco models directory. We place a symlink there.
"""
import os
from pathlib import Path

import stretch_mujoco

from trash_robot.config import SCENE_FILE


def models_dir() -> Path:
    return Path(stretch_mujoco.__file__).resolve().parent / "models"


def scene_path() -> str:
    """Path to trash_scene.xml inside the installed stretch_mujoco package (symlinked)."""
    link = models_dir() / SCENE_FILE.name
    if link.is_symlink() and link.resolve() == SCENE_FILE.resolve():
        return str(link)
    if link.exists() or link.is_symlink():
        raise RuntimeError(f"{link} exists but is not a symlink to {SCENE_FILE}; remove it and retry.")
    os.symlink(SCENE_FILE, link)
    return str(link)
