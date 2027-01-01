"""Release wheels carry the native library: package.sh copies it into heme/ and
names the platform in HEME_WHEEL_PLATFORM. Without it the wheel is pure Python."""

import os

from setuptools import setup

PLATFORM = os.environ.get("HEME_WHEEL_PLATFORM")
options = {}
if PLATFORM:
    from setuptools.command.bdist_wheel import bdist_wheel

    class NativeWheel(bdist_wheel):
        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            # ctypes: any Python 3, one operating system and CPU.
            return "py3", "none", PLATFORM

    options = {"bdist_wheel": NativeWheel}

setup(cmdclass=options)
