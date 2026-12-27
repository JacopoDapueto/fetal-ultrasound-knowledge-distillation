# makes the package fetal_kd visible when a script is run from any folder
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
