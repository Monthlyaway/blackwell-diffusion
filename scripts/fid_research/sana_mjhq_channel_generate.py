"""Generate a fresh holdout with the observed floating-point transformer time grid."""
from pathlib import Path
from unittest.mock import patch
import runpy
import sys

from sana_mjhq_observed_steps import parent, physical_trace, audit


def main():
    path = Path(parent.__file__)
    with patch.object(parent.deploy, 'expected_trace', physical_trace), patch.object(sys, 'argv', [str(path), 'confirm']):
        runpy.run_path(str(path), run_name='__main__')
    if parent.roles_for(parent.read(parent.OUT/'selection.json')):
        audit()


if __name__ == '__main__':
    main()
