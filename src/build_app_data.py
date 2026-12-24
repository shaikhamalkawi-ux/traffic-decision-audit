"""Current R05 application build. Historical R04 build is build_app_data_r04.py."""
from runpy import run_path
from pathlib import Path
run_path(str(Path(__file__).with_name('build_app_r05.py')),run_name='__main__')
