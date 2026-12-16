"""Run the complete frozen experiment with the local SetCE interpreter."""
import sys, subprocess
from pathlib import Path
if __name__=='__main__':
    for name in ['test_channel','prepare','search','direct_cmi','evaluate_all','verify']:
        subprocess.run([sys.executable,'-B','-u',name+'.py'],cwd=Path(__file__).parent,check=True)
