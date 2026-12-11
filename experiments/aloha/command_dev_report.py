"""Rebuild all development reports from receipted outputs, then plot."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
import json,sys,subprocess
from pathlib import Path
from command_campaign import check,digest
D=Path(__file__).resolve().parent

def run(root):
    for name,module,extra in [('grid-aloha','grid_report',None),('matrix','matrix_report',None),('logged','logged_report',None),
                              ('norm','norm_report','matrix'),('probe','probe_report','matrix'),('whole','whole_report','matrix'),
                              ('factual','factual_report','logged'),('bridge','bridge','grid-aloha')]:
        q=root/name
        c=check(q)
        receipt=json.loads((q/'receipt.json').read_text())
        assert receipt['manifest']==digest(q/'manifest.json')
        assert len(receipt['hashes'])==len(c['jobs'])==20
        for p,h in receipt['hashes'].items():assert digest(q/'rows'/p)==h
        args=[root/extra] if extra else []
        subprocess.run([sys.executable,D/f'command_{module}.py',q,*args],check=True,stdout=subprocess.DEVNULL)
        print(name,flush=True)
    subprocess.run([sys.executable,D/'command_figure.py',root],check=True)
if __name__=='__main__':run(Path(sys.argv[1]))
