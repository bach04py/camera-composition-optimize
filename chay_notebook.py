"""Chạy các cell code của một notebook trong một namespace, với mô hình giả."""
import json, sys, os, time
import matplotlib; matplotlib.use('Agg')
nb_path, mode = sys.argv[1], sys.argv[2]
os.environ.setdefault('BOCUC_GIA', '1')
os.environ.setdefault('BOCUC_LIB', os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('BOCUC_PICD', 'picd')
nb = json.load(open(nb_path)); g = {'__name__': '__main__'}
for i, c in enumerate(nb['cells']):
    if c['cell_type'] != 'code': continue
    s = ''.join(c['source']).replace("MODE = 'smoke'", f"MODE = '{mode}'")
    s = s.replace('from IPython.display import FileLink, display', 'FileLink = display = lambda *a: None')
    t0 = time.time(); print(f'\n#### cell {i+1}')
    exec(compile(s, f'cell{i+1}', 'exec'), g); print(f'## {time.time()-t0:.1f}s')
