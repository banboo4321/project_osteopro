"""Create contact sheets from generated scientific QC figures for inspection."""
from pathlib import Path
import sys
import json
from PIL import Image, ImageOps, ImageDraw
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from ctpipeline.common import Config
cfg=Config(ROOT/'configs'/'test.json')
cases=sys.argv[1:] or [p.name for p in (cfg.run/'cases').iterdir() if p.is_dir()]
for case in cases:
    directory=cfg.run/'cases'/case
    rows=json.loads((directory/'roi'/'vertebrae.json').read_text(encoding='utf-8'))
    files=[directory/'qc'/(r['vertebra']+'_overlay.png') for r in rows if r['roi_file']]
    width,height=780,330
    sheet=Image.new('RGB',(2*width,((len(files)+1)//2)*height),'white')
    for i,path in enumerate(files):
        with Image.open(path) as image:
            tile=ImageOps.contain(image.convert('RGB'),(width,height))
            sheet.paste(tile,((i%2)*width,(i//2)*height))
    result=ROOT/'reports'/(case+'_roi_contact_sheet.png')
    sheet.save(result)
    print(case, 'contact sheet:',len(files),'ROI images')
