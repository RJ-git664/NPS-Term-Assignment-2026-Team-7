from pathlib import Path
import random,csv
ROOT=Path(__file__).resolve().parent
RULES={'robot':('moves','box','crate','tool'),'sensor':('measures','temperature','pressure','humidity'),'camera':('captures','image','video','frame'),'computer':('processes','signal','data','packet'),'drone':('scans','field','road','roof'),'controller':('adjusts','motor','valve','switch')}
PLACES=['lab','factory','office','station','workshop']
TIMES=['today','daily','nightly','regularly']
def generate():
    sentences=[f'the {s} {r[0]} the {o} in the {p} {t}' for s,r in RULES.items() for o in r[1:] for p in PLACES for t in TIMES]
    random.Random(42).shuffle(sentences)
    with (ROOT/'corpus.csv').open('w',newline='') as f:
        w=csv.writer(f); w.writerow(['text','split']); w.writerows((s,'train' if i<288 else 'test') for i,s in enumerate(sentences))
    print('360 sentences: 288 train, 72 test')
if __name__=='__main__': generate()
