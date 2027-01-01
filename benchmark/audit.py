import csv,math,datetime as dt
from pathlib import Path
for name in ('ETTh1','ETTh2','ETTm1','ETTm2'):
    hourly='h' in name
    step=dt.timedelta(minutes=60 if hourly else 15)
    start=dt.datetime(2016,7,1)
    with Path('data',name+'.csv').open() as f:
        rows=csv.reader(f)
        assert next(rows)==['date','HUFL','HULL','MUFL','MULL','LUFL','LULL','OT']
        for i,row in enumerate(rows):
            assert len(row)==8 and all(math.isfinite(float(v)) for v in row[1:]),(name,i)
            assert dt.datetime.fromisoformat(row[0])==start+i*step,(name,i)
        assert i+1==(17420 if hourly else 69680),name
        print(name,i+1,'rows, 7 channels, complete grid')
