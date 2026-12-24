"""Static camera profile for the nine-panel Isaac viewer. No reference frames or class IDs at runtime."""
from pathlib import Path
import json,numpy as np,cv2 as cv
class CameraColor:
    def __init__(self,stream,folder):
        profiles=json.loads((Path(folder)/'data/tone.json').read_text())
        self.p={}
        self.enabled=True
        self.compose=stream.finish
        for name,row in profiles.items():
            mat=np.float32(row['mix'])
            lut=np.uint8(row['lut']).reshape(1,256,3)
            assert mat.shape==(3,3) and np.isfinite(mat).all()
            assert np.diff(lut.astype('i'),axis=1).min()>=0
            self.p[name]=(mat,lut)
        stream.finish=self.finish
    def finish(self,images):
        if self.enabled:
            images={k:cv.LUT(cv.transform(im,self.p[k][0]),self.p[k][1]) for k,im in images.items()}
        return self.compose(images)
