import cv2
import numpy as np
import sys
from pathlib import Path

out = Path("outputs/motion_alignment/bind/audit13/gallery")
for ds in sys.argv[1:]:
    ims = []
    for i in range(1, 13):
        im = cv2.imread(str(out / f"{ds}_{i:02}.jpg"))
        im = cv2.resize(im[64:626], (388, 152), interpolation=cv2.INTER_AREA)
        cv2.putText(im, str(i), (6, 21), 0, 0.63, (0, 0, 190), 2, cv2.LINE_AA)
        ims.append(im)
    cv2.imwrite(
        str(out / f"{ds}.jpg"), np.vstack([np.hstack(ims[i : i + 3]) for i in range(0, 12, 3)])
    )
