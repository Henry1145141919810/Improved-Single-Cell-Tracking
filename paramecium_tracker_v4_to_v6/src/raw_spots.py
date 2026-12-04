"""在原始灰度图局部寻找独立亮峰。所有坐标属于裁剪后的原图。"""
import cv2
import numpy as np

def spots(img, center, radius, sigma=3):
    cx,cy=center
    pad=radius+16
    x0,y0=max(0,int(cx-pad)),max(0,int(cy-pad))
    patch=img[y0:int(cy+pad+1),x0:int(cx+pad+1)].astype('float32')
    if min(patch.shape,default=0)<7:return []
    smooth=cv2.GaussianBlur(patch,(0,0),sigma)
    bg=float(np.median(smooth))
    noise=max(0.18,1.4826*float(np.median(np.abs(smooth-bg))))
    peaks=(smooth>=cv2.dilate(smooth,np.ones((9,9),np.uint8))) & (smooth>=bg+max(1.1,4*noise))
    count,_,_,centers=cv2.connectedComponentsWithStats(peaks.astype('uint8'))
    found=[]
    for x,y in centers[1:]:
        if np.hypot(x+x0-cx,y+y0-cy)>radius:continue
        yy,xx=np.ogrid[:patch.shape[0],:patch.shape[1]]
        disk=(xx-x)**2+(yy-y)**2<=8**2
        strength=float(smooth[round(y),round(x)]-bg)
        mask=disk & (smooth>=bg+0.45*strength)
        weights=(smooth-bg)*mask
        loc=np.array([x0+(xx*weights).sum()/weights.sum(),y0+(yy*weights).sum()/weights.sum()])
        found.append((loc,strength,mask.sum(),float(np.median(patch[mask]))))
    return found

