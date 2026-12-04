"""从同一帧裁剪原图构造三栏慢放；空帧没有轨迹符号。"""
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
def movie(path, frames, raw, old, new, camera, ids, captions, gain=9, sources=()):
    writer=None
    try:
        for f in frames:
            x,y,w,h=camera(f)
            scale=min(4,480/w,390/h)
            width,height=2*round(w*scale/2),2*round(h*scale/2)
            img=raw(f)[y:y+h,x:x+w]
            gray=cv2.resize(cv2.multiply(img,float(gain)),(width,height))
            canvas=Image.new('RGB',(width*3,height+68))
            draw=ImageDraw.Draw(canvas)
            for k,data in enumerate((None,old,new)):
                base=k*width
                canvas.paste(Image.fromarray(gray).convert('RGB'),(base,64))
                draw.text((base+5,3),captions[k],font=FONT,fill='white')
                draw.text((base+5,31),f'#{f}   原图 ×{gain}   0.5 倍速',font=FONT,fill='#a8c3d2')
                if data is None: continue
                rows=data[(data.frame==f)&data.x.between(x,x+w-1)&data.y.between(y,y+h-1)]
                boxes=[]
                for row in rows.itertuples():
                    tid=int(row.track_id)
                    xx=round((row.x-x)*width/w); yy=round((row.y-y)*height/h)+64
                    color='#ffd944' if tid in ids else '#5cd9e3'
                    draw.ellipse((base+xx-6,yy-6,base+xx+6,yy+6),outline=color,width=2)
                    label=f'{tid}〔源{int(row.online_track_id)}〕' if tid in sources else str(tid); lw=round(draw.textlength(label,font=FONT))
                    tx=max(0,min(width-lw-2,xx+8)); ty=max(65,min(height+40,yy-22))
                    while any(abs(ty-oy)<20 and abs(tx-ox)<50 for ox,oy in boxes) and ty+21<height+47:ty+=20
                    boxes.append((tx,ty));draw.text((base+tx,ty),label,font=FONT,fill=color,stroke_width=1,stroke_fill='black')
            if writer is None:
                writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),7.5,canvas.size)
                if not writer.isOpened():raise OSError(path)
            writer.write(cv2.cvtColor(np.asarray(canvas),cv2.COLOR_RGB2BGR))
    finally:
        if writer is not None: writer.release()
    cap=cv2.VideoCapture(str(path))
    count=0
    while cap.read()[0]:count+=1
    fps=cap.get(cv2.CAP_PROP_FPS);cap.release()
    assert count==len(frames) and abs(fps-7.5)<0.01

