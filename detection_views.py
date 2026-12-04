"""Deterministic overlapping views and class-aware duplicate suppression."""
def regions(width,height,side,overlap=.35,limit=16):
    if not side:return []
    def axis(length,size):
        if length<=size:return [0]
        stride=max(1,round(size*(1-overlap)))
        positions=list(range(0,length-size+1,stride))
        if positions[-1]!=length-size:positions.append(length-size)
        return positions
    while True:
        xs,ys=axis(width,min(side,width)),axis(height,min(side,height))
        if len(xs)*len(ys)<=limit:break
        side=round(side*1.15)+1
    result=[(x,y,min(width,x+side),min(height,y+side)) for y in ys for x in xs]
    return [r for r in result if r!=(0,0,width,height)]

def map_box(xyxy,region,width,height,edge_margin=2):
    left,top,right,bottom=region
    x1,y1,x2,y2=xyxy;cw,ch=right-left,bottom-top
    # Internal crop edges can cut one fruit into several apparent instances.
    if (left>0 and x1<=edge_margin) or (top>0 and y1<=edge_margin) or (right<width and x2>=cw-edge_margin) or (bottom<height and y2>=ch-edge_margin):return None
    return [max(0,x1+left),max(0,y1+top),min(width,x2+left),min(height,y2+top)]

def overlap(first,second):
    a,b=first['xyxy'],second['xyxy']
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=max(0,a[2]-a[0])*max(0,a[3]-a[1]);bb=max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return (intersection/(aa+bb-intersection) if aa+bb>intersection else 0,
            intersection/min(aa,bb) if min(aa,bb)>0 else 0)

def merge(boxes,iou=.5,ios=.85,max_det=100):
    selected=[];represented=[]
    for box in sorted(boxes,key=lambda b:-b['confidence']):
        duplicate=False;candidates=[];view=box.get('_view')
        for index,kept in enumerate(selected):
            if box['class']!=kept['class']:continue
            if view is not None and view in represented[index]:continue
            intersection,containment=overlap(box,kept)
            if intersection>=iou or containment>=ios:candidates.append((intersection+containment*.01,index))
        if candidates:
            _,index=max(candidates);represented[index].add(view);duplicate=True
        if not duplicate:selected.append(box);represented.append({view})
        if len(selected)>=max_det:break
    return selected
