from pairs import *
dst=Path("pilot")
dst.mkdir(exist_ok=True)
for k in cams:
    tiles=Path("twins")/(k+'.tiles')
    h=252 if k in cams[:2]else 280
    byte=6*448*h+448*h//4
    assert tiles.stat().st_size>=byte*1200
    if not (dst/tiles.name).exists():(dst/tiles.name).symlink_to(tiles.absolute())
    write(dst/(k+'.json'),dict(tile_width=448,tile_height=h,limit=1200,first=0))
mosaic(dst,'s320.mp4',320,30)
mosaic(dst,'s384.mp4',384,31)

