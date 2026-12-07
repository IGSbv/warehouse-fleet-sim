"""Shared metre-scale geometry for SDF, URDF and USD; decorative shapes never collide."""
from dataclasses import dataclass

@dataclass(frozen=True)
class Box:
    name: str
    size: tuple
    xyz: tuple
    color: tuple
    collision: bool = False

def layout():
    steel, orange = (0.09, 0.16, 0.22), (0.96, 0.39, 0.08)
    result = [Box('Floor', (14., 12., .1), (0., 0., -.05), (.39,.43,.47))]
    # One separate ground plane supplies ground contact at z=0.
    for row, y in enumerate((-2.7, 0., 2.7)):
        prefix = f'Rack_{row+1}'
        result.append(Box(prefix+'_Collision', (10.5, .55, 2.), (0., y, 1.), steel, True))
        for bay in range(8):
            x = -5.20 + bay * (10.4/7)
            for side in (-.24, .24):
                result.append(Box(f'{prefix}_Post_{bay}_{side}', (.065,.065,2.05), (x,y+side,1.025), steel))
        for level, z in enumerate((.18, .95, 1.72)):
            result.append(Box(f'{prefix}_Deck_{level}', (10.45,.54,.07), (0.,y,z), orange))
            for bay in range(7):
                x = -4.46 + bay * (10.4/7)
                result.append(Box(f'{prefix}_Parcel_{level}_{bay}', (.88,.46,.48), (x,y,z+.275), (.58+.04*(bay%3),.43,.27)))
    for side in (-1, 1):
        result += [Box(f'EndWall_{side}', (.16,12.,2.4), (side*7.,0.,1.2), (.67,.71,.73), True),
                   Box(f'SideWall_{side}', (14.,.16,2.4), (0.,side*6.,1.2), (.67,.71,.73), True)]
        for i in range(10):
            x,y = -5.+i,side*4.5
            result.append(Box(f'Bay_{side}_{i}', (.76,.76,.004), (x,y,.003), (.08,.26,.40)))
            for offset in (-.38,.38):
                result.append(Box(f'BayLine_{side}_{i}_{offset}', (.025,.78,.005), (x+offset,y,.005), (.85,.91,.94)))
        for y in (side*1.35,side*3.65):
            for i in range(13):
                result.append(Box(f'Lane_{y}_{i}', (.42,.028,.004), (-5.4+i*.9,y,.004), (.89,.75,.22)))
    for i,(x,y) in enumerate(((-5.5,-3.5),(-5.5,-4.5),(-5.5,4.5))):
        result.append(Box(f'Charging_{i}', (.82,.82,.005), (x,y,.006), (.08,.58,.42)))
    for i,x in enumerate((-5.7,5.7)):
        result.append(Box(f'Dispatch_{i}', (.75,1.,.005), (x,0.,.006), (.98,.64,.10)))
    return [Box(b.name.replace('-','m').replace('.','p'),b.size,b.xyz,b.color,b.collision) for b in result]
