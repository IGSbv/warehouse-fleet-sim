"""Generate Gazebo world and static URDF from the canonical layout."""
from pathlib import Path
import xml.etree.ElementTree as ET
from warehouse_layout import layout

def text(parent, tag, value):
    ET.SubElement(parent, tag).text = value

def numbers(values):
    return ' '.join(f'{v:.6g}' for v in values)

def main():
    root = Path(__file__).resolve().parents[1]
    sdf = ET.Element('sdf', version='1.6')
    world = ET.SubElement(sdf,'world',name='warehouse')
    text(world,'gravity','0 0 -9.81')
    physics = ET.SubElement(world,'physics',type='ode')
    text(physics,'max_step_size','.001')
    text(physics,'real_time_update_rate','1000')
    for name in ('ground_plane','sun'):
        text(ET.SubElement(world,'include'),'uri','model://'+name)
    scene = ET.SubElement(world,'scene')
    text(scene,'ambient','.65 .65 .65 1')
    text(scene,'background','.13 .18 .23 1')
    gui = ET.SubElement(world,'gui',fullscreen='0')
    text(ET.SubElement(gui,'camera',name='overview'),'pose','12 -14 13 0 .64 2.30')
    robot = ET.Element('robot',name='warehouse_scene')
    ET.SubElement(robot,'link',name='world')
    for box in layout():
        model = ET.SubElement(world,'model',name=box.name)
        text(model,'static','true')
        text(model,'pose',numbers((*box.xyz,0,0,0)))
        link = ET.SubElement(model,'link',name='body')
        if box.collision:
            geometry = ET.SubElement(ET.SubElement(link,'collision',name='proxy'),'geometry')
            text(ET.SubElement(geometry,'box'),'size',numbers(box.size))
        if not box.name.endswith('Collision'):
            visual = ET.SubElement(link,'visual',name='body')
            text(ET.SubElement(ET.SubElement(visual,'geometry'),'box'),'size',numbers(box.size))
            material = ET.SubElement(visual,'material')
            text(material,'ambient',numbers((*box.color,1)))
            text(material,'diffuse',numbers((*box.color,1)))
        urdf_link = ET.SubElement(robot,'link',name=box.name)
        kinds = ('collision',) if box.name.endswith('Collision') else ('visual','collision') if box.collision else ('visual',)
        for kind in kinds:
            shape = ET.SubElement(urdf_link,kind)
            ET.SubElement(ET.SubElement(shape,'geometry'),'box',size=numbers(box.size))
            if kind == 'visual':
                ET.SubElement(ET.SubElement(shape,'material',name=box.name+'_material'),'color',rgba=numbers((*box.color,1)))
        joint = ET.SubElement(robot,'joint',name=box.name+'_fixed',type='fixed')
        ET.SubElement(joint,'parent',link='world')
        ET.SubElement(joint,'child',link=box.name)
        ET.SubElement(joint,'origin',xyz=numbers(box.xyz),rpy='0 0 0')
    for element,path in ((sdf,root/'src/warehouse_gazebo/worlds/warehouse.world'),
                         (robot,root/'src/warehouse_description/urdf/warehouse_scene.urdf')):
        ET.indent(element,space='  ')
        ET.ElementTree(element).write(path,encoding='utf-8',xml_declaration=True)
        print('Generated',path)

if __name__ == '__main__':
    main()
