import xml.etree.ElementTree as ET
from datetime import datetime

import cairosvg

# Recursively browse all elements in the SVG
def browse_svg(element, depth=0):
    print("  " * depth + f"Tag: {element.tag}, Attributes: {element.attrib}")
    if element.text == 'Project Name':
        print('-------------')
        print('-------------')
    for subelement in element:
        browse_svg(subelement, depth + 1)

# browse_svg(root)


# Function to recursively find and delete the rectangle
def find_and_delete(element, rect):
    for child in element:
        if child.tag.endswith('rect') and all(child.attrib.get(k) == v for k, v in rect.attrib.items()):
            # If the rectangle matches the attributes, delete it
            print(f"Deleting rectangle: {child.attrib}")
            element.remove(child)
            return True
        # Recursively search in child elements
        if find_and_delete(child, rect):
            return True
    return False


def find_parent(root, target):
    for parent in root.iter():
        for child in parent:
            if child == target:
                return parent
    return None


def fix_svg_bkg(svg_path,background_color):
    # Load the SVG file
    tree = ET.parse(svg_path)
    root = tree.getroot()

    # Get SVG dimensions
    svg_width = float(root.attrib.get('width', 0))
    svg_height = float(root.attrib.get('height', 0))

    # Find rectangles matching SVG size
    rectangles = []
    for element in root.iter():
        if element.tag.endswith('rect'):
            rect_width = float(element.attrib.get('width', 0))
            rect_height = float(element.attrib.get('height', 0))
            if rect_width == svg_width and rect_height == svg_height:
                rectangles.append(element)

    # Keep only one large rectangle
    if len(rectangles) > 1:
        for rect in rectangles[1:]:
            find_and_delete(root, rect)

    # Set the color of the remaining large rectangle
    parent = find_parent(root, rectangles[0])
    styles = parent.attrib.get('style', '').split(';')
    for i,part in enumerate(styles):
        if part.strip().startswith('fill'):
            styles[i] = f'fill:rgb({background_color[0]},{background_color[1]},{background_color[2]})'
        if part.strip().startswith('stroke'):
            styles[i] = 'none'
    parent.attrib['style'] = ';'.join(styles)

    # Save the modified SVG
    today = datetime.now().strftime('%d%m%y')
    output_path = svg_path.replace('.svg', f'_fixed_{today}.svg')
    tree.write(output_path)
    cairosvg.svg2pdf(url=output_path, write_to=output_path.replace('.svg', '.pdf'))
    return tree


def fix_project_setup():
    # Load the SVG file
    svg_file = '/groups/branson/home/kabram/temp/APT_ProjectSetup.svg'
    new = fix_svg_bkg(svg_file,[0,62,93])


def fix_track_movie():
    # Load the SVG file
    svg_file = '/groups/branson/home/kabram/temp/APT_TrackMovie.svg'
    new = fix_svg_bkg(svg_file,[0,0,0])