# install svgwrite, lxml, cairosvg

import svgwrite
from lxml import etree
import xml.etree.ElementTree as ET
import os
from cairosvg import svg2png
import cv2
from matplotlib import pyplot as plt

def load(filename):
    svg_file = etree.parse(filename)
    return svg_file.getroot()

def save(svg, filename):
    svg.save(filename)


def show(svg):
    svg.save("temp.svg")
    svg2png(url="temp.svg", write_to="temp.png")
    img = cv2.imread("temp.png")
    plt.imshow(img)


def fig2svg(fig):
    fig.savefig("temp.svg")
    svg = load("temp.svg")
    return svg

def add_rectangle(dwg, insert=(0, 0), size=(100, 50), fill='none', stroke='black', stroke_width=2):
  """
  Adds a rectangle element to the SVG drawing.

  Args:
      dwg: The svgwrite drawing object.
      insert: A tuple (x, y) specifying the top-left corner of the rectangle.
      size: A tuple (width, height) of the rectangle.
      fill: The fill color for the rectangle (default: 'none').
      stroke: The stroke color for the outline (default: 'black').
      stroke_width: The width of the stroke (outline) in pixels (default: 2).
  """
  dwg.add(dwg.rect(insert=insert, size=size, fill=fill, stroke=stroke, stroke_width=stroke_width))


def add_arrow(root, x1, y1, x2, y2, stroke='black'):
    arrow = ET.Element('line', x1=str(x1), y1=str(y1), x2=str(x2), y2=str(y2), style='stroke:{}; marker-end: url(#arrowhead)'.format(stroke))
    root.append(arrow)

def add_text(root, x, y, text, fill='black', font_size='12px'):
    text_elem = ET.Element('text', x=str(x), y=str(y), fill=fill, style='font-size:{}'.format(font_size))
    text_elem.text = text
    root.append(text_elem)


def delete_selected_objects(root, selected_ids):
    for elem_id in selected_ids:
        # Find and remove elements with the specified ID
        for elem in root.findall(".//*[@id='{}']".format(elem_id)):
            root.remove(elem)

