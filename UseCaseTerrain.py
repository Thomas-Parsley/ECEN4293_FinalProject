import os
import numpy as np
from CubicSpline import show_spline

#this is just something for demo data if needed
def demo_terrain():
    x = np.linspace(0, 1000, 8)
    y = np.linspace(0, 1000, 8)
    xx, yy = np.meshgrid(x, y)

    def terrain_point(cx, cy, height, width):
        return height*np.exp(-((xx - cx)**2 + (yy - cy)**2)/(2*width**2))

    # flat ground at 100 (constant), two hills (additions), one dip (subratction)
    z = 100 + terrain_point(300, 300, 120, 160) + terrain_point(720, 650, 180, 200) - terrain_point(650, 250, 60, 140)
    return x, y, z

#random waves
def wave_terrain():
    x = np.linspace(0, 1000, 40)
    y = np.linspace(0, 1000, 40)
    xx, yy = np.meshgrid(x, y)
    z = np.zeros_like(xx)
    for _ in range(np.random.randint(3, 6)):
        #each wave gets a rando direction, size, and starting point
        angle = np.random.uniform(0, 2*np.pi)
        wavelength = np.random.uniform(150, 400)
        phase = np.random.uniform(0, 2*np.pi)
        height = np.random.uniform(0.3, 1)
        z += height * np.sin(2 * np.pi * (xx * np.cos(angle) + yy * np.sin(angle)) / wavelength + phase)
    #scale so the tallest wave is exactly 50
    z = z/np.abs(z).max()*50
    return x, y, z

#you can input a csv in to show the terrain of something
def load_csv(path):
    # CSV format: top row = x values, left column = y values, rest = z elevation; top-left cell: any number it doesnt matter
    lines = open(path).read().replace("\t", ",").splitlines()
    data = np.loadtxt(lines, delimiter=",")
    return data[0, 1:], data[1:, 0], data[1:, 1:]

# CSV format: top row = x values, left column = y values, rest = z elevation; top-left cell: any number it doesnt matter
# 0,   x0,  x1,  x2
# y0,  z,   z,   z
# y1,  z,   z,   z
# y2,  z,   z,   z
while True:
    name = input("Please input CSV file name, type wave for random waves, or press enter for demo: ").strip()
    if name == "":
        x, y, z = demo_terrain()
        break
    if name.lower() == "wave":
        x, y, z = wave_terrain()
        break
    # look in the terraindata subfolder first, then the same folder as this script
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, "terraindata", name), os.path.join(here, name)):
        if os.path.isfile(path):
            x, y, z = load_csv(path)
            break
    else:
        print(f"Couldn't find '{name}' in terraindata folder or the current folder. Try again.")
        continue
    break

# plot it (title and labels can be changed to use this for something else)
show_spline(x, y, z, title="Terrain Case", xlabel="x (m)", ylabel="y (m)", zlabel="elevation (m)")