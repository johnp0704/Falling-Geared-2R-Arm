import os
import numpy as np
import mujoco
import mediapy as media
import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont
from project2 import G, DT, HERE, arm2r_xml, simulate

media.set_ffmpeg(imageio_ffmpeg.get_ffmpeg_exe()) #bundled ffmpeg
FPS, W, H = 30, 640, 480 #video frame rate and size

# Scene
model = mujoco.MjModel.from_xml_string(arm2r_xml(G))
model.geom_size[:, 0] = 0.04 #thicker links so they show up, visual only
model.geom_rgba[:] = [[0.2, 0.5, 0.9, 1], [0.9, 0.5, 0.2, 1]] #link 1 blue, link 2 orange
data = mujoco.MjData(model)
cam = mujoco.MjvCamera() #camera looking at x-z plane
cam.lookat[:] = [0, 0, 0] #center view at origin
cam.distance, cam.azimuth, cam.elevation = 5.5, 90, 0 #cam params
renderer = mujoco.Renderer(model, H, W) #built-in renderer
font = ImageFont.load_default(size=24) #font size

# Frames
runs = [("a", G, "(a) open leads"), ("b", G, "(b) shorted leads"), ("c", G, "(c) held, shorted at t=1 s"), #d3 cases
        ("b", 10, "(b) shorted, G = 10"), ("b", 50, "(b) shorted, G = 50"), ("b", 100, "(b) shorted, G = 100")] #d6 gear ratios
every = int(round(1 / (FPS*DT))) #sim steps per video frame
frames = [] #frames list
for case, g, label in runs: #for each scenario
    s = simulate(case, g) #run simulation
    for k in range(0, len(s["t"]), every): #for 10 seconds at each case
        data.qpos[:] = s["q"][k] #get joint data, same links for every G so one model renders all
        mujoco.mj_forward(model, data) #place the links at the recorded angles
        renderer.update_scene(data, camera=cam) #update renderer
        img = Image.fromarray(renderer.render()) #update image
        ImageDraw.Draw(img).text((10, 10), f"{label}   t = {s['t'][k]:.2f} s", fill="white", font=font) #case and time label
        frames.append(np.array(img)) #append the frame
renderer.close() #end rendering
media.write_video(os.path.join(HERE, "D3_cases.mp4"), frames, fps=FPS) #write video file