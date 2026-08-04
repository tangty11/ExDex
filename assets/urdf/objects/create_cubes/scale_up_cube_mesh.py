import open3d as o3d
import os
import numpy as np

# Function to scale a geometry
def scale_geometry(geometry, scale_factors):
    transformation = [[scale_factors[0], 0, 0, 0],
                      [0, scale_factors[1], 0, 0],
                      [0, 0, scale_factors[2], 0],
                      [0, 0, 0, 1]]
    geometry.transform(transformation)
    return geometry

def generate_urdf_file(filename):
    urdf_template = '''<?xml version="1.0"?>
<robot name="object">
  <link name="object">
    <visual>
      <origin xyz="0 0 0"/>
      <geometry>
        <mesh filename="cube.obj" scale="1 1 1"/>
      </geometry>
    </visual>
    <collision>
      <origin xyz="0 0 0"/>
      <geometry>
        <mesh filename="cube.obj" scale="1 1 1"/>
      </geometry>
    </collision>
    <inertial>
      <density value="567.0"/>
    </inertial>
  </link>
</robot>'''

    with open('/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/{}/object.urdf'.format(filename), 'w') as file:
        file.write(urdf_template)

# Paths to your OBJ files
obj_files = ['/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/cube_multicolor.obj']  # Update with your file names and paths

# Scale factors range
scale_factor_range_x = range(1)
scale_factor_range_y = range(2)
scale_factor_range_z = range(6)

# Load and scale each OBJ file
for obj_file in obj_files:
    # Load OBJ file    
    # Generate random scale factors in the specified range
    # Scale the geometry
    for x in scale_factor_range_x:
        for y in scale_factor_range_y:
            for z in scale_factor_range_z:
                geometry = o3d.io.read_triangle_mesh(obj_file)
                # scaled_geometry = scale_geometry(geometry, [0.15+x*0.02, 0.3, 0.035+z*0.002])
                # scaled_geometry = scale_geometry(geometry, [0.3, 0.035+z*0.002, 0.15+x*0.02])
                scaled_geometry = scale_geometry(geometry, [0.2, 0.02+z*0.005, 0.15+y*0.05])
    
                # Export scaled geometry as OBJ
                dir_path = "/home/admin01/src/IsaacGymEnvs/assets/urdf/objects/meshes_wall_finetune/" + 'scaled_{}_{}_{}'.format(x, y, z)
                os.makedirs(dir_path, exist_ok=True)
                output_obj_file = dir_path + "/cube.obj"
                o3d.io.write_triangle_mesh(output_obj_file, scaled_geometry)
                
                print(f'Scaled mesh exported to {output_obj_file}')
                generate_urdf_file('scaled_{}_{}_{}'.format(x, y, z))

# Replace 'cube_multicolor_scale' with your desired filename (without the .obj extension)
