import open3d as o3d
import numpy as np

def cy_si1(radius, height, shift1, shift2,resolution, split):
    actual_radius = radius + shift1
    actual_height = height + shift2
    mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=actual_radius, height=actual_height,
        resolution=resolution, split=split)
    return mesh

def cy_si2(radius, height, total_points):
    side_points = int(total_points * 0.6)
    bottom_points = int(total_points * 0.2)
    top_points = total_points - side_points - bottom_points
    points_list = []
    angles = np.random.uniform(0, 2 * np.pi, side_points)
    z = np.random.uniform(0, height, side_points)
    r = radius * (1 + np.random.normal(0, 0.02, side_points))
    x = r * np.cos(angles)
    y = r * np.sin(angles)
    points_list.append(np.column_stack([x, y, z]))
    angles = np.random.uniform(0, 2 * np.pi, bottom_points)
    r = np.sqrt(np.random.uniform(0, 1, bottom_points)) * radius
    x = r * np.cos(angles)
    y = r * np.sin(angles)
    z = np.zeros(bottom_points)
    points_list.append(np.column_stack([x, y, z]))
    angles = np.random.uniform(0, 2 * np.pi, top_points)
    r = np.sqrt(np.random.uniform(0, 1, top_points)) * radius
    x = r * np.cos(angles)
    y = r * np.sin(angles)
    z = np.full(top_points, height)
    points_list.append(np.column_stack([x, y, z]))
    points_array = np.vstack(points_list)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points_array)
    pcd.paint_uniform_color([0, 0, 1])
    return pcd

cy1 = cy_si1(10,50,0,0,500,6)
cy2 = cy_si2(10,50,2000)

