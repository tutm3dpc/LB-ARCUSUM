import open3d as o3d
import numpy as np
from scipy import sparse
import scipy.sparse.linalg as lg
def norm(a):
    return np.sqrt(np.sum(a**2, axis=1))
def tri_area(p1, p2, p3):
    return norm(np.cross(p1 - p2, p1 - p3)) / 2
def cot(a, b):
    return np.einsum('ij,ij->i', a, b) / norm(np.cross(a, b))
def vertexArea(tri,ver):
    a =tri_area(ver[tri[:, 0]], ver[tri[:, 1]],ver[tri[:, 2]]).reshape(1, tri.shape[0])
    j = np.zeros((tri.shape[1], tri.shape[0]))
    s = np.concatenate((a, a, a), axis=0) / 3
    A = sparse.csr_matrix((s.flatten(), (tri.T.flatten(), j.flatten())),
                          shape=(ver.shape[0], 1)).T.toarray()
    A = sparse.spdiags(A, [0], ver.shape[0], ver.shape[0])
    return A
def cot_weight(tri, ver):
    i = tri.copy()
    j = i.copy()
    i = i.flatten(order='F')
    j[:, [0, 1, 2]] = j[:, [1, 2, 0]]
    j = j.flatten(order='F')
    a1 = cot(ver[tri[:, 0]] - ver[tri[:, 1]],
             ver[tri[:, 0]] - ver[tri[:, 2]])
    a2 = cot(ver[tri[:, 1]] -ver[tri[:, 0]],
             ver[tri[:, 1]] - ver[tri[:, 2]])
    a3 = cot(ver[tri[:, 2]] - ver[tri[:, 1]],
             ver[tri[:, 2]] - ver[tri[:, 0]])
    a_all = (np.concatenate((a3, a1, a2), axis=0) / 2)
    I = np.concatenate((i, j, i, j), axis=0)
    J = np.concatenate((j, i, i, j), axis=0)
    S = np.concatenate((-a_all, -a_all, a_all, a_all), axis=0)
    w = sparse.csr_matrix((S, (I, J)), shape=(ver.shape[0], ver.shape[0]))
    return w
def cot_lp(A, W, k):
    eig_value, eig_vec = lg.eigsh(W, M=A,k=lb_spectrum_matrix.shape[0], which='LM', sigma=0)
    return eig_value, eig_vec

def LB_spectrum_matrix(radius,height,loc,scale,k,N,shift1,shift2):
    global lb_spectrum_matrix
    lb_spectrum_matrix=np.mat(np.zeros((k, N)))
    np.random.seed(0)
    mesh = o3d.geometry.TriangleMesh.create_cylinder(radius + shift1, height + shift2, resolution=500,split=6)
    for i in range(N):
        ver = np.asarray(mesh.vertices)
        ver1 = ver + np.random.normal(loc, scale, size=(ver.shape[0], ver.shape[1]))
        tri= np.asarray(mesh.triangles)
        A = vertexArea(tri, ver1)
        W = cot_weight(tri, ver1)
        eig_value, eig_vec = cot_lp(A, W, k)
        lb_spectrum_matrix[:,i]=eig_value.reshape(k,1)
        np.savetxt('LB_spectrum_IC_16.csv', lb_spectrum_matrix.T, delimiter=',')

LB_spectrm_matrix_OC =LB_spectrum_matrix(10,50,0,0.05,16,2000,0,0)
# LB_spectrm_matrix_OC =LB_spectrum_matrix(10,50,0,0.05,16,2000,-0.008,0)
# LB_spectrm_matrix_OC =LB_spectrum_matrix(10,50,0,0.05,10,2000,0,-0.08)
