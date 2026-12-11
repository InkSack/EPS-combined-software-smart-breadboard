"""Numerical regression for planar calibration, not real-camera accuracy."""
import numpy as np
from board_plane import fit,transform,error
def main():
    target=np.array([[0,0],[80,0],[80,50],[0,50],[40,0],[80,25],[40,50],[0,25]],float)
    plane_to_image=np.array([[13,1.5,130],[-.4,11,80],[.001,.002,1]])
    source=transform(plane_to_image,target)
    H=fit(source,target)
    check=np.array([[12,8],[27,38],[62,18],[65,42],[39,27]])
    result=error(H,transform(plane_to_image,check),check)
    assert result['max_mm']<1e-8,result
    try:fit([[1,1],[2,2],[3,3],[4,4]],[[1,1],[2,2],[3,3],[4,4]])
    except ValueError:pass
    else:raise AssertionError('Collinear fit should fail.')
    rng=np.random.default_rng(33);H=fit(source+rng.normal(0,1,source.shape),target)
    noisy=error(H,transform(plane_to_image,check),check)
    print('Exact synthetic transform max residual:',result['max_mm'],'mm')
    print('Synthetic 1px landmark noise: independent RMSE',noisy['rmse_mm'],'mm; max',noisy['max_mm'],'mm')
    print('PASS: independent geometry test and degenerate point rejection.')
if __name__=='__main__':main()
