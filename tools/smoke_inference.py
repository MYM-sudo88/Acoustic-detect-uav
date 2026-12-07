"""CPU checkpoint/feature compatibility checks, not an accuracy benchmark."""
from pathlib import Path
import importlib.util
import json
import sys
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
def main():
    torch.set_num_threads(2)
    fp=ROOT/'fpga_acoustic'
    spec=importlib.util.spec_from_file_location('training_cnn',fp/'record_wav/train_real_rtk_tdoa_cnn_final.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    examples=fp/'record_wav/examples_pair_features'
    for split,n in [('train',256),('val',128),('test',128)]:
        with np.load(examples/(split+'_000.npz'),allow_pickle=False) as z:
            assert z['X_gcc'].shape==(n,11,97)
            assert np.isfinite(z['X_gcc']).all()
            assert np.allclose(z['y_soft'].sum(axis=1),1,atol=1e-5)
    with np.load(examples/'test_000.npz') as z:
        feature=z['X_gcc'][:8].copy()
    for label,folder in [('real RTK CNN',fp/'models_cnn-srp-phat'),
                         ('simulation CNN',ROOT/'TDOA_Models_5_11_hhxx')]:
        d=torch.load(folder/'tdoa_cnn.pt',map_location='cpu',weights_only=False)
        model=module.TDOACNN(d['n_alpha'],d['n_lags'],d.get('base_channels',32),d.get('dropout',0.2))
        model.load_state_dict(d['model_state']);model.eval()
        with np.load(folder/'tdoa_cnn_norm.npz') as z:
            x=(feature-z['mu'])/np.maximum(z['sd'],1e-6)
        with torch.no_grad():
            p=model(torch.from_numpy(np.clip(x,-8,8).astype('float32'))[:,None]).softmax(-1)
        assert p.shape==(8,97) and torch.isfinite(p).all()
        print(f'PASS: {label}, CPU forward {tuple(p.shape)}. This is a compatibility test, not cross-dataset evaluation.')
    sys.path.insert(0,str(fp/'simulation'))
    from ico_doa_baseline import load_runtime
    ico=load_runtime(fp/'simulation/results/best.pt',device='cpu')
    assert ico['feature_profile']=='ico_r2_32ch_496pairs_unit_upper_48k_balanced_v4'
    print('PASS: published IcoCNN checkpoint loads in the corrected v4 adapter on CPU.')
if __name__=='__main__':
    main()
