"""Rebuild a local WAV containing ONLY the archived analysis intervals."""
from pathlib import Path
import json
import numpy as np
import soundfile as sf

ROOT=Path(__file__).resolve().parents[1]
parts=ROOT/'data/hhxx_4_analysis_windows'
def main():
    meta=json.loads((parts/'parts.json').read_text())
    fs=meta['sample_rate']
    signal=np.zeros((round(meta['reconstruction_seconds']*fs),meta['channels']),dtype=np.int16)
    for part in meta['parts']:
        x,sr=sf.read(parts/part['file'],dtype='int16',always_2d=True)
        assert sr==fs and x.shape==(part['frames'],meta['channels'])
        start=part['start_sample']
        signal[start:start+len(x)]=x
    dest=ROOT/'fpga_acoustic/datasets_hhxx/hhxx_4_analysis_windows.wav'
    dest.parent.mkdir(exist_ok=True)
    sf.write(dest,signal,fs,subtype='PCM_16')
    print(dest)
    print('Only 0.5–2.5 s, 3.5–4.5 s and 20–25 s contain original samples; all other intervals are zero padding.')
if __name__=='__main__':
    main()
