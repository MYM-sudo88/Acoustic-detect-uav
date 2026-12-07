"""Check the curated release; no hardware, training or network access is used."""
from pathlib import Path
import argparse
import ast
import csv
import hashlib
import json
import re
import warnings
import wave

ROOT=Path(__file__).resolve().parents[1]
MANIFEST=ROOT/'docs/file_manifest.json'
EXCLUDED={'__pycache__','.git','reproduced','runs'}
def files():
    return [p for p in sorted(ROOT.rglob('*')) if p.is_file()
            and not any(x in EXCLUDED or x.startswith('cache') for x in p.relative_to(ROOT).parts)
            and p!=MANIFEST and p.name not in {'validation_report.json','hhxx_4_analysis_windows.wav'}]
def read_rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        first=f.readline();f.seek(0)
        return list(csv.DictReader(f,delimiter='\t' if '\t' in first else ','))
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--write-manifest',action='store_true')
    args=parser.parse_args()
    selected=files()
    for p in selected:
        assert p.stat().st_size < 20*1024*1024,f'Unexpected large release file: {p}'
        if p.suffix=='.py':
            with warnings.catch_warnings():
                warnings.simplefilter('ignore',SyntaxWarning)
                tree=ast.parse(p.read_text(encoding='utf-8-sig'),filename=str(p))
            for node in ast.walk(tree):
                if isinstance(node,ast.Assign):
                    for name in node.targets:
                        if isinstance(name,ast.Name) and name.id in {'NTRIP_USER','NTRIP_PASS','API_KEY','SECRET_KEY'}:
                            assert not (isinstance(node.value,ast.Constant) and isinstance(node.value.value,str) and node.value.value.strip()),f'Literal credential found in {p.name}:{node.lineno}'
    sim=ROOT/'fpga_acoustic/simulation'
    methods={'cnn_srp_phat','srp_phat','tdoa_gcc_phat','ico_doa'}
    az=read_rows(sim/'results_12_2/azimuth/doa_sim_summary.csv')
    snr=read_rows(sim/'results_12_2/snr/doa_sim_summary_by_snr.csv')
    assert len(az)==144 and {r['method'] for r in az}==methods
    assert len(snr)==24 and {r['method'] for r in snr}==methods
    assert len({(r['method'],r['az_true_deg']) for r in az})==144
    assert len({(r['method'],r['snr_db']) for r in snr})==24
    assert (sim/'results/best.pt').read_bytes()==(sim/'results_12_2/best.pt').read_bytes()
    assert (sim/'TDOA_Models_5_11_hhxx/tdoa_cnn.pt').read_bytes()==(ROOT/'TDOA_Models_5_11_hhxx/tdoa_cnn.pt').read_bytes()
    meta=json.loads((ROOT/'data/hhxx_4_analysis_windows/parts.json').read_text())
    for part in meta['parts']:
        with wave.open(str(ROOT/'data/hhxx_4_analysis_windows'/part['file'])) as w:
            assert (w.getnchannels(),w.getframerate(),w.getnframes())==(32,48000,part['frames'])
    required=[sim/'icoDOA_LICENSE',sim/'icoCNN_LICENSE',sim/'einops_LICENSE',
              sim/'baseline/azimuth/doa_sim_all_results.csv',sim/'baseline/snr/doa_sim_all_results.csv',
              sim/'baseline/complex/trial_results.csv',ROOT/'models/detector/mfcc_inference_norm.npz']
    assert all(p.is_file() for p in required)
    entries=[{'path':p.relative_to(ROOT).as_posix(),'bytes':p.stat().st_size,
              'sha256':hashlib.sha256(p.read_bytes()).hexdigest()} for p in selected]
    if args.write_manifest:
        MANIFEST.write_text(json.dumps(entries,indent=2),encoding='utf-8')
    elif MANIFEST.exists():
        expected={r['path']:r for r in json.loads(MANIFEST.read_text())}
        actual={r['path']:r for r in entries}
        assert actual==expected,'Files changed or are missing since the release manifest; review differences.'
    print(f'PASS: {len(entries)} release files; {sum(e["bytes"] for e in entries)/1048576:.1f} MiB.')
    print('PASS: Python syntax, literal-credential check, source splits, result keys, model aliases, audio intervals and license files.')
    print('Checks do not establish scientific accuracy or replace full experiment evaluation.')
if __name__=='__main__':
    main()
