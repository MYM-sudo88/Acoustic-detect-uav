"""Replot archived results into a separate output folder."""
from pathlib import Path
import argparse
import importlib.util

ROOT=Path(__file__).resolve().parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--table',action='store_true',help='Also produce an editable Word table; requires python-docx')
    p.add_argument('--out',type=Path,default=ROOT/'reproduced/paper_4_5_assets')
    args=p.parse_args()
    path=ROOT/'fpga_acoustic/simulation/results_12_2/paper_4_5_assets/make_paper_figures_and_table.py'
    spec=importlib.util.spec_from_file_location('paper_assets',path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    az,snr=m.read_rows(m.AZIMUTH_CSV),m.read_rows(m.SNR_CSV)
    m.validate_data(az,snr)
    m.HERE=args.out.resolve();m.HERE.mkdir(parents=True,exist_ok=True)
    m.make_plots(az,snr)
    if args.table:
        m.make_word_table(snr)
    print(m.HERE)
if __name__=='__main__':
    main()
