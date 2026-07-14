import numpy as np
import biotite.structure.io as strucio
import argparse as args

parser = args.ArgumentParser()
parser.add_argument('-i', '--input', type=str, required=True, help='input pdb file')
parser.add_argument('--before', type=str, required=True, help='from which chain id')
parser.add_argument('--after', type=str, required=True, help='to which chain id')
args = parser.parse_args()

array = strucio.load_structure(args.input)
mask = array.chain_id == args.before
array.chain_id[mask] = args.after

strucio.save_structure(args.input, array)
