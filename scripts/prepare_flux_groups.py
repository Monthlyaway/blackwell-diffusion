"""Prepare exact fused FLUX calibration groups from original BF16 captures."""
import argparse
from blackwell_quant.flux_fused import prepare_flux_groups


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', required=True, help='Original BF16 capture directory')
    p.add_argument('--output', required=True, help='Separate directory for the 304 fused groups')
    a = p.parse_args()
    manifest = prepare_flux_groups(a.source, a.output)
    print(f"Prepared {len(manifest)} fused groups in {a.output}", flush=True)


if __name__ == '__main__':
    main()
