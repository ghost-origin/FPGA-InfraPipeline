#!/usr/bin/env python3
"""Program q8_gemv_4hp.bit onto PYNQ-Z2 PL, lock FCLK0 to 100 MHz, and verify MMIO."""
import pathlib
import sys
import time

from pynq import Bitstream, MMIO
from pynq.ps import Clocks


def main() -> None:
    bit_path = pathlib.Path(
        sys.argv[1] if len(sys.argv) > 1 else "/home/xilinx/llm_infra/bitstream/q8_gemv_4hp.bit"
    )
    freq_mhz = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0

    if not bit_path.exists():
        raise FileNotFoundError(f"Bitstream not found: {bit_path}")

    print(f"[BIT] Downloading {bit_path} ({bit_path.stat().st_size} bytes)...", flush=True)
    bs = Bitstream(str(bit_path))
    bs.download()

    Clocks.fclk0_mhz = freq_mhz
    time.sleep(0.05)
    print(f"[CLK] FCLK0 actual = {Clocks.fclk0_mhz:.2f} MHz", flush=True)

    state = pathlib.Path("/sys/class/fpga_manager/fpga0/state").read_text().strip()
    print(f"[FPGA] fpga0 state = {state}", flush=True)

    mmio = MMIO(0x43C00000, 0x10000)
    ctrl = mmio.read(0x00)
    print(f"[MMIO] 0x43C00000 AP_CTRL = 0x{ctrl:08x} (expect bit2 ap_idle=1 -> 0x4)", flush=True)


if __name__ == "__main__":
    main()
