"""Pure decoupled PDF-to-Markdown CPM 3-tier heterogeneous pipeline (no AI summary/classification)."""

from .cpm_pipeline import run_baseline, run_cpm_cpu, run_cpm_fpga

__all__ = ["run_baseline", "run_cpm_cpu", "run_cpm_fpga"]
